// Formal specification of Crucible's host conversation cache, retention/eviction
// accounting, shared chunk ownership, and disk-tier staging protocol.
// All file:line citations refer to commit 1b73316106ffbbd78a0feb08565e4d0b84495ac0:
//   - engine/serve/batch_conversation_cache.h (BCC)
//   - engine/serve/batch_state_disk.h (BSD)
//   - engine/runtime/conversation_cache.h (CC)
//   - engine/runtime/snapshot_bytes.h (SB)
//   - engine/serve/batch_prefix_disk.h (BPD)
//   - engine/serve/batch_prefix_save.h (BPS)
module convCacheDiskStage {
  // Variant toggles: all three fixes are live at commit 1b73316; regression mutants flip each to false.
  pure val FIX_UNALLOC_SAVE = true       // BPS:23,132,181,241 + BSD:121 SaveHostAvailable
  pure val FIX_UNALLOC_READ = true       // BPD:88 + BSD:126 StageMakeRoomAvailable
  pure val FIX_READAHEAD_NOSPILL = true  // BCC:934-938,1234-1246 invoke read_ahead_evicted_ even if !spill_

  // Finite bounds (1 host-memory unit = 1 GiB in budget/stage; 1 entry unit in retention).
  pure val MODES = Set("budget", "retention", "compat", "stage", "handoff")
  pure val DEFAULT_HOST_RESERVE = 8      // BCC:116 kDefaultHostReserve = 8 GiB
  pure val STAGE_KEEP_FREE = 10          // BSD:83 kStageKeepFree = 10 GiB
  pure val STAGE_CAP = 16                // BSD:84 kStageCap = 16 GiB
  pure val SPILL_SLACK = 2               // BSD:88 kSpillSlack = 2 GiB
  pure val DIRECT_MARGIN = 1             // scaled direct margin (BSD:93 kDirectMargin tested in compat)
  pure val WAIT_SECONDS = 25             // BSD:138 BatchReadQueue::kWaitSeconds
  pure val MIN_TOKENS = 16               // disk minimum token length in model
  pure val ROWS = 8                      // prefill grid width
  pure val MAX_OPS = 4                   // bounded operation depth per scenario

  // Eviction tiers (BCC:1058-1086).
  pure val T_KEPT = -1
  pure val T_SUPERSEDED = 0
  pure val T_COPY = 1
  pure val T_STALE = 2
  pure val T_TRIAL = 3
  pure val T_PROBATION = 4
  pure val T_IDLE = 5
  pure val T_EXTRA = 7
  pure val T_NEWEST = 8
  pure val T_WAITING = 9
  pure val T_SHARED_FLOOR = 10
  pure val T_WAITING_ALONE = 11
  pure val T_READ_AHEAD = 12

  // Canonical key table (0..8), shared verbatim with replay_driver.cpp:
  //   0: [1..8]              len=8  tenant=0 (Plain, Shared system prefix S0)
  //   1: [1..16]             len=16 tenant=0 (Plain, Session frontier extending S0)
  //   2: [1..21]             len=21 tenant=0 (Plain, generated tail extending 1)
  //   3: [1..8, 201..208]    len=16 tenant=0 (Plain, Session branch B extending S0)
  //   4: [301..316]          len=16 tenant=0 (Plain, independent Session C)
  //   5: [1..16]             len=16 tenant=1 (Plain, same tokens as 1, other tenant)
  //   6: [1..21]             len=21 tenant=2 (YaRN2, same tokens as 2, RoPE tenant)
  //   7: [401..416]          len=16 tenant=0 (Plain, independent Session D)
  //   8: [1..24]             len=24 tenant=0 (Plain, speculative header frontier)
  pure def keyLen(k: int): int =
    if (k == 0) 8
    else if (k == 2 or k == 6) 21
    else if (k == 8) 24
    else 16

  pure def keyTenant(k: int): int =
    if (k == 5) 1 else if (k == 6) 2 else 0

  // BSD:224 DiskKeepsRope: YaRN tenant (2) never goes to or comes from disk.
  pure def diskKeepsRope(k: int): bool = keyTenant(k) != 2

  // Token-only prefix check (for BCC:1092 Held and BSD:205 BatchReadQueue::Prefix).
  pure def tokenPrefix(a: int, b: int): bool =
    if (a == b) true
    else if (a == 0) Set(0, 1, 2, 3, 5, 6, 8).contains(b)
    else if (a == 1 or a == 5) Set(1, 2, 5, 6, 8).contains(b)
    else if (a == 2 or a == 6) Set(2, 6, 8).contains(b)
    else false

  // BCC:1034-1040 Extends: same policy/tenant, strict length, token prefix.
  pure def strictExtends(longer: int, prefix: int): bool =
    keyTenant(longer) == keyTenant(prefix) and keyLen(prefix) < keyLen(longer) and tokenPrefix(prefix, longer)

  pure def sameOrExtends(longer: int, prefix: int): bool =
    keyTenant(longer) == keyTenant(prefix) and keyLen(prefix) <= keyLen(longer) and tokenPrefix(prefix, longer)

  // Physical chunks (1 unit each) owned by canonical keys in budget/stage families.
  // Key 2 can share chunk 10 with Key 1 (SharedSave::kept = Set(10), host_bytes = 1).
  pure def chunksOf(k: int, nBytes: int, sharedBase: bool): Set[int] =
    if (nBytes == 1) Set(k * 10 + 1)
    else if (k == 2 and sharedBase) Set(10, 21)
    else Set(k * 10, k * 10 + 1)

  type CacheEntry = {
    key: int,
    bytes: int,
    chunks: Set[int],
    shared: bool,
    promptOnly: bool,
    speculative: bool,
    confirmed: bool,
    proven: bool,
    superseded: bool,
    stale: bool,
    haveCarry: bool,
    guarded: bool,
  }
  type QueuedSpill = { key: int, bytes: int, chunks: Set[int] }
  type StagedRead = { key: int, bytes: int, allocated: bool, ready: bool }
  type WaitEntry = { key: int, pos: int, stale: bool }
  type TakenTag = { key: int, tag: int }

  type CompatOut = {
    ok: bool,
    word: str,
    fits: bool,
    waitCause: str,
    frontiers: List[int],
    frontierShared: List[bool],
    frontierSpec: List[bool],
  }

  type World = {
    ops: int,
    budget: int,
    live: int,
    hostReserve: int,
    hostFloor: int,
    spillSlack: int,      // -1 means unlimited (UINT64_MAX)
    directMargin: int,
    probation: bool,
    spillEnabled: bool,
    diskKeepsForeign: bool,
    initialRam: int,
    avail: int,
    ledgerNet: int,
    entries: List[CacheEntry],
    residentKey: int,     // -1 none
    heldKey: int,         // -1 none
    pdLeaseKey: int,      // -1 none
    pdLeaseBytes: int,
    pdLeaseChunks: Set[int],
    writerQueue: List[QueuedSpill],
    stagedReads: List[StagedRead],
    onDisk: Set[int],
    waitQueue: List[WaitEntry],
    takenTags: List[TakenTag],
    nextTag: int,
    lastRefusal: str,
    evictions: int,
    supersededEvictions: int,
    spilledCount: int,
    spilledNonEligible: bool, // ghost: true if kSuperseded or kCopy ever reached spill hook
    uafChunk: bool,           // ghost: true if any chunk in live/kept was freed prematurely
    oomFallbackLost: bool,    // ghost: true if deferred fallback was evicted on OOM/PdLease
    directSaveCalls: int,
    directLastResult: str,
    directLastRefusedArg: str,
    directLastKey: int,
    directEligible: bool,
    lastStageState: str,      // "none", "reading", "ready", "failed"
    lastStageReason: str,
    lastWaitCause: str,
    lastReadRoom: str,        // "", "start", "wait", "refuse"
    lastSpuriousRefuse: bool, // ghost: Finding 2 detector
    lastReadAheadLost: bool,  // ghost: Finding 3 detector
    lastDirectRoom: int,
    lastFoundKey: int,        // -1 none
    lastQueryTenant: int,
    lastQueryCarryReq: bool,
    lastMtpAccepted: bool,
    lastMtpValid: bool,
    lastFreedSum: int,
    lastExpectedFreed: int,
    lastOversizedOk: bool,
    lastNormalBypass: bool,   // ghost: true if two normal reads bypassed budget
    compat: CompatOut,
  }

  type Command = { op: str, k: int, a: int, b: int }
  type Result = { w: World, status: str, valOut: int }

  pure def cmd(op: str, k: int, a: int, b: int): Command = { op: op, k: k, a: a, b: b }
  pure def reply(w: World, status: str, valOut: int): Result = { w: w, status: status, valOut: valOut }

  pure val EMPTY_COMPAT: CompatOut = {
    ok: true, word: "", fits: true, waitCause: "none",
    frontiers: List(), frontierShared: List(), frontierSpec: List(),
  }

  pure def baseWorld(budget: int, live: int, reserve: int, floor: int, slack: int,
                     margin: int, probation: bool, spill: bool, ram: int, disk: Set[int]): World = {
    ops: 0, budget: budget, live: live, hostReserve: reserve, hostFloor: floor,
    spillSlack: slack, directMargin: margin, probation: probation, spillEnabled: spill,
    diskKeepsForeign: false, initialRam: ram, avail: ram, ledgerNet: 0,
    entries: List(), residentKey: -1, heldKey: -1,
    pdLeaseKey: -1, pdLeaseBytes: 0, pdLeaseChunks: Set(),
    writerQueue: List(), stagedReads: List(), onDisk: disk,
    waitQueue: List(), takenTags: List(), nextTag: 0,
    lastRefusal: "host", evictions: 0, supersededEvictions: 0, spilledCount: 0,
    spilledNonEligible: false, uafChunk: false, oomFallbackLost: false,
    directSaveCalls: 0, directLastResult: "", directLastRefusedArg: "", directLastKey: -1,
    directEligible: false, lastStageState: "none", lastStageReason: "", lastWaitCause: "none",
    lastReadRoom: "", lastSpuriousRefuse: false, lastReadAheadLost: false, lastDirectRoom: 0,
    lastFoundKey: -1, lastQueryTenant: 0, lastQueryCarryReq: false,
    lastMtpAccepted: true, lastMtpValid: true, lastFreedSum: 0, lastExpectedFreed: 0,
    lastOversizedOk: true, lastNormalBypass: false, compat: EMPTY_COMPAT,
  }

  // Initial worlds for each of the 5 scenario families.
  pure def begin(mode: str): World =
    if (mode == "budget")
      baseWorld(4, 1, DEFAULT_HOST_RESERVE, STAGE_KEEP_FREE, SPILL_SLACK, DIRECT_MARGIN, false, true, 18, Set())
    else if (mode == "retention")
      baseWorld(2, 1, DEFAULT_HOST_RESERVE, 0, -1, 0, true, true, 24, Set())
    else if (mode == "compat")
      baseWorld(6, 2, DEFAULT_HOST_RESERVE, 0, -1, 0, false, false, 24, Set())
    else if (mode == "stage")
      baseWorld(6, 1, DEFAULT_HOST_RESERVE, STAGE_KEEP_FREE, SPILL_SLACK, DIRECT_MARGIN, true, true, 14, Set(3, 4, 5))
    else // "handoff"
      baseWorld(4, 1, DEFAULT_HOST_RESERVE, STAGE_KEEP_FREE, SPILL_SLACK, DIRECT_MARGIN, false, true, 16, Set())

  // --- Pure math helpers citing exact header lines ---
  pure def max2(x: int, y: int): int = if (x > y) x else y
  pure def min2(x: int, y: int): int = if (x < y) x else y

  // BCC:172 HostReserve = max(host_reserve_, host_floor_).
  pure def hostReserveEff(w: World): int = max2(w.hostReserve, w.hostFloor)

  // BCC:190-193 DirectRoom(available) = max(0, available - (HostReserve() + direct_margin_)).
  pure def directRoom(w: World, available: int): int = {
    val keep = hostReserveEff(w) + w.directMargin
    if (available > keep) available - keep else 0
  }

  // Exact byte sums over lists.
  pure def cacheBytes(entries: List[CacheEntry]): int =
    entries.foldl(0, (acc, e) => acc + e.bytes)

  pure def queuedBytes(q: List[QueuedSpill]): int =
    q.foldl(0, (acc, s) => acc + s.bytes)

  pure def stagedBytes(rs: List[StagedRead]): int =
    rs.foldl(0, (acc, r) => acc + r.bytes)

  pure def unallocatedBytes(rs: List[StagedRead]): int =
    rs.foldl(0, (acc, r) => acc + (if (r.allocated) 0 else r.bytes))

  pure def allocatedStagedBytes(rs: List[StagedRead]): int =
    rs.foldl(0, (acc, r) => acc + (if (r.allocated) r.bytes else 0))

  // Physical chunks currently held by any live owner.
  pure def allLiveChunks(entries: List[CacheEntry], q: List[QueuedSpill], pdChunks: Set[int]): Set[int] = {
    val ec = entries.foldl(Set(), (acc, e) => acc.union(e.chunks))
    val qc = q.foldl(ec, (acc, s) => acc.union(s.chunks))
    qc.union(pdChunks)
  }

  pure def chunkRefCount(entries: List[CacheEntry], q: List[QueuedSpill], pdChunks: Set[int], c: int): int = {
    val ec = entries.foldl(0, (acc, e) => acc + (if (e.chunks.contains(c)) 1 else 0))
    val qc = q.foldl(ec, (acc, s) => acc + (if (s.chunks.contains(c)) 1 else 0))
    qc + (if (pdChunks.contains(c)) 1 else 0)
  }

  // SB:569-585 OwnBytes(kept) and BCC:1333-1341 Freed(item, kept).
  pure def ownBytes(w: World, e: CacheEntry, kept: Set[int]): int = {
    val ownChunks = e.chunks.filter(c =>
      chunkRefCount(w.entries, w.writerQueue, w.pdLeaseChunks, c) <= 1 and not(kept.contains(c))
    )
    ownChunks.size()
  }

  // BCC:1342-1348 InstallOutside: staged + (slack unlimited ? queued : max(0, queued - slack)).
  pure def outsideBytes(w: World, reading: bool): int = {
    val q = if (reading) 0 else queuedBytes(w.writerQueue)
    val counted = if (w.spillSlack < 0) q else if (q > w.spillSlack) q - w.spillSlack else 0
    stagedBytes(w.stagedReads) + counted
  }

  // BCC:180-185 SpillBudgetRoom(extra).
  pure def spillBudgetRoom(w: World, curCacheBytes: int, extra: int): int =
    if (w.spillSlack < 0) 999
    else {
      val held = curCacheBytes + stagedBytes(w.stagedReads) + queuedBytes(w.writerQueue) + extra
      val ceiling = w.budget + w.spillSlack
      if (ceiling > held) ceiling - held else 0
    }

  // BSD:97-101 StageRoom(staged, available, reserve, unallocated).
  pure def stageRoom(staged: int, available: int, reserve: int, unallocated: int): int = {
    val keep = max2(reserve, STAGE_KEEP_FREE)
    val effAvail = if (available > unallocated) available - unallocated else 0
    val extra = if (effAvail > keep) effAvail - keep else 0
    min2(STAGE_CAP, staged + extra)
  }

  // BSD:113-117 ReadRoom(staged, available, reserve, unallocated, pending, bytes).
  pure def readRoom(staged: int, available: int, reserve: int, unallocated: int,
                    pending: int, bytes: int): str =
    if (staged + bytes <= stageRoom(staged, available, reserve, unallocated)) "start"
    else if (pending > 0 and staged + bytes <= stageRoom(staged, available + pending, reserve, unallocated)) "wait"
    else "refuse"

  // BSD:71-77 StageWaitCause(status).
  pure def stageWaitCause(state: str, reason: str): str =
    if (state == "reading") (if (reason == "writing") "writer" else if (reason == "freeing") "room" else "reader")
    else if (state != "none") "none"
    else if (reason == "busy") "writer"
    else if (Set("room", "protected", "spill", "memory", "host").contains(reason)) "room"
    else "none"

  // BSD:532-534 BatchDiskTier::DirectRefusal.
  pure def directRefusal(refused: str): bool =
    Set("protected", "host", "memory", "budget").contains(refused)

  // BCC:42-55 BatchCacheFrontiers(length, boundary, rows, shared).
  // Returns (positions, isSharedList, isSpecList).
  pure def computeFrontiers(promptLen: int, boundary: int, rows: int, shared: int):
      { pos: List[int], sh: List[bool], sp: List[bool] } = {
    val stableOwn = if (boundary > 0) boundary else promptLen
    val own = (stableOwn / rows) * rows
    val sharedLim = if (shared > 0) min2(shared, stableOwn) else 0
    val common = if (shared > 0) (sharedLim / rows) * rows else 0
    val header = if (rows > 0 and promptLen > 0) ((promptLen - 1) / rows) * rows else 0
    val hasCommon = common > 0 and common != own
    val hasOwn = own > 0
    val ownIsShared = common == own
    val hasHeader = boundary > 0 and header > own and header > common
    val p1 = if (hasCommon) List(common) else List()
    val s1 = if (hasCommon) List(true) else List()
    val f1 = if (hasCommon) List(false) else List()
    val p2 = if (hasOwn) p1.append(own) else p1
    val s2 = if (hasOwn) s1.append(ownIsShared) else s1
    val f2 = if (hasOwn) f1.append(false) else f1
    val p3 = if (hasHeader) p2.append(header) else p2
    val s3 = if (hasHeader) s2.append(false) else s2
    val f3 = if (hasHeader) f2.append(true) else f2
    { pos: p3, sh: s3, sp: f3 }
  }

  // BCC:77-82 BatchCacheMtpState(length, mpos, haveCarry, pending).
  pure def mtpStateValid(resLen: int, mpos: int, haveCarry: bool, pending: int): bool = {
    val empty = mpos == 0 and not(haveCarry) and pending == 0
    val held = resLen > 0 and haveCarry and mpos == resLen - 1 and pending == 0
    empty or held
  }

  // BCC:83-103 BatchCacheConsumerCompatible and BatchCacheRejectWord.
  pure def consumerCompatible(promptOnly: bool, resLen: int, promptLen: int, boundary: int,
                              warmup: int, rows: int): bool = {
    val stable = if (boundary > 0) boundary else promptLen
    and {
      rows > 0, promptOnly, resLen > 0, resLen <= stable,
      resLen <= warmup, resLen <= promptLen, resLen % rows == 0,
    }
  }

  pure def rejectWord(promptOnly: bool, resLen: int, promptLen: int, boundary: int,
                      warmup: int, rows: int): str = {
    val stable = if (boundary > 0) boundary else promptLen
    if (rows <= 0) "rows"
    else if (not(promptOnly)) "tail"
    else if (resLen == 0) "empty"
    else if (resLen > promptLen) "above_prompt"
    else if (resLen > min2(stable, warmup)) "above_limit"
    else if (resLen % rows != 0) "off_grid"
    else ""
  }

  // BSD:39-44 DiskStateFits.
  pure def diskStateFits(promptOnly: bool, keyLength: int, prompt: int, boundary: int,
                         limit: int, rows: int, replay: bool): bool =
    if (not(promptOnly)) replay and keyLength + 1 <= prompt
    else {
      val stable = if (boundary > 0) boundary else prompt
      keyLength <= min2(stable, limit) and consumerCompatible(true, keyLength, prompt, boundary, limit, rows)
    }

  // --- BatchConversationCache::Plan and Admit (BCC:1100-1330) ---
  pure def isCopy(w: World, e: CacheEntry): bool =
    not(e.promptOnly) and w.residentKey >= 0 and e.key == w.residentKey

  // BCC:1092-1095 Held: same tenant and token prefix.
  pure def isHeld(w: World, e: CacheEntry): bool =
    w.heldKey >= 0 and keyTenant(e.key) == keyTenant(w.heldKey) and tokenPrefix(e.key, w.heldKey)

  pure def isPdLeased(w: World, e: CacheEntry): bool =
    w.pdLeaseKey >= 0 and e.key == w.pdLeaseKey

  pure def onProbation(w: World, e: CacheEntry): bool =
    w.probation and not(e.proven)

  pure def hasSharedKey(entries: List[CacheEntry], k: int): bool =
    entries.foldl(false, (acc, e) => acc or (e.shared and e.key == k))

  // Compute Plan() base tier, newest_ membership, and shared_floor_ key (BCC:1100-1211).
  pure def computePlan(w: World): {
    tiers: int -> int,
    newestKeys: Set[int],
    floorKey: int,
    aloneKeys: Set[int],
  } = {
    val es = w.entries
    val confirmed = es.select(e => not(e.superseded) and e.confirmed and not(isCopy(w, e)) and not(onProbation(w, e)))
    val heads = confirmed.select(e =>
      confirmed.foldl(true, (ok, o) => ok and not(strictExtends(o.key, e.key)))
    )
    // Heads are already in MRU (used descending) order.
    val liveHeads = heads.indices().filter(i => i < w.live and not(heads.nth(i).stale))
      .map(i => heads.nth(i).key)
    val staleHeads = heads.select(h => h.stale).foldl(Set(), (s, h) => s.union(Set(h.key)))
    val allHeadKeys = heads.foldl(Set(), (s, h) => s.union(Set(h.key)))

    // Owner of an entry: longest head that it strictly extends (-1 if none).
    def ownerOf(e) = heads.foldl(-1, (best, h) =>
      if (strictExtends(e.key, h.key) and (best < 0 or keyLen(h.key) > keyLen(best))) h.key else best
    )

    val keySet = es.foldl(Set(), (s, e) => s.union(Set(e.key)))
    val baseTiers = keySet.mapBy(k => {
      val e = es.select(x => x.key == k).head()
      val own = ownerOf(e)
      val headKey = if (allHeadKeys.contains(k)) k else own
      if (e.superseded) T_SUPERSEDED
      else if (isCopy(w, e)) T_COPY
      else if (headKey >= 0 and staleHeads.contains(headKey)) T_STALE
      else if (onProbation(w, e)) (if (e.confirmed) T_PROBATION else T_TRIAL)
      else if (allHeadKeys.contains(k)) (if (liveHeads.contains(k)) T_KEPT else T_WAITING)
      else T_EXTRA
    })

    // BCC:1154-1185 newest_ set (deepest non-idle entry per lineage; at most live unproven).
    val unprovenDeep = es.select(e => {
      val lv = baseTiers.get(e.key)
      val own = ownerOf(e)
      val headKey = if (own >= 0) own else if (allHeadKeys.contains(e.key)) e.key else -1
      val isIdle = if (headKey >= 0) staleHeads.contains(headKey) else e.stale
      val deepest = es.foldl(true, (ok, o) => ok and not(strictExtends(o.key, e.key)))
      not(e.superseded) and lv >= T_STALE and lv <= T_EXTRA and not(isIdle) and deepest and onProbation(w, e)
    })
    val provenDeep = es.select(e => {
      val lv = baseTiers.get(e.key)
      val own = ownerOf(e)
      val headKey = if (own >= 0) own else if (allHeadKeys.contains(e.key)) e.key else -1
      val isIdle = if (headKey >= 0) staleHeads.contains(headKey) else e.stale
      val deepest = es.foldl(true, (ok, o) => ok and not(strictExtends(o.key, e.key)))
      not(e.superseded) and lv >= T_STALE and lv <= T_EXTRA and not(isIdle) and deepest and not(onProbation(w, e))
    })
    val keptUnproven = unprovenDeep.indices().filter(i => i < max2(w.live, 1))
      .map(i => unprovenDeep.nth(i).key)
    val newestKeys = provenDeep.foldl(keptUnproven, (s, e) => s.union(Set(e.key)))

    // BCC:1191-1209 shared_floor_ (Shared prefix extended by >= 2 non-superseded branches).
    val branches = es.select(e =>
      not(e.superseded) and es.foldl(true, (ok, o) => ok and (o.superseded or not(strictExtends(o.key, e.key))))
    )
    val floorPick = es.foldl({ k: -1, cnt: 1 }, (best, e) => {
      val lv = baseTiers.get(e.key)
      if (e.superseded or not(e.shared) or lv < T_IDLE or lv > T_WAITING) best
      else {
        val c = branches.select(b => strictExtends(b.key, e.key)).length()
        if (c > best.cnt or (best.k >= 0 and c == best.cnt and keyLen(e.key) > keyLen(best.k)))
          { k: e.key, cnt: c }
        else best
      }
    })
    val floorKey = floorPick.k

    // BCC:1283-1288 alone: kWaiting entries not extending shared_floor_ and not disk_keeps_.
    val aloneKeys = if (floorKey < 0) Set()
      else keySet.filter(k =>
        baseTiers.get(k) == T_WAITING and not(strictExtends(k, floorKey)) and
        not(w.diskKeepsForeign and k == 4)
      )

    { tiers: baseTiers, newestKeys: newestKeys, floorKey: floorKey, aloneKeys: aloneKeys }
  }

  // BCC:1289-1317 effective victim rank inside Admit (-1 = protected / never evicted).
  pure def admitRank(w: World, e: CacheEntry, baseTier: int, newestKeys: Set[int],
                     floorKey: int, aloneKeys: Set[int], incomingShared: bool,
                     resident: bool, speculative: bool, reading: bool,
                     incomingKey: int, readAheadAllow: Set[int]): int =
    if (isHeld(w, e)) T_KEPT
    else if (isPdLeased(w, e)) T_KEPT
    else if (not(incomingShared) and e.shared and
             (reading or speculative or (incomingKey >= 0 and sameOrExtends(incomingKey, e.key)))) T_KEPT
    else if (resident and baseTier > T_SUPERSEDED) T_KEPT
    else if (speculative and (baseTier == T_WAITING or baseTier == T_PROBATION or e.key == floorKey)) T_KEPT
    else if (baseTier == T_KEPT and reading and
             (readAheadAllow.contains(e.key) or w.onDisk.contains(e.key))) T_READ_AHEAD
    else if (newestKeys.contains(e.key)) T_NEWEST
    else if (e.key == floorKey) T_SHARED_FLOOR
    else if (aloneKeys.contains(e.key)) T_WAITING_ALONE
    else if (not(incomingShared) and e.shared and baseTier >= T_TRIAL and baseTier < T_WAITING) T_WAITING
    else baseTier

  // Stable LRU-first selection of victims ordered by ascending rank (CC:158-173).
  // `lruList` is entries reversed (LRU first, matching CC:158-162 backward iteration).
  pure def reverseEntries(es: List[CacheEntry]): List[CacheEntry] =
    es.foldl(List(), (acc, e) => List(e).concat(acc))

  pure def sortVictims(items: List[{ e: CacheEntry, rank: int }]): List[{ e: CacheEntry, rank: int }] = {
    // Stable bucket sort across finite ranks 0..12.
    val ranks = List(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    ranks.foldl(List(), (acc, r) => acc.concat(items.select(x => x.rank == r)))
  }

  // CC:149-182 ReserveHost + BCC:1215-1249 SpillVictims + HandVictims.
  pure def admitAndSpill(w: World, bytes: int, hostBytes: int, available: int, reserve: int,
                         incomingShared: bool, resident: bool, speculative: bool, reading: bool,
                         checkBudget: bool, incomingKey: int, kept: Set[int],
                         fallbackKey: int, readAheadAllow: Set[int],
                         readAheadAcceptDisk: bool, spillAccept: bool):
      {
        ok: bool, refusal: str, w: World,
        deferredKey: int, deferredTier: int,
        freedSum: int, expectedFreed: int,
      } = {
    val curBytes = cacheBytes(w.entries)
    val outBytes = outsideBytes(w, reading)
    val needed = reserve + hostBytes
    val shortBy = if (needed > available) needed - available else 0
    val over = if (checkBudget and curBytes + outBytes + bytes > w.budget)
                 curBytes + outBytes + bytes - w.budget
               else 0
    if (over == 0 and shortBy == 0) {
      ok: true, refusal: "", w: w, deferredKey: -1, deferredTier: -1, freedSum: 0, expectedFreed: 0
    } else {
      val plan = computePlan(w)
      val lru = reverseEntries(w.entries)
      val cand = lru.foldl(List(), (acc, e) => {
        val r = admitRank(w, e, plan.tiers.get(e.key), plan.newestKeys, plan.floorKey, plan.aloneKeys,
                          incomingShared, resident, speculative, reading, incomingKey, readAheadAllow)
        if (r >= 0) acc.append({ e: e, rank: r }) else acc
      })
      val ordered = sortVictims(cand)
      val picked = ordered.foldl({ vs: List(), room: 0, hostRoom: 0 }, (acc, candItem) =>
        if (acc.room >= over and acc.hostRoom >= shortBy) acc
        else {
          val rel = ownBytes(w, candItem.e, kept)
          { vs: acc.vs.append(candItem), room: acc.room + candItem.e.bytes, hostRoom: acc.hostRoom + rel }
        }
      )
      if (picked.room < over or picked.hostRoom < shortBy) {
        val why = if (resident) "resident"
                  else if (available + curBytes >= needed) "protected"
                  else "host"
        { ok: false, refusal: why, w: { ...w, lastRefusal: why },
          deferredKey: -1, deferredTier: -1, freedSum: 0, expectedFreed: 0 }
      } else {
        // CC:175 keep_fallback: sole victim == deferred fallback and !shortBy.
        val sole = picked.vs.length() == 1 and shortBy == 0 and
                   fallbackKey >= 0 and picked.vs.head().e.key == fallbackKey
        if (sole) {
          { ok: true, refusal: "", w: w, deferredKey: fallbackKey, deferredTier: picked.vs.head().rank,
            freedSum: 0, expectedFreed: 0 }
        } else {
          val evictedKeys = picked.vs.foldl(Set(), (s, x) => s.union(Set(x.e.key)))
          val remainingEntries = w.entries.select(e => not(evictedKeys.contains(e.key)))
          val supCount = picked.vs.select(x => x.e.superseded).length()
          val freedTotal = picked.vs.foldl(0, (acc, x) => acc + ownBytes(w, x.e, kept))
          val expectedFreedTotal = picked.vs.foldl(0, (acc, x) => {
            val trueOwn = x.e.chunks.filter(c =>
              chunkRefCount(w.entries, w.writerQueue, w.pdLeaseChunks, c) <= 1 and not(kept.contains(c))
            ).size()
            acc + trueOwn
          })
          val newCacheBytes = cacheBytes(remainingEntries)

          // BCC:1215-1249 SpillVictims + HandVictims.
          val spillHostNeed = hostReserveEff(w) + (if (reading) 0 else hostBytes)
          val spillHostRoom0 = if (available + freedTotal > spillHostNeed) available + freedTotal - spillHostNeed else 0
          val spillBudRoom0 = if (reading) 999 else spillBudgetRoom(w, newCacheBytes, hostBytes)

          val handed = picked.vs.foldl({
            entries: remainingEntries,
            q: w.writerQueue,
            hRoom: spillHostRoom0,
            bRoom: spillBudRoom0,
            avail: w.avail,
            ledger: w.ledgerNet,
            spilled: 0,
            badSpill: false,
            raKept: false,
            raLost: false,
            uaf: false,
            tags: w.takenTags,
            nextTag: w.nextTag,
          }, (st, x) => {
            val v = x.e
            val tier = x.rank
            val eligibleSpill = tier >= T_STALE
            val vFreed = ownBytes(w, v, kept)
            val effRoom = min2(st.hRoom, st.bRoom)
            // BSD:243-252 BatchDiskTier::Spill uses caller-adjusted room without subtracting UnallocatedReadBytes again.
            val diskRoom = effRoom
            val spillRuns = w.spillEnabled and eligibleSpill
            val tookSpill = spillRuns and spillAccept and diskKeepsRope(v.key) and v.bytes <= diskRoom
            val badSpill = st.badSpill or (spillRuns and not(eligibleSpill))

            if (tookSpill) {
              // Victim moves to writerQueue: lease and chunks stay alive until writer completes.
              val newQ = st.q.append({ key: v.key, bytes: v.bytes, chunks: v.chunks })
              val nextHR = if (st.hRoom > vFreed) st.hRoom - vFreed else 0
              val nextBR = if (st.bRoom == 999) 999 else if (st.bRoom > v.bytes) st.bRoom - v.bytes else 0
              val tagAdded = if (tier == T_READ_AHEAD) st.nextTag + 1 else st.nextTag
              val newTags = if (tier == T_READ_AHEAD) st.tags.append({ key: v.key, tag: tagAdded }) else st.tags
              { ...st, q: newQ, hRoom: nextHR, bRoom: nextBR, spilled: st.spilled + 1,
                badSpill: badSpill, tags: newTags, nextTag: tagAdded }
            } else if (tier == T_READ_AHEAD) {
              // Finding 3 (BCC:934-938): when !spill_, OnEvicted records kReadAhead only if FIX_READAHEAD_NOSPILL.
              val callbackRuns = w.spillEnabled or FIX_READAHEAD_NOSPILL
              val stayOut = readAheadAcceptDisk and w.onDisk.contains(v.key)
              if (callbackRuns and not(stayOut)) {
                // Reinsert victim at MRU front (CC:185): lease and chunks stay alive.
                { ...st, entries: List(v).concat(st.entries), raKept: true, badSpill: badSpill }
              } else {
                // Victim leaves cache without spilling: release unshared chunks and lease.
                val liveAfter = allLiveChunks(st.entries, st.q, w.pdLeaseChunks)
                val releasedChunks = v.chunks.filter(c => not(liveAfter.contains(c)))
                val uaf = st.uaf or releasedChunks.exists(c => kept.contains(c) or liveAfter.contains(c))
                val tagAdded = if (callbackRuns) st.nextTag + 1 else st.nextTag
                val newTags = if (callbackRuns) st.tags.append({ key: v.key, tag: tagAdded }) else st.tags
                val lostPoint = not(callbackRuns) and not(stayOut)
                { ...st, avail: st.avail + releasedChunks.size(), ledger: st.ledger - v.bytes,
                  badSpill: badSpill, raLost: st.raLost or lostPoint, uaf: uaf,
                  tags: newTags, nextTag: tagAdded }
              }
            } else {
              // Non-spilled victim leaves cache: release only chunks with no remaining owner.
              val liveAfter = allLiveChunks(st.entries, st.q, w.pdLeaseChunks)
              val releasedChunks = v.chunks.filter(c => not(liveAfter.contains(c)))
              val uaf = st.uaf or releasedChunks.exists(c => kept.contains(c) or liveAfter.contains(c))
              { ...st, avail: st.avail + releasedChunks.size(), ledger: st.ledger - v.bytes,
                badSpill: badSpill, uaf: uaf }
            }
          })

          val postW = {
            ...w,
            entries: handed.entries,
            writerQueue: handed.q,
            avail: handed.avail,
            ledgerNet: handed.ledger,
            evictions: w.evictions + picked.vs.length(),
            supersededEvictions: w.supersededEvictions + supCount,
            spilledCount: w.spilledCount + handed.spilled,
            spilledNonEligible: w.spilledNonEligible or handed.badSpill,
            uafChunk: w.uafChunk or handed.uaf,
            lastReadAheadLost: handed.raLost,
            takenTags: handed.tags,
            nextTag: handed.nextTag,
            lastRefusal: if (handed.raKept) "spill" else w.lastRefusal,
          }
          { ok: not(handed.raKept), refusal: if (handed.raKept) "spill" else "", w: postW,
            deferredKey: -1, deferredTier: -1, freedSum: freedTotal, expectedFreed: expectedFreedTotal }
        }
      }
    }
  }

  // BCC:979-997 Supersede and Unmark.
  pure def markSuperseded(entries: List[CacheEntry], incomingKey: int, onlyPrompt: bool):
      { entries: List[CacheEntry], newlyMarked: Set[int], fallbackKey: int } = {
    val init = { entries: List(), newlyMarked: Set(), fallbackKey: -1, fbLen: 0 }
    val res = entries.foldl(init, (acc, e) => {
      val ok = not(e.shared) and (not(onlyPrompt) or e.promptOnly) and strictExtends(incomingKey, e.key)
      if (not(ok)) { ...acc, entries: acc.entries.append(e) }
      else {
        val nextFb = if (acc.fallbackKey < 0 or keyLen(e.key) > acc.fbLen) e.key else acc.fallbackKey
        val nextLen = if (acc.fallbackKey < 0 or keyLen(e.key) > acc.fbLen) keyLen(e.key) else acc.fbLen
        val nextMarked = if (e.superseded) acc.newlyMarked else acc.newlyMarked.union(Set(e.key))
        { entries: acc.entries.append({ ...e, superseded: true }),
          newlyMarked: nextMarked, fallbackKey: nextFb, fbLen: nextLen }
      }
    })
    { entries: res.entries, newlyMarked: res.newlyMarked, fallbackKey: res.fallbackKey }
  }

  pure def unmarkSuperseded(entries: List[CacheEntry], marked: Set[int]): List[CacheEntry] =
    entries.foldl(List(), (acc, e) =>
      acc.append(if (marked.contains(e.key)) { ...e, superseded: false } else e)
    )

  // BCC:304-386 Capture / CaptureTail unified transition.
  pure def doSave(w: World, k: int, bytes: int, shared: bool, promptOnly: bool,
                  speculative: bool, resident: bool, sharedBase: bool,
                  oom: bool, haveCarry: bool, guarded: bool, availOverride: int): Result = {
    if (bytes <= 0 or bytes > w.budget)
      reply({ ...w, lastRefusal: "budget" }, "refused", 0)
    else if (not(shared) and hasSharedKey(w.entries, k))
      reply({ ...w, lastRefusal: "present" }, "refused", 0)
    else {
      // BCC:959-966 ExtendsProven before Admit.
      val extendsProven = w.entries.foldl(false, (acc, e) => acc or (e.proven and strictExtends(k, e.key)))
      val doSup = not(speculative)
      val sup = if (doSup) markSuperseded(w.entries, k, promptOnly)
                else { entries: w.entries, newlyMarked: Set(), fallbackKey: -1 }
      val w1 = { ...w, entries: sup.entries }
      val kept = if (sharedBase and k == 2) Set(10) else Set()
      val hostBytes = if (sharedBase and k == 2 and bytes == 2) 1 else bytes
      val unalloc = unallocatedBytes(w1.stagedReads)
      val rawAvail = if (availOverride >= 0) availOverride else w1.avail
      val effAvail = if (FIX_UNALLOC_SAVE) (if (rawAvail > unalloc) rawAvail - unalloc else 0) else rawAvail
      val adm = admitAndSpill(w1, bytes, hostBytes, effAvail, hostReserveEff(w1),
                              shared, resident, speculative, false, true, k, kept,
                              sup.fallbackKey, Set(), false, true)
      if (not(adm.ok)) {
        val restored = unmarkSuperseded(adm.w.entries, sup.newlyMarked)
        reply({ ...adm.w, entries: restored, lastRefusal: adm.refusal,
                lastFreedSum: adm.freedSum, lastExpectedFreed: adm.expectedFreed }, "refused", 0)
      } else if (oom) {
        // BCC:337,384 bad_alloc: MemoryLease RAII releases bytes, Unmark restores marks, deferred fallback stays!
        val restored = unmarkSuperseded(adm.w.entries, sup.newlyMarked)
        val fbLost = sup.fallbackKey >= 0 and w.entries.select(e => e.key == sup.fallbackKey).length() > 0 and
                     restored.select(e => e.key == sup.fallbackKey).length() == 0 and adm.deferredKey >= 0
        val oomLeaseDelta = 0
        reply({ ...adm.w, entries: restored, ledgerNet: adm.w.ledgerNet + oomLeaseDelta, lastRefusal: "memory",
                oomFallbackLost: adm.w.oomFallbackLost or fbLost,
                lastFreedSum: adm.freedSum, lastExpectedFreed: adm.expectedFreed }, "oom", 0)
      } else {
        // BCC:1008-1030 Insert: check PdLeased on exact key or deferred fallback.
        val blockedByPd = adm.w.entries.foldl(false, (acc, e) =>
          acc or (isPdLeased(adm.w, e) and (e.key == k or (adm.deferredTier >= 0 and e.key == adm.deferredKey)))
        )
        if (blockedByPd) {
          val restored = unmarkSuperseded(adm.w.entries, sup.newlyMarked)
          reply({ ...adm.w, entries: restored, lastRefusal: "protected",
                  lastFreedSum: adm.freedSum, lastExpectedFreed: adm.expectedFreed }, "refused", 0)
        } else {
          // Exact-key replacement (CC:97-105) and deferred eviction (CC:107-113).
          val exactOld = adm.w.entries.select(e => e.key == k)
          val defOld = if (adm.deferredTier >= 0) adm.w.entries.select(e => e.key == adm.deferredKey and e.key != k)
                       else List()
          val keptEntries = adm.w.entries.select(e => e.key != k and (adm.deferredTier < 0 or e.key != adm.deferredKey))
          val newChunks = chunksOf(k, bytes, sharedBase)
          val newProven = (not(promptOnly) and not(speculative)) or extendsProven
          val newEntry: CacheEntry = {
            key: k, bytes: bytes, chunks: newChunks, shared: shared, promptOnly: promptOnly,
            speculative: speculative, confirmed: not(speculative), proven: newProven,
            superseded: false, stale: false, haveCarry: haveCarry, guarded: guarded,
          }
          val finalEntries = List(newEntry).concat(keptEntries)
          val prevLive = allLiveChunks(adm.w.entries, adm.w.writerQueue, adm.w.pdLeaseChunks)
          val nextLive = allLiveChunks(finalEntries, adm.w.writerQueue, adm.w.pdLeaseChunks)
          val addedPhys = nextLive.exclude(prevLive).size()
          val freedPhys = prevLive.exclude(nextLive).size()
          val removedBytes = exactOld.foldl(0, (a, e) => a + e.bytes) + defOld.foldl(0, (a, e) => a + e.bytes)
          val defEvict = if (defOld.length() > 0) 1 else 0
          val defSup = if (defOld.length() > 0 and defOld.head().superseded) 1 else 0
          val post = {
            ...adm.w,
            entries: finalEntries,
            avail: adm.w.avail - addedPhys + freedPhys,
            ledgerNet: adm.w.ledgerNet - removedBytes + bytes,
            evictions: adm.w.evictions + defEvict,
            supersededEvictions: adm.w.supersededEvictions + defSup,
            lastFreedSum: adm.freedSum,
            lastExpectedFreed: adm.expectedFreed,
          }
          reply(post, "saved", 1)
        }
      }
    }
  }

  // BCC:195-210 Find / FindTail + Confirm (BCC:1043-1054).
  pure def doFind(w: World, queryKey: int, wantTail: bool, requireCarry: bool): Result = {
    val qTenant = keyTenant(queryKey)
    val best = w.entries.foldl({ found: false, k: -1, len: 0 }, (acc, e) => {
      val sameTenant = keyTenant(e.key) == qTenant
      val prefixOk = tokenPrefix(e.key, queryKey)
      val lenOk = if (wantTail) keyLen(e.key) < keyLen(queryKey) else keyLen(e.key) <= keyLen(queryKey)
      val kindOk = if (wantTail) not(e.promptOnly) else (e.promptOnly and keyLen(e.key) % ROWS == 0)
      val carryOk = not(requireCarry) or e.haveCarry
      if (sameTenant and prefixOk and lenOk and kindOk and carryOk and keyLen(e.key) > acc.len)
        { found: true, k: e.key, len: keyLen(e.key) }
      else acc
    })
    if (not(best.found)) {
      reply({ ...w, lastFoundKey: -1, lastQueryTenant: qTenant, lastQueryCarryReq: requireCarry }, "miss", -1)
    } else {
      val hit = w.entries.select(e => e.key == best.k).head()
      val updatedHit = { ...hit, superseded: false, confirmed: true, proven: true, stale: false }
      val others = w.entries.select(e => e.key != best.k).foldl(List(), (acc, e) => {
        val mark = not(e.shared) and strictExtends(hit.key, e.key)
        acc.append(if (mark) { ...e, superseded: true } else e)
      })
      val post = {
        ...w,
        entries: List(updatedHit).concat(others),
        lastFoundKey: hit.key,
        lastQueryTenant: qTenant,
        lastQueryCarryReq: requireCarry,
      }
      reply(post, "hit", hit.key)
    }
  }

  // BCC:400-412 Touch (slot resume): refreshes active_at on all prefixes, proves longest.
  pure def doTouch(w: World, queryKey: int): Result = {
    val longest = w.entries.foldl(-1, (best, e) =>
      if (sameOrExtends(queryKey, e.key) and (best < 0 or keyLen(e.key) > keyLen(best))) e.key else best
    )
    val updated = w.entries.foldl(List(), (acc, e) =>
      if (sameOrExtends(queryKey, e.key))
        acc.append({ ...e, stale: false, proven: e.proven or e.key == longest })
      else acc.append(e)
    )
    reply({ ...w, entries: updated }, "ok", longest)
  }

  // Writer completes oldest queued spill (state_disk_io.h:55-74: release memory BEFORE queue count drops).
  pure def doWriterFinish(w: World): Result = {
    if (w.writerQueue.length() == 0) reply(w, "empty", 0)
    else {
      val done = w.writerQueue.head()
      val rest = w.writerQueue.tail()
      val prevLive = allLiveChunks(w.entries, w.writerQueue, w.pdLeaseChunks)
      val nextLive = allLiveChunks(w.entries, rest, w.pdLeaseChunks)
      val freedPhys = prevLive.exclude(nextLive).size()
      val post = {
        ...w,
        writerQueue: rest,
        avail: w.avail + freedPhys,
        ledgerNet: w.ledgerNet - done.bytes,
        onDisk: w.onDisk.union(Set(done.key)),
      }
      reply(post, "written", done.key)
    }
  }

  // BSD:135-201 BatchReadQueue operations.
  pure def doQueueSaw(w: World, k: int, pos: int, advanceTime: bool): Result = {
    val baseQ = if (advanceTime) List() else w.waitQueue.select(x => not(x.stale))
    val foundInQ = baseQ.select(x => x.key == k).length() > 0
    val nextQ = if (foundInQ)
                  baseQ.foldl(List(), (acc, x) => acc.append(if (x.key == k) { key: k, pos: pos, stale: false } else x))
                else baseQ.append({ key: k, pos: pos, stale: false })
    reply({ ...w, waitQueue: nextQ }, "ok", nextQ.length())
  }

  // BSD:167-175 BatchReadQueue::MayTake / MayTakeFor: same-tenant prefix protection only.
  pure def queueMayTakeFor(pointKey: int, readerKey: int, pos: int, inSlot: bool): bool =
    pos == 0 and not(keyTenant(pointKey) == keyTenant(readerKey) and tokenPrefix(pointKey, readerKey)) and
    (not(inSlot) or keyLen(pointKey) >= MIN_TOKENS)

  // BPD:50-102 Stage + BCC:478-510 MakeRoom + BSD:97-117 StageRoom/ReadRoom.
  pure def doStageRead(w: World, readKey: int, pos: int, inSlot: bool, payload: int,
                       incomingShared: bool, spillAccept: bool, raDiskOk: bool): Result = {
    if (not(diskKeepsRope(readKey))) {
      val cause = stageWaitCause("none", "rope")
      reply({ ...w, lastStageState: "none", lastStageReason: "rope", lastWaitCause: cause,
              lastReadRoom: "", lastSpuriousRefuse: false }, "rope", 0)
    } else if (w.stagedReads.select(r => r.key == readKey).length() > 0) {
      val existing = w.stagedReads.select(r => r.key == readKey).head()
      val st = if (existing.ready) "ready" else "reading"
      val rsn = if (existing.ready) "" else "start"
      reply({ ...w, lastStageState: st, lastStageReason: rsn, lastWaitCause: stageWaitCause(st, rsn),
              lastReadRoom: "", lastSpuriousRefuse: false }, st, existing.bytes)
    } else if (w.writerQueue.select(q => q.key == readKey).length() > 0) {
      reply({ ...w, lastStageState: "reading", lastStageReason: "writing",
              lastWaitCause: stageWaitCause("reading", "writing"),
              lastReadRoom: "", lastSpuriousRefuse: false }, "writing", readKey)
    } else if (not(w.onDisk.contains(readKey))) {
      reply({ ...w, lastStageState: "none", lastStageReason: "nostate",
              lastWaitCause: stageWaitCause("none", "nostate"),
              lastReadRoom: "", lastSpuriousRefuse: false }, "nostate", 0)
    } else {
      // BCC:489-497 MakeRoom check_budget rule.
      val sharedBytes = if (not(incomingShared))
                          w.entries.select(e => e.shared).foldl(0, (a, e) => a + e.bytes)
                        else 0
      val room = if (w.budget > sharedBytes) w.budget - sharedBytes else 0
      val curStaged = stagedBytes(w.stagedReads)
      val checkBudget = payload <= room and curStaged <= room
      val raAllow = w.entries.foldl(Set(), (s, e) =>
        if (queueMayTakeFor(e.key, readKey, pos, inSlot)) s.union(Set(e.key)) else s
      )
      val unalloc = unallocatedBytes(w.stagedReads)
      val qBytes = queuedBytes(w.writerQueue)
      // BPD:87-90 passes StageMakeRoomAvailable (missing - unalloc when FIX_UNALLOC_READ == false).
      val mrAvail = (if (FIX_UNALLOC_READ) (if (w.avail > unalloc) w.avail - unalloc else 0) else w.avail) + qBytes
      val mr = admitAndSpill(w, payload, payload, mrAvail, max2(hostReserveEff(w), STAGE_KEEP_FREE),
                             incomingShared, false, false, true, checkBudget, -1, Set(), -1,
                             raAllow, raDiskOk, spillAccept)
      if (not(mr.ok)) {
        val reason = if (mr.refusal == "host") "room" else mr.refusal
        val cause = stageWaitCause("none", reason)
        reply({ ...mr.w, lastStageState: "none", lastStageReason: reason, lastWaitCause: cause,
                lastReadRoom: "", lastSpuriousRefuse: false }, "refused", 0)
      } else {
        val postW = mr.w
        val stNow = stagedBytes(postW.stagedReads)
        val unNow = unallocatedBytes(postW.stagedReads)
        val pendNow = queuedBytes(postW.writerQueue)
        val stepRes = readRoom(stNow, postW.avail, hostReserveEff(postW), unNow, pendNow, payload)
        // Check Finding 2: MakeRoom evicted 0 entries while an evictable entry existed and ReadRoom refused!
        val hadEvictable = w.entries.select(e => not(e.shared) and (onProbation(w, e) or e.superseded)).length() > 0
        val spurious = stepRes == "refuse" and postW.evictions == w.evictions and unNow > 0 and hadEvictable and
                       stNow + payload <= stageRoom(stNow, postW.avail + 2, hostReserveEff(postW), unNow)
        if (stepRes == "start") {
          val nextReads = postW.stagedReads.append({ key: readKey, bytes: payload, allocated: false, ready: false })
          val cause = stageWaitCause("reading", "start")
          reply({ ...postW, stagedReads: nextReads, lastStageState: "reading", lastStageReason: "start",
                  lastWaitCause: cause, lastReadRoom: "start", lastSpuriousRefuse: spurious }, "start", payload)
        } else if (stepRes == "wait") {
          val cause = stageWaitCause("reading", "freeing")
          reply({ ...postW, lastStageState: "reading", lastStageReason: "freeing",
                  lastWaitCause: cause, lastReadRoom: "wait", lastSpuriousRefuse: spurious }, "wait", payload)
        } else {
          val cause = stageWaitCause("none", "room")
          reply({ ...postW, lastStageState: "none", lastStageReason: "room",
                  lastWaitCause: cause, lastReadRoom: "refuse", lastSpuriousRefuse: spurious }, "room", 0)
        }
      }
    }
  }

  // Reader thread allocates staged snapshot (state_disk_io.h:643-647).
  pure def doReaderAlloc(w: World, k: int): Result = {
    val target = w.stagedReads.select(r => r.key == k and not(r.allocated))
    if (target.length() == 0) reply(w, "none", 0)
    else {
      val r = target.head()
      val nextReads = w.stagedReads.foldl(List(), (acc, x) =>
        acc.append(if (x.key == k) { ...x, allocated: true } else x)
      )
      reply({ ...w, stagedReads: nextReads, avail: w.avail - r.bytes }, "allocated", r.bytes)
    }
  }

  // Reader finishes (ok -> Ready) or fails/cancels (releases staged + unallocated/avail).
  pure def doReaderFinish(w: World, k: int, ok: bool): Result = {
    val target = w.stagedReads.select(r => r.key == k and not(r.ready))
    if (target.length() == 0) reply(w, "none", 0)
    else {
      val r = target.head()
      if (ok and r.allocated) {
        val nextReads = w.stagedReads.foldl(List(), (acc, x) =>
          acc.append(if (x.key == k) { ...x, ready: true } else x)
        )
        reply({ ...w, stagedReads: nextReads, lastStageState: "ready", lastStageReason: "",
                lastWaitCause: stageWaitCause("ready", "") }, "ready", r.bytes)
      } else {
        // Failed or cancelled read: release staged bytes and any allocated host RAM.
        val nextReads = w.stagedReads.select(x => x.key != k)
        val refund = if (r.allocated) r.bytes else 0
        reply({ ...w, stagedReads: nextReads, avail: w.avail + refund,
                lastStageState: "failed", lastStageReason: "io",
                lastWaitCause: stageWaitCause("failed", "io") }, "failed", refund)
      }
    }
  }

  // BSD:308 Consume(ready) + BSD:183 BatchReadQueue::Restored(key).
  pure def doConsumeRead(w: World, k: int): Result = {
    val target = w.stagedReads.select(r => r.key == k and r.ready)
    if (target.length() == 0) reply(w, "none", 0)
    else {
      val r = target.head()
      val nextReads = w.stagedReads.select(x => x.key != k)
      // Remove first taken tag of the same tenant that prefixes k (BSD:183,205).
      val tagRes = w.takenTags.foldl({ kept: List(), matched: 0 }, (acc, t) =>
        if (acc.matched == 0 and keyTenant(t.key) == keyTenant(k) and tokenPrefix(t.key, k)) { ...acc, matched: t.tag }
        else { ...acc, kept: acc.kept.append(t) }
      )
      reply({ ...w, stagedReads: nextReads, avail: w.avail + r.bytes, takenTags: tagRes.kept },
            "consumed", tagRes.matched)
    }
  }

  // BSD:469-491 BatchDiskTier::SpillDirect preflight + save() gating.
  pure def doDirectSpill(w: World, k: int, refusedArg: str, need: int, dailyOver: bool, queueFull: bool): Result = {
    val onDiskNow = w.onDisk.contains(k)
    val waitingNow = w.writerQueue.select(q => q.key == k).length() > 0
    val room = directRoom(w, w.avail)
    val unalloc = unallocatedBytes(w.stagedReads)
    val effRoom = if (room > unalloc) room - unalloc else 0
    val elig = and {
      directRefusal(refusedArg), diskKeepsRope(k), keyLen(k) >= MIN_TOKENS,
      not(onDiskNow), not(waitingNow), not(dailyOver), need <= effRoom, not(queueFull),
    }
    val res =
      if (not(directRefusal(refusedArg))) ""
      else if (not(diskKeepsRope(k))) "rope"
      else if (keyLen(k) < MIN_TOKENS) "short"
      else if (onDiskNow) "present"
      else if (waitingNow) "waiting"
      else if (dailyOver) "daily"
      else if (need > effRoom) "memory"
      else if (queueFull) "busy"
      else "queued"
    val didSave = res == "queued"
    val nextQ = if (didSave) w.writerQueue.append({ key: k, bytes: need, chunks: chunksOf(k, need, false) })
                else w.writerQueue
    val prevLive = allLiveChunks(w.entries, w.writerQueue, w.pdLeaseChunks)
    val nextLive = allLiveChunks(w.entries, nextQ, w.pdLeaseChunks)
    val added = nextLive.exclude(prevLive).size()
    val post = {
      ...w,
      writerQueue: nextQ,
      avail: w.avail - added,
      ledgerNet: w.ledgerNet + (if (didSave) need else 0),
      directSaveCalls: w.directSaveCalls + (if (didSave) 1 else 0),
      directLastResult: res,
      directLastRefusedArg: refusedArg,
      directLastKey: k,
      directEligible: elig,
      lastDirectRoom: room,
    }
    reply(post, if (res == "") "ignored" else res, if (didSave) 1 else 0)
  }

  // Family "compat" pure checks (profiles for frontiers, rejectWord, DiskStateFits, MTP, StageWaitCause).
  pure def doCompat(w: World, c: Command): Result = {
    if (c.op == "frontiers") {
      val p = c.a
      val promptLen = if (p == 0) 25 else if (p == 4) 7 else 40
      val boundary = if (p == 0) 22 else if (p == 3) 0 else if (p == 4) 6 else if (p == 5) 12 else 39
      val shared = if (p == 1) 20 else if (p == 2) 35 else if (p == 5) 30 else 0
      val f = computeFrontiers(promptLen, boundary, ROWS, shared)
      val co: CompatOut = {
        ok: true, word: "", fits: true, waitCause: "none",
        frontiers: f.pos, frontierShared: f.sh, frontierSpec: f.sp,
      }
      reply({ ...w, compat: co }, "ok", f.pos.length())
    } else if (c.op == "compat_rule") {
      // Profiles 0..8 exercise all BatchCacheRejectWord and DiskStateFits outcomes.
      val p = c.a
      val promptOnly = p != 1 and p != 7 and p != 8
      val resLen = if (p == 2) 0 else if (p == 3) 48 else if (p == 5) 12 else if (p == 7 or p == 8) 21 else 16
      val promptLen = if (p == 8) 21 else 40
      val boundary = if (p == 4) 12 else 39
      val warmup = if (p == 4) 8 else 40
      val rows = if (p == 0) 0 else ROWS
      val replay = p == 7 or p == 8
      val comp = consumerCompatible(promptOnly, resLen, promptLen, boundary, warmup, rows)
      val word = rejectWord(promptOnly, resLen, promptLen, boundary, warmup, rows)
      val fits = diskStateFits(promptOnly, resLen, promptLen, boundary, warmup, rows, replay)
      val co: CompatOut = {
        ok: comp, word: word, fits: fits, waitCause: "none",
        frontiers: List(), frontierShared: List(), frontierSpec: List(),
      }
      reply({ ...w, compat: co }, if (word == "") "ok" else word, if (fits) 1 else 0)
    } else if (c.op == "mtp_rule") {
      // Profiles 0..4: 0 empty, 1 full carry, 2 partial mpos, 3 carry wrong mpos, 4 pending > 0.
      val p = c.a
      val len = 16
      val mpos = if (p == 0) 0 else if (p == 1 or p == 4) 15 else 4
      val carry = p == 1 or p == 3 or p == 4
      val pend = if (p == 4) 1 else 0
      val valid = mtpStateValid(len, mpos, carry, pend)
      val accepted = valid
      reply({ ...w, lastMtpValid: valid, lastMtpAccepted: accepted }, if (accepted) "ok" else "fault", if (valid) 1 else 0)
    } else if (c.op == "wait_cause") {
      val p = c.a
      val st = if (p <= 2) "reading" else if (p == 3) "ready" else if (p == 4) "failed" else "none"
      val rsn = if (p == 0) "writing" else if (p == 1) "freeing" else if (p == 2) "start"
                else if (p == 5) "busy" else if (p == 6) "room" else if (p == 7) "protected"
                else if (p == 8) "spill" else "floor"
      val cause = stageWaitCause(st, rsn)
      val co: CompatOut = {
        ok: true, word: rsn, fits: true, waitCause: cause,
        frontiers: List(), frontierShared: List(), frontierSpec: List(),
      }
      reply({ ...w, lastStageState: st, lastStageReason: rsn, lastWaitCause: cause, compat: co }, cause, 0)
    } else if (c.op == "oversized_check") {
      // BCC:489-497 MakeRoom oversized vs two normal reads + writer queue non-bypass.
      // p=0: budget=4, shared=1 (room=3), staged=0, bytes=4 (oversized > room, tight host RAM evicts session, keeps shared)
      // p=1: budget=4, shared=0 (room=4), protected=2, staged=2, bytes=2 (two normal reads -> MUST refuse "protected")
      // p=2: budget=4, shared=0 (room=4), protected=2, staged=0, queued=6, bytes=2 (writer queue > room -> MUST NOT bypass!)
      val p = c.a
      val room = if (p == 0) 3 else 4
      val staged = if (p == 1) 2 else 0
      val bytes = if (p == 0) 4 else 2
      val checkBudget = bytes <= room and staged <= room
      val bypassedForNormal = p >= 1 and not(checkBudget)
      val status = if (checkBudget) "protected" else "ok"
      reply({ ...w, lastOversizedOk: not(bypassedForNormal), lastNormalBypass: bypassedForNormal,
              lastRefusal: if (checkBudget) "protected" else w.lastRefusal }, status, if (checkBudget) 0 else 1)
    } else {
      reply(w, "ok", 0)
    }
  }

  // --- Unified command dispatcher ---
  pure def dispatch(w: World, mode: str, c: Command): Result = {
    val wInc = { ...w, ops: w.ops + 1 }
    if (c.op == "begin") reply(begin(mode), "ready", 0)
    else if (c.op == "release") reply(begin(mode), "released", 0)
    else if (c.op == "save") {
      // a encodes mode: 0=Session frontier, 1=Shared frontier, 2=Speculative header,
      //   3=Speculative tail, 4=Trusted tail, 5=Resident tail, 6=Trusted tail SharedSave,
      //   7=Trusted tail SharedSave OOM, 8=Session frontier with MTP carry
      val shared = c.a == 1
      val promptOnly = c.a == 0 or c.a == 1 or c.a == 2 or c.a == 8
      val spec = c.a == 2 or c.a == 3 or c.a == 5
      val res = c.a == 5
      val shBase = c.a == 6 or c.a == 7
      val oom = c.a == 7
      val carry = c.a == 8
      val bytes = if (mode == "retention" or mode == "compat") 1 else 2
      doSave(wInc, c.k, bytes, shared, promptOnly, spec, res, shBase, oom, carry, false, c.b)
    } else if (c.op == "find") doFind(wInc, c.k, c.a == 1, c.b == 1)
    else if (c.op == "touch") doTouch(wInc, c.k)
    else if (c.op == "set_resident") reply({ ...wInc, residentKey: c.k }, "ok", c.k)
    else if (c.op == "clear_resident") reply({ ...wInc, residentKey: -1 }, "ok", 0)
    else if (c.op == "hold") reply({ ...wInc, heldKey: c.k }, "ok", c.k)
    else if (c.op == "unhold") reply({ ...wInc, heldKey: -1 }, "ok", 0)
    else if (c.op == "keep_in_slot") {
      val updated = if (c.a == 1) wInc.entries else markSuperseded(wInc.entries, c.k, true).entries
      reply({ ...wInc, entries: updated }, "ok", 0)
    } else if (c.op == "tick_stale") {
      val aged = wInc.entries.foldl(List(), (acc, e) => acc.append({ ...e, stale: true }))
      reply({ ...wInc, entries: aged }, "ok", 0)
    } else if (c.op == "disk_keeps") reply({ ...wInc, diskKeepsForeign: c.a == 1 }, "ok", c.a)
    else if (c.op == "pd_lease") {
      val found = wInc.entries.select(e => e.key == c.k)
      if (found.length() == 0) reply(wInc, "miss", 0)
      else {
        val e = found.head()
        reply({ ...wInc, pdLeaseKey: e.key, pdLeaseBytes: e.bytes, pdLeaseChunks: e.chunks }, "leased", e.key)
      }
    } else if (c.op == "pd_release") {
      reply({ ...wInc, pdLeaseKey: -1, pdLeaseBytes: 0, pdLeaseChunks: Set() }, "ok", 0)
    } else if (c.op == "direct_room") {
      val dr = directRoom(wInc, wInc.avail)
      reply({ ...wInc, lastDirectRoom: dr }, "ok", dr)
    } else if (c.op == "writer_finish") doWriterFinish(wInc)
    else if (c.op == "queue_saw") doQueueSaw(wInc, c.k, c.a, c.b == 1)
    else if (c.op == "stage_read") {
      // a: pos (0 or 1), b: flags (0=normal, 1=inSlot, 2=spillRefuse+noDisk, 3=spillRefuse+onDisk)
      val inSlot = c.b == 1
      val spillAcc = c.b < 2
      val raDisk = c.b == 3
      doStageRead(wInc, c.k, c.a, inSlot, 2, false, spillAcc, raDisk)
    } else if (c.op == "makeroom_nospill") {
      // Dedicated setup for Finding 3: 2 live entries (1 and 3) in budget 4 with spillEnabled=false.
      val e1: CacheEntry = {
        key: 1, bytes: 2, chunks: chunksOf(1, 2, false), shared: false, promptOnly: true,
        speculative: false, confirmed: true, proven: true, superseded: false, stale: false,
        haveCarry: false, guarded: false,
      }
      val e3: CacheEntry = {
        key: 3, bytes: 2, chunks: chunksOf(3, 2, false), shared: false, promptOnly: true,
        speculative: false, confirmed: true, proven: true, superseded: false, stale: false,
        haveCarry: false, guarded: false,
      }
      val w0 = {
        ...baseWorld(4, 2, 0, 0, -1, 0, false, false, 20, Set()),
        ops: wInc.ops, avail: 16, ledgerNet: 4, entries: List(e3, e1),
      }
      val mr = admitAndSpill(w0, 2, 2, 16, 0, false, false, false, true, true, -1, Set(), -1,
                             Set(3), false, false)
      reply(mr.w, if (mr.ok) "ok" else mr.refusal, mr.w.entries.length())
    } else if (c.op == "reader_alloc") doReaderAlloc(wInc, c.k)
    else if (c.op == "reader_finish") doReaderFinish(wInc, c.k, c.a == 1)
    else if (c.op == "consume_read") doConsumeRead(wInc, c.k)
    else if (c.op == "direct_spill") {
      val refused = if (c.a == 0) "protected" else if (c.a == 1) "policy"
                    else if (c.a == 2) "resident" else "host"
      val need = if (c.b == 1) 12 else 2
      val dailyOver = c.b == 2
      val qFull = c.b == 3
      doDirectSpill(wInc, c.k, refused, need, dailyOver, qFull)
    } else if (c.op == "stage_room_probe") {
      // Probe StageRoom / ReadRoom across boundary inputs (k=avail, a=staged, b=pending).
      val sr = stageRoom(c.a, c.k, DEFAULT_HOST_RESERVE, 0)
      val rr = readRoom(c.a, c.k, DEFAULT_HOST_RESERVE, 0, c.b, 2)
      reply({ ...wInc, lastReadRoom: rr }, rr, sr)
    } else doCompat(wInc, c)
  }

  // --- State variables ---
  var family: str
  var event: Command
  var prior: World  // ghost: pre-step world for frame and delta invariants
  var result: Result

  val now = result.w
  val op = event.op
  val status = result.status

  // --- Bounded purposeful action schedules per family (keeps TLC state space compact) ---
  pure def hasKey(w: World, k: int): bool = w.entries.select(e => e.key == k).length() > 0

  pure def budgetChoices(w: World): Set[Command] = {
    if (w.ops >= MAX_OPS) Set(cmd("release", 0, 0, 0))
    else if (w.ops == 0) Set(cmd("save", 1, 0, -1))
    else if (w.ops == 1)
      Set(cmd("save", 4, 0, -1), cmd("save", 2, 6, -1), cmd("pd_lease", 1, 0, 0))
    else if (w.ops == 2) {
      if (w.pdLeaseKey >= 0) Set(cmd("save", 1, 0, -1), cmd("pd_release", 0, 0, 0))
      else if (hasKey(w, 2)) Set(cmd("save", 4, 0, -1), cmd("save", 7, 0, -1)) // evicts 1 while 2 shares chunk 10!
      else Set(
        cmd("save", 2, 6, -1),   // trusted tail sharing chunk 10 with key 1 (deferred fallback)
        cmd("save", 2, 7, -1),   // same with OOM (bad_alloc) -> deferred fallback stays & unmarked
        cmd("save", 2, 6, 9),    // tight RAM avail=9 with kept={10}: Freed=1 < shortBy=2 -> refused
        cmd("save", 7, 0, -1),   // independent save -> evicts 1 & spills within slack
        cmd("save", 7, 0, 9),    // tight RAM avail=9 < floor=10 -> refused "host"
        cmd("direct_room", 0, 0, 0),
      )
    } else {
      val wrOps = if (w.writerQueue.length() > 0)
                    Set(cmd("writer_finish", 0, 0, 0), cmd("save", 3, 0, -1)) // save 3 tests SpillBudgetRoom == 0
                  else Set()
      val endOps = if (hasKey(w, 2) and hasKey(w, 4)) Set(cmd("save", 7, 0, -1)) else Set()
      val combined = wrOps.union(endOps)
      if (combined == Set()) Set(cmd("release", 0, 0, 0)) else combined
    }
  }

  pure def retentionChoices(w: World): Set[Command] = {
    if (w.ops >= MAX_OPS) Set(cmd("release", 0, 0, 0))
    else if (w.ops == 0) Set(cmd("save", 0, 1, -1), cmd("save", 1, 0, -1))
    else if (w.ops == 1) {
      if (hasKey(w, 0))
        Set(cmd("save", 1, 0, -1), cmd("save", 0, 0, -1), cmd("save", 4, 0, -1))
      else
        Set(cmd("save", 2, 3, -1), cmd("save", 2, 4, -1), cmd("find", 2, 0, 0),
            cmd("save", 4, 0, -1), cmd("tick_stale", 0, 0, 0))
    } else if (w.ops == 2) {
      val core = Set(cmd("save", 3, 0, -1), cmd("save", 8, 2, -1), cmd("save", 2, 5, -1))
      val extra =
        if (hasKey(w, 2) and w.residentKey < 0) Set(cmd("set_resident", 2, 0, 0), cmd("find", 2, 1, 0))
        else if (hasKey(w, 4) and w.heldKey < 0)
          Set(cmd("hold", 4, 0, 0), cmd("disk_keeps", 0, 1, 0))
            .union(if (hasKey(w, 1)) Set(cmd("hold", 5, 0, 0)) else Set())
        else if (hasKey(w, 1)) Set(cmd("keep_in_slot", 2, 0, 0), cmd("touch", 2, 0, 0))
        else Set()
      core.union(extra)
    } else {
      Set(cmd("save", 7, 0, -1), cmd("save", 2, 3, -1), cmd("save", 2, 5, -1))
    }
  }

  pure def compatChoices(w: World): Set[Command] = {
    if (w.ops >= 3) Set(cmd("release", 0, 0, 0))
    else if (w.ops == 0) {
      val fProfs = 0.to(5).map(p => cmd("frontiers", 0, p, 0))
      val cProfs = 0.to(8).map(p => cmd("compat_rule", 0, p, 0))
      val mProfs = 0.to(4).map(p => cmd("mtp_rule", 0, p, 0))
      val wProfs = 0.to(9).map(p => cmd("wait_cause", 0, p, 0))
      val oProfs = 0.to(2).map(p => cmd("oversized_check", 0, p, 0))
      val tenants = Set(cmd("save", 1, 8, -1)) // seed tenant 0 with MTP carry
      fProfs.union(cProfs).union(mProfs).union(wProfs).union(oProfs).union(tenants)
    } else if (hasKey(w, 1) and w.ops == 1) {
      Set(cmd("save", 5, 0, -1), cmd("find", 5, 0, 0), cmd("find", 1, 0, 1), cmd("save", 6, 4, -1))
    } else if (hasKey(w, 1) and w.ops == 2) {
      Set(cmd("find", 5, 0, 0), cmd("find", 1, 0, 1), cmd("touch", 5, 0, 0),
          cmd("keep_in_slot", 5, 0, 0), cmd("stage_read", 6, 0, 0))
    } else Set(cmd("release", 0, 0, 0))
  }

  pure def stageChoices(w: World, lastOp: str): Set[Command] = {
    if (w.ops >= 5) Set(cmd("release", 0, 0, 0))
    else if (w.ops == 4) {
      val conOps = w.stagedReads.select(r => r.ready).foldl(Set(), (s, r) => s.union(Set(cmd("consume_read", r.key, 0, 0))))
      if (conOps == Set()) Set(cmd("release", 0, 0, 0)) else conOps
    } else if (w.ops == 0) {
      Set(
        cmd("save", 1, 0, -1),              // 1 unproven in cache, avail=12 -> Finding 1 & 2 setup
        cmd("save", 1, 4, -1),              // 1 trusted live head, avail=12 -> Wait / ReadAhead / FIFO setup
        cmd("makeroom_nospill", 0, 0, 0),   // Finding 3 setup
        cmd("stage_room_probe", 28, 16, 0), // StageCap saturation probe
        cmd("queue_saw", 3, 0, 0),          // BatchReadQueue Saw/expire setup
      )
    } else if (w.ops == 1) {
      if (lastOp == "makeroom_nospill" or lastOp == "stage_room_probe") Set(cmd("release", 0, 0, 0))
      else if (lastOp == "queue_saw") Set(cmd("queue_saw", 4, 1, 0), cmd("queue_saw", 4, 0, 1))
      else Set(
        cmd("stage_read", 3, 0, 0),         // starts read 3 (unalloc=2, avail=12)
        cmd("save", 7, 4, -1),              // fills avail to 10 with live head 7 & waiting 1
      )
    } else if (w.ops == 2) {
      if (w.stagedReads.length() > 0) {
        val r = w.stagedReads.head()
        Set(
          cmd("save", 4, 0, -1),            // triggers Finding 1 (allocates 2 while read 3 unallocated)
          cmd("stage_read", 4, 0, 0),       // triggers Finding 2 (MakeRoom skips evicting 1 -> spurious Refuse)
          cmd("reader_alloc", r.key, 0, 0),
          cmd("reader_finish", r.key, 0, 0), // early fail before alloc
        )
      } else if (hasKey(w, 7)) {
        // avail=10, entries=[7(live), 1(waiting)]: stage_read evicts 1 -> spills -> ReadRoom::Wait!
        Set(
          cmd("stage_read", 3, 0, 0),       // evicts 1 to writer -> Wait ("freeing")
          cmd("stage_read", 4, 1, 0),       // non-head pos=1
        )
      } else Set(cmd("release", 0, 0, 0))
    } else {
      val allocOps = w.stagedReads.select(r => not(r.allocated)).foldl(Set(), (s, r) => s.union(Set(cmd("reader_alloc", r.key, 0, 0))))
      val finOps = w.stagedReads.select(r => r.allocated and not(r.ready)).foldl(Set(), (s, r) =>
        s.union(Set(cmd("reader_finish", r.key, 1, 0), cmd("reader_finish", r.key, 0, 0)))
      )
      val raOps = if (w.avail == STAGE_KEEP_FREE and w.writerQueue.length() == 0 and hasKey(w, 1))
                    Set(cmd("stage_read", 4, 1, 0), cmd("stage_read", 4, 0, 2), cmd("stage_read", 4, 0, 0),
                        cmd("stage_read", 5, 0, 0))
                  else Set()
      val wrOps = if (w.writerQueue.length() > 0)
                    Set(cmd("writer_finish", 0, 0, 0), cmd("stage_read", 4, 0, 2))
                  else Set()
      val combined = allocOps.union(finOps).union(raOps).union(wrOps)
      if (combined == Set()) Set(cmd("release", 0, 0, 0)) else combined
    }
  }

  pure def handoffChoices(w: World): Set[Command] = {
    if (w.ops >= 4) Set(cmd("release", 0, 0, 0))
    else if (w.ops == 0) {
      Set(
        cmd("direct_spill", 1, 0, 0), // protected, plain, len 16 -> queued
        cmd("direct_spill", 1, 1, 0), // policy -> ignored ""
        cmd("direct_spill", 1, 2, 0), // resident -> ignored ""
        cmd("direct_spill", 6, 0, 0), // YaRN2 -> "rope"
        cmd("direct_spill", 0, 0, 0), // len 8 < MIN_TOKENS -> "short"
        cmd("direct_spill", 1, 0, 1), // need 12 > room -> "memory"
        cmd("direct_spill", 1, 0, 2), // daily over -> "daily"
        cmd("direct_spill", 1, 0, 3), // queue full -> "busy"
      )
    } else {
      val wrOps = if (w.writerQueue.length() > 0)
                    Set(cmd("writer_finish", 0, 0, 0), cmd("stage_read", 1, 0, 0), cmd("direct_spill", 1, 0, 0))
                  else Set()
      val stOps = if (w.onDisk.contains(1))
                    Set(cmd("stage_read", 1, 0, 0), cmd("direct_spill", 1, 3, 0))
                  else Set()
      val rdOps = w.stagedReads.foldl(Set(), (s, r) =>
        s.union(if (not(r.allocated)) Set(cmd("reader_alloc", r.key, 0, 0))
                else if (not(r.ready)) Set(cmd("reader_finish", r.key, 1, 0))
                else Set(cmd("consume_read", r.key, 0, 0), cmd("stage_read", r.key, 0, 0)))
      )
      val combined = wrOps.union(stOps).union(rdOps)
      if (combined == Set()) Set(cmd("release", 0, 0, 0)) else combined
    }
  }

  val choices =
    if (status == "released") Set(cmd("begin", 0, 0, 0))
    else if (family == "budget") budgetChoices(now)
    else if (family == "retention") retentionChoices(now)
    else if (family == "compat") compatChoices(now)
    else if (family == "stage") stageChoices(now, op)
    else handoffChoices(now)

  // --- Init and Step ---
  action init = {
    nondet scenario = MODES.oneOf()
    all {
      family' = scenario,
      prior' = begin(scenario),
      event' = cmd("begin", 0, 0, 0),
      result' = reply(begin(scenario), "ready", 0),
    }
  }

  action step = {
    nondet req = choices.oneOf()
    all {
      family' = family,
      prior' = now,
      event' = req,
      result' = dispatch(now, family, req),
    }
  }

  // ============================================================================
  // 19 Safety Invariants (16 hold at-sync; 3 findings fail at-sync, hold fixed)
  // ============================================================================

  // 1. Exact byte and SnapshotMemoryLedger conservation, plus physical RAM conservation.
  val byteConservation = and {
    now.ledgerNet == cacheBytes(now.entries) + queuedBytes(now.writerQueue),
    now.ledgerNet >= 0,
    cacheBytes(now.entries) >= 0,
    // Physical RAM conservation in budget, stage, and handoff (except synthetic makeroom_nospill reset).
    (op != "makeroom_nospill" and Set("budget", "stage", "handoff").contains(family)) implies (
      now.avail + allLiveChunks(now.entries, now.writerQueue, now.pdLeaseChunks).size() +
      allocatedStagedBytes(now.stagedReads) == now.initialRam
    ),
  }

  // 2. Host budget ceiling and physical spill-slack ceiling.
  val budgetCeiling = and {
    cacheBytes(now.entries) <= now.budget,
    (now.spillSlack >= 0 and op == "save" and status == "saved") implies (
      allLiveChunks(now.entries, now.writerQueue, now.pdLeaseChunks).size() +
      stagedBytes(now.stagedReads) <= now.budget + now.spillSlack
    ),
  }

  // 3. Host reserve floor on save and DirectRoom exact agreement.
  val hostReserveOnSave = and {
    (op == "save" and status == "saved") implies (now.avail >= max2(now.hostReserve, now.hostFloor)),
    (op == "direct_room") implies (
      now.lastDirectRoom == (if (prior.avail > max2(prior.hostReserve, prior.hostFloor) + prior.directMargin)
                               prior.avail - (max2(prior.hostReserve, prior.hostFloor) + prior.directMargin)
                             else 0)
    ),
  }

  // 4. Shared chunk refcount / no-UAF on kept owners, and OwnBytes freed accounting.
  val sharedChunkSafety = and {
    not(now.uafChunk),
    now.entries.foldl(true, (ok, e) => ok and e.chunks.forall(c =>
      chunkRefCount(now.entries, now.writerQueue, now.pdLeaseChunks, c) >= 1
    )),
    now.writerQueue.foldl(true, (ok, q) => ok and q.chunks.forall(c =>
      chunkRefCount(now.entries, now.writerQueue, now.pdLeaseChunks, c) >= 1
    )),
    now.lastFreedSum == now.lastExpectedFreed,
  }

  // 5. Protected entries (Held, PdLeased, Shared downgrade, resident) never improperly evicted.
  val retentionProtected = and {
    // Held prompt prefix entries of the held tenant stay in cache across saves.
    (op == "save" and prior.heldKey >= 0) implies (
      prior.entries.select(e => keyTenant(e.key) == keyTenant(prior.heldKey) and tokenPrefix(e.key, prior.heldKey)).foldl(true, (ok, e) =>
        ok and hasKey(now, e.key)
      )
    ),
    // PD-leased entry stays in cache and blocks exact-key replacement.
    (op == "save" and prior.pdLeaseKey >= 0) implies (
      (not(hasKey(prior, prior.pdLeaseKey)) or hasKey(now, prior.pdLeaseKey)) and
      (event.k != prior.pdLeaseKey or (status == "refused" and now.lastRefusal == "protected"))
    ),
    // HasSharedKey: Session capture or tail on an existing Shared key refuses "present".
    (op == "save" and event.a != 1 and hasSharedKey(prior.entries, event.k)) implies (
      status == "refused" and now.lastRefusal == "present" and hasSharedKey(now.entries, event.k)
    ),
    // Resident save never evicts non-superseded entries.
    (op == "save" and event.a == 5 and status == "saved") implies (
      prior.entries.select(e => not(e.superseded) and e.key != event.k).foldl(true, (ok, e) =>
        ok and hasKey(now, e.key)
      )
    ),
  }

  // 6. Eviction order, spill tier eligibility, speculative protection, and OOM deferred fallback.
  val evictionOrderSound = and {
    not(now.spilledNonEligible),
    not(now.oomFallbackLost),
    // Speculative save never evicts Shared entries, nor kWaiting/kProbation entries.
    (op == "save" and (event.a == 2 or event.a == 3)) implies (
      prior.entries.select(e => e.shared).foldl(true, (ok, e) => ok and hasKey(now, e.key)) and
      prior.entries.select(e => e.confirmed and not(e.superseded) and not(e.stale) and
                                (not(prior.probation) or e.proven or e.confirmed) and
                                e.key != event.k and not(isCopy(prior, e))).foldl(true, (ok, e) => {
        val t = computePlan(prior).tiers.get(e.key)
        ok and ((t != T_WAITING and t != T_PROBATION) or hasKey(now, e.key))
      })
    ),
    // Session save never evicts its own Shared prefix.
    (op == "save" and event.a != 1) implies (
      prior.entries.select(e => e.shared and sameOrExtends(event.k, e.key)).foldl(true, (ok, e) =>
        ok and hasKey(now, e.key)
      )
    ),
    // On OOM (bad_alloc), deferred fallback stays in cache and unmarked.
    (op == "save" and status == "oom") implies (
      now.lastRefusal == "memory" and
      prior.entries.select(e => not(e.superseded)).foldl(true, (ok, e) =>
        ok and (not(hasKey(now, e.key)) or not(now.entries.select(x => x.key == e.key).head().superseded))
      )
    ),
  }

  // 7. BatchCacheFrontiers structure and speculative supersession rule.
  val speculativeFrontiers = and {
    (op == "frontiers") implies (
      now.compat.frontiers.indices().forall(i =>
        now.compat.frontiers.nth(i) > 0 and now.compat.frontiers.nth(i) % ROWS == 0 and
        (i == 0 or now.compat.frontiers.nth(i - 1) < now.compat.frontiers.nth(i))
      ) and
      // Profile 2: shared=35 in same grid cell as own=32 keeps Shared class!
      (event.a != 2 or (now.compat.frontiers == List(32) and now.compat.frontierShared == List(true))) and
      // Profile 0: length=25, boundary=22 -> own=16 (non-spec), header=24 (spec).
      (event.a != 0 or (now.compat.frontiers == List(16, 24) and now.compat.frontierSpec == List(false, true)))
    ),
    // Speculative frontier/tail never marks any entry superseded.
    (op == "save" and (event.a == 2 or event.a == 3)) implies (
      prior.entries.select(e => not(e.superseded)).foldl(true, (ok, e) =>
        ok and (not(hasKey(now, e.key)) or not(now.entries.select(x => x.key == e.key).head().superseded))
      )
    ),
  }

  // 8. Tenant isolation across RAM and disk (including YaRN RoPE disk exclusion).
  val tenantIsolation = and {
    (op == "find" and now.lastFoundKey >= 0) implies (
      keyTenant(now.lastFoundKey) == now.lastQueryTenant and tokenPrefix(now.lastFoundKey, event.k)
    ),
    // Tenant 1 touch/keep_in_slot never modifies tenant 0 entries.
    ((op == "touch" or op == "keep_in_slot") and keyTenant(event.k) == 1) implies (
      now.entries.select(e => keyTenant(e.key) == 0) == prior.entries.select(e => keyTenant(e.key) == 0)
    ),
    // CRU-H4: Tenant 1 Hold on shared tokens [1..16] never pins Tenant 0's waiting entry 1.
    (op == "save" and event.k == 7 and prior.heldKey == 5 and hasKey(prior, 1) and hasKey(prior, 4) and
     not(hasKey(prior, 5)) and cacheBytes(prior.entries) == prior.budget) implies (
      status == "saved" and not(hasKey(now, 1))
    ),
    // CRU-H4: Tenant 1 Stage on key 5 [1..16] may evict Tenant 0's live head key 1 (never "protected").
    (op == "stage_read" and event.k == 5 and event.a == 0 and event.b == 0 and
     prior.avail == STAGE_KEEP_FREE and prior.writerQueue.length() == 0 and
     unallocatedBytes(prior.stagedReads) == 0 and hasKey(prior, 1)) implies (
      status == "wait" and not(hasKey(now, 1))
    ),
    // YaRN tenant (key 6) never appears on disk, in writer queue, or in staged reads.
    not(now.onDisk.contains(6)),
    now.writerQueue.select(q => not(diskKeepsRope(q.key))).length() == 0,
    now.stagedReads.select(r => not(diskKeepsRope(r.key))).length() == 0,
  }

  // 9. Exact agreement among BatchCacheConsumerCompatible, BatchCacheRejectWord, and DiskStateFits.
  val consumerCompatAgreement = (op == "compat_rule") implies and {
    now.compat.ok == (now.compat.word == ""),
    // For prompt-only profiles (p not in 1, 7, 8), DiskStateFits agrees with ConsumerCompatible.
    (not(Set(1, 7, 8).contains(event.a))) implies (now.compat.fits == now.compat.ok),
    // Tail profile 1 (replay=false) rejected; tail profile 7 (replay=true, len 21 < 40) fits;
    // tail profile 8 (replay=true, len 21 == 21) rejected (must leave >= 1 row).
    (event.a != 1 or not(now.compat.fits)),
    (event.a != 7 or now.compat.fits),
    (event.a != 8 or not(now.compat.fits)),
  }

  // 10. MTP state soundness and Find require_mtp_carry filter.
  val mtpStateSound = and {
    (op == "mtp_rule") implies (
      now.lastMtpAccepted == now.lastMtpValid and
      now.lastMtpValid == (event.a == 0 or event.a == 1)
    ),
    (op == "find" and now.lastQueryCarryReq and now.lastFoundKey >= 0) implies (
      now.entries.select(e => e.key == now.lastFoundKey).head().haveCarry
    ),
  }

  // 11. StageRoom cap/floor and ReadRoom Start/Wait/Refuse exact soundness.
  val stageRoomSound = and {
    (op == "stage_room_probe") implies and {
      result.valOut <= STAGE_CAP,
      (event.k == 28 and event.a == 16) implies (result.valOut == STAGE_CAP and status == "refuse"),
    },
    (op == "stage_read" and now.lastReadRoom != "") implies {
      val st = stagedBytes(prior.stagedReads)
      val un = unallocatedBytes(prior.stagedReads)
      val pend = queuedBytes(now.writerQueue)
      val keep = max2(max2(now.hostReserve, now.hostFloor), STAGE_KEEP_FREE)
      val effNow = if (now.avail > un) now.avail - un else 0
      val roomNow = min2(STAGE_CAP, st + (if (effNow > keep) effNow - keep else 0))
      val effLater = if (now.avail + pend > un) now.avail + pend - un else 0
      val roomLater = min2(STAGE_CAP, st + (if (effLater > keep) effLater - keep else 0))
      val fitsNow = st + 2 <= roomNow
      val fitsLater = pend > 0 and st + 2 <= roomLater
      and {
        (now.lastReadRoom == "start") == fitsNow,
        (now.lastReadRoom == "wait") == (not(fitsNow) and fitsLater),
        (now.lastReadRoom == "refuse") == (not(fitsNow) and not(fitsLater)),
      }
    },
  }

  // 12. Zero leaked or underflowed staged, unallocated, or queued bytes.
  val noStagedOrQueueLeak = and {
    stagedBytes(now.stagedReads) >= 0,
    unallocatedBytes(now.stagedReads) >= 0,
    unallocatedBytes(now.stagedReads) <= stagedBytes(now.stagedReads),
    stagedBytes(now.stagedReads) <= STAGE_CAP,
    queuedBytes(now.writerQueue) >= 0,
    // Failed or consumed read removes its bytes from stagedReads cleanly.
    (op == "reader_finish" and status == "failed") implies (
      stagedBytes(now.stagedReads) < stagedBytes(prior.stagedReads)
    ),
    (op == "consume_read" and status == "consumed") implies (
      stagedBytes(now.stagedReads) < stagedBytes(prior.stagedReads) and now.avail > prior.avail
    ),
  }

  // 13. StageWaitCause closed-set agreement.
  val stageWaitCauseSound = and {
    Set("none", "room", "reader", "writer").contains(now.lastWaitCause),
    (now.lastStageState == "reading" and now.lastStageReason == "writing") implies (now.lastWaitCause == "writer"),
    (now.lastStageState == "reading" and now.lastStageReason == "freeing") implies (now.lastWaitCause == "room"),
    (now.lastStageState == "reading" and now.lastStageReason == "start") implies (now.lastWaitCause == "reader"),
    (now.lastStageState == "none" and now.lastStageReason == "busy") implies (now.lastWaitCause == "writer"),
    (now.lastStageState == "none" and Set("room", "protected", "spill", "memory", "host").contains(now.lastStageReason))
      implies (now.lastWaitCause == "room"),
    (now.lastStageState == "ready" or now.lastStageState == "failed") implies (now.lastWaitCause == "none"),
  }

  // 14. BatchReadQueue FIFO fairness (only pos=0 takes; never own prefix; monotonic tags).
  val readQueueFifoFairness = and {
    // Non-head reader (pos > 0) never takes any live resume point (no new tag added).
    (op == "stage_read" and event.a > 0) implies (now.nextTag == prior.nextTag),
    // Reader never takes a same-tenant prefix of its own prompt.
    (op == "stage_read" and now.nextTag > prior.nextTag) implies (
      not(keyTenant(now.takenTags.nth(now.takenTags.length() - 1).key) == keyTenant(event.k) and
          tokenPrefix(now.takenTags.nth(now.takenTags.length() - 1).key, event.k))
    ),
    // Tags are strictly monotonic positive integers.
    now.takenTags.indices().forall(i =>
      now.takenTags.nth(i).tag > 0 and
      (i == 0 or now.takenTags.nth(i - 1).tag < now.takenTags.nth(i).tag)
    ),
  }

  // 15. BatchDiskTier::SpillDirect preflight soundness (independent oracle; save() called iff all guards pass).
  val directSpillPreflight = (op == "direct_spill") implies {
    val refOk = Set("protected", "host", "memory", "budget").contains(now.directLastRefusedArg)
    val ropeOk = keyTenant(now.directLastKey) != 2
    val lenOk = keyLen(now.directLastKey) >= MIN_TOKENS
    val notPresent = not(prior.onDisk.contains(now.directLastKey))
    val notWaiting = prior.writerQueue.select(q => q.key == now.directLastKey).length() == 0
    val need = if (event.b == 1) 12 else 2
    val dailyOk = event.b != 2
    val qOk = event.b != 3
    val dr = if (prior.avail > max2(prior.hostReserve, prior.hostFloor) + prior.directMargin)
               prior.avail - (max2(prior.hostReserve, prior.hostFloor) + prior.directMargin)
             else 0
    val un = unallocatedBytes(prior.stagedReads)
    val roomOk = need <= (if (dr > un) dr - un else 0)
    val expectedElig = and { refOk, ropeOk, lenOk, notPresent, notWaiting, dailyOk, roomOk, qOk }
    and {
      (now.directSaveCalls == prior.directSaveCalls + 1) == expectedElig,
      (now.directLastResult == "queued") == expectedElig,
      (not(refOk)) implies (now.directLastResult == ""),
      (refOk and not(ropeOk)) implies (now.directLastResult == "rope"),
    }
  }

  // 16. Oversized MakeRoom monotonicity (independent oracle: never bypass budget for two normal reads or writer queue).
  val oversizedReadMonotonic = and {
    now.lastOversizedOk,
    not(now.lastNormalBypass),
    (op == "oversized_check") implies (
      (event.a == 0 and status == "ok") or (event.a >= 1 and status == "protected")
    ),
  }

  // --- Three Findings (violated at-sync at 8dd7a77; all 3 hold in `fixed`) ---

  // 17. Finding 1: MemAvailable stays >= kStageKeepFree across concurrent save + unallocated read.
  val memAvailableFloor = (family == "stage" and op != "makeroom_nospill") implies (now.avail >= STAGE_KEEP_FREE)

  // 18. Finding 2 + H1: MakeRoom accounts for UnallocatedReadBytes once (never skipping eviction
  //     and never double-subtracting in BatchDiskTier::Spill to drop or refuse a spillable victim).
  val makeRoomUnallocEvict = and {
    not(now.lastSpuriousRefuse),
    (family == "stage" and op == "stage_read" and event.k == 4 and event.a == 0 and event.b == 0 and
     unallocatedBytes(prior.stagedReads) > 0 and prior.avail == STAGE_KEEP_FREE + unallocatedBytes(prior.stagedReads) and
     prior.writerQueue.length() == 0 and hasKey(prior, 1)) implies (
      status == "wait" and not(hasKey(now, 1)) and now.writerQueue.length() == 1
    ),
  }

  // 19. Finding 3: MakeRoom without spill_ still reports kReadAhead victim to evicted and reinserts on false.
  val readAheadNoDrop = not(now.lastReadAheadLost)

  // ============================================================================
  // Named Witnesses (invariants that MUST fail so fv.mjs traces captures rare paths)
  // ============================================================================
  val witnessSharedChunkSave = not(family == "budget" and op == "save" and event.a == 6 and status == "saved")
  val witnessOomDeferredFallback = not(family == "budget" and op == "save" and event.a == 7 and status == "oom")
  val witnessPdLeaseBlocks = not(family == "budget" and op == "save" and prior.pdLeaseKey >= 0 and status == "refused")
  val witnessSpillSlackWriter = not(family == "budget" and op == "writer_finish" and status == "written")
  val witnessDirectRoom = not(family == "budget" and op == "direct_room")
  val witnessTightSaveRefused = not(family == "budget" and op == "save" and event.b == 9 and status == "refused")
  val witnessSharedDowngradeRefused = not(family == "retention" and op == "save" and event.k == 0 and now.lastRefusal == "present")
  val witnessSpecHeaderSaved = not(family == "retention" and op == "save" and event.a == 2 and status == "saved")
  val witnessResidentCopy = not(family == "retention" and op == "set_resident" and status == "ok")
  val witnessHoldProtects = not(family == "retention" and op == "save" and event.k == 7 and prior.heldKey == 4 and hasKey(prior, 0) and hasKey(now, 4))
  val witnessKeepInSlot = not(family == "retention" and op == "keep_in_slot" and event.a == 0)
  val witnessStaleEvicted = not(family == "retention" and op == "tick_stale")
  val witnessTouchProves = not(family == "retention" and op == "touch")
  val witnessFrontiersSameCell = not(family == "compat" and op == "frontiers" and event.a == 2)
  val witnessFrontiersHeader = not(family == "compat" and op == "frontiers" and event.a == 0)
  val witnessCompatRejectAll = not(family == "compat" and op == "compat_rule" and event.a == 4)
  val witnessCompatTailFits = not(family == "compat" and op == "compat_rule" and event.a == 7)
  val witnessCompatTailExact = not(family == "compat" and op == "compat_rule" and event.a == 8)
  val witnessMtpReject = not(family == "compat" and op == "mtp_rule" and event.a == 2)
  val witnessMtpValid = not(family == "compat" and op == "mtp_rule" and event.a == 1)
  val witnessWaitCauseFreeing = not(family == "compat" and op == "wait_cause" and event.a == 1)
  val witnessOversizedCheck = not(family == "compat" and op == "oversized_check" and event.a == 0)
  val witnessTenantIsolation = not(family == "compat" and op == "find" and event.k == 5 and status == "miss")
  val witnessYarnRefusedDisk = not(family == "compat" and op == "stage_read" and event.k == 6 and status == "rope")
  val witnessStageReadConsume = not(family == "stage" and op == "consume_read" and status == "consumed")
  val witnessStageReadFail = not(family == "stage" and op == "reader_finish" and status == "failed")
  val witnessStageCapProbe = not(family == "stage" and op == "stage_room_probe" and status == "refuse")
  val witnessDirectSpillQueued = not(family == "handoff" and op == "direct_spill" and status == "queued")
  val witnessDirectSpillWriting = not(family == "handoff" and op == "stage_read" and status == "writing")
  val witnessUnallocSaveGuarded = not(family == "stage" and op == "save" and event.k == 4 and unallocatedBytes(prior.stagedReads) > 0 and now.avail >= STAGE_KEEP_FREE)
  val witnessUnallocReadEvicts = not(family == "stage" and op == "stage_read" and event.k == 4 and unallocatedBytes(prior.stagedReads) > 0 and status == "wait")
  val witnessReadAheadNoSpillReinsert = not(family == "stage" and op == "makeroom_nospill" and status == "spill" and result.valOut == 2)
  val witnessCrossTenantHold = not(family == "retention" and op == "save" and event.k == 7 and prior.heldKey == 5 and hasKey(prior, 1) and not(hasKey(now, 1)) and status == "saved")
  val witnessCrossTenantStageEvict = not(family == "stage" and op == "stage_read" and event.k == 5 and prior.entries.select(e => e.key == 1 and e.proven).length() > 0 and not(hasKey(now, 1)) and status == "wait")
  val witnessNonHeadRefused = not(family == "stage" and op == "stage_read" and event.k == 4 and event.a == 1 and prior.entries.select(e => e.key == 1 and e.proven).length() > 0 and status == "refused")
}
