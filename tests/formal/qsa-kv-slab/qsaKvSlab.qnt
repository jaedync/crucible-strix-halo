// Model of the Qwen4 paged KV pool: page tables, reference counts, prefix sharing, eviction, segments, recurrent
// checkpoints, and the ring and fold rules of the recurrent state that a checkpoint saves.
//
// The model and line numbers refer to 8dd7a77, including the CK1 fix in #474.
//
//   engine/runtime/qwen4_kv_pool.h             QsaUnifiedKvController: each public step of a slot, the checkpoint store
//   engine/runtime/kv_page_pool.h              KvPagePool: leases, prefix tree, eviction, relocation
//   engine/runtime/kv_page_pool_admission.h    the admission queue and CanAdmitPlan
//   engine/runtime/kv_page_pool_segments.h     free lists, segment growth, shrink and retirement
//   engine/runtime/kv_page_pool_types.h        page states and the block hash
//   engine/runtime/qsa_kv_slab.h               the device page tables and segments
//   engine/runtime/kv_spill_policy.h           KvSpillWriter::Evicted
//   engine/model/flashnext/fixed_state.h       PendingGdnFoldRowsForCheckpoint
//   engine/serve/prefill_batch_plan.h, batch_session_{launch,prefill,publish,open}.h, engine/runtime/{retained_prefix,
//   spec_span,sampling,batch_spec_forward,conversation_snapshot}.h, engine/engine.hip      the callers
module qsaKvSlab {
  // ---- Config selector and bounds (override via fv.json replacements) ----
  pure val CONFIG = "joint"         // "joint" | "ring" | "pool" | "prefill-finish" | "lifo-three"
                                    // | "faults" | "ckpt-pin" | "sharing" | "fork" | "f2-reset-side"
                                    // | "f3-grow-preempt" | "f4-gdn-bf16" | "f6-think-alpha" | "ckpt-cost" | "contract"
  pure val MAX_OPENS_OVR = 0        // 0 uses CONFIG default
  pure val MAX_DECODE_OVR = 0       // 0 uses CONFIG default
  pure val CKPT_CAP_OVR = 0         // 0 uses CONFIG default (4, matching qwen4_kv_pool.h:1102)
  pure val PAGES_OVR = 0            // 0 uses CONFIG default
  pure val SLOTS_OVR = 0            // 0 uses CONFIG default
  pure val TRACK_WITNESSES = false  // true only during trace/witness generation so TLC merges states

  // ---- Fix switches: true is the code of now. Without another note, false is the code of d0c65b3. ----
  // F1: a failed page read gives each page of the eviction back (KvSpillWriter::EvictedAll), and a shrink copies and binds
  //     the moved pages before it writes.
  pure val FIX_SPILL_THROW_ROLLBACK = true
  // F2, a precondition: Engine::Reset drops the pending side rows of all streams. Each caller settles a wide span with
  //     Truncate in the step that ran it, so no reset can meet one. The value true is a reset of the active stream only.
  pure val FIX_RESET_SIDE_SCOPE = false
  // F3: Grow compares the final page count with the full size of the pool before it pauses a slot.
  pure val FIX_GROW_PREEMPT_CHECK = true
  // F4: an FP32 engine unpacks a state with an unknown tag before the materialize kernel (fixed in #417, before d0c65b3).
  pure val FIX_GDN_BF16_RESTORE_ORDER = true
  // A rule of the router, not a fix: at the native width the gate normalization changes nothing (engine.hip:1178). So a
  // pass can cross the end of a thought whose route differs only in think_moe_alpha_norm.
  pure val NATIVE_WIDTH_IGNORES_ALPHA = true
  // F7e: ForkSlot refuses before the fork marks the prefix as proven.
  pure val FIX_FORK_CHECK_FIRST = true
  // ISM-03: StopSharing has a state of its own, so a PD promotion cannot end it.
  pure val FIX_STOP_IS_FINAL = true
  // ISM-03: the checkpoint store keeps a matched checkpoint until the first own row of the slot.
  pure val FIX_CKPT_PIN = true
  // ISM-03: the slab frees a retired segment before the pool drops it.
  pure val FIX_FREE_BEFORE_FINALIZE = true
  // CK1: a new checkpoint before stored ones takes its place in their links. The value false is the code of e031e31.
  pure val FIX_CKPT_RELINK = true

  // ---- Exact code constants (never scaled down: exact ring and page geometry) ----
  pure val PAGE_TOKENS = 64         // kv_page_pool_types.h:31 kKvPageTokens
  pure val CONV_RING = 16           // fixed_state.h:208 kConvRingSlots
  pure val MAX_ROWS = 8             // limits.h:10 kMaxRows
  pure val PLE_PRIOR = 9            // fixed_state.h:212 kPlePriorRows (dilation-3 4-tap conv)
  pure val PLE_SAFE_TAIL = 7        // fixed_state.h:213 kPleSafeTailRows = 16 - 9
  pure val GDN_PRIOR = 3            // fixed_state.h:222 kGdnPriorRows (dilation-1 4-tap conv)
  pure val GDN_SAFE_TAIL = 13       // fixed_state.h:223 kGdnSafeTailRows = 16 - 3 (kGdnRingSafeRows)
  pure val SPEC_SPAN_MAX = 16       // spec_span.h:27 kSpecSpanMax
  pure val HALF_COST_TOKENS = 2048  // qwen4_kv_pool.h kHalfCostTokens
  pure val MAX_NODES: int = if (CONFIG == "ckpt-cost" or CONFIG == "contract") MAX_PAGES else 6  // node table slots (alive nodes <= total pages)

  // ---- Derived bounds per CONFIG ----
  pure val NUM_SLOTS: int =
    if (SLOTS_OVR > 0) SLOTS_OVR
    else if (CONFIG == "ring" or CONFIG == "prefill-finish" or CONFIG == "sharing"
        or CONFIG == "f4-gdn-bf16" or CONFIG == "f6-think-alpha") 1
    else if (CONFIG == "lifo-three") 3
    else 2
  pure val SLOTS: Set[int] = 0.to(NUM_SLOTS - 1)

  pure val PAGES_PER_SEG: int =
    if (PAGES_OVR > 0) PAGES_OVR
    else if (CONFIG == "ckpt-cost") 6
    else if (CONFIG == "ring" or CONFIG == "lifo-three" or CONFIG == "prefill-finish"
        or CONFIG == "ckpt-pin" or CONFIG == "sharing") 3
    else if (CONFIG == "f3-grow-preempt") 1
    else 2
  pure val MIN_SEGS: int = 1
  pure val MAX_SEGS: int =
    if (CONFIG == "ring" or CONFIG == "lifo-three" or CONFIG == "prefill-finish"
        or CONFIG == "ckpt-pin" or CONFIG == "sharing" or CONFIG == "fork"
        or CONFIG == "f4-gdn-bf16" or CONFIG == "f6-think-alpha" or CONFIG == "ckpt-cost") 1
    else if (CONFIG == "contract") 3
    else 2
  pure val MAX_PAGES: int = MAX_SEGS * PAGES_PER_SEG
  pure val PAGE_IDS: Set[int] = 0.to(MAX_PAGES - 1)
  pure val NODE_IDS: Set[int] = 0.to(MAX_NODES - 1)
  pure val RING_SLOTS: Set[int] = 0.to(CONV_RING - 1)
  pure val PEND_SLOTS: Set[int] = 0.to(SPEC_SPAN_MAX - 1)
  pure val PLE_SIDE_SLOTS: Set[int] = 0.to(SPEC_SPAN_MAX - MAX_ROWS - 1)
  pure val GDN_SIDE_SLOTS: Set[int] = 0.to(SPEC_SPAN_MAX - GDN_SAFE_TAIL - 1)

  // qwen4_kv_pool.h:1102: std::max<size_t>(4, cache_budget_bytes / ckpt_bytes)
  pure val CKPT_CAP: int =
    if (CKPT_CAP_OVR > 0) CKPT_CAP_OVR
    else if (CONFIG == "ckpt-pin") 1
    else if (CONFIG == "ckpt-cost" or CONFIG == "contract") 2
    else 4
  // Each stored checkpoint has a page of its own, so with fewer pages the store is never over its cap and reads no age.
  pure val TRACK_AGES: bool = MAX_PAGES > CKPT_CAP or TRACK_WITNESSES

  pure val MAX_OPENS: int =
    if (MAX_OPENS_OVR > 0) MAX_OPENS_OVR
    else if (CONFIG == "ckpt-cost") 4
    else if (CONFIG == "ring" or CONFIG == "prefill-finish"
             or CONFIG == "sharing" or CONFIG == "faults" or CONFIG == "fork" or CONFIG == "f2-reset-side"
             or CONFIG == "f3-grow-preempt" or CONFIG == "f4-gdn-bf16" or CONFIG == "f6-think-alpha") 2
    else 3

  pure val MAX_DECODE_STEPS: int =
    if (MAX_DECODE_OVR > 0) MAX_DECODE_OVR
    else if (CONFIG == "ckpt-cost" or CONFIG == "contract") 0
    else if (CONFIG == "ring" or CONFIG == "lifo-three" or CONFIG == "pool") 2
    else if (CONFIG == "faults" or CONFIG == "ckpt-pin" or CONFIG == "sharing" or CONFIG == "f4-gdn-bf16") 1
    else 2

  pure val MAX_TOKENS: int = 192
  pure val MAX_DEPTH: int = MAX_TOKENS / PAGE_TOKENS  // blocks on one path of the prefix tree

  pure val ALLOW_SPILL: bool =
    CONFIG == "joint" or CONFIG == "pool" or CONFIG == "faults"
  pure val ALLOW_SPILL_FAIL: bool = CONFIG == "faults"
  pure val ALLOW_SHRINK: bool =
    CONFIG == "joint" or CONFIG == "pool" or CONFIG == "faults" or CONFIG == "contract"
  pure val MAX_SHRINKS: int = if (CONFIG == "contract" and TRACK_WITNESSES) 8 else 2
  // Without a spill store, maintenance marks cold pages as expired (qwen4_kv_pool.h:1357-1360).
  pure val ALLOW_EXPIRE: bool = CONFIG == "contract"
  pure val ALLOW_FREE_FAIL: bool = CONFIG == "faults"
  pure val ALLOW_SHARING_OPS: bool = CONFIG == "sharing" or TRACK_WITNESSES
  pure val ALLOW_FORK: bool =
    CONFIG == "joint" or CONFIG == "pool" or CONFIG == "fork" or CONFIG == "f3-grow-preempt"
  pure val ALLOW_OPEN_FAIL: bool = CONFIG == "joint" or CONFIG == "pool"
  pure val ALLOW_EXPAND_FAIL: bool = CONFIG == "f3-grow-preempt"
  pure val ALLOW_WIDE_SPAN: bool =
    CONFIG == "joint" or CONFIG == "ring" or CONFIG == "prefill-finish" or CONFIG == "f2-reset-side"
  pure val ALLOW_EXACT: bool = CONFIG == "joint" or CONFIG == "prefill-finish"
  pure val ALLOW_BYPASS_REFRESH: bool = CONFIG == "joint" or CONFIG == "pool" or CONFIG == "prefill-finish"
  pure val ALLOW_ENGINE_RESET: bool = CONFIG == "f2-reset-side"
  pure val ALLOW_PD_RESTORE: bool = CONFIG == "f4-gdn-bf16"
  pure val ALLOW_THINK_ALPHA: bool = CONFIG == "f6-think-alpha"

  // ---- Packed entry encoding for 16-slot rings and pending rows ----
  pure def packEntry(pos: int, tag: int): int = pos * 8 + (tag + 1)

  // ---- Types ----
  type KvContent = { written: int, branch: int, blockIdx: int, routeOk: bool }

  type PageDesc = {
    st: str,            // "Unallocated" | "Free" | "Active" | "ColdCached" | "Spilling"
    ref: int,           // PageDesc::active_ref (kv_page_pool.h:1042)
    node: int,          // PageDesc::tree_node (-1 = kInvalidTreeNode)
    partialLen: int,    // PageDesc::partial_len
    exp: int,           // PageDesc::expired: 0 = no, 1 = no stored checkpoint is at or after it, 2 = past the age limit
    kv: KvContent,      // physical KV rows currently stored on this page
  }

  type TreeNode = {
    alive: bool,
    proven: bool,       // false = probation, true = protected
    pageId: int,
    parent: int,        // -1 = root
    tenant: int,
    depth: int,         // 0-based block index
    tag: int,           // blockTokenTag(branch, depth)
    children: List[int],
    use: int,           // TreeNode::last_use of a cold page. The code only compares it, so it is a rank. 0 = active or stranded
    ckptId: int,        // 0 = none
    ckptPos: int,       // (depth + 1) * PAGE_TOKENS when ckptId > 0
    tier: str,          // "None" | "Probation" | "Protected"
  }

  type CkptPayload = {
    tokenPos: int,
    tenant: int,
    branch: int,
    gstateLen: int,
    gstateValid: bool,
    gdnFp32Valid: bool,
    routeValid: bool,
    pleRing: int -> int,
    ghist: int -> int,
    before: int,        // CkptEntry::before, 0 = none
    age: int,           // ckpt_saves_ - CkptEntry::last_use. The code reads only this difference
  }

  type SlotEntry = {
    active: bool,
    reqId: int,
    admitOrder: int,
    tenant: int,
    baseTenant: int,
    reqCtrl: str,       // cache_control of the request: "auto" | "refresh" | "bypass"
    cacheCtrl: str,     // SlotSharingPolicy: "auto" | "refresh" (PdPendingPromote) | "stopped" | "bypass"
    stopSeen: bool,     // ghost: StopSharing ran on this slot
    branch: int,
    promptLen: int,
    tokenCount: int,
    writtenTokens: int,
    matchedTokens: int,
    generatedTokens: int,
    phase: str,         // "idle" | "prefill" | "decode"
    pageIds: List[int],
    canonBlocks: int,
    partialTokens: int,
    mappingGen: int,
    boundGen: int,
    boundPages: List[int],
    overflowAttached: bool,
    overflowRows: int,
    overflowBranch: int,
    matchedCkptId: int,
    exactMode: bool,
    specEnabled: bool,
    histLen: int,
    retLen: int,
    retCommitted: int,
    retWindowStart: int,
    retPending: int,
    replay: int,
    gstateLen: int,
    gstateBranch: int,
    gstateValid: bool,
    gpend: int -> int,
    pleRing: int -> int,
    ghist: int -> int,
    gdnLazy: bool,
    gdnBf16Actual: bool,
    gdnBf16Flag: bool,
    gdnBf16Unknown: bool,
    engineUsesBf16: bool,
    alphaOnlyRoute: bool,
    routeContaminated: bool,
  }

  type SideBuf = {
    stream: int,        // -1 = none (batch_spec_forward.h:444)
    pos0: int,
    rows: int,
    ple: int -> int,
    gdn: int -> int,
    gdnSliValid: bool,  // models side_gdn_sli_ (batch_spec_forward.h:448,463-466)
  }

  type State = {
    allocSegs: int,
    retiringSeg: int,
    slabSegs: Set[int],
    segFree: int -> List[int],
    pages: int -> PageDesc,
    nodes: int -> TreeNode,
    probationLru: List[int],
    protectedLru: List[int],
    spillingPages: Set[int],
    leakedSpilling: Set[int],
    ckptStore: int -> CkptPayload,
    ckptLru: List[int],
    nextCkptId: int,
    nextReqId: int,
    admitSeq: int,
    slots: int -> SlotEntry,
    side: SideBuf,
    pressureCeiling: bool,
    decodeSteps: int,
    spillsDone: int,
    shrinksDone: int,
    forksDone: int,
    openFailsDone: int,
    resetsDone: int,
    freeFailsDone: int,
    badRingRead: bool,
    badFoldRead: bool,
    badCheckpoint: bool,
    badKv: bool,
    badLifo: bool,
    badPreempt: bool,
    badPrefillCut: bool,
    badFreeSync: bool,
    badCkptCap: bool,
    badCkptDrop: bool,
    badStop: bool,
    badForkUndo: bool,
    badEvictOrder: bool,
    badIdleShrink: bool,
    badStrandedScan: bool,
    badShrinkDeficit: bool,
    wit: Set[str],
  }

  var st: State

  // ---- Pure helper primitives ----
  pure def letSt(x: State, f: (State) => State): State = [0].foldl(x, (v, idx) => f(v))

  pure val EMPTY_KV: KvContent = { written: 0, branch: -1, blockIdx: -1, routeOk: true }
  pure val EMPTY_RING: int -> int = RING_SLOTS.mapBy(_ => -1)
  pure val EMPTY_PEND: int -> int = PEND_SLOTS.mapBy(_ => -1)
  pure val EMPTY_PLE_SIDE: int -> int = PLE_SIDE_SLOTS.mapBy(_ => -1)
  pure val EMPTY_GDN_SIDE: int -> int = GDN_SIDE_SLOTS.mapBy(_ => -1)
  pure val EMPTY_SIDE: SideBuf = {
    stream: -1, pos0: 0, rows: 0, ple: EMPTY_PLE_SIDE, gdn: EMPTY_GDN_SIDE, gdnSliValid: false,
  }
  pure val EMPTY_PAGE_UNALLOC: PageDesc = { st: "Unallocated", ref: 0, node: -1, partialLen: 0, exp: 0, kv: EMPTY_KV }
  pure val EMPTY_PAGE_FREE: PageDesc = { st: "Free", ref: 0, node: -1, partialLen: 0, exp: 0, kv: EMPTY_KV }
  pure val EMPTY_NODE: TreeNode = {
    alive: false, proven: false, pageId: -1, parent: -1, tenant: 0, depth: 0, tag: -1,
    children: [], use: 0, ckptId: 0, ckptPos: 0, tier: "None",
  }
  pure val EMPTY_SLOT: SlotEntry = {
    active: false, reqId: 0, admitOrder: 0, tenant: 0, baseTenant: 0, reqCtrl: "auto", cacheCtrl: "auto",
    stopSeen: false, branch: 0, promptLen: 0, tokenCount: 0, writtenTokens: 0, matchedTokens: 0, generatedTokens: 0,
    phase: "idle", pageIds: [], canonBlocks: 0, partialTokens: 0, mappingGen: 0,
    boundGen: 0, boundPages: [], overflowAttached: false, overflowRows: 0,
    overflowBranch: -1, matchedCkptId: 0, exactMode: false, specEnabled: false,
    histLen: 0, retLen: 0, retCommitted: 0, retWindowStart: 0, retPending: 0,
    replay: 0, gstateLen: 0, gstateBranch: -1, gstateValid: true,
    gpend: EMPTY_PEND, pleRing: EMPTY_RING, ghist: EMPTY_RING,
    gdnLazy: false, gdnBf16Actual: false, gdnBf16Flag: false, gdnBf16Unknown: false,
    engineUsesBf16: false, alphaOnlyRoute: false, routeContaminated: false,
  }

  pure def minInt(a: int, b: int): int = if (a < b) a else b
  pure def maxInt(a: int, b: int): int = if (a > b) a else b

  pure def noteWit(w: Set[str], tag: str, cond: bool): Set[str] =
    if (TRACK_WITNESSES and cond) w.union(Set(tag)) else w

  // The code takes mapping generations from a counter and only compares them. Two values keep that comparison, and equal
  // tables of different histories become one state.
  pure val STALE_GEN = 2
  pure val BOUND_GEN = 1

  // KvPagePool::PagesForTokens (kv_page_pool.h:1033-1035)
  pure def pagesForTokens(n: int): int =
    if (n <= 0) 0 else (n - 1) / PAGE_TOKENS + 1

  pure def blockTokenTag(branch: int, blockIdx: int): int =
    if (branch == 1 and blockIdx == 0) 0 else branch

  pure def posTokenTag(branch: int, p: int): int =
    blockTokenTag(branch, p / PAGE_TOKENS)

  pure def branchesAgreePrefix(b1: int, b2: int, n: int): bool =
    if (n <= 0 or b1 == b2) true
    else (b1 == 0 and b2 == 1 and n <= PAGE_TOKENS) or (b1 == 1 and b2 == 0 and n <= PAGE_TOKENS)

  pure def listRemove(xs: List[int], x: int): List[int] =
    xs.foldl([], (acc, e) => if (e == x) acc else acc.append(e))

  pure def listContains(xs: List[int], x: int): bool =
    xs.indices().exists(i => xs.nth(i) == x)

  pure def mapRemoveCkpt(m: int -> CkptPayload, k: int): int -> CkptPayload =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def segOfPage(pid: int): int = pid / PAGES_PER_SEG
  pure def totalPagesOf(s: State): int = s.allocSegs * PAGES_PER_SEG

  pure def initSegFreeList(segId: int): List[int] =
    range(0, PAGES_PER_SEG).foldl([], (acc, i) =>
      acc.append(segId * PAGES_PER_SEG + (PAGES_PER_SEG - 1 - i))
    )

  pure def lastPosForRingSlot(lo: int, hiExcl: int, slot: int): int =
    if (hiExcl <= lo) -1
    else {
      val hi = hiExcl - 1
      val rem = (hi - slot) % CONV_RING
      val adj = if (rem < 0) rem + CONV_RING else rem
      val p = hi - adj
      if (p >= lo) p else -1
    }

  // ---- Pure models of fixed_state.h, spec_span.h, prefill_batch_plan.h, qwen4_kv_pool.h ----

  pure def pleSideKeep(rows: int, kept: int): int = {
    val k = minInt(kept, rows)
    if (k > MAX_ROWS) k - MAX_ROWS else 0
  }
  pure def gdnSideKeep(rows: int, kept: int): int = {
    val k = minInt(kept, rows)
    if (k > GDN_SAFE_TAIL) k - GDN_SAFE_TAIL else 0
  }

  // PendingGdnFoldRowsForCheckpoint (fixed_state.h:192-230)
  pure def pendingGdnFoldRowsForCheckpoint(
    retLen: int, committed: int, windowStart: int, pending: int,
    histSize: int, tokenPos: int, maxPendRows: int
  ): int =
    if (tokenPos <= 0 or tokenPos % PAGE_TOKENS != 0) -1
    else if (histSize != retLen or committed > retLen or windowStart > committed) -1
    else if (tokenPos < committed or tokenPos > retLen) -1
    else {
      val foldRows = tokenPos - committed
      if (foldRows > pending or maxPendRows < 0 or foldRows > maxPendRows) -1
      else {
        val commitRows = committed - windowStart
        val forwardRows = commitRows + pending
        val pleWrittenEnd =
          if (forwardRows <= MAX_ROWS) windowStart + forwardRows
          else maxInt(windowStart + MAX_ROWS, retLen)
        val pleUnsafe = pleWrittenEnd > tokenPos and (pleWrittenEnd - tokenPos) > PLE_SAFE_TAIL
        val ghistWrittenEnd =
          if (forwardRows <= GDN_SAFE_TAIL) windowStart + forwardRows
          else maxInt(windowStart + GDN_SAFE_TAIL, retLen)
        val ghistUnsafe = ghistWrittenEnd > tokenPos and (ghistWrittenEnd - tokenPos) > GDN_SAFE_TAIL
        if (pleUnsafe) -1
        else if (ghistUnsafe) -1
        else foldRows
      }
    }

  // PagedPrefillCut single-stream tail_cut (prefill_batch_plan.h:41-92)
  pure def pagedPrefillCut(cursor: int, rows: int, promptLen: int, cacheCtrl: str, exactMode: bool): int =
    if (rows <= 0 or cursor >= promptLen or exactMode or cacheCtrl != "auto") rows
    else {
      val chunkEnd = cursor + rows
      if (chunkEnd == promptLen and promptLen % PAGE_TOKENS != 0) {
        val rawCut = (promptLen / PAGE_TOKENS) * PAGE_TOKENS
        val tailCut =
          if (promptLen - rawCut <= MAX_ROWS) (if (rawCut >= PAGE_TOKENS) rawCut - PAGE_TOKENS else 0)
          else rawCut
        if (tailCut > cursor and (tailCut - cursor) >= PAGE_TOKENS and (promptLen - tailCut) > MAX_ROWS)
          tailCut - cursor
        else rows
      } else rows
    }

  // QsaOverflowRowsToPromote (qwen4_kv_pool.h:117-127)
  pure def qsaOverflowRowsToPromote(prevTokens: int, committedCount: int): int =
    if (committedCount <= 0) 0
    else {
      val prevPages = pagesForTokens(prevTokens)
      val newTokens = prevTokens + committedCount
      val newPages = pagesForTokens(newTokens)
      if (newPages <= prevPages) 0
      else {
        val boundary = prevPages * PAGE_TOKENS
        if (newTokens <= boundary) 0
        else minInt(newTokens - boundary, PAGE_TOKENS)
      }
    }

  // ---- Ring verification and O(16) mapBy updates ----
  pure def pleWindowValidAt(ring: int -> int, tokenPos: int, branch: int): bool =
    1.to(PLE_PRIOR).forall(k => {
      val src = tokenPos - k
      src < 0 or ring.get(src % CONV_RING) == packEntry(src, posTokenTag(branch, src))
    })

  pure def ghistWindowValidAt(ring: int -> int, tokenPos: int, branch: int): bool =
    1.to(GDN_PRIOR).forall(k => {
      val src = tokenPos - k
      src < 0 or ring.get(src % CONV_RING) == packEntry(src, posTokenTag(branch, src))
    })

  pure def pleForwardReadsValid(ring: int -> int, pos0: int, rows: int, branch: int): bool = {
    val lim = minInt(rows, PLE_PRIOR)
    0.to(lim - 1).forall(r => {
      val p = pos0 + r
      0.to(2).forall(t => {
        val src = p - 9 + 3 * t
        src < 0 or src >= pos0 or ring.get(src % CONV_RING) == packEntry(src, posTokenTag(branch, src))
      })
    })
  }

  pure def ghistForwardReadsValid(ring: int -> int, pos0: int, rows: int, branch: int): bool = {
    val lim = minInt(rows, GDN_PRIOR)
    0.to(lim - 1).forall(r => {
      val p = pos0 + r
      1.to(3).forall(back => {
        val src = p - back
        src < 0 or src >= pos0 or ring.get(src % CONV_RING) == packEntry(src, posTokenTag(branch, src))
      })
    })
  }

  pure def writeRingRange(ring: int -> int, startPos: int, count: int, branch: int): int -> int =
    RING_SLOTS.mapBy(s => {
      val p = lastPosForRingSlot(startPos, startPos + count, s)
      if (p >= 0) packEntry(p, posTokenTag(branch, p)) else ring.get(s)
    })

  pure def writeRingSpec(ring: int -> int, pos0: int, directCount: int, accepted: int, branch: int): int -> int =
    RING_SLOTS.mapBy(s => {
      val p = lastPosForRingSlot(pos0, pos0 + directCount, s)
      if (p < 0) ring.get(s)
      else {
        val r = p - pos0
        packEntry(p, if (r <= accepted) posTokenTag(branch, p) else -1)
      }
    })

  pure def commitSideToRing(ring: int -> int, side: int -> int, sideStartPos: int, count: int): int -> int =
    if (count <= 0) ring
    else RING_SLOTS.mapBy(s => {
      val p = lastPosForRingSlot(sideStartPos, sideStartPos + count, s)
      if (p >= 0) side.get(p - sideStartPos) else ring.get(s)
    })

  // ---- Pool counting and lookup helpers ----
  pure def countByState(s: State, target: str): int =
    0.to(totalPagesOf(s) - 1).fold(0, (acc, pid) => if (s.pages.get(pid).st == target) acc + 1 else acc)

  pure def segCountByState(s: State, segId: int, target: str): int =
    (segId * PAGES_PER_SEG).to((segId + 1) * PAGES_PER_SEG - 1).fold(0, (acc, pid) =>
      if (s.pages.get(pid).st == target) acc + 1 else acc
    )

  pure def allocatableFreePages(s: State): int = {
    val totalFree = countByState(s, "Free")
    if (s.retiringSeg < 0) totalFree
    else totalFree - segCountByState(s, s.retiringSeg, "Free")
  }

  pure def coldLeafCount(s: State): int = s.probationLru.length() + s.protectedLru.length()
  pure def activeSlotCount(s: State): int = SLOTS.fold(0, (acc, sl) => if (s.slots.get(sl).active) acc + 1 else acc)

  pure def findNodeByKey(s: State, tenant: int, parent: int, tag: int): int =
    NODE_IDS.fold(-1, (found, nid) =>
      if (found >= 0) found
      else {
        val n = s.nodes.get(nid)
        if (n.alive and n.tenant == tenant and n.parent == parent and n.tag == tag) nid else -1
      }
    )

  pure def allocNodeSlot(s: State): int =
    range(0, MAX_NODES).foldl(-1, (found, nid) =>
      if (found >= 0) found else if (not(s.nodes.get(nid).alive)) nid else -1
    )

  type PlanRes = { matchedNodes: List[int], matchedPages: List[int], coldMatched: int, newPagesNeeded: int }

  pure def planPrefix(s: State, tenant: int, branch: int, promptLen: int, maxMatch: int): PlanRes = {
    val totalNeeded = pagesForTokens(promptLen)
    val fullBlocks = minInt(promptLen, maxMatch) / PAGE_TOKENS
    val stepRes = range(0, fullBlocks).foldl(
      { nodes: [], pages: [], cold: 0, parent: -1, stopped: false },
      (acc, b) =>
        if (acc.stopped) acc
        else {
          val tag = blockTokenTag(branch, b)
          val nid = findNodeByKey(s, tenant, acc.parent, tag)
          if (nid < 0) { ...acc, stopped: true }
          else {
            val pid = s.nodes.get(nid).pageId
            val isCold = if (s.pages.get(pid).st == "ColdCached") 1 else 0
            { nodes: acc.nodes.append(nid), pages: acc.pages.append(pid),
              cold: acc.cold + isCold, parent: nid, stopped: false }
          }
        }
    )
    {
      matchedNodes: stepRes.nodes,
      matchedPages: stepRes.pages,
      coldMatched: stepRes.cold,
      newPagesNeeded: totalNeeded - stepRes.nodes.length(),
    }
  }

  type MatchCkptRes = { matchedTokens: int, ckptId: int }

  pure def findPrefixCheckpointMatch(s: State, tenant: int, branch: int, promptLen: int, maxSafeMatch: int): MatchCkptRes =
    if (promptLen <= 1 or maxSafeMatch <= 0) { matchedTokens: 0, ckptId: 0 }
    else {
      val bound = minInt(promptLen - 1, maxSafeMatch)
      val plan = planPrefix(s, tenant, branch, promptLen, bound)
      val nMatched = plan.matchedNodes.length()
      range(0, nMatched).foldl({ matchedTokens: 0, ckptId: 0 }, (acc, i) =>
        if (acc.matchedTokens > 0) acc
        else {
          val b = nMatched - 1 - i
          val nid = plan.matchedNodes.nth(b)
          val node = s.nodes.get(nid)
          val pos = (b + 1) * PAGE_TOKENS
          if (pos <= bound and node.ckptId > 0 and s.ckptStore.keys().contains(node.ckptId))
            { matchedTokens: pos, ckptId: node.ckptId }
          else acc
        }
      )
    }

  pure def canAdmitPlan(s: State, plan: PlanRes): bool =
    if (activeSlotCount(s) >= NUM_SLOTS) false
    else {
      val coldTotal = countByState(s, "ColdCached")
      val evictableCold = if (coldTotal >= plan.coldMatched) coldTotal - plan.coldMatched else 0
      allocatableFreePages(s) + evictableCold >= plan.newPagesNeeded
    }

  // ---- Pure state transformers ----

  pure def removeFromEvictList(s: State, nid: int): State = {
    val n = s.nodes.get(nid)
    if (n.tier == "Probation")
      { ...s, probationLru: listRemove(s.probationLru, nid), nodes: s.nodes.set(nid, { ...n, tier: "None" }) }
    else if (n.tier == "Protected")
      { ...s, protectedLru: listRemove(s.protectedLru, nid), nodes: s.nodes.set(nid, { ...n, tier: "None" }) }
    else s
  }

  // KvPagePool::AddToEvictionListIfColdLeaf (kv_page_pool.h:1112-1126): the oldest use comes first.
  pure def insertByUse(s: State, leaves: List[int], nid: int): List[int] = {
    val use = s.nodes.get(nid).use
    if (leaves.length() == 0 or s.nodes.get(leaves.nth(leaves.length() - 1)).use <= use) leaves.append(nid)
    else leaves.foldl({ out: [], placed: false }, (acc, e) =>
      if (not(acc.placed) and s.nodes.get(e).use >= use) { out: acc.out.append(nid).append(e), placed: true }
      else { ...acc, out: acc.out.append(e) }
    ).out
  }

  pure def addToEvictListIfColdLeaf(s: State, nid: int): State = {
    val n = s.nodes.get(nid)
    if (not(n.alive) or n.tier != "None" or n.children.length() > 0) s
    else if (s.pages.get(n.pageId).st != "ColdCached") s
    else {
      val leaves = if (n.proven) s.protectedLru else s.probationLru
      val placed = insertByUse(s, leaves, nid)
      val wit = noteWit(s.wit, "evictListInsert", placed != leaves.append(nid))
      if (n.proven) { ...s, protectedLru: placed, nodes: s.nodes.set(nid, { ...n, tier: "Protected" }), wit: wit }
      else { ...s, probationLru: placed, nodes: s.nodes.set(nid, { ...n, tier: "Probation" }), wit: wit }
    }
  }

  // The use of the next released sequence: KvPagePool::ReleaseSequence adds one to use_clock_ (kv_page_pool.h:830).
  pure def nextUse(s: State): int = 1 + NODE_IDS.fold(0, (acc, k) => maxInt(acc, s.nodes.get(k).use))

  // Takes the use of a page that leaves the cold pages. The other uses stay a rank without a gap.
  pure def forgetUse(s: State, nid: int): State = {
    val use = s.nodes.get(nid).use
    if (use == 0) s
    else {
      val shared = NODE_IDS.exists(k => k != nid and s.nodes.get(k).use == use)
      { ...s, nodes: s.nodes.keys().mapBy(k => {
        val n = s.nodes.get(k)
        if (k == nid) { ...n, use: 0 } else if (not(shared) and n.use > use) { ...n, use: n.use - 1 } else n
      }) }
    }
  }

  // The order in which cold pages leave. Pages that no request can resume from are first. Then an allocation takes the
  // unproven pages before the proven ones, with LRU ties after pricing. A shrink takes the oldest use of both
  // groups, and the unproven page on a tie. The rank reads the pages and not the eviction lists.
  pure def evictRank(s: State, nid: int, oldestFirst: bool): int = {
    val n = s.nodes.get(nid)
    val proven = if (n.proven) 1 else 0
    if (s.pages.get(n.pageId).exp == 1) 0
    else if (oldestFirst) 2 * n.use + proven
    else n.use + (1 + proven) * MAX_NODES
  }
  pure def coldNodes(s: State): Set[int] =
    NODE_IDS.filter(k => s.nodes.get(k).alive and s.pages.get(s.nodes.get(k).pageId).st == "ColdCached")

  pure def promoteNode(s: State, nid: int): State = {
    val n = s.nodes.get(nid)
    if (not(n.alive) or n.proven) s
    else if (n.tier == "Probation")
      { ...s,
        probationLru: listRemove(s.probationLru, nid),
        protectedLru: s.protectedLru.append(nid),
        nodes: s.nodes.set(nid, { ...n, proven: true, tier: "Protected" }) }
    else
      { ...s, nodes: s.nodes.set(nid, { ...n, proven: true }) }
  }

  pure def ckptStored(s: State, cid: int): bool = s.ckptStore.keys().contains(cid)

  // QsaUnifiedKvController::RemoveCheckpoint (qwen4_kv_pool.h:1030-1039): the checkpoints that link to this one then link to the one before it.
  pure def reclaimCkptId(s: State, cid: int): State =
    if (cid <= 0 or not(ckptStored(s, cid))) s
    else {
      val removed = s.ckptStore.get(cid)
      val rest = mapRemoveCkpt(s.ckptStore, cid)
      val linked = rest.keys().filter(k => rest.get(k).before == cid)
      { ...s,
        ckptStore: rest.keys().mapBy(k =>
          if (linked.contains(k)) { ...rest.get(k), before: removed.before } else rest.get(k)
        ),
        ckptLru: listRemove(s.ckptLru, cid),
        wit: noteWit(s.wit, "ckptRemoveRelinks", linked != Set() and removed.before > 0) }
    }

  pure def touchCkptLru(s: State, cid: int): State =
    if (cid <= 0 or not(ckptStored(s, cid))) s
    else { ...s, ckptLru: listRemove(s.ckptLru, cid).append(cid),
           ckptStore: s.ckptStore.set(cid, { ...s.ckptStore.get(cid), age: 0 }) }

  // QsaUnifiedKvController::StoredCheckpointAt (qwen4_kv_pool.h:993-996): the stored checkpoint of a block, or 0. A block
  // keeps the id of a checkpoint that left the store.
  pure def storedCkptAt(s: State, nid: int): int = {
    val n = s.nodes.get(nid)
    if (n.alive and ckptStored(s, n.ckptId)) n.ckptId else 0
  }

  pure def childSet(n: TreeNode): Set[int] = n.children.indices().map(i => n.children.nth(i))

  // The nearest stored checkpoint before a block, or 0.
  pure def storedCkptBefore(s: State, nid: int): int =
    if (nid < 0) 0
    else range(0, MAX_DEPTH).foldl({ at: s.nodes.get(nid).parent, cid: 0 }, (acc, _) =>
      if (acc.at < 0 or acc.cid > 0) acc
      else { at: s.nodes.get(acc.at).parent, cid: storedCkptAt(s, acc.at) }
    ).cid

  // QsaUnifiedKvController::LinkCheckpoint (qwen4_kv_pool.h:1000-1014). The second part walks each path after the block to
  // its first stored checkpoint.
  pure def linkCkpt(s: State, cid: int, nid: int): State =
    letSt(
      { ...s, ckptStore: s.ckptStore.set(cid, { ...s.ckptStore.get(cid), before: storedCkptBefore(s, nid) }) },
      s1 => if (not(FIX_CKPT_RELINK)) s1 else range(0, MAX_DEPTH).foldl({ cur: s1, open: Set(nid) }, (acc, _) => {
        val children = acc.open.map(n => childSet(acc.cur.nodes.get(n))).flatten()
        val stored = children.filter(n => storedCkptAt(acc.cur, n) > 0)
        {
          cur: { ...acc.cur,
            ckptStore: stored.fold(acc.cur.ckptStore, (m, n) => {
              val later = acc.cur.nodes.get(n).ckptId
              m.set(later, { ...m.get(later), before: cid })
            }),
            wit: noteWit(acc.cur.wit, "ckptInsertRelinks", stored != Set()) },
          open: children.exclude(stored),
        }
      }).cur
    )

  // CkptEntry::continued: the stored checkpoints that link to this one.
  pure def ckptContinued(s: State, cid: int): int =
    s.ckptStore.keys().filter(k => s.ckptStore.get(k).before == cid).size()

  // QsaUnifiedKvController::MeasureCheckpointEnds (qwen4_kv_pool.h:1044-1057): from each end, a walk over the links to the next end.
  pure def measureCkptEnds(s: State): int -> int =
    s.ckptStore.keys().fold(s.ckptStore.keys().mapBy(_ => 0), (ends, cid) =>
      if (ckptContinued(s, cid) == 1) ends
      else range(0, MAX_DEPTH).foldl({ at: s.ckptStore.get(cid).before, ends: ends }, (acc, _) =>
        if (not(ckptStored(s, acc.at)) or ckptContinued(s, acc.at) != 1) { ...acc, at: 0 }
        else {
          at: s.ckptStore.get(acc.at).before,
          ends: acc.ends.set(acc.at, s.ckptStore.get(cid).tokenPos - s.ckptStore.get(acc.at).tokenPos),
        }
      ).ends
    )

  type CkptCost = { tokens: int, toEnd: int, age: int }

  // tokens * 2048 / (2048 + toEnd) / (age + 1), compared without a division. Up to an age of 15 and 192 tokens, the
  // doubles of the code give the same order: each tie here is a tie there.
  pure def costsLess(a: CkptCost, b: CkptCost): bool =
    a.tokens * (HALF_COST_TOKENS + b.toEnd) * (b.age + 1) < b.tokens * (HALF_COST_TOKENS + a.toEnd) * (a.age + 1)

  pure def ckptCost(s: State, ends: int -> int, cid: int): CkptCost = {
    val c = s.ckptStore.get(cid)
    val start = if (ckptStored(s, c.before)) s.ckptStore.get(c.before).tokenPos else 0
    { tokens: c.tokenPos - start, toEnd: ends.get(cid), age: c.age }
  }

  // The same cost, read from the prefix tree and not from the links.
  pure def nodeOfCkpt(s: State, cid: int): int =
    NODE_IDS.fold(-1, (found, nid) => if (s.nodes.get(nid).alive and s.nodes.get(nid).ckptId == cid) nid else found)
  pure def treeCkptEnd(s: State, cid: int): int = {
    val last = range(0, MAX_DEPTH).foldl(cid, (at, _) => {
      val after = s.ckptStore.keys().filter(k => storedCkptBefore(s, nodeOfCkpt(s, k)) == at)
      if (after.size() == 1) after.fold(at, (_, k) => k) else at
    })
    s.ckptStore.get(last).tokenPos - s.ckptStore.get(cid).tokenPos
  }
  pure def treeCkptCost(s: State, cid: int): CkptCost = {
    val c = s.ckptStore.get(cid)
    val before = storedCkptBefore(s, nodeOfCkpt(s, cid))
    { tokens: c.tokenPos - (if (before > 0) s.ckptStore.get(before).tokenPos else 0), toEnd: treeCkptEnd(s, cid), age: c.age }
  }

  // QsaUnifiedKvController::CheckpointInUse (qwen4_kv_pool.h:986-990): until its first own row, a slot can still load the checkpoint of its match.
  pure def slotNeedsCkpt(sl: SlotEntry, cid: int): bool =
    sl.active and sl.matchedCkptId == cid and sl.writtenTokens == sl.matchedTokens
  pure def ckptInUse(s: State, cid: int): bool = SLOTS.exists(i => slotNeedsCkpt(s.slots.get(i), cid))

  // QsaUnifiedKvController::CheckpointToDrop (qwen4_kv_pool.h:1075-1096): the least cost, and on a tie the least recently
  // used one. 0 when each checkpoint but the newest is in use.
  pure def ckptToDrop(s: State, newest: int): int = {
    val ends = measureCkptEnds(s)
    s.ckptLru.foldl(0, (victim, cid) => {
      val skipped = cid == newest or (FIX_CKPT_PIN and ckptInUse(s, cid))
      if (skipped) victim
      else if (victim > 0 and not(costsLess(ckptCost(s, ends, cid), ckptCost(s, ends, victim)))) victim
      else cid
    })
  }

  pure def dropCkpt(s: State, newest: int, victim: int): State = {
    val others = s.ckptStore.keys().filter(k => k != newest and k != victim and not(ckptInUse(s, k)))
    val first = s.ckptLru.nth(0)
    letSt(
      { ...s,
        badCkptDrop: s.badCkptDrop or others.exists(k => costsLess(treeCkptCost(s, k), treeCkptCost(s, victim))),
        wit: noteWit(noteWit(s.wit, "ckptDropByCost", victim != first and not(ckptInUse(s, first))),
                     "ckptDropSkipsUsed", s.ckptStore.keys().exists(k =>
                       ckptInUse(s, k) and costsLess(treeCkptCost(s, k), treeCkptCost(s, victim)))) },
      s1 => reclaimCkptId(s1, victim)
    )
  }

  // QsaUnifiedKvController::StoreCheckpointPayload (qwen4_kv_pool.h:1099-1121)
  pure def storeCkptPayload(s: State, nid: int, cid: int, payload: CkptPayload): State = {
    val added = not(ckptStored(s, cid))
    val before = if (added) 0 else s.ckptStore.get(cid).before
    val aged = s.ckptStore.keys().mapBy(k =>
      { ...s.ckptStore.get(k), age: if (TRACK_AGES) s.ckptStore.get(k).age + 1 else 0 })
    letSt({ ...s, ckptStore: aged.put(cid, { ...payload, before: before, age: 0 }),
            ckptLru: listRemove(s.ckptLru, cid).append(cid) }, s1 =>
      letSt(if (added or not(FIX_CKPT_RELINK)) linkCkpt(s1, cid, nid) else s1, s2 =>
        letSt(
          range(0, NUM_SLOTS + 1).foldl(s2, (cur, _) => {
            val victim = if (cur.ckptStore.keys().size() > CKPT_CAP) ckptToDrop(cur, cid) else 0
            if (victim > 0) dropCkpt(cur, cid, victim) else cur
          }),
          s3 => {
            val overCap = s3.ckptStore.keys().size() > CKPT_CAP and
                          s3.ckptStore.keys().exists(k => k != cid and not(ckptInUse(s3, k)))
            { ...s3, badCkptCap: s3.badCkptCap or overCap }
          }
        )
      )
    )
  }

  // The last child takes the place of the removed one, as in DetachColdLeafNode (kv_page_pool.h:1305-1313).
  pure def removeChild(children: List[int], nid: int): List[int] = {
    val last = children.nth(children.length() - 1)
    children.slice(0, children.length() - 1).foldl([], (acc, c) => acc.append(if (c == nid) last else c))
  }

  pure def detachColdLeafNode(s: State, nid: int): State = {
    val n = s.nodes.get(nid)
    val parentId = n.parent
    val evictedCid = n.ckptId
    letSt(forgetUse(s, nid), s1 =>
      letSt(reclaimCkptId({ ...s1, nodes: s1.nodes.set(nid, EMPTY_NODE) }, evictedCid), s2 =>
        if (parentId >= 0) {
          val p = s2.nodes.get(parentId)
          addToEvictListIfColdLeaf(
            { ...s2, nodes: s2.nodes.set(parentId, { ...p, children: removeChild(p.children, nid) }) },
            parentId
          )
        } else s2
      )
    )
  }

  pure def transitionColdToFree(s: State, pid: int): State = {
    val segId = segOfPage(pid)
    { ...s,
      pages: s.pages.set(pid, EMPTY_PAGE_FREE),
      segFree: s.segFree.set(segId, s.segFree.get(segId).append(pid)) }
  }

  // KvPagePool::RecoveryPrice. All leaves fit in the 32-candidate window in this model.
  // Charge only private pages, up to the previous live checkpoint. The host replay uses a 152-byte
  // checkpoint and a page larger than 128 such states. A 128:1 ratio gives the same order at this depth.
  pure def recoveryPrice(s: State, nid: int): { work: int, bytes: int } = {
    def live(n) = storedCkptAt(s, n) > 0
    if (not(live(nid))) { work: 0, bytes: 1 }
    else {
      val path = range(0, MAX_NODES).foldl({ at: s.nodes.get(nid).parent, work: 1, pages: 1 }, (p, _) =>
        if (p.at < 0 or live(p.at)) p
        else {
          val node = s.nodes.get(p.at)
          val own = p.pages == p.work and node.children.length() == 1 and s.pages.get(node.pageId).ref == 0
          { at: node.parent, work: p.work + 1, pages: if (own) p.pages + 1 else p.pages }
        }
      )
      { work: path.work, bytes: 128 * path.pages + 1 }
    }
  }

  pure def cheaperLeaf(s: State, a: int, b: int): bool = {
    val x = recoveryPrice(s, a)
    val y = recoveryPrice(s, b)
    x.work * y.bytes < y.work * x.bytes
  }

  pure def allocationVictim(s: State, leaves: List[int]): int = {
    val first = leaves.nth(0)
    if (leaves.length() == 1 or s.pages.get(s.nodes.get(first).pageId).exp != 0) first
    else leaves.foldl(first, (best, n) => if (cheaperLeaf(s, n, best)) n else best)
  }

  // KvPagePool::NextVictimIsUnproven (kv_page_pool.h:1086-1090). A shrink takes the oldest use of both lists, and a tie takes the
  // unproven leaf.
  pure def nextLeaf(s: State, oldestFirst: bool): int =
    if (not(oldestFirst)) allocationVictim(s, if (s.probationLru.length() > 0) s.probationLru else s.protectedLru)
    else if (s.probationLru.length() == 0) s.protectedLru.nth(0)
    else if (oldestFirst and s.protectedLru.length() > 0 and
             s.nodes.get(s.protectedLru.nth(0)).use < s.nodes.get(s.probationLru.nth(0)).use) s.protectedLru.nth(0)
    else s.probationLru.nth(0)

  pure def evictOneColdLeaf(s: State, allowSpill: bool, injectSpillThrow: bool, oldestFirst: bool): State =
    if (coldLeafCount(s) == 0) s
    else {
      val nid = nextLeaf(s, oldestFirst)
      val pid = s.nodes.get(nid).pageId
      val q = if (s.probationLru.length() > 0) s.probationLru else s.protectedLru
      val outOfOrder = if (oldestFirst or s.pages.get(s.nodes.get(q.nth(0)).pageId).exp != 0)
        coldNodes(s).exists(k => evictRank(s, k, oldestFirst) < evictRank(s, nid, oldestFirst))
      else coldNodes(s).exists(k => {
        val other = s.nodes.get(k)
        val chosen = s.nodes.get(nid)
        other.children.length() == 0 and (
          (not(other.proven) and chosen.proven) or
          (other.proven == chosen.proven and (cheaperLeaf(s, k, nid) or
            (not(cheaperLeaf(s, nid, k)) and other.use < chosen.use))))
      })
      val strandedFirst = s.pages.get(pid).exp == 1 and coldNodes(s).exists(k => s.pages.get(s.nodes.get(k).pageId).exp == 0)
      letSt({ ...s, badEvictOrder: s.badEvictOrder or outOfOrder, wit: noteWit(s.wit, "strandedLeavesFirst", strandedFirst) }, s1 =>
      letSt(detachColdLeafNode(removeFromEvictList(s1, nid), nid), s2 => {
        val p = s2.pages.get(pid)
        letSt({ ...s2, pages: s2.pages.set(pid, { ...p, node: -1, partialLen: 0 }) }, s3 =>
          if (not(allowSpill)) transitionColdToFree(s3, pid)
          else if (injectSpillThrow) {
            if (FIX_SPILL_THROW_ROLLBACK) transitionColdToFree(s3, pid)
            else {
              ...s3,
              pages: s3.pages.set(pid, { ...EMPTY_PAGE_FREE, st: "Spilling", kv: p.kv }),
              spillingPages: s3.spillingPages.union(Set(pid)),
              leakedSpilling: s3.leakedSpilling.union(Set(pid)),
            }
          } else {
            ...s3,
            pages: s3.pages.set(pid, { ...EMPTY_PAGE_FREE, st: "Spilling", kv: p.kv }),
            spillingPages: s3.spillingPages.union(Set(pid)),
          }
        )
      }))
    }

  pure def popLowestFreePage(s: State): { st: State, pid: int } = {
    val chosenSeg = range(0, s.allocSegs).foldl(-1, (found, segId) =>
      if (found >= 0) found
      else if (segId != s.retiringSeg and s.segFree.get(segId).length() > 0) segId
      else -1
    )
    if (chosenSeg < 0) { st: s, pid: -1 }
    else {
      val fl = s.segFree.get(chosenSeg)
      val pid = fl.nth(fl.length() - 1)
      { st: { ...s, segFree: s.segFree.set(chosenSeg, fl.slice(0, fl.length() - 1)) }, pid: pid }
    }
  }

  pure def allocateUrgentPages(s: State, count: int): { st: State, pids: List[int] } = {
    val sEvicted =
      if (allocatableFreePages(s) >= count) s
      else range(0, MAX_PAGES).foldl(s, (cur, _) =>
        if (allocatableFreePages(cur) < count and coldLeafCount(cur) > 0)
          evictOneColdLeaf(cur, false, false, false)
        else cur
      )
    if (allocatableFreePages(sEvicted) < count) { st: sEvicted, pids: [] }
    else {
      range(0, count).foldl({ st: sEvicted, pids: [] }, (acc, _) => {
        val popped = popLowestFreePage(acc.st)
        if (popped.pid < 0) acc
        else {
          val p = { st: "Active", ref: 1, node: -1, partialLen: 0, exp: 0, kv: EMPTY_KV }
          { st: { ...popped.st, pages: popped.st.pages.set(popped.pid, p) },
            pids: acc.pids.append(popped.pid) }
        }
      })
    }
  }

  pure def pinTreeNodeActive(s: State, nid: int, promote: bool): State =
    letSt(if (promote) promoteNode(removeFromEvictList(s, nid), nid) else removeFromEvictList(s, nid), s1 =>
      letSt(forgetUse(s1, nid), s2 => {
        val pid = s2.nodes.get(nid).pageId
        val p = s2.pages.get(pid)
        { ...s2, pages: s2.pages.set(pid, { ...p, st: "Active", exp: 0, ref: p.ref + 1 }),
                 wit: noteWit(s2.wit, "agedPageHit", p.exp == 2) }
      })
    )

  // KvPagePool::ReleaseActivePage (kv_page_pool.h:1365-1403). A page without a tree node has no use.
  pure def releaseActivePage(s: State, pid: int, keepInCache: bool, use: int): State = {
    val p = s.pages.get(pid)
    if (p.ref <= 0) s
    else if (p.ref > 1)
      { ...s, pages: s.pages.set(pid, { ...p, ref: p.ref - 1 }) }
    else if (p.node >= 0) {
      val nid = p.node
      if (keepInCache or s.nodes.get(nid).children.length() > 0) {
        addToEvictListIfColdLeaf({ ...s, pages: s.pages.set(pid, { ...p, st: "ColdCached", ref: 0 }),
                                         nodes: s.nodes.set(nid, { ...s.nodes.get(nid), use: use }) }, nid)
      } else {
        letSt(detachColdLeafNode(removeFromEvictList(s, nid), nid), s2 => {
          val segId = segOfPage(pid)
          { ...s2, pages: s2.pages.set(pid, EMPTY_PAGE_FREE), segFree: s2.segFree.set(segId, s2.segFree.get(segId).append(pid)) }
        })
      }
    } else {
      val segId = segOfPage(pid)
      { ...s, pages: s.pages.set(pid, EMPTY_PAGE_FREE), segFree: s.segFree.set(segId, s.segFree.get(segId).append(pid)) }
    }
  }

  pure def releasePagesReverse(s: State, pageIds: List[int], keepInCache: bool): State = {
    val n = pageIds.length()
    val use = nextUse(s)
    range(0, n).foldl(s, (cur, i) => releaseActivePage(cur, pageIds.nth(n - 1 - i), keepInCache, use))
  }

  pure def attachFullPageToTree(s: State, pid: int, tenant: int, parentId: int, depth: int, tag: int): State = {
    val nid = allocNodeSlot(s)
    val newNode: TreeNode = {
      alive: true, proven: false, pageId: pid, parent: parentId, tenant: tenant,
      depth: depth, tag: tag, children: [], use: 0, ckptId: 0, ckptPos: 0, tier: "None",
    }
    letSt({ ...s, nodes: s.nodes.set(nid, newNode) }, s1 =>
      letSt(
        if (parentId >= 0) {
          letSt(removeFromEvictList(s1, parentId), sRm => {
            val par = sRm.nodes.get(parentId)
            { ...sRm, nodes: sRm.nodes.set(parentId, { ...par, children: par.children.append(nid) }) }
          })
        } else s1,
        s2 => {
          val p = s2.pages.get(pid)
          val badUnwritten = p.kv.written != PAGE_TOKENS or p.kv.blockIdx != depth or
                             blockTokenTag(p.kv.branch, depth) != tag or not(p.kv.routeOk)
          { ...s2,
            pages: s2.pages.set(pid, { ...p, node: nid, partialLen: 0 }),
            badKv: s2.badKv or badUnwritten }
        }
      )
    )
  }

  pure def canonicalizeBlockAt(s: State, slot: int, blockIdx: int): State = {
    val sl = s.slots.get(slot)
    if (blockIdx >= sl.pageIds.length()) s
    else {
      val localPid = sl.pageIds.nth(blockIdx)
      val parentId = if (blockIdx == 0) -1 else s.pages.get(sl.pageIds.nth(blockIdx - 1)).node
      val tag = blockTokenTag(sl.branch, blockIdx)
      val existingNid = findNodeByKey(s, sl.tenant, parentId, tag)
      if (existingNid >= 0) {
        letSt(pinTreeNodeActive(s, existingNid, true), s1 => {
          val existingPid = s1.nodes.get(existingNid).pageId
          val curSl = s1.slots.get(slot)
          val nextSl = { ...curSl, pageIds: curSl.pageIds.replaceAt(blockIdx, existingPid),
                         canonBlocks: blockIdx + 1, mappingGen: STALE_GEN }
          releaseActivePage(
            { ...s1, slots: s1.slots.set(slot, nextSl),
              wit: noteWit(s1.wit, "dedup", true) },
            localPid, false, 0
          )
        })
      } else {
        letSt(attachFullPageToTree(s, localPid, sl.tenant, parentId, blockIdx, tag), s1 => {
          val curSl = s1.slots.get(slot)
          { ...s1, slots: s1.slots.set(slot, { ...curSl, canonBlocks: blockIdx + 1 }) }
        })
      }
    }
  }

  pure def canonicalizeCompletedBlocks(s: State, slot: int, maxBlocks: int): State = {
    val sl = s.slots.get(slot)
    val fullBlocks = minInt(sl.tokenCount / PAGE_TOKENS, maxBlocks)
    if (sl.canonBlocks >= fullBlocks) s
    else range(sl.canonBlocks, fullBlocks).foldl({ ...s, badStop: s.badStop or sl.stopSeen }, (cur, b) =>
      canonicalizeBlockAt(cur, slot, b)
    )
  }

  pure def bindSlotIfChanged(s: State, slot: int): State = {
    val sl = s.slots.get(slot)
    if (not(sl.active) or sl.boundGen == sl.mappingGen) s
    else {
      val nextSl = { ...sl, boundPages: sl.pageIds, overflowAttached: true, mappingGen: BOUND_GEN, boundGen: BOUND_GEN }
      { ...s, slots: s.slots.set(slot, nextSl) }
    }
  }

  pure def unbindSlot(s: State, slot: int): State =
    { ...s, slots: s.slots.set(slot, EMPTY_SLOT) }

  // ---- Dynamic segment expand & shrink ----

  pure def canExpandSegment(s: State): bool = s.retiringSeg < 0 and s.allocSegs < MAX_SEGS

  pure def expandOneSegment(s: State): State =
    if (not(canExpandSegment(s))) s
    else {
      val segId = s.allocSegs
      val base = segId * PAGES_PER_SEG
      val nextPages = PAGE_IDS.mapBy(pid =>
        if (pid >= base and pid < base + PAGES_PER_SEG) EMPTY_PAGE_FREE else s.pages.get(pid)
      )
      { ...s,
        allocSegs: s.allocSegs + 1,
        slabSegs: s.slabSegs.union(Set(segId)),
        segFree: s.segFree.put(segId, initSegFreeList(segId)),
        pages: nextPages,
        pressureCeiling: false,
        wit: noteWit(s.wit, "expand", true) }
    }

  pure def canFinalizeRetiring(s: State): bool =
    if (s.retiringSeg < 0 or s.retiringSeg != s.allocSegs - 1) false
    else {
      val tid = s.retiringSeg
      segCountByState(s, tid, "Active") == 0 and
      segCountByState(s, tid, "ColdCached") == 0 and
      segCountByState(s, tid, "Spilling") == 0 and
      segCountByState(s, tid, "Free") == PAGES_PER_SEG
    }

  pure def tryFinalizeRetiringSegment(s: State): State =
    if (not(canFinalizeRetiring(s))) s
    else {
      val tid = s.retiringSeg
      val base = tid * PAGES_PER_SEG
      val nextPages = PAGE_IDS.mapBy(pid =>
        if (pid >= base and pid < base + PAGES_PER_SEG) EMPTY_PAGE_UNALLOC else s.pages.get(pid)
      )
      val nextSegFree = s.segFree.keys().exclude(Set(tid)).mapBy(k => s.segFree.get(k))
      val stillBound = SLOTS.exists(sl =>
        s.slots.get(sl).active and
        base.to(base + PAGES_PER_SEG - 1).exists(pid => listContains(s.slots.get(sl).boundPages, pid))
      )
      { ...s,
        allocSegs: s.allocSegs - 1,
        retiringSeg: -1,
        slabSegs: s.slabSegs.exclude(Set(tid)),
        segFree: nextSegFree,
        pages: nextPages,
        pressureCeiling: false,
        badFreeSync: s.badFreeSync or stillBound }
    }

  // TryFinalizeRetiringSegment when FreeKvSegment throws (qwen4_kv_pool.h:1246-1266). The pool drops the segment after
  // the slab, so both sides still have it. The old order left it in the slab only.
  pure def failedFinalize(s: State): State =
    if (FIX_FREE_BEFORE_FINALIZE) { ...s, freeFailsDone: s.freeFailsDone + 1 }
    else { ...tryFinalizeRetiringSegment(s), slabSegs: s.slabSegs, freeFailsDone: s.freeFailsDone + 1 }

  pure def finalizeOrFail(s: State, injectFreeFail: bool): State =
    if (injectFreeFail and canFinalizeRetiring(s)) failedFinalize(s) else tryFinalizeRetiringSegment(s)

  pure def ensurePagesOrExpand(s: State, needPages: int, expandFail: bool): State =
    letSt(tryFinalizeRetiringSegment(s), s0 =>
      if (expandFail or not(canExpandSegment(s0)) or allocatableFreePages(s0) >= needPages) s0
      else range(0, MAX_SEGS).foldl(s0, (cur, _) =>
        if (canExpandSegment(cur) and allocatableFreePages(cur) < needPages) expandOneSegment(cur)
        else cur
      )
    )

  pure def detachSingleColdNode(
    s: State, nid: int, retiringSegId: int, allowSpillRetiring: bool, injectSpillThrow: bool
  ): State = {
    val n = s.nodes.get(nid)
    if (not(n.alive) or n.children.length() > 0) s
    else {
      val pid = n.pageId
      if (s.pages.get(pid).st != "ColdCached") s
      else {
        letSt(detachColdLeafNode(removeFromEvictList(s, nid), nid), s2 => {
          val p2 = s2.pages.get(pid)
          letSt({ ...s2, pages: s2.pages.set(pid, { ...p2, node: -1, partialLen: 0 }) }, s3 =>
            if (segOfPage(pid) == retiringSegId and allowSpillRetiring) {
              if (injectSpillThrow) {
                if (FIX_SPILL_THROW_ROLLBACK) transitionColdToFree(s3, pid)
                else {
                  ...s3,
                  pages: s3.pages.set(pid, { ...EMPTY_PAGE_FREE, st: "Spilling", kv: p2.kv }),
                  spillingPages: s3.spillingPages.union(Set(pid)),
                  leakedSpilling: s3.leakedSpilling.union(Set(pid)),
                }
              } else {
                ...s3,
                pages: s3.pages.set(pid, { ...EMPTY_PAGE_FREE, st: "Spilling", kv: p2.kv }),
                spillingPages: s3.spillingPages.union(Set(pid)),
                wit: noteWit(s3.wit, "shrinkSpillRetire", true),
              }
            } else transitionColdToFree(s3, pid)
          )
        })
      }
    }
  }

  // KvPagePool::EvictColdSubtree (kv_page_pool_segments.h:235-281): the last child first, and each page after its children.
  pure def lastLeafAfter(s: State, root: int): int =
    range(0, MAX_DEPTH).foldl(root, (at, _) => {
      val children = s.nodes.get(at).children
      if (children.length() == 0) at else children.nth(children.length() - 1)
    })

  pure def evictColdSubtree(
    s: State, rootNid: int, retiringSegId: int, allowSpillRetiring: bool, injectSpillThrow: bool
  ): State =
    range(0, MAX_NODES).foldl(s, (cur, _) =>
      if (not(cur.nodes.get(rootNid).alive)) cur
      else detachSingleColdNode(cur, lastLeafAfter(cur, rootNid), retiringSegId, allowSpillRetiring, injectSpillThrow)
    )

  pure def relocateActivePage(s: State, srcPid: int, skipGpuCopyAndRebind: bool): State = {
    val sEv =
      if (allocatableFreePages(s) > 0) s
      else range(0, MAX_PAGES).foldl(s, (cur, _) =>
        if (allocatableFreePages(cur) == 0 and coldLeafCount(cur) > 0) evictOneColdLeaf(cur, false, false, false)
        else cur
      )
    val popped = popLowestFreePage(sEv)
    if (popped.pid < 0) popped.st
    else {
      val dstPid = popped.pid
      letSt(popped.st, s1 => {
        val srcDesc = s1.pages.get(srcPid)
        val dstDesc = if (skipGpuCopyAndRebind) { ...srcDesc, kv: EMPTY_KV } else srcDesc
        letSt({ ...s1, pages: s1.pages.set(dstPid, dstDesc) }, s2 =>
          letSt(
            if (srcDesc.node >= 0) {
              val n = s2.nodes.get(srcDesc.node)
              { ...s2, nodes: s2.nodes.set(srcDesc.node, { ...n, pageId: dstPid }) }
            } else s2,
            s3 => {
              val s4 = range(0, NUM_SLOTS).foldl(s3, (cur, slIdx) => {
                val sl = cur.slots.get(slIdx)
                if (not(sl.active) or not(listContains(sl.pageIds, srcPid))) cur
                else {
                  val nextPids = sl.pageIds.foldl([], (acc, pid) => acc.append(if (pid == srcPid) dstPid else pid))
                  val nextSl = { ...sl, pageIds: nextPids, mappingGen: STALE_GEN }
                  val updated = { ...cur, slots: cur.slots.set(slIdx, nextSl) }
                  if (skipGpuCopyAndRebind) updated else bindSlotIfChanged(updated, slIdx)
                }
              })
              val srcSeg = segOfPage(srcPid)
              { ...s4,
                pages: s4.pages.set(srcPid, EMPTY_PAGE_FREE),
                segFree: s4.segFree.set(srcSeg, s4.segFree.get(srcSeg).append(srcPid)),
                wit: noteWit(s4.wit, "shrinkReloc", true) }
            }
          )
        )
      })
    }
  }

  // KvPagePool::RelocateColdPage (kv_page_pool_segments.h:338-351). The controller copies the rows (qwen4_kv_pool.h:1330-1332).
  pure def relocateColdPage(s: State, srcPid: int): State = {
    val popped = popLowestFreePage(s)
    val desc = popped.st.pages.get(srcPid)
    val node = popped.st.nodes.get(desc.node)
    val srcSeg = segOfPage(srcPid)
    { ...popped.st,
      pages: popped.st.pages.set(popped.pid, desc).set(srcPid, EMPTY_PAGE_FREE),
      nodes: popped.st.nodes.set(desc.node, { ...node, pageId: popped.pid }),
      segFree: popped.st.segFree.set(srcSeg, popped.st.segFree.get(srcSeg).append(srcPid)),
      wit: noteWit(popped.st.wit, "coldMove", true) }
  }

  // The loop of BeginShrinkTailSegment that makes room for the pages of the tail (kv_page_pool_segments.h:121-129): expired
  // pages leave first, then the least recently used ones. An idle shrink stops after the expired ones.
  pure def shrinkLacksRoom(s: State, tailId: int): bool =
    allocatableFreePages(s) < segCountByState(s, tailId, "Active") + segCountByState(s, tailId, "ColdCached")
  pure def makeShrinkRoom(s: State, tailId: int, idle: bool): State =
    letSt(range(0, tailId * PAGES_PER_SEG).foldl(s, (cur, pid) => {
      val p = cur.pages.get(pid)
      if (shrinkLacksRoom(cur, tailId) and p.st == "ColdCached" and p.exp > 0)
        letSt(evictColdSubtree(cur, p.node, tailId, false, false), s1 =>
          { ...s1, wit: noteWit(s1.wit, "idleDropsExpired", idle) })
      else cur
    }), s1 =>
      if (idle) s1
      else range(0, MAX_PAGES).foldl(s1, (cur, _) =>
        if (shrinkLacksRoom(cur, tailId) and coldLeafCount(cur) > 0)
          letSt(evictOneColdLeaf(cur, false, false, true), s2 =>
            { ...s2, wit: noteWit(s2.wit, "shrinkTakesProven", nextLeaf(cur, true) != nextLeaf(cur, false)) })
        else cur
      )
    )

  pure def countExpired(s: State, begin: int, end: int): int =
    begin.to(end - 1).fold(0, (acc, pid) => if (s.pages.get(pid).exp > 0) acc + 1 else acc)

  // KvPagePool::WithinIdleShrinkCap (kv_page_pool.h:108-111)
  pure def withinIdleShrinkCap(s: State): bool = {
    val occupied = countByState(s, "Active") + countByState(s, "ColdCached") - countExpired(s, 0, totalPagesOf(s))
    s.allocSegs > MIN_SEGS and occupied <= (s.allocSegs - 1) * PAGES_PER_SEG / 2
  }

  // KvPagePool::CanIdleShrinkTailSegment (kv_page_pool_segments.h:8-15): each page that stays usable has room.
  pure def canIdleShrink(s: State): bool = {
    val tailId = s.allocSegs - 1
    val expiredTail = countExpired(s, tailId * PAGES_PER_SEG, totalPagesOf(s))
    val room = countByState(s, "Free") - segCountByState(s, tailId, "Free") + countExpired(s, 0, tailId * PAGES_PER_SEG)
    withinIdleShrinkCap(s) and s.retiringSeg < 0 and
    room >= segCountByState(s, tailId, "Active") + segCountByState(s, tailId, "ColdCached") - expiredTail
  }

  // The blocks with a stored checkpoint at or after them. A request resumes at a stored checkpoint, so it can use only these.
  pure def nodesBeforeCkpt(s: State): Set[int] =
    NODE_IDS.filter(k => storedCkptAt(s, k) > 0).map(k =>
      range(0, MAX_DEPTH).foldl({ at: k, path: Set() }, (acc, _) =>
        if (acc.at < 0) acc else { at: s.nodes.get(acc.at).parent, path: acc.path.union(Set(acc.at)) }
      ).path
    ).flatten()

  // A page past its age limit can be stranded too. It then also gets the first place in the eviction order.
  pure def strandedNodes(s: State): Set[int] =
    coldNodes(s).filter(k => s.pages.get(s.nodes.get(k).pageId).exp != 1).exclude(nodesBeforeCkpt(s))

  // KvPagePool::ExpireStrandedPages (kv_page_pool_segments.h:23-62)
  pure def markStranded(s: State): State = {
    val stranded = strandedNodes(s)
    range(0, MAX_PAGES).foldl(s, (cur, pid) => {
      val nid = cur.pages.get(pid).node
      if (not(stranded.contains(nid))) cur
      else letSt(forgetUse(removeFromEvictList(cur, nid), nid), s1 =>
        addToEvictListIfColdLeaf({ ...s1,
          pages: s1.pages.set(pid, { ...s1.pages.get(pid), exp: 1 }),
          nodes: s1.nodes.set(nid, { ...s1.nodes.get(nid), proven: false }) }, nid))
    })
  }

  pure def canShrinkTailSegment(s: State): bool =
    if (s.retiringSeg >= 0 or s.allocSegs <= MIN_SEGS) false
    else {
      val tailId = s.allocSegs - 1
      val remainingCap = tailId * PAGES_PER_SEG
      val spillingOutside = countByState(s, "Spilling") - segCountByState(s, tailId, "Spilling")
      countByState(s, "Active") + spillingOutside <= remainingCap
    }

  // ---- Engine side-buffer settlement & checkpoint save/restore ----

  pure def settlePleSide(s: State): State =
    if (s.side.stream < 0) s
    else {
      val side = s.side
      val sl = s.slots.get(side.stream)
      val kept = maxInt(0, minInt(sl.histLen - side.pos0, side.rows))
      val pleCount = pleSideKeep(side.rows, kept)
      val gdnCount = if (side.gdnSliValid) gdnSideKeep(side.rows, kept) else 0
      val nextPle = commitSideToRing(sl.pleRing, side.ple, side.pos0 + MAX_ROWS, pleCount)
      val nextGhist = commitSideToRing(sl.ghist, side.gdn, side.pos0 + GDN_SAFE_TAIL, gdnCount)
      val nextSl = { ...sl, pleRing: nextPle, ghist: nextGhist }
      { ...s,
        slots: s.slots.set(side.stream, nextSl),
        side: EMPTY_SIDE,
        wit: noteWit(s.wit, "wideSpanSettle", pleCount > 0 or gdnCount > 0) }
    }

  pure def saveRecurrentCheckpointAt(s: State, slot: int, tokenPos: int): State = {
    val sl0 = s.slots.get(slot)
    if (not(sl0.active) or sl0.cacheCtrl != "auto") s
    else if (tokenPos < PAGE_TOKENS or tokenPos % PAGE_TOKENS != 0) s
    else {
      letSt(settlePleSide(s), s1 => {
        val sl = s1.slots.get(slot)
        val maxPend = if (ALLOW_WIDE_SPAN) SPEC_SPAN_MAX else MAX_ROWS
        val foldRows = pendingGdnFoldRowsForCheckpoint(
          sl.retLen, sl.retCommitted, sl.retWindowStart, sl.retPending,
          sl.histLen, tokenPos, maxPend
        )
        if (foldRows < 0) {
          val pleRefused =
            tokenPos >= sl.retCommitted and tokenPos <= sl.retLen and sl.histLen == sl.retLen and
            (tokenPos - sl.retCommitted) <= sl.retPending
          { ...s1, wit: noteWit(s1.wit, "foldRefusePle", pleRefused) }
        } else {
          // F4 (engine.hip:392-404,865-871): before #417 EnsureGdnFp32 looked at an unknown tag only on a BF16 engine.
          val unpackRuns =
            if (FIX_GDN_BF16_RESTORE_ORDER) sl.gdnBf16Flag or sl.gdnBf16Unknown
            else sl.gdnBf16Flag or (sl.engineUsesBf16 and sl.gdnBf16Unknown)
          val savedStillPackedBf16 = sl.gdnBf16Actual and not(unpackRuns)
          val gdnFp32Ok = not(savedStillPackedBf16)
          val foldInputsOk =
            sl.gstateValid and sl.gstateLen == sl.retCommitted and
            0.to(foldRows - 1).forall(r =>
              sl.gpend.get(r) == packEntry(sl.retCommitted + r, posTokenTag(sl.branch, sl.retCommitted + r))
            )
          val foldedGstateLen = sl.gstateLen + foldRows
          val blockIdx = tokenPos / PAGE_TOKENS - 1
          val fullPages = sl.tokenCount / PAGE_TOKENS
          if (blockIdx >= fullPages or blockIdx >= sl.pageIds.length()) s1
          else {
            val pid = sl.pageIds.nth(blockIdx)
            val nid = s1.pages.get(pid).node
            if (nid < 0) s1
            else {
              val node = s1.nodes.get(nid)
              val cid = if (node.ckptId > 0) node.ckptId else s1.nextCkptId + 1
              val nextCid = if (node.ckptId > 0) s1.nextCkptId else cid
              val payload: CkptPayload = {
                tokenPos: tokenPos, tenant: sl.tenant, branch: sl.branch,
                gstateLen: foldedGstateLen, gstateValid: foldInputsOk,
                gdnFp32Valid: gdnFp32Ok, routeValid: not(sl.routeContaminated),
                pleRing: sl.pleRing, ghist: sl.ghist, before: 0, age: 0,
              }
              val ringsBad = not(pleWindowValidAt(payload.pleRing, tokenPos, sl.branch)) or
                             not(ghistWindowValidAt(payload.ghist, tokenPos, sl.branch))
              val stateBad = not(foldInputsOk) or foldedGstateLen != tokenPos or
                             not(gdnFp32Ok) or sl.routeContaminated
              val nextSl = {
                ...sl,
                gdnLazy: false,
                gdnBf16Actual: if (sl.gdnBf16Flag and sl.engineUsesBf16) true else savedStillPackedBf16,
                gdnBf16Flag: sl.gdnBf16Flag and sl.engineUsesBf16,
                gdnBf16Unknown: if (unpackRuns) false else sl.gdnBf16Unknown,
              }
              storeCkptPayload(
                {
                  ...s1,
                  nextCkptId: nextCid,
                  nodes: s1.nodes.set(nid, { ...node, ckptId: cid, ckptPos: tokenPos }),
                  slots: s1.slots.set(slot, nextSl),
                  badRingRead: s1.badRingRead or ringsBad,
                  badFoldRead: s1.badFoldRead or not(foldInputsOk),
                  badCheckpoint: s1.badCheckpoint or stateBad,
                  wit: noteWit(s1.wit, "foldSave", foldRows > 0),
                },
                nid, cid, payload
              )
            }
          }
        }
      })
    }
  }

  pure def maybeSaveDecodeCkpt(s: State, slot: int, prevTokens: int, committedTokens: int, liveTokens: int): State =
    if (committedTokens < PAGE_TOKENS) s
    else {
      val boundary = (committedTokens / PAGE_TOKENS) * PAGE_TOKENS
      if (boundary <= prevTokens) s
      else {
        val sl = s.slots.get(slot)
        val canExact = liveTokens == boundary and not(sl.specEnabled and sl.replay > 0)
        if (canExact) saveRecurrentCheckpointAt(s, slot, boundary)
        else if (not(sl.exactMode)) saveRecurrentCheckpointAt(s, slot, boundary)
        else s
      }
    }

  pure def pauseSlotLifoInternal(s: State, victimSlot: int): State = {
    val v = s.slots.get(victimSlot)
    letSt(
      if (v.cacheCtrl == "auto")
        canonicalizeCompletedBlocks(s, victimSlot, v.writtenTokens / PAGE_TOKENS)
      else s,
      sCanon => {
        val v2 = sCanon.slots.get(victimSlot)
        letSt(releasePagesReverse(sCanon, v2.pageIds, v2.cacheCtrl != "bypass"), sRel => {
          val w1 = noteWit(sRel.wit, "lifoPause", true)
          val w2 = noteWit(w1, "midPrefillPause", v2.phase == "prefill")
          unbindSlot({ ...sRel, wit: w2 }, victimSlot)
        })
      }
    )
  }

  pure def newestActiveSlot(s: State): int =
    range(0, NUM_SLOTS).foldl(-1, (best, i) =>
      if (not(s.slots.get(i).active)) best
      else if (best < 0 or s.slots.get(i).admitOrder >= s.slots.get(best).admitOrder) i
      else best
    )

  pure def pagesNeededToAppend(s: State, slot: int, newTokCount: int): int = {
    val sl = s.slots.get(slot)
    if (not(sl.active) or newTokCount <= 0) 0
    else if (sl.partialTokens > 0) {
      val tailPid = sl.pageIds.nth(sl.pageIds.length() - 1)
      val tailDesc = s.pages.get(tailPid)
      val needsCow = tailDesc.ref > 1 or tailDesc.node >= 0
      val spaceInTail = PAGE_TOKENS - sl.partialTokens
      val afterTail = if (newTokCount > spaceInTail) newTokCount - spaceInTail else 0
      (if (needsCow) 1 else 0) + pagesForTokens(afterTail)
    } else pagesForTokens(newTokCount)
  }

  pure def releaseSlotHelper(s: State, slot: int, writtenTokens: int, keepInCache: bool): State = {
    val sl0 = s.slots.get(slot)
    if (not(sl0.active)) s
    else {
      val effWritten = maxInt(sl0.writtenTokens, minInt(writtenTokens, sl0.tokenCount))
      letSt({ ...s, slots: s.slots.set(slot, { ...sl0, writtenTokens: effWritten }) }, sUpd =>
        letSt(
          if (keepInCache and sl0.cacheCtrl == "auto")
            canonicalizeCompletedBlocks(sUpd, slot, effWritten / PAGE_TOKENS)
          else sUpd,
          sCanon => {
            val sl2 = sCanon.slots.get(slot)
            letSt(releasePagesReverse(sCanon, sl2.pageIds, keepInCache and sl2.cacheCtrl != "bypass"), sRel =>
              unbindSlot({ ...sRel, pressureCeiling: false }, slot)
            )
          }
        )
      )
    }
  }

  // ---- Init ----
  action init = {
    val initPages = PAGE_IDS.mapBy(pid =>
      if (pid < MIN_SEGS * PAGES_PER_SEG) EMPTY_PAGE_FREE else EMPTY_PAGE_UNALLOC
    )
    val initFree = 0.to(MIN_SEGS - 1).mapBy(segId => initSegFreeList(segId))
    st' = {
      allocSegs: MIN_SEGS, retiringSeg: -1, slabSegs: 0.to(MIN_SEGS - 1), segFree: initFree,
      pages: initPages, nodes: NODE_IDS.mapBy(_ => EMPTY_NODE),
      probationLru: [], protectedLru: [], spillingPages: Set(), leakedSpilling: Set(),
      ckptStore: Map(), ckptLru: [], nextCkptId: 0, nextReqId: 0, admitSeq: 0,
      slots: SLOTS.mapBy(_ => EMPTY_SLOT), side: EMPTY_SIDE, pressureCeiling: false,
      decodeSteps: 0, spillsDone: 0, shrinksDone: 0, forksDone: 0, openFailsDone: 0, resetsDone: 0,
      freeFailsDone: 0,
      badRingRead: false, badFoldRead: false, badCheckpoint: false, badKv: false,
      badLifo: false, badPreempt: false, badPrefillCut: false, badFreeSync: false,
      badCkptCap: false, badCkptDrop: false, badStop: false, badForkUndo: false,
      badEvictOrder: false, badIdleShrink: false, badStrandedScan: false, badShrinkDeficit: false, wit: Set(),
    }
  }

  // ---- Actions (strict singleton nondet bindings for fast first-order TLC evaluation) ----

  // 1. OpenRequest (qwen4_kv_pool.h:300-412, kv_page_pool.h:324-418, batch_session_open.h:234-251)
  action openReq(
    slot: int, branch: int, promptLen: int, baseTenant: int,
    cacheCtrl: str, exactMode: bool, specEnabled: bool,
    injectBindFail: bool, alphaOnlyRoute: bool, expandFail: bool
  ): bool = all {
    st.nextReqId < MAX_OPENS,
    not(st.slots.get(slot).active),
    pagesForTokens(promptLen) <= MAX_PAGES,
    not(injectBindFail) or (ALLOW_OPEN_FAIL and st.openFailsDone < 1),
    {
      val reqId = st.nextReqId + 1
      val poolTenant = if (cacheCtrl == "bypass") 10 + reqId else baseTenant
      val maxSafeMatch = promptLen - 1
      val matchRes =
        if (cacheCtrl == "auto") findPrefixCheckpointMatch(st, poolTenant, branch, promptLen, maxSafeMatch)
        else { matchedTokens: 0, ckptId: 0 }
      val matched = matchRes.matchedTokens
      val ckptId = matchRes.ckptId
      val plan0 = planPrefix(st, poolTenant, branch, promptLen, matched)
      nondet sExp = Set(
        if (not(canAdmitPlan(st, plan0)) or (canExpandSegment(st) and allocatableFreePages(st) < plan0.newPagesNeeded + 1))
          ensurePagesOrExpand(st, plan0.newPagesNeeded + 1, expandFail)
        else st
      ).oneOf()
      val plan = planPrefix(sExp, poolTenant, branch, promptLen, matched)
      if (not(canAdmitPlan(sExp, plan))) {
        st' = sExp
      } else {
        nondet sPinned = Set(plan.matchedNodes.foldl(sExp, (cur, nid) => pinTreeNodeActive(cur, nid, true))).oneOf()
        nondet allocRes = Set(allocateUrgentPages(sPinned, plan.newPagesNeeded)).oneOf()
        val sAlloc = allocRes.st
        val allPages = plan.matchedPages.concat(allocRes.pids)
        val nextAdmit = sAlloc.admitSeq + 1
        val rem = promptLen % PAGE_TOKENS
        nondet sTailSet = Set(
          if (rem > 0 and allPages.length() > 0) {
            val tPid = allPages.nth(allPages.length() - 1)
            val tp = sAlloc.pages.get(tPid)
            { ...sAlloc, pages: sAlloc.pages.set(tPid, { ...tp, partialLen: rem }) }
          } else sAlloc
        ).oneOf()

        if (injectBindFail) {
          nondet sRolled = Set(releasePagesReverse(sTailSet, allPages, true)).oneOf()
          st' = unbindSlot({
            ...sRolled,
            nextReqId: reqId, admitSeq: nextAdmit,
            openFailsDone: sRolled.openFailsDone + 1,
            wit: noteWit(sRolled.wit, "openFailRollback", true),
          }, slot)
        } else {
          val hasHit = matched > 0 and ckptId > 0
          val hitCkpt = if (hasHit) sTailSet.ckptStore.get(ckptId) else {
            tokenPos: 0, tenant: 0, branch: -1, gstateLen: 0, gstateValid: true,
            gdnFp32Valid: true, routeValid: true, pleRing: EMPTY_RING, ghist: EMPTY_RING, before: 0, age: 0,
          }
          val restoreRingBad =
            hasHit and (not(pleWindowValidAt(hitCkpt.pleRing, matched, branch)) or
                        not(ghistWindowValidAt(hitCkpt.ghist, matched, branch)))
          val restoreStateBad =
            hasHit and (not(hitCkpt.gstateValid) or not(hitCkpt.gdnFp32Valid) or not(hitCkpt.routeValid) or
                        hitCkpt.gstateLen != matched or hitCkpt.tokenPos != matched or
                        not(branchesAgreePrefix(hitCkpt.branch, branch, matched)) or
                        hitCkpt.tenant != poolTenant)
          // BatchSession::Open calls Engine::Reset() (engine.hip:605-614) before RestorePagedPrefixState.
          val nextSide =
            if (FIX_RESET_SIDE_SCOPE) {
              if (sTailSet.side.stream == slot) EMPTY_SIDE else sTailSet.side
            } else if (sTailSet.side.stream >= 0) {
              { ...sTailSet.side, gdnSliValid: false }
            } else sTailSet.side
          nondet sTouched = Set(if (hasHit) touchCkptLru(sTailSet, ckptId) else sTailSet).oneOf()
          val newSlot: SlotEntry = {
            active: true, reqId: reqId, admitOrder: nextAdmit, tenant: poolTenant, baseTenant: baseTenant,
            reqCtrl: cacheCtrl, cacheCtrl: cacheCtrl, stopSeen: false,
            branch: branch, promptLen: promptLen, tokenCount: promptLen,
            writtenTokens: matched, matchedTokens: matched, generatedTokens: 0, phase: "prefill", pageIds: allPages,
            canonBlocks: plan.matchedNodes.length(), partialTokens: rem, mappingGen: STALE_GEN,
            boundGen: 0, boundPages: [], overflowAttached: false, overflowRows: 0, overflowBranch: -1,
            matchedCkptId: ckptId, exactMode: exactMode, specEnabled: specEnabled,
            histLen: matched, retLen: matched, retCommitted: matched, retWindowStart: matched,
            retPending: 0, replay: 0,
            gstateLen: if (hasHit) hitCkpt.gstateLen else 0,
            gstateBranch: if (hasHit) hitCkpt.branch else branch,
            gstateValid: if (hasHit) hitCkpt.gstateValid else true,
            gpend: EMPTY_PEND,
            pleRing: if (hasHit) hitCkpt.pleRing else EMPTY_RING,
            ghist: if (hasHit) hitCkpt.ghist else EMPTY_RING,
            gdnLazy: false, gdnBf16Actual: false, gdnBf16Flag: false, gdnBf16Unknown: false,
            engineUsesBf16: false, alphaOnlyRoute: alphaOnlyRoute, routeContaminated: false,
          }
          val w1 = noteWit(sTouched.wit, "ckptHit", hasHit)
          val w2 = noteWit(noteWit(w1, "ckptHitAfterFold", hasHit and sTouched.wit.contains("foldSave")),
                           "hitAfterColdMove", hasHit and sTouched.wit.contains("coldMove"))
          st' = bindSlotIfChanged({
            ...sTouched,
            nextReqId: reqId, admitSeq: nextAdmit,
            side: nextSide,
            slots: sTouched.slots.set(slot, newSlot),
            badRingRead: sTouched.badRingRead or restoreRingBad,
            badCheckpoint: sTouched.badCheckpoint or restoreStateBad,
            wit: w2,
          }, slot)
        }
      }
    }
  }

  // 2. PrefillChunk (prefill_batch_plan.h:41-92, batch_session_prefill.h:247-251, CanonicalizeCompleted qwen4_kv_pool.h:557-560)
  action prefillChunk(slot: int): bool = all {
    st.slots.get(slot).active,
    st.slots.get(slot).phase == "prefill",
    {
      nondet s0 = Set(settlePleSide(st)).oneOf()
      val sl = s0.slots.get(slot)
      val cursor = sl.writtenTokens
      val left = sl.promptLen - cursor
      val cutRows = pagedPrefillCut(cursor, left, sl.promptLen, sl.reqCtrl, sl.exactMode)
      val newCursor = cursor + cutRows
      val isFinal = newCursor == sl.promptLen
      val cutHappened = cutRows < left
      val cutBad =
        cutHappened and (sl.exactMode or sl.reqCtrl != "auto" or
                         newCursor % PAGE_TOKENS != 0 or (sl.promptLen - newCursor) <= MAX_ROWS)
      val stepBack =
        not(sl.exactMode) and sl.reqCtrl == "auto" and sl.promptLen % PAGE_TOKENS != 0 and
        sl.promptLen - (sl.promptLen / PAGE_TOKENS) * PAGE_TOKENS <= MAX_ROWS
      val prefillReadsBad =
        cursor > 0 and (not(pleForwardReadsValid(sl.pleRing, cursor, minInt(cutRows, PLE_PRIOR), sl.branch)) or
                        not(ghistForwardReadsValid(sl.ghist, cursor, minInt(cutRows, GDN_PRIOR), sl.branch)))
      val startBlk = cursor / PAGE_TOKENS
      val endBlk = pagesForTokens(newCursor)
      val nextPages = range(startBlk, endBlk).foldl(s0.pages, (pm, b) => {
        val pid = sl.pageIds.nth(b)
        val p = pm.get(pid)
        val blkEnd = minInt(newCursor - b * PAGE_TOKENS, PAGE_TOKENS)
        pm.set(pid, { ...p, kv: { written: blkEnd, branch: sl.branch, blockIdx: b, routeOk: true } })
      })
      val nextPle = writeRingRange(sl.pleRing, cursor, cutRows, sl.branch)
      val nextGhist = writeRingRange(sl.ghist, cursor, cutRows, sl.branch)
      val nextSl: SlotEntry = {
        ...sl,
        writtenTokens: newCursor,
        phase: if (isFinal) "decode" else "prefill",
        histLen: newCursor, retLen: newCursor, retCommitted: newCursor,
        retWindowStart: cursor, retPending: 0, replay: 0,
        gstateLen: newCursor, gstateBranch: sl.branch,
        gstateValid: sl.gstateValid and sl.gstateLen == cursor,
        pleRing: nextPle, ghist: nextGhist, gdnLazy: cutRows > MAX_ROWS,
      }
      val w1 = noteWit(s0.wit, "tailCut", cutHappened)
      val w2 = noteWit(w1, "tailCutStepBack", stepBack)
      nondet s1 = Set({
        ...s0, pages: nextPages, slots: s0.slots.set(slot, nextSl),
        badRingRead: s0.badRingRead or prefillReadsBad,
        badPrefillCut: s0.badPrefillCut or cutBad,
        wit: w2,
      }).oneOf()
      nondet sCanon = Set(
        if (sl.cacheCtrl == "auto" and newCursor / PAGE_TOKENS > 0)
          bindSlotIfChanged(canonicalizeCompletedBlocks(s1, slot, newCursor / PAGE_TOKENS), slot)
        else s1
      ).oneOf()
      val saveCkpt = (isFinal or not(sl.exactMode)) and newCursor > 0 and newCursor % PAGE_TOKENS == 0
      st' = if (saveCkpt) saveRecurrentCheckpointAt(sCanon, slot, newCursor) else sCanon
    }
  }

  // 3. SpecDecodeStep (Engine::Forward engine.hip, Grow qwen4_kv_pool.h:626-730, batch_session_publish.h:63-82,87-114)
  action specDecode(
    slot: int, rows: int, accepted: int, finishing: bool,
    leaveUnsettled: bool, crossesThinkEnd: bool, expandFail: bool
  ): bool = all {
    st.decodeSteps < MAX_DECODE_STEPS,
    st.slots.get(slot).active,
    st.slots.get(slot).phase == "decode",
    rows >= 1,
    rows <= (if (st.slots.get(slot).specEnabled) (if (ALLOW_WIDE_SPAN) SPEC_SPAN_MAX else MAX_ROWS) else 1),
    accepted >= 0,
    accepted <= rows - 1,
    st.slots.get(slot).tokenCount + accepted + 1 <= MAX_TOKENS,
    not(leaveUnsettled) or (ALLOW_ENGINE_RESET and rows > MAX_ROWS and accepted == rows - 1 and not(finishing)),
    not(crossesThinkEnd) or (ALLOW_THINK_ALPHA and st.slots.get(slot).alphaOnlyRoute and accepted >= 1),
    not(finishing) or (
      st.slots.get(slot).reqCtrl == "auto" and
      st.slots.get(slot).tokenCount > 0 and
      st.slots.get(slot).tokenCount % PAGE_TOKENS != 0 and
      accepted + 1 >= PAGE_TOKENS - (st.slots.get(slot).tokenCount % PAGE_TOKENS)
    ),
    {
      nondet s0 = Set(settlePleSide(st)).oneOf()
      val sl0 = s0.slots.get(slot)
      val pos0 = sl0.histLen
      val prevTokens = sl0.tokenCount
      val matUnpacksBf16 =
        if (FIX_GDN_BF16_RESTORE_ORDER) sl0.gdnBf16Flag or sl0.gdnBf16Unknown
        else false
      val bf16CorruptDecode =
        sl0.gdnBf16Actual and not(sl0.engineUsesBf16) and not(matUnpacksBf16)
      val routeWrong = crossesThinkEnd and sl0.alphaOnlyRoute and not(NATIVE_WIDTH_IGNORES_ALPHA)
      val ringReadBad =
        not(pleForwardReadsValid(sl0.pleRing, pos0, rows, sl0.branch)) or
        not(ghistForwardReadsValid(sl0.ghist, pos0, rows, sl0.branch))
      val replayBad =
        not(sl0.gstateValid) or bf16CorruptDecode or
        sl0.gstateLen != sl0.retCommitted or
        sl0.replay != sl0.retLen - sl0.retCommitted or
        0.to(sl0.replay - 1).exists(i =>
          sl0.gpend.get(i) != packEntry(sl0.retCommitted + i, posTokenTag(sl0.branch, sl0.retCommitted + i))
        )
      val pleDirectCount = minInt(rows, MAX_ROWS)
      val nextPle = writeRingSpec(sl0.pleRing, pos0, pleDirectCount, accepted, sl0.branch)
      val nextPleSide =
        if (rows > MAX_ROWS)
          PLE_SIDE_SLOTS.mapBy(j => {
            val r = MAX_ROWS + j
            if (r < rows) packEntry(pos0 + r, if (r <= accepted) posTokenTag(sl0.branch, pos0 + r) else -1)
            else -1
          })
        else EMPTY_PLE_SIDE
      val gdnDirectCount = minInt(rows, GDN_SAFE_TAIL)
      val nextGhist = writeRingSpec(sl0.ghist, pos0, gdnDirectCount, accepted, sl0.branch)
      val nextGdnSide =
        if (rows > GDN_SAFE_TAIL)
          GDN_SIDE_SLOTS.mapBy(j => {
            val r = GDN_SAFE_TAIL + j
            if (r < rows) packEntry(pos0 + r, if (r <= accepted) posTokenTag(sl0.branch, pos0 + r) else -1)
            else -1
          })
        else EMPTY_GDN_SIDE
      val nextGpend =
        if (rows <= 1) sl0.gpend
        else PEND_SLOTS.mapBy(i => {
          val r = i + 1
          if (r < rows) packEntry(pos0 + r, if (r <= accepted) posTokenTag(sl0.branch, pos0 + r) else -1)
          else sl0.gpend.get(i)
        })
      val prevPages = pagesForTokens(prevTokens)
      val boundaryPos = prevPages * PAGE_TOKENS
      val inTailCount = maxInt(0, minInt(accepted + 1, boundaryPos - prevTokens))
      val inOverflowCount = maxInt(0, (accepted + 1) - inTailCount)
      val tailPageBad =
        inTailCount > 0 and (
          sl0.boundPages.length() < prevPages or
          s0.pages.get(sl0.boundPages.nth(prevPages - 1)).ref != 1 or
          s0.pages.get(sl0.boundPages.nth(prevPages - 1)).st != "Active" or
          // The pass reads the earlier rows of the open page, so each of them must be there.
          (prevTokens % PAGE_TOKENS > 0 and {
            val kv = s0.pages.get(sl0.boundPages.nth(prevPages - 1)).kv
            kv.written != prevTokens % PAGE_TOKENS or kv.blockIdx != prevPages - 1 or kv.branch != sl0.branch
          })
        )
      val nextPagesAfterWrite =
        if (inTailCount > 0) {
          val tPid = sl0.boundPages.nth(prevPages - 1)
          val tp = s0.pages.get(tPid)
          val newWritten = (prevTokens % PAGE_TOKENS) + inTailCount
          s0.pages.set(tPid, {
            ...tp,
            kv: { written: newWritten, branch: sl0.branch, blockIdx: prevPages - 1, routeOk: tp.kv.routeOk and not(routeWrong) },
          })
        } else s0.pages
      val nextSide: SideBuf =
        if (rows > MAX_ROWS) {
          stream: slot, pos0: pos0, rows: rows, ple: nextPleSide, gdn: nextGdnSide,
          gdnSliValid: rows > GDN_SAFE_TAIL,
        } else EMPTY_SIDE
      val liveLen = pos0 + accepted + 1
      val slAfterFwd: SlotEntry = {
        ...sl0,
        histLen: liveLen, retLen: liveLen, retCommitted: pos0 + 1,
        retWindowStart: pos0, retPending: rows - 1, replay: accepted,
        gstateLen: pos0 + 1, gstateBranch: sl0.branch, gstateValid: not(replayBad),
        gpend: nextGpend, pleRing: nextPle, ghist: nextGhist,
        gdnLazy: false,
        gdnBf16Actual: if (sl0.engineUsesBf16) true else (sl0.gdnBf16Actual and not(matUnpacksBf16)),
        gdnBf16Flag: sl0.engineUsesBf16,
        gdnBf16Unknown: if (sl0.engineUsesBf16 or matUnpacksBf16) false else sl0.gdnBf16Unknown,
        overflowRows: inOverflowCount,
        overflowBranch: if (inOverflowCount > 0) sl0.branch else sl0.overflowBranch,
        routeContaminated: sl0.routeContaminated or routeWrong,
      }
      nondet sAfterFwd = Set({
        ...s0,
        pages: nextPagesAfterWrite,
        slots: s0.slots.set(slot, slAfterFwd),
        side: nextSide,
        decodeSteps: s0.decodeSteps + 1,
        badRingRead: s0.badRingRead or ringReadBad,
        badFoldRead: s0.badFoldRead or replayBad,
        badCheckpoint: s0.badCheckpoint or bf16CorruptDecode,
        badKv: s0.badKv or tailPageBad,
      }).oneOf()
      nondet sSettled = Set(
        if (rows > 1 and not(leaveUnsettled)) settlePleSide(sAfterFwd) else sAfterFwd
      ).oneOf()

      if (finishing) {
        val needRows = boundaryPos - prevTokens
        val needPages = pagesNeededToAppend(sSettled, slot, needRows)
        if (needPages != 0) {
          st' = releaseSlotHelper(sSettled, slot, prevTokens, true)
        } else {
          val curSl = sSettled.slots.get(slot)
          val updSl: SlotEntry = {
            ...curSl,
            tokenCount: boundaryPos, writtenTokens: boundaryPos,
            generatedTokens: curSl.generatedTokens + needRows,
            partialTokens: 0, overflowRows: 0,
          }
          val tailPid = curSl.pageIds.nth(curSl.pageIds.length() - 1)
          val tp = sSettled.pages.get(tailPid)
          nondet sApp = Set({
            ...sSettled,
            pages: sSettled.pages.set(tailPid, { ...tp, partialLen: 0 }),
            slots: sSettled.slots.set(slot, updSl),
          }).oneOf()
          nondet sCanon = Set(
            if (curSl.cacheCtrl == "auto")
              bindSlotIfChanged(canonicalizeCompletedBlocks(sApp, slot, boundaryPos / PAGE_TOKENS), slot)
            else sApp
          ).oneOf()
          nondet sCkpt = Set(maybeSaveDecodeCkpt(sCanon, slot, prevTokens, boundaryPos, liveLen)).oneOf()
          nondet sRel = Set(releaseSlotHelper(sCkpt, slot, boundaryPos, true)).oneOf()
          st' = { ...sRel, wit: noteWit(sRel.wit, "finishCkpt", true) }
        }
      } else {
        val commitCount = accepted + 1
        val need = pagesNeededToAppend(sSettled, slot, commitCount)
        nondet sExp = Set(
          if (need > 0 and (allocatableFreePages(sSettled) + countByState(sSettled, "ColdCached") < need or
                            (canExpandSegment(sSettled) and allocatableFreePages(sSettled) < need + 1)))
            ensurePagesOrExpand(sSettled, need + 1, expandFail)
          else sSettled
        ).oneOf()
        val exceedsFullPool = pagesForTokens(prevTokens + commitCount) > MAX_PAGES
        val needPause = need > 0 and allocatableFreePages(sExp) + countByState(sExp, "ColdCached") < need
        nondet pauseLoop = Set(
          if (not(needPause)) { cur: sExp, outcome: "Ok" }
          else range(0, NUM_SLOTS + 1).foldl(
            { cur: sExp, outcome: "Ok" },
            (acc, _) =>
              if (acc.outcome != "Ok") acc
              else {
                val curNeed = if (FIX_GROW_PREEMPT_CHECK) pagesNeededToAppend(acc.cur, slot, commitCount) else need
                if (curNeed == 0 or allocatableFreePages(acc.cur) + countByState(acc.cur, "ColdCached") >= curNeed) acc
                else {
                  val victim = newestActiveSlot(acc.cur)
                  val actCnt = activeSlotCount(acc.cur)
                  if (victim < 0) { cur: { ...acc.cur, pressureCeiling: true }, outcome: "Ceiling" }
                  else if ((victim == slot and actCnt <= 1) or (FIX_GROW_PREEMPT_CHECK and exceedsFullPool)) {
                    cur: {
                      ...acc.cur, pressureCeiling: true, wit: noteWit(acc.cur.wit, "ceiling", true),
                      // While the pool can still grow later, a paused slot can resume, and an ended one cannot.
                      badLifo: acc.cur.badLifo or (actCnt > 1 and not(exceedsFullPool)),
                    },
                    outcome: "Ceiling",
                  } else {
                    val vOrder = acc.cur.slots.get(victim).admitOrder
                    val lifoViol = SLOTS.exists(o => acc.cur.slots.get(o).active and acc.cur.slots.get(o).admitOrder > vOrder)
                    val pointlessPreempt = victim != slot and (exceedsFullPool or pagesNeededToAppend(acc.cur, slot, commitCount) == 0)
                    val cChecked = {
                      ...acc.cur,
                      badLifo: acc.cur.badLifo or lifoViol,
                      badPreempt: acc.cur.badPreempt or pointlessPreempt,
                    }
                    if (victim == slot) {
                      cur: letSt(pauseSlotLifoInternal(cChecked, slot), sPaused =>
                        { ...sPaused, wit: noteWit(sPaused.wit, "selfPause", true) }
                      ),
                      outcome: "SelfPaused",
                    } else {
                      { cur: pauseSlotLifoInternal(cChecked, victim), outcome: "Ok" }
                    }
                  }
                }
              }
          )
        ).oneOf()
        if (pauseLoop.outcome == "SelfPaused") {
          st' = pauseLoop.cur
        } else if (pauseLoop.outcome == "Ceiling") {
          st' = releaseSlotHelper(pauseLoop.cur, slot, prevTokens, true)
        } else {
          val sBeforeApp = pauseLoop.cur
          val effNeed = pagesNeededToAppend(sBeforeApp, slot, commitCount)
          val overflowRows = qsaOverflowRowsToPromote(prevTokens, commitCount)
          nondet allocRes = Set(if (effNeed > 0) allocateUrgentPages(sBeforeApp, effNeed) else { st: sBeforeApp, pids: [] }).oneOf()
          if (effNeed > 0 and allocRes.pids.length() != effNeed) {
            st' = releaseSlotHelper({ ...allocRes.st, pressureCeiling: true, wit: noteWit(allocRes.st.wit, "ceiling", true) }, slot, prevTokens, true)
          } else {
            val sAlloc = allocRes.st
            val curSl = sAlloc.slots.get(slot)
            val newTokens = prevTokens + commitCount
            val newPartial = newTokens % PAGE_TOKENS
            val newPageIds = curSl.pageIds.concat(allocRes.pids)
            val nextGen = if (allocRes.pids.length() > 0) STALE_GEN else curSl.mappingGen
            nondet sTailUpd = Set(
              if (curSl.partialTokens > 0) {
                val oldTailPid = curSl.pageIds.nth(curSl.pageIds.length() - 1)
                val otp = sAlloc.pages.get(oldTailPid)
                val newTailLen = if (curSl.partialTokens + commitCount >= PAGE_TOKENS) 0 else curSl.partialTokens + commitCount
                { ...sAlloc, pages: sAlloc.pages.set(oldTailPid, { ...otp, partialLen: newTailLen }) }
              } else sAlloc
            ).oneOf()
            nondet sPromoted = Set(
              if (overflowRows > 0 and allocRes.pids.length() > 0) {
                val dstPid = newPageIds.nth(newPageIds.length() - 1)
                val dp = sTailUpd.pages.get(dstPid)
                val ovBad = curSl.overflowRows != overflowRows or curSl.overflowBranch != curSl.branch
                val blkIdx = newPageIds.length() - 1
                { ...sTailUpd,
                  pages: sTailUpd.pages.set(dstPid, {
                    ...dp, partialLen: newPartial,
                    kv: { written: overflowRows, branch: curSl.overflowBranch, blockIdx: blkIdx, routeOk: not(curSl.routeContaminated) },
                  }),
                  badKv: sTailUpd.badKv or ovBad,
                  wit: noteWit(sTailUpd.wit, "overflowPromote", true) }
              } else sTailUpd
            ).oneOf()
            val slAfterApp: SlotEntry = {
              ...curSl,
              tokenCount: newTokens, writtenTokens: newTokens,
              generatedTokens: curSl.generatedTokens + commitCount,
              pageIds: newPageIds, partialTokens: newPartial,
              mappingGen: nextGen, overflowRows: 0,
            }
            nondet sPostApp = Set({
              ...sPromoted,
              slots: sPromoted.slots.set(slot, slAfterApp),
            }).oneOf()
            nondet sCanon = Set(
              if (curSl.cacheCtrl == "auto" and prevTokens / PAGE_TOKENS != newTokens / PAGE_TOKENS)
                canonicalizeCompletedBlocks(sPostApp, slot, newTokens / PAGE_TOKENS)
              else sPostApp
            ).oneOf()
            nondet sBound = Set(bindSlotIfChanged(sCanon, slot)).oneOf()
            st' = maybeSaveDecodeCkpt(sBound, slot, prevTokens, newTokens, liveLen)
          }
        }
      }
    }
  }

  // 4. ForkSlot (qwen4_kv_pool.h:418-466, kv_page_pool.h:423-445,450-475, paged_slot_state.inc:4-30)
  action forkSlot(srcSlot: int, dstSlot: int, expandFail: bool): bool = all {
    ALLOW_FORK,
    st.forksDone < 1,
    st.nextReqId < MAX_OPENS,
    srcSlot != dstSlot,
    st.slots.get(srcSlot).active,
    not(st.slots.get(dstSlot).active),
    st.slots.get(srcSlot).phase == "decode",
    st.slots.get(srcSlot).generatedTokens == 0,
    st.slots.get(srcSlot).writtenTokens == st.slots.get(srcSlot).tokenCount,
    st.slots.get(srcSlot).cacheCtrl == "auto",
    st.slots.get(srcSlot).replay == 0,
    st.slots.get(srcSlot).canonBlocks == st.slots.get(srcSlot).tokenCount / PAGE_TOKENS,
    {
      nondet s0 = Set(settlePleSide(st)).oneOf()
      val src = s0.slots.get(srcSlot)
      val openTail = src.partialTokens > 0
      nondet sExp = Set(
        if (openTail and (allocatableFreePages(s0) == 0 or (canExpandSegment(s0) and allocatableFreePages(s0) < 2)))
          ensurePagesOrExpand(s0, 2, expandFail)
        else s0
      ).oneOf()
      val refused = openTail and allocatableFreePages(sExp) + countByState(sExp, "ColdCached") == 0
      nondet sForked = Set(if (refused and FIX_FORK_CHECK_FIRST) sExp else src.pageIds.foldl(sExp, (cur, pid) => {
        val p = cur.pages.get(pid)
        val c1 = { ...cur, pages: cur.pages.set(pid, { ...p, ref: p.ref + 1 }) }
        if (p.node >= 0) promoteNode(c1, p.node) else c1
      })).oneOf()
      val reqId = sForked.nextReqId + 1
      val nextAdmit = sForked.admitSeq + 1
      if (not(openTail)) {
        val dstEntry: SlotEntry = {
          ...src,
          reqId: reqId, admitOrder: nextAdmit, mappingGen: STALE_GEN, boundGen: 0,
          boundPages: [], overflowAttached: false, matchedCkptId: 0, matchedTokens: 0,
        }
        st' = bindSlotIfChanged({
          ...sForked,
          nextReqId: reqId, admitSeq: nextAdmit,
          slots: sForked.slots.set(dstSlot, dstEntry),
          forksDone: sForked.forksDone + 1,
        }, dstSlot)
      } else {
        if (refused) {
          nondet sUndo = Set(if (FIX_FORK_CHECK_FIRST) sForked else releasePagesReverse(sForked, src.pageIds, true)).oneOf()
          st' = unbindSlot({
            ...sUndo,
            badForkUndo: sUndo.badForkUndo or NODE_IDS.exists(n => sUndo.nodes.get(n).proven != sExp.nodes.get(n).proven),
            nextReqId: reqId, admitSeq: nextAdmit,
            forksDone: sUndo.forksDone + 1,
            wit: noteWit(sUndo.wit, "forkRefused", true),
          }, dstSlot)
        } else {
          nondet allocRes = Set(allocateUrgentPages(sForked, 1)).oneOf()
          val freshPid = allocRes.pids.nth(0)
          val sAlloc = allocRes.st
          val oldTailPid = src.pageIds.nth(src.pageIds.length() - 1)
          val oldTailDesc = sAlloc.pages.get(oldTailPid)
          nondet sCopied = Set({
            ...sAlloc,
            pages: sAlloc.pages.set(freshPid, {
              st: "Active", ref: 1, node: -1, partialLen: src.partialTokens, exp: 0, kv: oldTailDesc.kv,
            }),
          }).oneOf()
          nondet sRelOld = Set(releaseActivePage(sCopied, oldTailPid, true, 0)).oneOf()
          val dstPageIds = src.pageIds.replaceAt(src.pageIds.length() - 1, freshPid)
          val dstEntry: SlotEntry = {
            ...src,
            reqId: reqId, admitOrder: nextAdmit, pageIds: dstPageIds, mappingGen: STALE_GEN,
            boundGen: 0, boundPages: [], overflowAttached: false, matchedCkptId: 0, matchedTokens: 0,
          }
          st' = bindSlotIfChanged({
            ...sRelOld,
            nextReqId: reqId, admitSeq: nextAdmit,
            slots: sRelOld.slots.set(dstSlot, dstEntry),
            forksDone: sRelOld.forksDone + 1,
            wit: noteWit(sRelOld.wit, "forkCow", true),
          }, dstSlot)
        }
      }
    }
  }

  // 5. ReleaseSlot / Close / Cancel (qwen4_kv_pool.h:742-754)
  action releaseSlot(slot: int, keepInCache: bool): bool = all {
    st.slots.get(slot).active,
    {
      val sl = st.slots.get(slot)
      val midPrefill = sl.phase == "prefill"
      nondet sRel = Set(releaseSlotHelper(st, slot, sl.writtenTokens, keepInCache)).oneOf()
      st' = { ...sRel, wit: noteWit(sRel.wit, "midPrefillCancel", midPrefill) }
    }
  }

  // 6. SpillColdPages (qwen4_kv_pool.h:765-777, kv_spill_policy.h:121-145)
  action spillCold(injectThrow: bool): bool = all {
    ALLOW_SPILL,
    st.spillsDone < 2,
    coldLeafCount(st) > 0,
    not(injectThrow) or ALLOW_SPILL_FAIL,
    st' = { ...evictOneColdLeaf(st, true, injectThrow, false), spillsDone: st.spillsDone + 1 },
  }

  // 7. CompleteSpill (kv_page_pool.h:1004-1025, qwen4_kv_pool.h:1405-1411)
  action completeSpill(pid: int, injectFreeFail: bool): bool = all {
    st.spillingPages.contains(pid),
    not(st.leakedSpilling.contains(pid)),
    {
      val segId = segOfPage(pid)
      val fl = st.segFree.get(segId)
      nondet s1 = Set({
        ...st,
        pages: st.pages.set(pid, EMPTY_PAGE_FREE),
        segFree: st.segFree.set(segId, fl.append(pid)),
        spillingPages: st.spillingPages.exclude(Set(pid)),
      }).oneOf()
      st' = finalizeOrFail(s1, injectFreeFail)
    }
  }

  // 8. ShrinkTailSegment (qwen4_kv_pool.h:1312-1348, kv_page_pool_segments.h:96-163, kv_spill_policy.h:121-145). An idle shrink
  // that cannot start changes nothing. Pressure and a manual call have the same rules.
  action shrinkTail(idle: bool, allowSpillCold: bool, injectThrow: bool, injectFreeFail: bool): bool = all {
    ALLOW_SHRINK,
    st.shrinksDone < MAX_SHRINKS,
    canShrinkTailSegment(st),
    not(allowSpillCold) or (ALLOW_SPILL and not(idle)),
    not(injectThrow) or (ALLOW_SPILL_FAIL and allowSpillCold),
    if (idle and not(canIdleShrink(st))) {
      st' = st
    } else {
      val tailId = st.allocSegs - 1
      val segBegin = tailId * PAGES_PER_SEG
      val segEnd = segBegin + PAGES_PER_SEG
      val hasTailCold = segBegin.to(segEnd - 1).exists(pid => st.pages.get(pid).st == "ColdCached")
      val spillThrew = injectThrow and allowSpillCold and hasTailCold
      val skipCopyRebind = spillThrew and not(FIX_SPILL_THROW_ROLLBACK)
      nondet sRet = Set({ ...st, retiringSeg: tailId }).oneOf()
      nondet sCold = Set(range(segBegin, segEnd).foldl(sRet, (cur, pid) => {
        val p = cur.pages.get(pid)
        if (p.st == "ColdCached" and (allowSpillCold or p.exp > 0))
          evictColdSubtree(cur, p.node, tailId, allowSpillCold, injectThrow)
        else cur
      })).oneOf()
      nondet sRoom = Set(makeShrinkRoom(sCold, tailId, idle)).oneOf()
      nondet sActive = Set(range(segBegin, segEnd).foldl(sRoom, (cur, pid) =>
        if (cur.pages.get(pid).st != "Active") cur
        else relocateActivePage(cur, pid, skipCopyRebind)
      )).oneOf()
      nondet sReloc = Set(range(segBegin, segEnd).foldl(sActive, (cur, pid) =>
        if (cur.pages.get(pid).st != "ColdCached") cur
        else if (allocatableFreePages(cur) == 0) evictColdSubtree(cur, cur.pages.get(pid).node, tailId, false, false)
        else relocateColdPage(cur, pid)
      )).oneOf()
      // What the shrink gave up, read from the state before it. The capacity is what the other segments can hold.
      val usable = coldNodes(st).filter(k => st.pages.get(st.nodes.get(k).pageId).exp == 0)
      val lost = usable.filter(k => not(sReloc.nodes.get(k).alive))
      val capacity = segBegin - (countByState(st, "Spilling") - segCountByState(st, tailId, "Spilling"))
      val deficit = maxInt(0, countByState(st, "Active") + usable.size() - capacity)
      val wrongPages = lost.exists(k => usable.exclude(lost).exists(o => evictRank(st, o, true) < evictRank(st, k, true)))
      // A throw leaves the shrink before its end, so a later step frees the segment.
      nondet sFin = Set(if (spillThrew) sReloc else finalizeOrFail(sReloc, injectFreeFail)).oneOf()
      st' = { ...sFin, shrinksDone: sFin.shrinksDone + 1,
              badIdleShrink: sFin.badIdleShrink or (idle and lost != Set()),
              badShrinkDeficit: sFin.badShrinkDeficit or
                                (not(idle) and not(allowSpillCold) and (lost.size() != deficit or wrongPages)),
              wit: noteWit(noteWit(sFin.wit, "idleMove", idle and not(st.wit.contains("coldMove")) and sFin.wit.contains("coldMove")),
                           "deficitAndMove", deficit > 0 and segBegin.to(segEnd - 1).exists(pid =>
                             st.pages.get(pid).st == "ColdCached" and sFin.nodes.get(st.pages.get(pid).node).alive)) }
    }
  }

  // 8a. MaybeContractSegments marks the cold pages that an idle shrink can evict (qwen4_kv_pool.h:1357-1360). A page expires
  // when no stored checkpoint is at or after it, or by its age. Pages of one release have one age, and an earlier release is
  // older, so the age limit takes the pages up to some use.
  action expireStranded: bool = all {
    ALLOW_EXPIRE,
    st.retiringSeg < 0,
    strandedNodes(st) != Set(),
    {
      nondet sMarked = Set(markStranded(st)).oneOf()
      val missed = coldNodes(sMarked).exclude(nodesBeforeCkpt(sMarked)).exists(k =>
        sMarked.pages.get(sMarked.nodes.get(k).pageId).exp != 1)
      st' = { ...sMarked, badStrandedScan: sMarked.badStrandedScan or missed,
              wit: noteWit(sMarked.wit, "strandsAgedPage", strandedNodes(st).exists(k => st.pages.get(st.nodes.get(k).pageId).exp == 2)) }
    },
  }
  action expireAged(upTo: int): bool = all {
    ALLOW_EXPIRE,
    st.retiringSeg < 0,
    st' = { ...st, pages: st.pages.keys().mapBy(pid => {
      val p = st.pages.get(pid)
      if (p.st == "ColdCached" and p.exp == 0 and st.nodes.get(p.node).use <= upTo) { ...p, exp: 2 } else p
    }) },
  }

  // 8b. The next maintenance tick, open or grow frees a retired segment that an exception left behind
  // (qwen4_kv_pool.h:1246-1266,271-276).
  action finalizeRetiring(injectFreeFail: bool): bool = all {
    canFinalizeRetiring(st),
    st' = finalizeOrFail(st, injectFreeFail),
  }

  // 8c. StopSharing (qwen4_kv_pool.h:551-554, batch_session_publish.h:46,104, batch_session_open.h:611) and
  // PromotePdRestoredSlot (qwen4_kv_pool.h:545-548, conversation_snapshot.h:664-665).
  action stopSharing(slot: int): bool = all {
    ALLOW_SHARING_OPS,
    st.slots.get(slot).active,
    {
      val sl = st.slots.get(slot)
      val nextCtrl =
        if (sl.cacheCtrl == "bypass") "bypass"
        else if (FIX_STOP_IS_FINAL) "stopped"
        else "refresh"
      st' = { ...st, slots: st.slots.set(slot, { ...sl, cacheCtrl: nextCtrl, stopSeen: true }),
              wit: noteWit(st.wit, "stopSharing", sl.cacheCtrl == "auto") }
    }
  }
  action promotePd(slot: int): bool = all {
    ALLOW_SHARING_OPS,
    st.slots.get(slot).active,
    {
      val sl = st.slots.get(slot)
      val pending = sl.cacheCtrl == "refresh"
      st' = { ...st, slots: st.slots.set(slot, { ...sl, cacheCtrl: if (pending) "auto" else sl.cacheCtrl }),
              wit: noteWit(noteWit(st.wit, "promotePd", pending), "promoteAfterStop", sl.cacheCtrl == "stopped") }
    }
  }

  // 9. EngineReset (F2: engine.hip:605-614, batch_spec_forward.h:444,463-466)
  action engineReset(slot: int): bool = all {
    ALLOW_ENGINE_RESET,
    st.resetsDone < 1,
    st.side.stream >= 0,
    not(st.slots.get(slot).active),  // batch_session_open.h:228 resets the slot of a new request only
    {
      val nextSide =
        if (FIX_RESET_SIDE_SCOPE) {
          if (st.side.stream == slot) EMPTY_SIDE else st.side
        } else {
          { ...st.side, gdnSliValid: false }
        }
      st' = { ...st, side: nextSide, resetsDone: st.resetsDone + 1 }
    }
  }

  // 10. RestorePagedSnapshot (F4: conversation_snapshot.h:621, engine.hip:392-404,850-864,865-871)
  // ApplyRestoredState publishes the staged history (conversation_snapshot.h:500-511).
  action restorePagedSnapshot(slot: int, snapLen: int, snapIsBf16: bool, engineUsesBf16: bool): bool = all {
    ALLOW_PD_RESTORE,
    st.nextReqId < MAX_OPENS,
    not(st.slots.get(slot).active),
    {
      val reqId = st.nextReqId + 1
      val needPages = pagesForTokens(snapLen)
      nondet allocRes = Set(allocateUrgentPages(st, needPages)).oneOf()
      if (allocRes.pids.length() != needPages) {
        st' = allocRes.st
      } else {
        val sAlloc = allocRes.st
        val nextAdmit = sAlloc.admitSeq + 1
        val rem = snapLen % PAGE_TOKENS
        val fullRing = writeRingRange(EMPTY_RING, 0, snapLen, 0)
        val nextPages = range(0, needPages).foldl(sAlloc.pages, (pm, b) => {
          val pid = allocRes.pids.nth(b)
          val p = pm.get(pid)
          val w = minInt(snapLen - b * PAGE_TOKENS, PAGE_TOKENS)
          val pl = if (w < PAGE_TOKENS) w else 0
          pm.set(pid, { ...p, partialLen: pl, kv: { written: w, branch: 0, blockIdx: b, routeOk: true } })
        })
        val newSlot: SlotEntry = {
          active: true, reqId: reqId, admitOrder: nextAdmit, tenant: 0, baseTenant: 0,
          reqCtrl: "auto", cacheCtrl: "auto", stopSeen: false,
          branch: 0, promptLen: snapLen, tokenCount: snapLen,
          writtenTokens: snapLen, matchedTokens: 0, generatedTokens: 0, phase: "decode", pageIds: allocRes.pids,
          canonBlocks: 0, partialTokens: rem, mappingGen: STALE_GEN, boundGen: 0, boundPages: [],
          overflowAttached: false, overflowRows: 0, overflowBranch: -1, matchedCkptId: 0,
          exactMode: false, specEnabled: false,
          histLen: snapLen, retLen: snapLen, retCommitted: snapLen, retWindowStart: 0,
          retPending: 0, replay: 0, gstateLen: snapLen, gstateBranch: 0, gstateValid: true,
          gpend: EMPTY_PEND, pleRing: fullRing, ghist: fullRing,
          gdnLazy: true, gdnBf16Actual: snapIsBf16, gdnBf16Flag: false, gdnBf16Unknown: true,
          engineUsesBf16: engineUsesBf16, alphaOnlyRoute: false, routeContaminated: false,
        }
        nondet sPop = Set({
          ...sAlloc,
          nextReqId: reqId, admitSeq: nextAdmit,
          pages: nextPages, slots: sAlloc.slots.set(slot, newSlot),
        }).oneOf()
        nondet sCanon = Set(bindSlotIfChanged(canonicalizeCompletedBlocks(sPop, slot, snapLen / PAGE_TOKENS), slot)).oneOf()
        st' = if (snapLen % PAGE_TOKENS == 0) saveRecurrentCheckpointAt(sCanon, slot, snapLen) else sCanon
      }
    }
  }

  action rest: bool = all {
    st' = st,
  }

  // ---- Parameter domains per CONFIG ----
  pure val PROMPT_LENS: Set[int] =
    if (CONFIG == "ring") Set(56, 62, 63, 74)
    else if (CONFIG == "prefill-finish") Set(62, 64, 70, 74, 136)
    else if (CONFIG == "lifo-three") Set(62, 64, 128)
    else if (CONFIG == "ckpt-pin") Set(64, 74, 128)
    else if (CONFIG == "sharing") Set(74, 128, 136)
    else if (CONFIG == "faults") Set(64, 128)
    else if (CONFIG == "fork") Set(62, 74)
    else if (CONFIG == "pool") Set(62, 74, 128)
    else if (CONFIG == "f2-reset-side") Set(48)
    else if (CONFIG == "f3-grow-preempt") Set(64, 128)
    else if (CONFIG == "f6-think-alpha") Set(62)
    else if (CONFIG == "ckpt-cost") Set(64, 128, 192)
    else if (CONFIG == "contract") Set(64, 128, 136)
    else Set(62, 64, 70, 74, 128)

  pure val BRANCHES: Set[int] =
    if (CONFIG == "prefill-finish") Set(0)
    else Set(0, 1)

  pure val TENANTS: Set[int] =
    if (CONFIG == "ckpt-cost" and TRACK_WITNESSES) Set(0, 1)
    else if (CONFIG == "pool" or CONFIG == "joint") Set(0, 1)
    else Set(0)

  pure val CACHE_CTRLS: Set[str] =
    if (CONFIG == "prefill-finish" or CONFIG == "pool") Set("auto", "bypass")
    else if (ALLOW_BYPASS_REFRESH or CONFIG == "sharing") Set("auto", "refresh", "bypass")
    else Set("auto")

  pure val SPEC_ROWS: Set[int] =
    if (CONFIG == "ring") Set(1, 8, 9, 13, 16)
    else if (CONFIG == "f2-reset-side") Set(1, 15)
    else if (CONFIG == "f3-grow-preempt") Set(1)
    else if (CONFIG == "f6-think-alpha") Set(4)
    else if (ALLOW_WIDE_SPAN) Set(1, 4, 8, 10, 14, 16)
    else Set(1, 4, 8)

  pure def acceptedDomain(pos0: int, rows: int): Set[int] =
    if (rows <= 1) Set(0)
    else {
      val nextBoundary = ((pos0 / PAGE_TOKENS) + 1) * PAGE_TOKENS
      val toBoundary = nextBoundary - pos0 - 1
      val raw = Set(0, rows - 1, toBoundary, toBoundary + 1, toBoundary + PLE_SAFE_TAIL, toBoundary + PLE_SAFE_TAIL + 1)
      raw.filter(a => a >= 0 and a <= rows - 1)
    }

  pure def freeFailChoice(s: State): Set[bool] =
    if (ALLOW_FREE_FAIL and s.freeFailsDone < 1) Set(false, true) else Set(false)
  // The slots have equal rules, so one free slot stands for each of them. The traces use all of them.
  pure def freeSlotChoice(free: Set[int]): Set[int] =
    if (TRACK_WITNESSES) free else free.filter(s => free.forall(o => s <= o))

  action step = any {
    {
      val freeSlots = SLOTS.filter(s => not(st.slots.get(s).active))
      all {
        not(ALLOW_PD_RESTORE),
        st.nextReqId < MAX_OPENS,
        freeSlots != Set(),
        nondet slot = freeSlotChoice(freeSlots).oneOf()
        nondet branch = BRANCHES.oneOf()
        nondet promptLen = PROMPT_LENS.oneOf()
        nondet baseTenant = TENANTS.oneOf()
        nondet cacheCtrl = CACHE_CTRLS.oneOf()
        nondet exactMode = (if (ALLOW_EXACT) Set(false, true) else Set(false)).oneOf()
        nondet specEnabled = (if (CONFIG == "ring" or CONFIG == "f2-reset-side" or CONFIG == "f6-think-alpha") Set(true)
                              else if (CONFIG == "f3-grow-preempt" or CONFIG == "faults" or CONFIG == "ckpt-pin"
                                       or CONFIG == "ckpt-cost" or CONFIG == "sharing" or CONFIG == "lifo-three" or CONFIG == "pool"
                                       or CONFIG == "contract") Set(false)
                              else Set(false, true)).oneOf()
        nondet injectBindFail = (if (ALLOW_OPEN_FAIL and st.openFailsDone < 1) Set(false, true) else Set(false)).oneOf()
        nondet alphaOnlyRoute = (if (ALLOW_THINK_ALPHA) Set(true) else Set(false)).oneOf()
        nondet expandFail = (if (ALLOW_EXPAND_FAIL) Set(false, true) else Set(false)).oneOf()
        openReq(slot, branch, promptLen, baseTenant, cacheCtrl, exactMode, specEnabled,
                injectBindFail, alphaOnlyRoute, expandFail)
      }
    },
    {
      val preSlots = SLOTS.filter(s => st.slots.get(s).active and st.slots.get(s).phase == "prefill")
      all {
        preSlots != Set(),
        nondet slot = preSlots.oneOf()
        prefillChunk(slot)
      }
    },
    {
      val decSlots = SLOTS.filter(s => st.slots.get(s).active and st.slots.get(s).phase == "decode")
      all {
        st.decodeSteps < MAX_DECODE_STEPS,
        decSlots != Set(),
        nondet slot = decSlots.oneOf()
        {
          val sl = st.slots.get(slot)
          val rowDom = if (sl.specEnabled) SPEC_ROWS else Set(1)
          nondet rows = rowDom.oneOf()
          {
            val accSet = acceptedDomain(sl.histLen, rows).filter(a => sl.tokenCount + a + 1 <= MAX_TOKENS)
            all {
              accSet != Set(),
              nondet accepted = accSet.oneOf()
              {
                val canFin =
                  sl.reqCtrl == "auto" and sl.tokenCount > 0 and sl.tokenCount % PAGE_TOKENS != 0 and
                  accepted + 1 >= PAGE_TOKENS - (sl.tokenCount % PAGE_TOKENS)
                nondet finishing = (if (canFin) Set(false, true) else Set(false)).oneOf()
                nondet leaveUnsettled = (if (ALLOW_ENGINE_RESET and rows > MAX_ROWS and accepted == rows - 1 and not(finishing))
                                           Set(true) else Set(false)).oneOf()
                nondet crossesThinkEnd = (if (ALLOW_THINK_ALPHA and sl.alphaOnlyRoute and accepted >= 1)
                                            Set(false, true) else Set(false)).oneOf()
                nondet expandFail = (if (ALLOW_EXPAND_FAIL) Set(false, true) else Set(false)).oneOf()
                specDecode(slot, rows, accepted, finishing, leaveUnsettled, crossesThinkEnd, expandFail)
              }
            }
          }
        }
      }
    },
    {
      val srcSet = SLOTS.filter(s =>
        st.slots.get(s).active and st.slots.get(s).phase == "decode" and
        st.slots.get(s).generatedTokens == 0 and st.slots.get(s).cacheCtrl == "auto" and
        st.slots.get(s).replay == 0 and st.slots.get(s).writtenTokens == st.slots.get(s).tokenCount and
        st.slots.get(s).canonBlocks == st.slots.get(s).tokenCount / PAGE_TOKENS
      )
      val dstSet = SLOTS.filter(s => not(st.slots.get(s).active))
      all {
        ALLOW_FORK,
        st.forksDone < 1,
        st.nextReqId < MAX_OPENS,
        srcSet != Set(),
        dstSet != Set(),
        nondet srcSlot = srcSet.oneOf()
        nondet dstSlot = freeSlotChoice(dstSet).oneOf()
        nondet expandFail = (if (ALLOW_EXPAND_FAIL) Set(false, true) else Set(false)).oneOf()
        forkSlot(srcSlot, dstSlot, expandFail)
      }
    },
    {
      val actSlots = SLOTS.filter(s => st.slots.get(s).active)
      all {
        actSlots != Set(),
        nondet slot = actSlots.oneOf()
        nondet keepInCache = (if (CONFIG == "ckpt-cost" or (CONFIG == "contract" and not(TRACK_WITNESSES))) Set(true) else Set(false, true)).oneOf()
        releaseSlot(slot, keepInCache)
      }
    },
    all {
      ALLOW_SPILL,
      st.spillsDone < 2,
      coldLeafCount(st) > 0,
      nondet injectThrow = (if (ALLOW_SPILL_FAIL) Set(false, true) else Set(false)).oneOf()
      spillCold(injectThrow)
    },
    {
      val completable = st.spillingPages.exclude(st.leakedSpilling)
      all {
        completable != Set(),
        nondet pid = completable.oneOf()
        nondet injectFreeFail = freeFailChoice(st).oneOf()
        completeSpill(pid, injectFreeFail)
      }
    },
    all {
      canFinalizeRetiring(st),
      nondet injectFreeFail = freeFailChoice(st).oneOf()
      finalizeRetiring(injectFreeFail)
    },
    {
      val actSlots = SLOTS.filter(s => st.slots.get(s).active)
      all {
        ALLOW_SHARING_OPS,
        actSlots != Set(),
        nondet slot = actSlots.oneOf()
        nondet stop = Set(false, true).oneOf()
        if (stop) stopSharing(slot) else promotePd(slot)
      }
    },
    all {
      ALLOW_SHRINK,
      st.shrinksDone < MAX_SHRINKS,
      canShrinkTailSegment(st),
      nondet idle = Set(false, true).oneOf()
      nondet allowSpillCold = (if (ALLOW_SPILL and not(idle)) Set(false, true) else Set(false)).oneOf()
      nondet injectThrow = (if (ALLOW_SPILL_FAIL and allowSpillCold) Set(false, true) else Set(false)).oneOf()
      nondet injectFreeFail = freeFailChoice(st).oneOf()
      shrinkTail(idle, allowSpillCold, injectThrow, injectFreeFail)
    },
    all {
      ALLOW_EXPIRE,
      st.retiringSeg < 0,
      strandedNodes(st) != Set(),
      expireStranded,
    },
    {
      val uses = coldNodes(st).filter(k => st.pages.get(st.nodes.get(k).pageId).exp == 0).map(k => st.nodes.get(k).use)
      all {
        ALLOW_EXPIRE,
        st.retiringSeg < 0,
        uses != Set(),
        nondet upTo = uses.oneOf()
        expireAged(upTo)
      }
    },
    all {
      ALLOW_ENGINE_RESET,
      st.resetsDone < 1,
      st.side.stream >= 0,
      SLOTS.exists(s => not(st.slots.get(s).active)),
      nondet slot = freeSlotChoice(SLOTS.filter(s => not(st.slots.get(s).active))).oneOf()
      engineReset(slot)
    },
    {
      val freeSlots = SLOTS.filter(s => not(st.slots.get(s).active))
      all {
        ALLOW_PD_RESTORE,
        st.nextReqId < MAX_OPENS,
        freeSlots != Set(),
        nondet slot = freeSlotChoice(freeSlots).oneOf()
        nondet snapLen = Set(64, 65).oneOf()
        nondet snapIsBf16 = Set(false, true).oneOf()
        nondet engineUsesBf16 = Set(false, true).oneOf()
        restorePagedSnapshot(slot, snapLen, snapIsBf16, engineUsesBf16)
      }
    },
    rest,
  }

  // ---- Safety invariants ----

  val noOverwrittenRingSlot =
    not(st.badRingRead) and
    st.ckptStore.keys().forall(cid => {
      val c = st.ckptStore.get(cid)
      pleWindowValidAt(c.pleRing, c.tokenPos, c.branch) and
      ghistWindowValidAt(c.ghist, c.tokenPos, c.branch)
    })

  val checkpointMatchesCommittedTokens =
    not(st.badCheckpoint) and
    not(st.badFoldRead) and
    NODE_IDS.forall(nid => {
      val n = st.nodes.get(nid)
      if (not(n.alive) or n.ckptId == 0 or not(st.ckptStore.keys().contains(n.ckptId))) true
      else {
        val c = st.ckptStore.get(n.ckptId)
        c.gstateValid and
        c.gdnFp32Valid and
        c.routeValid and
        c.tokenPos == (n.depth + 1) * PAGE_TOKENS and
        c.gstateLen == c.tokenPos and
        c.tenant == n.tenant and
        blockTokenTag(c.branch, n.depth) == n.tag
      }
    })

  val noUnwrittenCanonicalPage =
    not(st.badKv) and
    NODE_IDS.forall(nid => {
      val n = st.nodes.get(nid)
      if (not(n.alive)) true
      else {
        val p = st.pages.get(n.pageId)
        p.kv.written == PAGE_TOKENS and
        p.kv.blockIdx == n.depth and
        p.kv.routeOk and
        blockTokenTag(p.kv.branch, n.depth) == n.tag
      }
    })

  val pageConservation = {
    val tot = totalPagesOf(st)
    val f = countByState(st, "Free")
    val a = countByState(st, "Active")
    val c = countByState(st, "ColdCached")
    val sp = countByState(st, "Spilling")
    f + a + c + sp == tot and
    st.slabSegs == 0.to(st.allocSegs - 1) and
    0.to(st.allocSegs - 1).forall(segId => {
      val fl = st.segFree.get(segId)
      val base = segId * PAGES_PER_SEG
      fl.length() == segCountByState(st, segId, "Free") and
      fl.indices().forall(i => {
        val pid = fl.nth(i)
        pid >= base and pid < base + PAGES_PER_SEG and st.pages.get(pid).st == "Free" and
        fl.indices().forall(j => i == j or fl.nth(j) != pid)
      })
    }) and
    tot.to(MAX_PAGES - 1).forall(pid => st.pages.get(pid).st == "Unallocated")
  }

  val refcountExact =
    0.to(totalPagesOf(st) - 1).forall(pid => {
      val expectedRef = SLOTS.fold(0, (acc, s) =>
        if (st.slots.get(s).active and listContains(st.slots.get(s).pageIds, pid)) acc + 1 else acc
      )
      val p = st.pages.get(pid)
      p.ref == expectedRef and
      ((p.st == "Active") == (p.ref > 0)) and
      (p.st == "Free" implies (p.ref == 0 and p.node == -1)) and
      (p.st == "ColdCached" implies (p.ref == 0 and p.node >= 0)) and
      (p.st == "Spilling" implies (p.ref == 0 and p.node == -1 and st.spillingPages.contains(pid)))
    }) and
    st.spillingPages.size() == countByState(st, "Spilling")

  val noUseAfterFree =
    not(st.badFreeSync) and
    SLOTS.forall(s => {
      val sl = st.slots.get(s)
      if (not(sl.active)) true
      else {
        sl.pageIds.length() == pagesForTokens(sl.tokenCount) and
        sl.pageIds.indices().forall(i => {
          val pid = sl.pageIds.nth(i)
          pid >= 0 and pid < totalPagesOf(st) and
          st.slabSegs.contains(segOfPage(pid)) and
          st.pages.get(pid).st == "Active" and
          st.pages.get(pid).ref >= 1 and
          sl.pageIds.indices().forall(j => i == j or sl.pageIds.nth(j) != pid)
        })
      }
    })

  val noLeakedPagesOrCheckpoints = {
    val allIdle = SLOTS.forall(s => not(st.slots.get(s).active))
    val lruSet = st.ckptLru.indices().map(i => st.ckptLru.nth(i))
    (allIdle implies countByState(st, "Active") == 0) and
    st.leakedSpilling == Set() and
    st.ckptLru.length() == st.ckptStore.keys().size() and
    lruSet == st.ckptStore.keys() and
    not(st.badCkptCap) and
    st.ckptStore.keys().forall(cid =>
      NODE_IDS.exists(nid => st.nodes.get(nid).alive and st.nodes.get(nid).ckptId == cid)
    ) and
    NODE_IDS.forall(n1 => NODE_IDS.forall(n2 =>
      (n1 != n2 and st.nodes.get(n1).alive and st.nodes.get(n2).alive and st.nodes.get(n1).ckptId > 0)
        implies st.nodes.get(n1).ckptId != st.nodes.get(n2).ckptId
    ))
  }

  val treeAndEvictionSound = {
    val probSet = st.probationLru.indices().map(i => st.probationLru.nth(i))
    val protSet = st.protectedLru.indices().map(i => st.protectedLru.nth(i))
    probSet.size() == st.probationLru.length() and
    protSet.size() == st.protectedLru.length() and
    probSet.intersect(protSet) == Set() and
    NODE_IDS.forall(nid => {
      val n = st.nodes.get(nid)
      if (not(n.alive)) not(probSet.contains(nid)) and not(protSet.contains(nid))
      else {
        val p = st.pages.get(n.pageId)
        val shouldBeLeaf = p.st == "ColdCached" and n.children.length() == 0
        p.node == nid and
        (p.st == "Active" or p.st == "ColdCached") and
        (n.parent >= 0 implies (st.nodes.get(n.parent).alive and
          childSet(st.nodes.get(n.parent)).contains(nid) and
          (p.st == "Active" implies st.pages.get(st.nodes.get(n.parent).pageId).st == "Active"))) and
        childSet(n).size() == n.children.length() and
        childSet(n).forall(ch => st.nodes.get(ch).alive and st.nodes.get(ch).parent == nid) and
        (shouldBeLeaf implies (if (n.proven) (n.tier == "Protected" and protSet.contains(nid))
                               else (n.tier == "Probation" and probSet.contains(nid)))) and
        (not(shouldBeLeaf) implies (n.tier == "None" and not(probSet.contains(nid)) and not(protSet.contains(nid)))) and
        NODE_IDS.forall(other =>
          (other != nid and st.nodes.get(other).alive) implies
            not(st.nodes.get(other).tenant == n.tenant and st.nodes.get(other).parent == n.parent and st.nodes.get(other).tag == n.tag)
        )
      }
    }) and
    (countByState(st, "ColdCached") > 0 implies coldLeafCount(st) > 0)
  }

  val privatePartialTail =
    SLOTS.forall(s => {
      val sl = st.slots.get(s)
      if (not(sl.active) or sl.partialTokens == 0) true
      else {
        val tPid = sl.pageIds.nth(sl.pageIds.length() - 1)
        val tp = st.pages.get(tPid)
        tp.ref == 1 and tp.node == -1 and tp.partialLen == sl.partialTokens
      }
    })

  val lifoPauseOrderValid = not(st.badLifo) and not(st.badPreempt)

  val bindingMatchesPageTable =
    SLOTS.forall(s => {
      val sl = st.slots.get(s)
      if (sl.active)
        sl.boundPages == sl.pageIds and sl.overflowAttached and sl.boundGen == sl.mappingGen
      else
        sl.boundPages == [] and not(sl.overflowAttached)
    })

  val noRetiringAlloc =
    st.retiringSeg == -1 or (
      st.retiringSeg == st.allocSegs - 1 and
      segCountByState(st, st.retiringSeg, "Active") == 0 and
      segCountByState(st, st.retiringSeg, "ColdCached") == 0
    )

  // Each retired segment can still end: it is free, or a write that will complete holds one of its pages.
  val retiredSegmentCanEnd =
    st.retiringSeg == -1 or canFinalizeRetiring(st) or
    st.spillingPages.exists(pid => segOfPage(pid) == st.retiringSeg and not(st.leakedSpilling.contains(pid)))

  val prefillTailCutSafe = not(st.badPrefillCut)

  val activeSlotTenantAndTreeSound =
    SLOTS.forall(s => {
      val sl = st.slots.get(s)
      if (not(sl.active)) true
      else {
        val fullBlocks = sl.tokenCount / PAGE_TOKENS
        sl.canonBlocks <= fullBlocks and
        0.to(sl.canonBlocks - 1).forall(i => {
          val pid = sl.pageIds.nth(i)
          val nid = st.pages.get(pid).node
          val expectedParent = if (i == 0) -1 else st.pages.get(sl.pageIds.nth(i - 1)).node
          nid >= 0 and st.nodes.get(nid).alive and
          st.nodes.get(nid).tenant == sl.tenant and
          st.nodes.get(nid).parent == expectedParent and
          st.nodes.get(nid).tag == blockTokenTag(sl.branch, i)
        }) and
        sl.canonBlocks.to(fullBlocks - 1).forall(i => {
          val pid = sl.pageIds.nth(i)
          st.pages.get(pid).node == -1 and st.pages.get(pid).ref == 1
        })
      }
    })

  // RestoreSlotRecurrentCheckpoint can load the matched state at any time before the first own row of the slot.
  val matchedCheckpointStays =
    SLOTS.forall(i => {
      val sl = st.slots.get(i)
      (sl.matchedCkptId > 0 and slotNeedsCkpt(sl, sl.matchedCkptId)) implies
        (st.ckptStore.keys().contains(sl.matchedCkptId) and st.ckptStore.get(sl.matchedCkptId).tokenPos == sl.matchedTokens)
    })

  // Each stored checkpoint links to the nearest stored one before it in the prefix tree, so a link names a stored
  // checkpoint of an earlier block in the same text and tenant.
  val checkpointLinksFollowTree =
    st.ckptStore.keys().forall(cid => {
      val c = st.ckptStore.get(cid)
      c.before == storedCkptBefore(st, nodeOfCkpt(st, cid)) and
      (c.before == 0 or (ckptStored(st, c.before) and st.ckptStore.get(c.before).tokenPos < c.tokenPos and
                         st.ckptStore.get(c.before).tenant == c.tenant))
    })

  // MeasureCheckpointEnds finds the nearest end of the text of each checkpoint, as the prefix tree gives it.
  val checkpointEndsExact = {
    val ends = measureCkptEnds(st)
    st.ckptStore.keys().forall(cid => ends.get(cid) == treeCkptEnd(st, cid))
  }

  // The checkpoint that leaves a full store costs least, by the prefix tree.
  val cheapestCheckpointLeaves = not(st.badCkptDrop)

  // The rows after StopSharing belong to another tenant or route, so no later block becomes shared.
  val stopEndsSharing = not(st.badStop)

  // The SSD tier writes a proven prefix early. Only a second request makes a prefix proven.
  val refusedForkChangesNothing = not(st.badForkUndo)

  // A shrink takes the oldest use. Demand takes the least work per byte within the first tier,
  // with the oldest use first on ties. Both lists remain in order of use.
  val leastRecentPageLeaves =
    not(st.badEvictOrder) and
    Set(st.probationLru, st.protectedLru).forall(leaves =>
      1.to(leaves.length() - 1).forall(k => st.nodes.get(leaves.nth(k - 1)).use <= st.nodes.get(leaves.nth(k)).use)
    ) and
    coldNodes(st).forall(k => {
      val up = st.nodes.get(k).parent
      up < 0 or st.pages.get(st.nodes.get(up).pageId).st != "ColdCached" or st.nodes.get(up).use >= st.nodes.get(k).use
    })

  // An expired page is cold, and the pages after it are expired too. While a page is stranded, no request can resume at it or
  // after it. A scan finds each stranded page, also one past its age limit.
  val expiredPagesHaveNoUse =
    not(st.badStrandedScan) and
    PAGE_IDS.forall(pid => {
      val p = st.pages.get(pid)
      p.exp == 0 or (p.st == "ColdCached" and
        childSet(st.nodes.get(p.node)).forall(ch => st.pages.get(st.nodes.get(ch).pageId).exp > 0) and
        (p.exp == 1 implies not(nodesBeforeCkpt(st).contains(p.node))))
    })

  // An idle shrink evicts only expired pages. Each other cold page keeps its place in the tree.
  val idleShrinkKeepsUsablePages = not(st.badIdleShrink)

  // A shrink for memory pressure without a disk write evicts as many usable pages as the other segments cannot hold, and
  // takes the least recently used ones.
  val pressureShrinkTakesTheDeficit = not(st.badShrinkDeficit)

  // ---- Witnesses for conformance trace generation ----
  val wFoldSave = not(st.wit.contains("foldSave"))
  val wFoldRefusePle = not(st.wit.contains("foldRefusePle"))
  val wCkptHitAfterFold = not(st.wit.contains("ckptHitAfterFold"))
  val wFinishCkpt = not(st.wit.contains("finishCkpt"))
  val wTailCut = not(st.wit.contains("tailCut"))
  val wTailCutStepBack = not(st.wit.contains("tailCutStepBack"))
  val wLifoPause = not(st.wit.contains("lifoPause"))
  val wSelfPause = not(st.wit.contains("selfPause"))
  val wCeiling = not(st.wit.contains("ceiling"))
  val wForkCow = not(st.wit.contains("forkCow"))
  val wOpenFailRollback = not(st.wit.contains("openFailRollback"))
  val wShrinkReloc = not(st.wit.contains("shrinkReloc"))
  val wShrinkSpillRetire = not(st.wit.contains("shrinkSpillRetire"))
  val wCkptRemoveRelinks = not(st.wit.contains("ckptRemoveRelinks"))
  val wCkptInsertRelinks = not(st.wit.contains("ckptInsertRelinks"))
  val wCkptDropByCost = not(st.wit.contains("ckptDropByCost"))
  val wCkptDropSkipsUsed = not(st.wit.contains("ckptDropSkipsUsed"))
  val wDedup = not(st.wit.contains("dedup"))
  val wOverflowPromote = not(st.wit.contains("overflowPromote"))
  val wMidPrefillPause = not(st.wit.contains("midPrefillPause"))
  val wForkRefused = not(st.wit.contains("forkRefused"))
  val wStopSharing = not(st.wit.contains("stopSharing"))
  val wPromotePd = not(st.wit.contains("promotePd"))
  val wPromoteAfterStop = not(st.wit.contains("promoteAfterStop"))
  val wWideSpanSettle = not(st.wit.contains("wideSpanSettle"))
  val wColdMove = not(st.wit.contains("coldMove"))
  val wIdleMove = not(st.wit.contains("idleMove"))
  val wIdleDropsExpired = not(st.wit.contains("idleDropsExpired"))
  val wDeficitAndMove = not(st.wit.contains("deficitAndMove"))
  val wHitAfterColdMove = not(st.wit.contains("hitAfterColdMove"))
  val wAgedPageHit = not(st.wit.contains("agedPageHit"))
  val wStrandedLeavesFirst = not(st.wit.contains("strandedLeavesFirst"))
  val wShrinkTakesProven = not(st.wit.contains("shrinkTakesProven"))
  val wStrandsAgedPage = not(st.wit.contains("strandsAgedPage"))
  val wEvictListInsert = not(st.wit.contains("evictListInsert"))
}
