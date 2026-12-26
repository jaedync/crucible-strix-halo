// Formal Quint model of the Hy4.1-flash unified paged KV pool, 12-source storage binding,
// turn checkpoints (grid and off-grid partial tail), multimodal image boundaries, tenant/policy
// isolation, SSD spill/reload with corruption handling, dynamic segments, and LIFO preemption.
//
// Covered headers (base commit e031e31 + fixes H1, H2, H3):
//   engine/ffi/hy4flash_paged_kv.h          Hy4FlashPagedStorage, Hy4FlashPagedKvPolicy, Hy4FlashPagedKvManager
//   engine/model/hy4flash/kv_pool_layout.h  EncodeHy4FlashGpuPageId, Hy4FlashOverflowGpuPageId
//   engine/runtime/paged_kv_coordinator.h   SlotMappedStorage, PagedKvCoordinator (AdmitAndBind, EnsureCapacityForStep,
//                                           CommitDecodeTokens, AtCeiling, PauseSequence, ReleaseSequence)
//   engine/runtime/kv_segment_controller.h  HostCheckpointStore, KvSegmentController (ExpandIfLow, ShrinkTailSegmentNow,
//                                           TryFinalizeRetiringSegment, EvictColdPages, RestoreSpilledPages)
//   engine/runtime/kv_page_pool.h           KvPagePool (PlanPrefix, OpenSequence, ForkSequence, MakeTailPrivate,
//                                           AppendTokens, CanonicalizeCompletedBlocks, AttachGdpCheckpoint,
//                                           RestoreColdPageAfter, ReleaseSequence, EvictOneColdLeaf, CompleteSpill)
//   engine/runtime/kv_page_pool_segments.h  BeginShrinkTailSegment, FinalizeShrinkTailSegment, RelocateActivePage
//   engine/runtime/kv_page_pool_admission.h FifoAdmissionController (Submit, TryAdmitFront, CompleteSpill)
//   engine/runtime/kv_spill_policy.h        PruneOrphanedOffGridCheckpoints, KvSpillWriter, WaitForAdmissionSpills,
//                                           PlanSpilledPrefix, CompleteSpills
module hy41PagedKv {
  // ---- Config selector and bounds (override via fv.json replacements) ----
  pure val CONFIG = "core"          // "core" | "admit-wait" | "admit-partial" | "lifo-cap" | "faults" | "spill-reload" | "ckpt-cap"
  pure val MAX_OPENS_OVR = 0        // 0 uses CONFIG default
  pure val MAX_DECODE_OVR = 0       // 0 uses CONFIG default
  pure val TRACK_WITNESSES = false  // true only during trace/witness generation so TLC merges states

  // ---- Fix switches: true is fixed code; false reproduces discovered findings on base e031e31 / R1 ----
  // H1 (CRITICAL): PagedKvCoordinator::AdmitAndBind (paged_kv_coordinator.h:358-425) recomputes plan after
  // WaitForAdmissionSpills and checks matched prefix integrity so a checkpoint is never restored onto evicted pages.
  pure val FIX_ADMIT_MATCH_CHECK = true
  // H1b (HIGH, R1): PagedKvCoordinator::AdmitAndBind (paged_kv_coordinator.h:369-374, 412-422) truncates partial
  // prefix plans to 0 before OpenSequence and reopens private pages if Restore returns false on shared prefix blocks.
  pure val FIX_ADMIT_PRIVATE_UNMATCHED = true
  // H2 (HIGH): PagedKvCoordinator::EnsureCapacityForStep and CommitDecodeTokens (paged_kv_coordinator.h:213-258)
  // check final_pages > MaxTotalPages() before calling AtCeiling so no peer pauses for an ungrowable sequence.
  pure val FIX_LIFO_MAX_POOL_CAP = true
  // H3 (HIGH): Hy4FlashPagedStorage::BindSlotPages (hy4flash_paged_kv.h:110-131) validates all page IDs and
  // completes Upload before mutating host shadow cache b.gpu_ids / b.used.
  pure val FIX_BIND_ATOMIC_DIFF = true
  // H3b (HIGH): Hy4FlashPagedStorage::SetSegment (hy4flash_paged_kv.h:207-222) restores host_ table pointers
  // if Upload(tables_, ...) fails so HasSegment(id) stays coherent with the device segment table.
  pure val FIX_SET_SEGMENT_ATOMIC = true

  // ---- Exact code geometry constants ----
  pure val PAGE_TOKENS = 64         // kv_pool_layout.h:18 kHy4FlashKvPageTokens
  pure val SEG_SHIFT = 1024         // kv_pool_layout.h:20 1 << kHy4FlashKvSegShift
  pure val OVERFLOW_SEG = 256       // kv_pool_layout.h:25 kHy4FlashKvOverflowSeg
  pure val IMG_START = 60           // multimodal image span [60, 65) straddling block 0/1 boundary (64)
  pure val IMG_END = 65
  pure val MAX_NODES = 6            // bounded prefix tree node slots (alive nodes <= MAX_PAGES <= 6)

  // Normalized checkpoint byte weights for HostCheckpointStore budget checks
  // (kv_segment_controller.h:178, hy4flash_paged_kv.h:458-464)
  pure val GRID_BYTES = 2
  pure val TAIL_BYTES = 3

  // ---- Derived bounds per CONFIG ----
  pure val NUM_SLOTS: int = 2
  pure val SLOTS: Set[int] = 0.to(NUM_SLOTS - 1)

  pure val PAGES_PER_SEG: int =
    if (CONFIG == "admit-partial") 6
    else if (CONFIG == "admit-wait" or CONFIG == "ckpt-cap") 4
    else if (CONFIG == "core" and not(TRACK_WITNESSES)) 3
    else if (CONFIG == "lifo-cap") 1
    else 2
  pure val MIN_SEGS: int = 1
  pure val MAX_SEGS: int =
    if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "ckpt-cap" or ((CONFIG == "core" or CONFIG == "spill-reload") and not(TRACK_WITNESSES))) 1
    else 2
  pure val MAX_PAGES: int = MAX_SEGS * PAGES_PER_SEG
  pure val TABLE_LEN: int = MAX_PAGES + 1  // kHy4PageTableEntries always has >= 1 overflow sentinel
  pure val PAGE_IDS: Set[int] = 0.to(MAX_PAGES - 1)
  pure val NODE_IDS: Set[int] = 0.to(MAX_NODES - 1)

  // HostCheckpointStore configured budget (kv_segment_controller.h:178, 213)
  pure val CACHE_BUDGET: int =
    if (CONFIG == "ckpt-cap") 6     // holds 3 grid (6) or 2 tail (6); tests mixed eviction & protected_off
    else 100
  // Minimum floor in StoreGrid is 4 * GRID_BYTES (kv_segment_controller.h:178), except ckpt-cap overrides floor to test cap
  pure val GRID_BUDGET_FLOOR: int = if (CONFIG == "ckpt-cap") 4 else 4 * GRID_BYTES
  pure val TAIL_BUDGET_FLOOR: int = 2 * TAIL_BYTES
  // KvSegmentController::ExpandLowWater (kv_segment_controller.h:698)
  pure val EXPAND_LOW_WATER: int = maxInt(1, PAGES_PER_SEG / 4)

  pure val MAX_OPENS: int =
    if (MAX_OPENS_OVR > 0) MAX_OPENS_OVR
    else if (CONFIG == "ckpt-cap") 3
    else 2
  pure val MAX_DECODE_STEPS: int =
    if (MAX_DECODE_OVR > 0) MAX_DECODE_OVR
    else if (CONFIG == "lifo-cap") 2
    else if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "faults" or CONFIG == "spill-reload" or CONFIG == "ckpt-cap") 0
    else 1

  pure val ALLOW_SPILL: bool =
    CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "faults" or CONFIG == "spill-reload" or TRACK_WITNESSES
  pure val ALLOW_CORRUPT_DISK: bool = CONFIG == "spill-reload" or TRACK_WITNESSES
  pure val ALLOW_SHRINK: bool = CONFIG == "faults" or TRACK_WITNESSES
  pure val ALLOW_FAULT_INJECT: bool = CONFIG == "faults"
  pure val ALLOW_FIFO_QUEUE: bool = CONFIG == "admit-wait" or CONFIG == "admit-partial"
  pure val ALLOW_FORK: bool = CONFIG == "core" or CONFIG == "lifo-cap" or TRACK_WITNESSES
  pure val ALLOW_IMAGES: bool = CONFIG == "spill-reload" or TRACK_WITNESSES
  pure val ALLOW_EXACT: bool = CONFIG == "ckpt-cap" and not(TRACK_WITNESSES)
  pure val ALLOW_BYPASS_REFRESH: bool = CONFIG == "core" or CONFIG == "spill-reload" or TRACK_WITNESSES
  pure val ALLOW_RESTORE_FAIL: bool = CONFIG == "faults" or TRACK_WITNESSES
  pure val ALLOW_EXPAND_FAIL: bool = CONFIG == "lifo-cap"

  // ---- Types ----
  type BlockKey = {
    tenant: int,
    depth: int,
    tag: int,        // blockTokenTag(branch, depth)
    imgTag: int,     // blockImageTag(imgMode, depth)
  }

  type KvContent = {
    written: int,    // number of rows [0..64] validly written
    tenant: int,     // effective tenant that wrote these rows (-1 = unwritten)
    branch: int,     // prompt branch that wrote these rows (-1 = unwritten)
    blockIdx: int,
    imgMode: int,
  }

  type PageDesc = {
    st: str,         // "Unallocated" | "Free" | "Active" | "ColdCached" | "Spilling"
    ref: int,        // PageDesc::active_ref (kv_page_pool.h:1035)
    node: int,       // PageDesc::tree_node (-1 = kInvalidTreeNode)
    partialLen: int, // PageDesc::partial_len
    kv: KvContent,   // physical KV rows currently stored on this page
  }

  type TreeNode = {
    alive: bool,
    proven: bool,    // false = probation, true = protected
    pageId: int,
    parent: int,     // -1 = root
    key: BlockKey,
    children: Set[int],
    ckptId: int,     // 0 = none (TreeNode::gdp_checkpoint)
    ckptPos: int,
    tier: str,       // "None" | "Probation" | "Protected"
  }

  type GridCkpt = {
    tenant: int,
    branch: int,
    imgMode: int,
    exactMode: bool,
    tokenPos: int,
    version: int,    // incremented on refresh
  }

  type TailCkpt = {
    id: int,
    hasParentKey: bool,
    parentKey: BlockKey,
    tenant: int,
    branch: int,
    imgMode: int,
    exactMode: bool,
    tokens: int,
    version: int,
    charge: int,
    tailWrittenTenant: int,
    tailWrittenBranch: int,
    tailWrittenImgMode: int,
  }

  type DiskPage = {
    branch: int,
    imgMode: int,
    corrupt: bool,
  }

  type DiskCkpt = {
    branch: int,
    imgMode: int,
    exactMode: bool,
    tokenPos: int,
    version: int,
    corrupt: bool,
  }

  type PendingSpill = {
    key: BlockKey,
    branch: int,
    imgMode: int,
    hasCkpt: bool,
    ckptId: int,
    ckptExact: bool,
    ckptPos: int,
    ckptVersion: int,
    replaceCkpt: bool,
  }

  type QueuedFifoReq = {
    present: bool,
    reqId: int,
    tenant: int,
    branch: int,
    promptLen: int,
    imgMode: int,
  }

  type SlotEntry = {
    active: bool,
    seqId: int,
    admitOrder: int,
    tenant: int,          // effective tenant: PolicyTenant(base, policy, exact) or BypassTenant(nonce)
    baseTenant: int,
    policy: int,
    exactMode: bool,
    cacheCtrl: str,       // "auto" | "refresh" | "bypass"
    branch: int,
    imgMode: int,
    promptLen: int,
    tokenCount: int,
    writtenTokens: int,
    matchedTokens: int,
    pageIds: List[int],
    canonBlocks: int,
    partialTokens: int,
    // Hy4FlashPagedStorage::Binding (hy4flash_paged_kv.h:63-69)
    hostShadowIds: List[int],
    hostUsed: int,
    devPageIds: List[int],
    bindDirty: bool,      // true if last BindSlotPages threw during Upload
    historyLen: int,      // tracks host EngramHistory length matching writtenTokens
    restoredPos: int,     // last RestoreTurnCheckpoint position (0 if none)
    restoredTenant: int,
    restoredBranch: int,
    restoredImgMode: int,
    overflowWritten: int,
  }

  type State = {
    allocSegs: int,
    retiringSeg: int,
    storageSegs: Set[int],   // physical segment allocations in storage
    tableSegs: Set[int],     // host_.kv[0][id] != nullptr (HasSegment)
    devTableSegs: Set[int],  // GPU tables_ segment pointers
    segFree: int -> List[int],
    pages: int -> PageDesc,
    nodes: int -> TreeNode,
    probationLru: List[int],
    protectedLru: List[int],
    pendingSpills: int -> PendingSpill,
    leakedSpilling: Set[int],
    diskPages: BlockKey -> DiskPage,
    diskCkpts: BlockKey -> DiskCkpt,
    gridCkpts: int -> GridCkpt,
    gridLru: List[int],      // oldest first (kv_segment_controller.h:265)
    upgradedCkpts: Set[int],
    tailCkpts: List[TailCkpt], // MRU first (kv_segment_controller.h:118)
    evictedSincePrune: bool,
    pruneRecheck: bool,
    nextCkptId: int,
    nextTailId: int,
    bypassNonce: int,
    admitSeq: int,
    slots: int -> SlotEntry,
    fifoQ: QueuedFifoReq,
    fifoActiveSeqs: int,     // active sequences owned directly by admission_ (outside slots_)
    fifoPages: List[int],    // pages pinned by fifoQ once admitted by TryAdmitFront
    pressureCeiling: bool,
    oomExpand: bool,
    opensDone: int,
    decodeSteps: int,
    spillsDone: int,
    shrinksDone: int,
    forksDone: int,
    faultsDone: int,
    corruptsDone: int,
    // Ghost violation latches (checked by invariants)
    badTenantRead: bool,
    badContentRead: bool,
    badCheckpoint: bool,
    badLifo: bool,
    badUselessPause: bool,
    badMissedPause: bool,
    badCowOnDecode: bool,
    badReloadLeak: bool,
    badFreeOrder: bool,
    badCkptCap: bool,
    wit: Set[str],
  }

  var st: State

  // ---- Pure helper primitives ----
  pure def letSt(x: State, f: (State) => State): State = [0].foldl(x, (v, _) => f(v))
  pure def minInt(a: int, b: int): int = if (a < b) a else b
  pure def maxInt(a: int, b: int): int = if (a > b) a else b

  pure def noteWit(w: Set[str], tag: str, cond: bool): Set[str] =
    if (TRACK_WITNESSES and cond) w.union(Set(tag)) else w

  // KvPagePool::PagesForTokens (kv_page_pool.h:1028-1030)
  pure def pagesForTokens(n: int): int =
    if (n <= 0) 0 else (n - 1) / PAGE_TOKENS + 1

  // EncodeHy4FlashGpuPageId (kv_pool_layout.h:38-43)
  pure def encodeGpuPageId(pid: int): int =
    (pid / PAGES_PER_SEG) * SEG_SHIFT + (pid % PAGES_PER_SEG)

  // Hy4FlashOverflowGpuPageId (kv_pool_layout.h:45-48)
  pure def overflowGpuPageId(slot: int): int =
    OVERFLOW_SEG * SEG_SHIFT + slot

  pure def makeOverflowTable(slot: int): List[int] =
    range(0, TABLE_LEN).foldl([], (acc, _) => acc.append(overflowGpuPageId(slot)))

  pure def expectedDevTable(slot: int, pids: List[int]): List[int] =
    range(0, TABLE_LEN).foldl([], (acc, i) =>
      if (i < pids.length()) acc.append(encodeGpuPageId(pids.nth(i)))
      else acc.append(overflowGpuPageId(slot))
    )

  // PolicyTenant(base, policy) with exact_mode in identity_ (hy4flash_paged_kv.h:439-445)
  pure def policyTenant(baseTenant: int, policy: int, exactMode: bool): int =
    baseTenant * 4 + policy * 2 + (if (exactMode) 1 else 0)

  pure def bypassTenant(nonce: int): int = 100 + nonce

  // Branch 0 and branch 1 share block 0 (tag 0) and diverge at block 1 (tag 0 vs 1). Branch 2 is distinct everywhere.
  pure def blockTokenTag(branch: int, blockIdx: int): int =
    if (branch == 1 and blockIdx == 0) 0 else branch

  pure def branchesAgreeAt(b1: int, b2: int, blockIdx: int): bool =
    blockTokenTag(b1, blockIdx) == blockTokenTag(b2, blockIdx)

  pure def branchesAgreePrefix(b1: int, b2: int, n: int): bool =
    if (n <= 0 or b1 == b2) true
    else (b1 == 0 and b2 == 1 and n <= PAGE_TOKENS) or (b1 == 1 and b2 == 0 and n <= PAGE_TOKENS)

  // ComputeBlockImageDigest (kv_page_pool_types.h:179-199) for image span [IMG_START, IMG_END) = [60, 65)
  // imgMode == 0: text-only; imgMode == 1: digest A at [60, 65); imgMode == 2: digest B at [60, 65)
  pure def blockImageTag(imgMode: int, start: int, len: int): int =
    if (imgMode == 0 or len <= 0) 0
    else if (IMG_END <= start or IMG_START >= start + len) 0
    else imgMode

  // Prefix::Safe (hy4flash_paged_kv.h:321-325): refuses checkpoints strictly inside an image span
  pure def prefixSafe(n: int, imgMode: int): bool =
    not(imgMode > 0 and IMG_START < n and n < IMG_END)

  pure def makeBlockKey(tenant: int, branch: int, depth: int, imgMode: int): BlockKey = {
    tenant: tenant,
    depth: depth,
    tag: blockTokenTag(branch, depth),
    imgTag: blockImageTag(imgMode, depth * PAGE_TOKENS, PAGE_TOKENS),
  }

  pure def listRemove(xs: List[int], x: int): List[int] =
    xs.foldl([], (acc, e) => if (e == x) acc else acc.append(e))

  pure def listContains(xs: List[int], x: int): bool =
    xs.indices().exists(i => xs.nth(i) == x)

  pure def mapRemoveGrid(m: int -> GridCkpt, k: int): int -> GridCkpt =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def mapRemovePending(m: int -> PendingSpill, k: int): int -> PendingSpill =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def mapRemoveDiskPage(m: BlockKey -> DiskPage, k: BlockKey): BlockKey -> DiskPage =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def mapRemoveDiskCkpt(m: BlockKey -> DiskCkpt, k: BlockKey): BlockKey -> DiskCkpt =
    m.keys().exclude(Set(k)).mapBy(x => m.get(x))

  pure def segOfPage(pid: int): int = pid / PAGES_PER_SEG
  pure def totalPagesOf(s: State): int = s.allocSegs * PAGES_PER_SEG

  pure def initSegFreeList(segId: int): List[int] =
    range(0, PAGES_PER_SEG).foldl([], (acc, i) =>
      acc.append(segId * PAGES_PER_SEG + (PAGES_PER_SEG - 1 - i))
    )

  pure val EMPTY_KEY: BlockKey = { tenant: -1, depth: -1, tag: -1, imgTag: -1 }
  pure val EMPTY_KV: KvContent = { written: 0, tenant: -1, branch: -1, blockIdx: -1, imgMode: 0 }
  pure val EMPTY_PAGE_UNALLOC: PageDesc = { st: "Unallocated", ref: 0, node: -1, partialLen: 0, kv: EMPTY_KV }
  pure val EMPTY_PAGE_FREE: PageDesc = { st: "Free", ref: 0, node: -1, partialLen: 0, kv: EMPTY_KV }
  pure val EMPTY_NODE: TreeNode = {
    alive: false, proven: false, pageId: -1, parent: -1, key: EMPTY_KEY,
    children: Set(), ckptId: 0, ckptPos: 0, tier: "None",
  }
  pure val EMPTY_FIFO: QueuedFifoReq = { present: false, reqId: 0, tenant: 0, branch: 0, promptLen: 0, imgMode: 0 }

  pure def emptySlot(slot: int): SlotEntry = {
    active: false, seqId: 0, admitOrder: 0, tenant: 0, baseTenant: 0, policy: 0,
    exactMode: false, cacheCtrl: "auto", branch: 0, imgMode: 0, promptLen: 0,
    tokenCount: 0, writtenTokens: 0, matchedTokens: 0, pageIds: [], canonBlocks: 0,
    partialTokens: 0, hostShadowIds: makeOverflowTable(slot), hostUsed: 0,
    devPageIds: makeOverflowTable(slot), bindDirty: false, historyLen: 0,
    restoredPos: 0, restoredTenant: -1, restoredBranch: -1, restoredImgMode: 0,
    overflowWritten: 0,
  }

  // ---- Page counts & pool queries (kv_page_pool.h:67-105) ----
  pure def countByState(s: State, target: str): int =
    PAGE_IDS.fold(0, (acc, pid) =>
      if (pid < totalPagesOf(s) and s.pages.get(pid).st == target) acc + 1 else acc
    )

  pure def allocatableFreePages(s: State): int =
    range(0, s.allocSegs).foldl(0, (acc, seg) =>
      if (seg == s.retiringSeg) acc else acc + s.segFree.get(seg).length()
    )

  pure def coldCachedCount(s: State): int = countByState(s, "ColdCached")
  pure def activeUniqueCount(s: State): int = countByState(s, "Active")
  pure def spillingCount(s: State): int = countByState(s, "Spilling")
  pure def freeCount(s: State): int = countByState(s, "Free")

  pure def activeSlotCount(s: State): int =
    SLOTS.fold(0, (acc, i) => if (s.slots.get(i).active) acc + 1 else acc) + s.fifoActiveSeqs

  pure def canExpandSegment(s: State): bool =
    s.retiringSeg < 0 and s.allocSegs < MAX_SEGS

  pure def segCountInState(s: State, seg: int, target: str): int =
    range(seg * PAGES_PER_SEG, (seg + 1) * PAGES_PER_SEG).foldl(0, (acc, pid) =>
      if (s.pages.get(pid).st == target) acc + 1 else acc
    )

  // KvPagePool::CanShrinkTailSegment (kv_page_pool_segments.h:33-44)
  pure def canShrinkTailSegment(s: State): bool =
    if (s.retiringSeg >= 0 or s.allocSegs <= MIN_SEGS) false
    else {
      val tailId = s.allocSegs - 1
      val remainingCap = tailId * PAGES_PER_SEG
      val spillingOutside = spillingCount(s) - segCountInState(s, tailId, "Spilling")
      activeUniqueCount(s) + spillingOutside <= remainingCap
    }

  // KvPagePool::CanFinalizeRetiringSegment (kv_page_pool.h:70-76)
  pure def canFinalizeRetiring(s: State): bool =
    if (s.retiringSeg < 0 or s.retiringSeg != s.allocSegs - 1) false
    else {
      val tailSeg = s.retiringSeg
      segCountInState(s, tailSeg, "Active") == 0 and
      segCountInState(s, tailSeg, "ColdCached") == 0 and
      segCountInState(s, tailSeg, "Spilling") == 0 and
      segCountInState(s, tailSeg, "Free") == PAGES_PER_SEG
    }

  // ---- HostCheckpointStore helpers (kv_segment_controller.h:116-265) ----
  pure def tailBytesTotal(tails: List[TailCkpt]): int =
    tails.foldl(0, (acc, t) => acc + t.charge)

  pure def storeTotalBytes(s: State): int =
    s.gridCkpts.keys().size() * GRID_BYTES + tailBytesTotal(s.tailCkpts)

  pure def eraseGridCkpt(s: State, cid: int): State = {
    ...s,
    gridCkpts: if (s.gridCkpts.keys().contains(cid)) mapRemoveGrid(s.gridCkpts, cid) else s.gridCkpts,
    gridLru: listRemove(s.gridLru, cid),
    upgradedCkpts: s.upgradedCkpts.exclude(Set(cid)),
  }

  pure def touchGridCkpt(s: State, cid: int): State =
    if (s.gridCkpts.keys().contains(cid)) {
      ...s,
      gridLru: listRemove(s.gridLru, cid).append(cid),
    } else s

  pure def removeTailById(tails: List[TailCkpt], tid: int): List[TailCkpt] =
    tails.foldl([], (acc, e) => if (e.id == tid) acc else acc.append(e))

  pure def touchTailById(tails: List[TailCkpt], tid: int): List[TailCkpt] = {
    val found = tails.foldl([], (acc, e) => if (e.id == tid) acc.append(e) else acc)
    if (found.length() == 0) tails
    else found.concat(removeTailById(tails, tid))
  }

  pure def evictOldestGrid(s: State): { st: State, evicted: bool } =
    if (s.gridLru.length() == 0) { st: s, evicted: false }
    else { st: eraseGridCkpt(s, s.gridLru.nth(0)), evicted: true }

  // HostCheckpointStore::EvictOldestOffGrid (kv_segment_controller.h:252-262)
  pure def evictOldestTail(s: State, protectedTailId: int): { st: State, evicted: bool } = {
    val n = s.tailCkpts.length()
    val victimIdx = range(0, n).foldl(-1, (best, i) => {
      val idx = n - 1 - i
      if (best >= 0) best
      else if (s.tailCkpts.nth(idx).id == protectedTailId) -1
      else idx
    })
    if (victimIdx < 0) { st: s, evicted: false }
    else {
      val tid = s.tailCkpts.nth(victimIdx).id
      { st: { ...s, tailCkpts: removeTailById(s.tailCkpts, tid) }, evicted: true }
    }
  }

  // HostCheckpointStore::EvictFor (kv_segment_controller.h:213-225)
  pure def evictForOneStep(s: State, incoming: int, budget: int, preferOffGrid: bool, protectedTailId: int): State =
    if (storeTotalBytes(s) + incoming <= budget) s
    else if (preferOffGrid) {
      val tryOffFirst = tailBytesTotal(s.tailCkpts) > budget / 2
      if (tryOffFirst) {
        val r1 = evictOldestTail(s, protectedTailId)
        if (r1.evicted) r1.st
        else {
          val r2 = evictOldestGrid(s)
          if (r2.evicted) r2.st else evictOldestTail(s, protectedTailId).st
        }
      } else {
        val r1 = evictOldestGrid(s)
        if (r1.evicted) r1.st else evictOldestTail(s, protectedTailId).st
      }
    } else {
      val tryGridFirst = s.gridCkpts.keys().size() * GRID_BYTES > budget / 2
      if (tryGridFirst) {
        val r1 = evictOldestGrid(s)
        if (r1.evicted) r1.st
        else {
          val r2 = evictOldestTail(s, protectedTailId)
          if (r2.evicted) r2.st else evictOldestGrid(s).st
        }
      } else {
        val r1 = evictOldestTail(s, protectedTailId)
        if (r1.evicted) r1.st else evictOldestGrid(s).st
      }
    }

  pure def evictFor(s: State, incoming: int, budget: int, preferOffGrid: bool, protectedTailId: int): State =
    range(0, 8).foldl(s, (cur, _) => evictForOneStep(cur, incoming, budget, preferOffGrid, protectedTailId))

  // HostCheckpointStore::StoreGrid (kv_segment_controller.h:175-192)
  pure def storeGridCkpt(s: State, cid: int, ckpt: GridCkpt, optional: bool, protectedTailId: int): { st: State, ok: bool } = {
    val s0 = eraseGridCkpt(s, cid)
    val budget = maxInt(CACHE_BUDGET, GRID_BUDGET_FLOOR)
    val s1 = evictFor(s0, GRID_BYTES, budget, true, protectedTailId)
    if (optional and storeTotalBytes(s1) + GRID_BYTES > budget) { st: s1, ok: false }
    else {
      val s2 = {
        ...s1,
        gridCkpts: s1.gridCkpts.put(cid, ckpt),
        gridLru: s1.gridLru.append(cid),
      }
      { st: s2, ok: true }
    }
  }

  // ---- Prefix tree helpers (kv_page_pool.h:205-242, 1158-1360) ----
  pure def findNodeByKey(s: State, key: BlockKey, parentId: int): int =
    NODE_IDS.fold(-1, (found, nid) =>
      if (found >= 0) found
      else {
        val n = s.nodes.get(nid)
        if (n.alive and n.key == key and n.parent == parentId) nid else -1
      }
    )

  pure def hasPrefixKey(s: State, key: BlockKey): bool =
    NODE_IDS.exists(nid => {
      val n = s.nodes.get(nid)
      n.alive and n.key == key
    })

  pure def allocNodeSlot(s: State): int =
    NODE_IDS.fold(-1, (found, nid) =>
      if (found >= 0) found
      else if (not(s.nodes.get(nid).alive)) nid
      else -1
    )

  pure def removeFromEvictList(s: State, nid: int): State = {
    val n = s.nodes.get(nid)
    if (n.tier == "None") s
    else {
      ...s,
      probationLru: if (n.tier == "Probation") listRemove(s.probationLru, nid) else s.probationLru,
      protectedLru: if (n.tier == "Protected") listRemove(s.protectedLru, nid) else s.protectedLru,
      nodes: s.nodes.set(nid, { ...n, tier: "None" }),
    }
  }

  pure def addToEvictListIfColdLeaf(s: State, nid: int): State = {
    val n = s.nodes.get(nid)
    if (not(n.alive) or n.tier != "None" or n.children != Set()) s
    else {
      val p = s.pages.get(n.pageId)
      if (p.st != "ColdCached") s
      else if (n.proven) {
        ...s,
        protectedLru: s.protectedLru.append(nid),
        nodes: s.nodes.set(nid, { ...n, tier: "Protected" }),
      } else {
        ...s,
        probationLru: s.probationLru.append(nid),
        nodes: s.nodes.set(nid, { ...n, tier: "Probation" }),
      }
    }
  }

  pure def promoteNode(s: State, nid: int): State = {
    val n = s.nodes.get(nid)
    if (not(n.alive) or n.proven) s
    else if (n.tier == "Probation") {
      ...s,
      probationLru: listRemove(s.probationLru, nid),
      protectedLru: s.protectedLru.append(nid),
      nodes: s.nodes.set(nid, { ...n, proven: true, tier: "Protected" }),
    } else {
      ...s,
      nodes: s.nodes.set(nid, { ...n, proven: true }),
    }
  }

  // KvPagePool::PinTreeNodeActive (kv_page_pool.h:1158-1174)
  pure def pinTreeNodeActive(s: State, nid: int, promote: bool): State = {
    val s1 = removeFromEvictList(s, nid)
    val s2 = if (promote) promoteNode(s1, nid) else s1
    val pid = s2.nodes.get(nid).pageId
    val p = s2.pages.get(pid)
    {
      ...s2,
      pages: s2.pages.set(pid, { ...p, st: "Active", ref: p.ref + 1 }),
    }
  }

  // KvPagePool::DetachColdLeafNode + ReclaimEvicted (kv_page_pool.h:1261-1290, kv_segment_controller.h:170)
  pure def detachColdLeafNode(s: State, nid: int, reclaimNow: bool): { st: State, ckptId: int } = {
    val n = s.nodes.get(nid)
    val parentId = n.parent
    val evictedCid = n.ckptId
    val s0 = removeFromEvictList(s, nid)
    val s1 = { ...s0, nodes: s0.nodes.set(nid, EMPTY_NODE) }
    val s2 =
      if (parentId >= 0) {
        val pn = s1.nodes.get(parentId)
        val sP = { ...s1, nodes: s1.nodes.set(parentId, { ...pn, children: pn.children.exclude(Set(nid)) }) }
        addToEvictListIfColdLeaf(sP, parentId)
      } else s1
    val s3 = if (reclaimNow and evictedCid > 0) eraseGridCkpt(s2, evictedCid) else s2
    { st: s3, ckptId: evictedCid }
  }

  // KvPagePool::AttachFullPageToTree (kv_page_pool.h:1187-1215)
  pure def attachFullPageToTree(s: State, pid: int, parentId: int, key: BlockKey): { st: State, nid: int } = {
    val nid = allocNodeSlot(s)
    val s1 = if (parentId >= 0) removeFromEvictList(s, parentId) else s
    val s2 =
      if (parentId >= 0) {
        val pn = s1.nodes.get(parentId)
        { ...s1, nodes: s1.nodes.set(parentId, { ...pn, children: pn.children.union(Set(nid)) }) }
      } else s1
    val p = s2.pages.get(pid)
    val newNode: TreeNode = {
      alive: true, proven: false, pageId: pid, parent: parentId, key: key,
      children: Set(), ckptId: 0, ckptPos: 0, tier: "None",
    }
    val s3 = {
      ...s2,
      nodes: s2.nodes.set(nid, newNode),
      pages: s2.pages.set(pid, { ...p, node: nid, partialLen: 0 }),
    }
    { st: s3, nid: nid }
  }

  // KvPagePool::TransitionColdToFree (kv_page_pool.h:1312-1330)
  // Note: preserves p.kv to catch any stale-page read after realloc!
  pure def transitionToFree(s: State, pid: int): State = {
    val seg = segOfPage(pid)
    val p = s.pages.get(pid)
    {
      ...s,
      pages: s.pages.set(pid, { ...p, st: "Free", ref: 0, node: -1, partialLen: 0 }),
      segFree: s.segFree.set(seg, s.segFree.get(seg).append(pid)),
    }
  }

  // KvPagePool::ReleaseActivePage (kv_page_pool.h:1340-1375)
  pure def releaseActivePage(s: State, pid: int, keepInCache: bool): State = {
    val p = s.pages.get(pid)
    if (p.ref <= 0) s
    else if (p.ref > 1) {
      ...s,
      pages: s.pages.set(pid, { ...p, ref: p.ref - 1 }),
    } else if (p.node >= 0) {
      val nid = p.node
      if (keepInCache or s.nodes.get(nid).children != Set()) {
        val s1 = { ...s, pages: s.pages.set(pid, { ...p, st: "ColdCached", ref: 0 }) }
        addToEvictListIfColdLeaf(s1, nid)
      } else {
        val det = detachColdLeafNode(s, nid, true)
        transitionToFree(det.st, pid)
      }
    } else {
      transitionToFree(s, pid)
    }
  }

  pure def releasePagesReverse(s: State, pids: List[int], keepInCache: bool): State = {
    val n = pids.length()
    range(0, n).foldl(s, (cur, i) => releaseActivePage(cur, pids.nth(n - 1 - i), keepInCache))
  }

  // PruneOrphanedOffGridCheckpoints (kv_spill_policy.h:32-55)
  pure def hasDiskOrPendingPage(s: State, key: BlockKey): bool =
    s.diskPages.keys().contains(key) or
    s.pendingSpills.keys().exists(pid => s.pendingSpills.get(pid).key == key)

  pure def pruneOrphans(s: State): State =
    if (not(s.evictedSincePrune) and not(s.pruneRecheck)) s
    else {
      val res = s.tailCkpts.foldl({ kept: [], recheck: false }, (acc, e) =>
        if (not(e.hasParentKey) or hasPrefixKey(s, e.parentKey))
          { ...acc, kept: acc.kept.append(e) }
        else if (ALLOW_SPILL and hasDiskOrPendingPage(s, e.parentKey))
          { kept: acc.kept.append(e), recheck: true }
        else acc
      )
      { ...s, tailCkpts: res.kept, evictedSincePrune: false, pruneRecheck: res.recheck }
    }

  // KvPagePool::EvictOneColdLeaf (kv_page_pool.h:887-955)
  pure def evictOneColdLeaf(s: State, allowSpill: bool): { st: State, evicted: bool, pid: int, key: BlockKey, ckptId: int, kv: KvContent } = {
    val nid =
      if (s.probationLru.length() > 0) s.probationLru.nth(0)
      else if (s.protectedLru.length() > 0) s.protectedLru.nth(0)
      else -1
    if (nid < 0) { st: s, evicted: false, pid: -1, key: EMPTY_KEY, ckptId: 0, kv: EMPTY_KV }
    else {
      val n = s.nodes.get(nid)
      val pid = n.pageId
      val key = n.key
      val kv = s.pages.get(pid).kv
      val det = detachColdLeafNode(s, nid, not(allowSpill))
      val s1 = { ...det.st, evictedSincePrune: true }
      if (not(allowSpill)) {
        { st: transitionToFree(s1, pid), evicted: true, pid: pid, key: key, ckptId: det.ckptId, kv: kv }
      } else {
        val p = s1.pages.get(pid)
        val s2 = {
          ...s1,
          pages: s1.pages.set(pid, { ...p, st: "Spilling", ref: 0, node: -1, partialLen: 0 }),
        }
        { st: s2, evicted: true, pid: pid, key: key, ckptId: det.ckptId, kv: kv }
      }
    }
  }

  // KvPagePool::PopLowestFreePage (kv_page_pool_segments.h:206-216)
  pure def popLowestFreePage(s: State): { st: State, pid: int } = {
    val seg = range(0, s.allocSegs).foldl(-1, (found, segId) =>
      if (found >= 0) found
      else if (segId != s.retiringSeg and s.segFree.get(segId).length() > 0) segId
      else -1
    )
    if (seg < 0) { st: s, pid: -1 }
    else {
      val fl = s.segFree.get(seg)
      val pid = fl.nth(fl.length() - 1)
      val newFl = fl.slice(0, fl.length() - 1)
      { st: { ...s, segFree: s.segFree.set(seg, newFl) }, pid: pid }
    }
  }

  // KvPagePool::AllocateUrgentPages (kv_page_pool.h:1383-1405)
  pure def allocateUrgentPages(s: State, count: int): { st: State, pids: List[int] } = {
    val sEv = range(0, MAX_PAGES).foldl(s, (cur, _) =>
      if (allocatableFreePages(cur) >= count) cur
      else {
        val ev = evictOneColdLeaf(cur, false)
        if (ev.evicted) ev.st else cur
      }
    )
    if (allocatableFreePages(sEv) < count) { st: sEv, pids: [] }
    else {
      range(0, count).foldl({ st: sEv, pids: [] }, (acc, _) => {
        val pop = popLowestFreePage(acc.st)
        val p = pop.st.pages.get(pop.pid)
        val sNext = {
          ...pop.st,
          pages: pop.st.pages.set(pop.pid, { ...p, st: "Active", ref: 1, node: -1, partialLen: 0 }),
        }
        { st: sNext, pids: acc.pids.append(pop.pid) }
      })
    }
  }

  // ---- Hy4FlashPagedStorage::BindSlotPages (hy4flash_paged_kv.h:110-131) ----
  // Models differential upload: uploads only indices where hostShadowIds[i] != targetId.
  // When FIX_BIND_ATOMIC_DIFF == false, hostShadowIds is mutated BEFORE Upload, so an Upload throw
  // poisons hostShadowIds and suppresses subsequent retries!
  pure def bindSlotPages(s: State, slot: int, pids: List[int], injectUploadFail: bool): { st: State, threw: bool } = {
    val sl = s.slots.get(slot)
    val target = expectedDevTable(slot, pids)
    val count = maxInt(pids.length(), sl.hostUsed)
    val hasDiff = range(0, count).indices().exists(i => sl.hostShadowIds.nth(i) != target.nth(i))
    val newShadow = range(0, TABLE_LEN).foldl([], (acc, i) =>
      if (i < count) acc.append(target.nth(i)) else acc.append(sl.hostShadowIds.nth(i))
    )
    if (hasDiff and injectUploadFail) {
      if (FIX_BIND_ATOMIC_DIFF) {
        // Atomic fix: hostShadowIds and hostUsed stay at old device values when Upload throws.
        val slNext = { ...sl, bindDirty: true }
        { st: { ...s, slots: s.slots.set(slot, slNext) }, threw: true }
      } else {
        // Unfixed H3: hostShadowIds and hostUsed mutated before Upload threw!
        val slNext = { ...sl, hostShadowIds: newShadow, hostUsed: pids.length(), bindDirty: true }
        { st: { ...s, slots: s.slots.set(slot, slNext) }, threw: true }
      }
    } else if (hasDiff) {
      // Upload changed [first..end) range into devPageIds and commit shadow.
      val slNext = {
        ...sl,
        hostShadowIds: newShadow,
        hostUsed: pids.length(),
        devPageIds: newShadow,
        bindDirty: false,
      }
      { st: { ...s, slots: s.slots.set(slot, slNext) }, threw: false }
    } else {
      // No diff seen against hostShadowIds -> Upload skipped!
      val slNext = { ...sl, hostUsed: pids.length(), bindDirty: false }
      { st: { ...s, slots: s.slots.set(slot, slNext) }, threw: false }
    }
  }

  // ---- KvSegmentController::ExpandIfLow / EnsurePagesOrExpand (kv_segment_controller.h:367-402) ----
  pure def expandOneSegment(s: State): State =
    if (not(canExpandSegment(s)) or s.oomExpand) { ...s, pressureCeiling: true }
    else {
      val newSeg = s.allocSegs
      val base = newSeg * PAGES_PER_SEG
      val newPages = range(base, base + PAGES_PER_SEG).foldl(s.pages, (pm, pid) => pm.set(pid, EMPTY_PAGE_FREE))
      {
        ...s,
        allocSegs: newSeg + 1,
        storageSegs: s.storageSegs.union(Set(newSeg)),
        tableSegs: s.tableSegs.union(Set(newSeg)),
        devTableSegs: s.devTableSegs.union(Set(newSeg)),
        segFree: s.segFree.put(newSeg, initSegFreeList(newSeg)),
        pages: newPages,
        pressureCeiling: false,
      }
    }

  pure def ensurePagesOrExpand(s: State, needPages: int, coldMatched: int): State = {
    val s0 = if (canFinalizeRetiring(s)) finalizeRetiringSegment(s, false, false) else s
    range(0, MAX_SEGS).foldl({ st: s0, stopped: false }, (acc, _) =>
      if (acc.stopped or not(canExpandSegment(acc.st))) acc
      else {
        val cur = acc.st
        val room = allocatableFreePages(cur) + (if (cur.pressureCeiling) maxInt(0, coldCachedCount(cur) - coldMatched) else 0)
        if (room >= needPages + EXPAND_LOW_WATER) { ...acc, stopped: true }
        else if (cur.oomExpand) { st: { ...cur, pressureCeiling: true }, stopped: true }
        else { st: expandOneSegment(cur), stopped: false }
      }
    ).st
  }

  pure def expandToFit(s: State, needPages: int, coldMatched: int): State = {
    val backoff = s.pressureCeiling
    val room0 = allocatableFreePages(s) + (if (backoff) maxInt(0, coldCachedCount(s) - coldMatched) else 0)
    val thresh = needPages + (if (backoff) 0 else EXPAND_LOW_WATER)
    if (not(canExpandSegment(s)) or room0 >= thresh) s
    else ensurePagesOrExpand(s, needPages, coldMatched)
  }

  // ---- Prefix matching (KvPagePool::PlanPrefix, kv_page_pool.h:205-242) ----
  pure def planPrefix(s: State, tenant: int, branch: int, imgMode: int, maxTokens: int): {
    nodes: List[int], pids: List[int], coldMatched: int
  } = {
    val maxBlocks = maxTokens / PAGE_TOKENS
    val r = range(0, maxBlocks).foldl({ nodes: [], pids: [], coldMatched: 0, parent: -1, stopped: false }, (acc, b) =>
      if (acc.stopped) acc
      else {
        val key = makeBlockKey(tenant, branch, b, imgMode)
        val nid = findNodeByKey(s, key, acc.parent)
        if (nid < 0) { ...acc, stopped: true }
        else {
          val pid = s.nodes.get(nid).pageId
          val isCold = if (s.pages.get(pid).st == "ColdCached") 1 else 0
          {
            nodes: acc.nodes.append(nid),
            pids: acc.pids.append(pid),
            coldMatched: acc.coldMatched + isCold,
            parent: nid,
            stopped: false,
          }
        }
      }
    )
    { nodes: r.nodes, pids: r.pids, coldMatched: r.coldMatched }
  }

  // ---- Tail checkpoint matching (Hy4FlashPagedKvManager::Prefix::Matches, hy4flash_paged_kv.h:326-328) ----
  pure def tailMatchesPrefix(e: TailCkpt, tenant: int, branch: int, imgMode: int, prefixLen: int, matchedBlocks: int): bool = {
    val blocks = e.tokens / PAGE_TOKENS
    val rem = e.tokens % PAGE_TOKENS
    e.tenant == tenant and
    e.tokens <= prefixLen and
    blocks <= matchedBlocks and
    prefixSafe(e.tokens, imgMode) and
    branchesAgreePrefix(e.branch, branch, e.tokens) and
    blockImageTag(e.imgMode, blocks * PAGE_TOKENS, rem) == blockImageTag(imgMode, blocks * PAGE_TOKENS, rem) and
    (not(e.hasParentKey) or e.parentKey == makeBlockKey(tenant, branch, blocks - 1, imgMode))
  }

  // ---- SSD Spill Reload (Hy4FlashPagedKvManager::Reload + RestoreSpilledPages) ----
  // hy4flash_paged_kv.h:468-478, paged_kv_coordinator.h:324-334, kv_segment_controller.h:563-584, kv_page_pool.h:764-815
  pure def reloadSpilledPrefix(s: State, tenant: int, branch: int, imgMode: int, prefixLen: int): State =
    if (not(ALLOW_SPILL) or prefixLen < PAGE_TOKENS) s
    else if (freeCount(s) == 0 and coldCachedCount(s) == 0 and not(canExpandSegment(s))) s
    else {
      val plan0 = planPrefix(s, tenant, branch, imgMode, prefixLen)
      val maxBlocks = prefixLen / PAGE_TOKENS
      // PlanSpilledPrefix (kv_spill_policy.h:259-286): find contiguous disk suffix up to last usable checkpoint/tail
      val scan = range(plan0.nodes.length(), maxBlocks).foldl({ keys: [], usable: 0, stopped: false }, (acc, b) =>
        if (acc.stopped) acc
        else {
          val key = makeBlockKey(tenant, branch, b, imgMode)
          if (not(s.diskPages.keys().contains(key))) { ...acc, stopped: true }
          else {
            val nextKeys = acc.keys.append(key)
            val blocks = b + 1
            val hasTail = s.tailCkpts.indices().exists(i => {
              val e = s.tailCkpts.nth(i)
              e.tokens / PAGE_TOKENS == blocks and e.hasParentKey and e.parentKey == key and
              tailMatchesPrefix(e, tenant, branch, imgMode, prefixLen, blocks)
            })
            val hasDiskGrid = prefixSafe(blocks * PAGE_TOKENS, imgMode) and s.diskCkpts.keys().contains(key)
            { keys: nextKeys, usable: if (hasTail or hasDiskGrid) nextKeys.length() else acc.usable, stopped: false }
          }
        }
      )
      val keysToLoad = scan.keys.slice(0, scan.usable)
      val initParent = if (plan0.nodes.length() > 0) plan0.nodes.nth(plan0.nodes.length() - 1) else -1
      // RestoreSpilledPages loop (kv_segment_controller.h:569-584)
      range(0, keysToLoad.length()).foldl({ st: s, parent: initParent, stopped: false }, (acc, i) =>
        if (acc.stopped) acc
        else {
          val key = keysToLoad.nth(i)
          val sExp = expandToFit(acc.st, 1, plan0.coldMatched + i)
          if (not(sExp.diskPages.keys().contains(key))) { ...acc, st: sExp, stopped: true }
          else {
            val dp = sExp.diskPages.get(key)
            if (dp.corrupt) {
              // TryReloadPage SHA-256 mismatch: deletes corrupt .kvp file and returns false (fail closed)
              val sDel = {
                ...sExp,
                diskPages: mapRemoveDiskPage(sExp.diskPages, key),
                wit: noteWit(sExp.wit, "corrupt-kvp-rejected", true),
              }
              { ...acc, st: sDel, stopped: true }
            } else {
              // RestoreColdPageAfter (kv_page_pool.h:770-815): pin parent if no free pages so ancestors survive eviction!
              val pinParent = acc.parent >= 0 and allocatableFreePages(sExp) == 0
              val sPin = if (pinParent) pinTreeNodeActive(sExp, acc.parent, false) else sExp
              val alloc = allocateUrgentPages(sPin, 1)
              val sUnpin = if (pinParent) releaseActivePage(alloc.st, alloc.st.nodes.get(acc.parent).pageId, true) else alloc.st
              if (alloc.pids.length() == 0) { ...acc, st: sUnpin, stopped: true }
              else {
                val pid = alloc.pids.nth(0)
                val kvLoaded: KvContent = {
                  written: PAGE_TOKENS, tenant: if (dp.corrupt) -1 else key.tenant, branch: dp.branch,
                  blockIdx: key.depth, imgMode: dp.imgMode,
                }
                val sWrite = { ...sUnpin, pages: sUnpin.pages.set(pid, { ...sUnpin.pages.get(pid), kv: kvLoaded }) }
                val att = attachFullPageToTree(sWrite, pid, acc.parent, key)
                val sCold = releaseActivePage(att.st, pid, true)
                val sWit = { ...sCold, wit: noteWit(sCold.wit, "reloaded-page-from-ssd", true) }
                { st: sWit, parent: att.nid, stopped: false }
              }
            }
          }
        }
      ).st
    }

  // ---- Hy4FlashPagedKvManager::Find (hy4flash_paged_kv.h:479-509) ----
  pure def findBestMatch(s: State, tenant: int, branch: int, imgMode: int, prefixLen: int, allowDisk: bool): {
    st: State, tokens: int, gridId: int, tailId: int
  } = {
    val plan = planPrefix(s, tenant, branch, imgMode, prefixLen)
    // 1. Scan host off-grid tail checkpoints
    val bestTail = s.tailCkpts.foldl({ tokens: 0, tailId: 0 }, (best, e) =>
      if (e.tokens > best.tokens and tailMatchesPrefix(e, tenant, branch, imgMode, prefixLen, plan.nodes.length()))
        { tokens: e.tokens, tailId: e.id }
      else best
    )
    // 2. Scan full blocks from longest down to bestTail.tokens
    val numMatched = plan.nodes.length()
    val r = range(0, numMatched).foldl({ st: s, tokens: bestTail.tokens, gridId: 0, tailId: bestTail.tailId, done: false }, (acc, idx) =>
      if (acc.done) acc
      else {
        val b = numMatched - idx
        val n = b * PAGE_TOKENS
        if (n <= acc.tokens) { ...acc, done: true }
        else if (not(prefixSafe(n, imgMode))) acc
        else {
          val nid = plan.nodes.nth(b - 1)
          val node = acc.st.nodes.get(nid)
          if (node.ckptId > 0 and acc.st.gridCkpts.keys().contains(node.ckptId)) {
            { ...acc, tokens: n, gridId: node.ckptId, tailId: 0, done: true }
          } else if (not(allowDisk) or not(ALLOW_SPILL)) {
            acc
          } else {
            val key = node.key
            if (not(acc.st.diskCkpts.keys().contains(key))) acc
            else {
              val dc = acc.st.diskCkpts.get(key)
              if (dc.corrupt) {
                // TryReloadGdpCheckpoint SHA-256 mismatch: deletes corrupt .gdp file and continues (fail closed)
                val sDel = {
                  ...acc.st,
                  diskCkpts: mapRemoveDiskCkpt(acc.st.diskCkpts, key),
                  wit: noteWit(acc.st.wit, "corrupt-gdp-rejected", true),
                }
                { ...acc, st: sDel }
              } else {
                val newCid = acc.st.nextCkptId + 1
                val payload: GridCkpt = {
                  tenant: key.tenant, branch: dc.branch, imgMode: dc.imgMode,
                  exactMode: dc.exactMode, tokenPos: n, version: dc.version,
                }
                val sId = { ...acc.st, nextCkptId: newCid }
                // Protect shorter host tail until reload + attach succeed (hy4flash_paged_kv.h:501-506)
                val stored = storeGridCkpt(sId, newCid, payload, true, acc.tailId)
                if (not(stored.ok)) { ...acc, st: stored.st }
                else {
                  val sAtt = {
                    ...stored.st,
                    nodes: stored.st.nodes.set(nid, { ...stored.st.nodes.get(nid), ckptId: newCid, ckptPos: n }),
                    wit: noteWit(stored.st.wit, "reloaded-grid-ckpt", true),
                  }
                  { st: sAtt, tokens: n, gridId: newCid, tailId: 0, done: true }
                }
              }
            }
          }
        }
      }
    )
    { st: r.st, tokens: r.tokens, gridId: r.gridId, tailId: r.tailId }
  }

  // ---- FifoAdmissionController::TryAdmitFront (kv_page_pool_admission.h:208-231) ----
  // Models queued request admission when spills complete during DrainSpillCompletions!
  pure def tryAdmitFifoFront(s: State): State =
    if (not(s.fifoQ.present) or s.fifoActiveSeqs > 0) s
    else {
      val needPages = pagesForTokens(s.fifoQ.promptLen)
      val avail = allocatableFreePages(s) + coldCachedCount(s)
      if (activeSlotCount(s) >= NUM_SLOTS or avail < needPages) s
      else {
        val alloc = allocateUrgentPages(s, needPages)
        if (alloc.pids.length() != needPages) alloc.st
        else {
          // Fifo request overwrites its allocated pages with its own tenant's KV data!
          val sWritten = range(0, alloc.pids.length()).foldl(alloc.st, (cur, i) => {
            val pid = alloc.pids.nth(i)
            val kv: KvContent = {
              written: PAGE_TOKENS, tenant: cur.fifoQ.tenant, branch: cur.fifoQ.branch,
              blockIdx: i, imgMode: cur.fifoQ.imgMode,
            }
            { ...cur, pages: cur.pages.set(pid, { ...cur.pages.get(pid), kv: kv }) }
          })
          {
            ...sWritten,
            fifoQ: EMPTY_FIFO,
            fifoActiveSeqs: 1,
            fifoPages: alloc.pids,
            wit: noteWit(sWritten.wit, "fifo-admitted-on-spill", true),
          }
        }
      }
    }

  // ---- TryFinalizeRetiringSegment (kv_segment_controller.h:431-442) ----
  pure def finalizeRetiringSegment(s: State, injectFreeFail: bool, injectTableFail: bool): State =
    if (not(canFinalizeRetiring(s))) s
    else {
      val seg = s.retiringSeg
      if (injectTableFail) {
        // SetSegment(seg, nullptr) throws during Upload(tables_, ...)
        if (FIX_SET_SEGMENT_ATOMIC) s
        else { ...s, tableSegs: s.tableSegs.exclude(Set(seg)) }
      } else if (injectFreeFail) {
        // FreeSegment throws after table clear or fails; pool keeps retiringSeg so next call retries
        s
      } else {
        val base = seg * PAGES_PER_SEG
        val newPages = range(base, base + PAGES_PER_SEG).foldl(s.pages, (pm, pid) => pm.set(pid, EMPTY_PAGE_UNALLOC))
        {
          ...s,
          allocSegs: s.allocSegs - 1,
          retiringSeg: -1,
          storageSegs: s.storageSegs.exclude(Set(seg)),
          tableSegs: s.tableSegs.exclude(Set(seg)),
          devTableSegs: s.devTableSegs.exclude(Set(seg)),
          pages: newPages,
          pressureCeiling: false,
          wit: noteWit(s.wit, "retiring-finalized", true),
        }
      }
    }

  // ---- Complete one pending spill (kv_page_pool.h:999-1020, kv_spill_policy.h:216-225) ----
  pure def completeOneSpill(s: State, pid: int, succeeded: bool): State =
    if (not(s.pendingSpills.keys().contains(pid))) s
    else {
      val ps = s.pendingSpills.get(pid)
      val sRem = { ...s, pendingSpills: mapRemovePending(s.pendingSpills, pid) }
      val sFree = transitionToFree(sRem, pid)
      val sDisk =
        if (not(succeeded)) sFree
        else {
          val dp: DiskPage = { branch: ps.branch, imgMode: ps.imgMode, corrupt: false }
          val nextPages = sFree.diskPages.put(ps.key, dp)
          val writeCkpt = ps.hasCkpt and (ps.replaceCkpt or not(sFree.diskCkpts.keys().contains(ps.key)))
          val nextCkpts =
            if (writeCkpt) {
              val dc: DiskCkpt = {
                branch: ps.branch, imgMode: ps.imgMode, exactMode: ps.ckptExact,
                tokenPos: ps.ckptPos, version: ps.ckptVersion, corrupt: false,
              }
              sFree.diskCkpts.put(ps.key, dc)
            } else sFree.diskCkpts
          {
            ...sFree,
            diskPages: nextPages,
            diskCkpts: nextCkpts,
            upgradedCkpts: if (writeCkpt) sFree.upgradedCkpts.exclude(Set(ps.ckptId)) else sFree.upgradedCkpts,
            wit: noteWit(sFree.wit, "spill-completed-to-disk", true),
          }
        }
      val sFifo = tryAdmitFifoFront(sDisk)
      // TryFinalizeRetiringSegment if retiring segment is now completely free (kv_segment_controller.h:514)
      if (canFinalizeRetiring(sFifo)) finalizeRetiringSegment(sFifo, false, false) else sFifo
    }

  // ---- KvPagePool::CanonicalizeCompletedBlocks (kv_page_pool.h:624-640, 1216-1245) ----
  pure def canonicalizeBlocks(s: State, slot: int, maxBlocks: int): State = {
    val sl0 = s.slots.get(slot)
    if (not(sl0.active)) s
    else {
      val limit = minInt(minInt(sl0.tokenCount / PAGE_TOKENS, sl0.writtenTokens / PAGE_TOKENS), maxBlocks)
      val res = range(sl0.canonBlocks, limit).foldl({ st: s, changed: false }, (acc, b) => {
        val sl = acc.st.slots.get(slot)
        val localPid = sl.pageIds.nth(b)
        val parentId = if (b == 0) -1 else acc.st.pages.get(sl.pageIds.nth(b - 1)).node
        val key = makeBlockKey(sl.tenant, sl.branch, b, sl.imgMode)
        val existing = findNodeByKey(acc.st, key, parentId)
        if (existing >= 0) {
          val sPin = pinTreeNodeActive(acc.st, existing, true)
          val existPid = sPin.nodes.get(existing).pageId
          val newPids = sl.pageIds.replaceAt(b, existPid)
          val sSl = { ...sPin, slots: sPin.slots.set(slot, { ...sl, pageIds: newPids, canonBlocks: b + 1 }) }
          val sRel = releaseActivePage(sSl, localPid, false)
          { st: { ...sRel, wit: noteWit(sRel.wit, "dedup-canonical-block", true) }, changed: true }
        } else {
          val att = attachFullPageToTree(acc.st, localPid, parentId, key)
          val sSl = { ...att.st, slots: att.st.slots.set(slot, { ...sl, canonBlocks: b + 1 }) }
          { st: sSl, changed: acc.changed }
        }
      })
      if (res.changed) bindSlotPages(res.st, slot, res.st.slots.get(slot).pageIds, false).st
      else res.st
    }
  }

  // ---- Pause / Release slot helpers (paged_kv_coordinator.h:277-289) ----
  pure def pauseSlot(s: State, slot: int, keepInCache: bool): State = {
    val sl = s.slots.get(slot)
    if (not(sl.active)) s
    else {
      val sRel = releasePagesReverse(s, sl.pageIds, keepInCache)
      val sFlag = if (not(keepInCache)) { ...sRel, pruneRecheck: true } else sRel
      val sBound = bindSlotPages(sFlag, slot, [], false).st
      val slReset = { ...emptySlot(slot), hostShadowIds: sBound.slots.get(slot).hostShadowIds,
                      hostUsed: sBound.slots.get(slot).hostUsed, devPageIds: sBound.slots.get(slot).devPageIds }
      val sCleared = { ...sBound, slots: sBound.slots.set(slot, slReset) }
      val sNorm = if (activeSlotCount(sCleared) == 0) { ...sCleared, admitSeq: 0 } else sCleared
      val sPruned = if (not(keepInCache)) pruneOrphans(sNorm) else sNorm
      { ...sPruned, wit: noteWit(sPruned.wit, "lifo-paused", true) }
    }
  }

  // ---- Newest active slot (KvPagePool::NewestActiveSequence, kv_page_pool.h:846-858) ----
  pure def newestActiveSlot(s: State): int =
    SLOTS.fold(-1, (best, i) =>
      if (not(s.slots.get(i).active)) best
      else if (best < 0 or s.slots.get(i).admitOrder > s.slots.get(best).admitOrder) i
      else best
    )

  // ---- PagedKvCoordinator::AtCeiling (paged_kv_coordinator.h:461-474) ----
  pure def runAtCeiling(s: State, reqSlot: int, needPages: int, finalPages: int, allowPreempt: bool): {
    st: State, outcome: str
  } = {
    val s0 = s
    // H2 check: if finalPages > MAX_PAGES, no pause can ever let reqSlot fit!
    if (FIX_LIFO_MAX_POOL_CAP and finalPages > MAX_PAGES) {
      { st: { ...s0, wit: noteWit(s0.wit, "single-session-ceiling-no-pause", true) }, outcome: "SingleSessionCeiling" }
    } else {
      val res = range(0, NUM_SLOTS).foldl({ st: s0, outcome: "Pending" }, (acc, _) =>
        if (acc.outcome != "Pending") acc
        else if (not(allowPreempt) or activeSlotCount(acc.st) <= 1) { ...acc, outcome: "SingleSessionCeiling" }
        else {
          val victim = newestActiveSlot(acc.st)
          if (victim < 0) { ...acc, outcome: "SingleSessionCeiling" }
          else {
            val isNewest = SLOTS.forall(other => not(acc.st.slots.get(other).active) or
                                                 acc.st.slots.get(other).admitOrder <= acc.st.slots.get(victim).admitOrder)
            val sPaused = pauseSlot(acc.st, victim, true)
            val useless = finalPages > MAX_PAGES
            val sFlagged = { ...sPaused, badUselessPause: sPaused.badUselessPause or useless,
                             badLifo: sPaused.badLifo or not(isNewest) }
            if (victim == reqSlot) { st: sFlagged, outcome: "SelfPaused" }
            else if (allocatableFreePages(sFlagged) + coldCachedCount(sFlagged) >= needPages and
                     finalPages <= totalPagesOf(sFlagged)) {
              { st: sFlagged, outcome: "Ok" }
            } else { st: sFlagged, outcome: "Pending" }
          }
        }
      )
      if (res.outcome == "Pending") { st: res.st, outcome: "SingleSessionCeiling" } else res
    }
  }

  // ---- Actions ----

  pure val ADMIT_WAIT_KEY: BlockKey = makeBlockKey(policyTenant(0, 0, false), 0, 0, 0)
  pure val ADMIT_WAIT_NODE: TreeNode = {
    alive: true, proven: true, pageId: 0, parent: -1, key: ADMIT_WAIT_KEY,
    children: Set(), ckptId: 0, ckptPos: 0, tier: "Protected",
  }
  pure val ADMIT_WAIT_PAGE0: PageDesc = {
    st: "ColdCached", ref: 0, node: 0, partialLen: 0,
    kv: { written: PAGE_TOKENS, tenant: policyTenant(0, 0, false), branch: 0, blockIdx: 0, imgMode: 0 },
  }
  pure val ADMIT_WAIT_TAIL: TailCkpt = {
    id: 1, hasParentKey: true, parentKey: ADMIT_WAIT_KEY,
    tenant: policyTenant(0, 0, false), branch: 0, imgMode: 0, exactMode: false,
    tokens: 66, version: 1, charge: TAIL_BYTES,
    tailWrittenTenant: policyTenant(0, 0, false), tailWrittenBranch: 0, tailWrittenImgMode: 0,
  }

  // Initial reachable state for admit-partial (H1b): 2-block prefix B0 -> B1 where slot 0 pins B0 active
  // (ref=1) and B1 is ColdCached Protected with a tail checkpoint at 130 tokens; 4 pages free.
  pure val ADMIT_PARTIAL_B1_KEY: BlockKey = makeBlockKey(policyTenant(0, 0, false), 0, 1, 0)
  pure val ADMIT_PARTIAL_NODE0: TreeNode = {
    alive: true, proven: true, pageId: 0, parent: -1, key: ADMIT_WAIT_KEY,
    children: Set(1), ckptId: 0, ckptPos: 0, tier: "None",
  }
  pure val ADMIT_PARTIAL_NODE1: TreeNode = {
    alive: true, proven: true, pageId: 1, parent: 0, key: ADMIT_PARTIAL_B1_KEY,
    children: Set(), ckptId: 1, ckptPos: 128, tier: "Protected",
  }
  pure val ADMIT_PARTIAL_PAGE0: PageDesc = {
    st: "Active", ref: 1, node: 0, partialLen: 0,
    kv: { written: PAGE_TOKENS, tenant: policyTenant(0, 0, false), branch: 0, blockIdx: 0, imgMode: 0 },
  }
  pure val ADMIT_PARTIAL_PAGE1: PageDesc = {
    st: "ColdCached", ref: 0, node: 1, partialLen: 0,
    kv: { written: PAGE_TOKENS, tenant: policyTenant(0, 0, false), branch: 0, blockIdx: 1, imgMode: 0 },
  }
  pure val ADMIT_PARTIAL_GRID1: GridCkpt = {
    tenant: policyTenant(0, 0, false), branch: 0, imgMode: 0, exactMode: false, tokenPos: 128, version: 1,
  }
  pure val ADMIT_PARTIAL_TAIL: TailCkpt = {
    id: 1, hasParentKey: true, parentKey: ADMIT_PARTIAL_B1_KEY,
    tenant: policyTenant(0, 0, false), branch: 0, imgMode: 0, exactMode: false,
    tokens: 130, version: 1, charge: TAIL_BYTES,
    tailWrittenTenant: policyTenant(0, 0, false), tailWrittenBranch: 0, tailWrittenImgMode: 0,
  }
  pure val ADMIT_PARTIAL_SLOT0: SlotEntry = {
    active: true, seqId: 1, admitOrder: 1,
    tenant: policyTenant(0, 0, false), baseTenant: 0, policy: 0, exactMode: false, cacheCtrl: "auto",
    branch: 0, imgMode: 0, promptLen: 64, tokenCount: 64, writtenTokens: 64, matchedTokens: 0,
    pageIds: [0], canonBlocks: 1, partialTokens: 0,
    hostShadowIds: expectedDevTable(0, [0]), hostUsed: 1, devPageIds: expectedDevTable(0, [0]),
    bindDirty: false, historyLen: 64, restoredPos: 0, restoredTenant: -1, restoredBranch: -1, restoredImgMode: 0,
    overflowWritten: 0,
  }

  action init = all {
    st' = {
      allocSegs: MIN_SEGS,
      retiringSeg: -1,
      storageSegs: Set(0),
      tableSegs: Set(0),
      devTableSegs: Set(0),
      segFree: Map(0 -> (
        if (CONFIG == "admit-partial") [5, 4, 3, 2]
        else if (CONFIG == "admit-wait") [3, 2, 1]
        else initSegFreeList(0)
      )),
      pages: PAGE_IDS.mapBy(pid =>
        if (CONFIG == "admit-partial" and pid == 0) ADMIT_PARTIAL_PAGE0
        else if (CONFIG == "admit-partial" and pid == 1) ADMIT_PARTIAL_PAGE1
        else if (CONFIG == "admit-wait" and pid == 0) ADMIT_WAIT_PAGE0
        else if (pid < PAGES_PER_SEG) EMPTY_PAGE_FREE
        else EMPTY_PAGE_UNALLOC
      ),
      nodes: NODE_IDS.mapBy(nid =>
        if (CONFIG == "admit-partial" and nid == 0) ADMIT_PARTIAL_NODE0
        else if (CONFIG == "admit-partial" and nid == 1) ADMIT_PARTIAL_NODE1
        else if (CONFIG == "admit-wait" and nid == 0) ADMIT_WAIT_NODE
        else EMPTY_NODE
      ),
      probationLru: [],
      protectedLru: if (CONFIG == "admit-partial") [1] else if (CONFIG == "admit-wait") [0] else [],
      pendingSpills: Map(),
      leakedSpilling: Set(),
      diskPages: Map(),
      diskCkpts: Map(),
      gridCkpts: if (CONFIG == "admit-partial") Map(1 -> ADMIT_PARTIAL_GRID1) else Map(),
      gridLru: if (CONFIG == "admit-partial") [1] else [],
      upgradedCkpts: Set(),
      tailCkpts: if (CONFIG == "admit-partial") [ADMIT_PARTIAL_TAIL] else if (CONFIG == "admit-wait") [ADMIT_WAIT_TAIL] else [],
      evictedSincePrune: false,
      pruneRecheck: false,
      nextCkptId: if (CONFIG == "admit-partial") 1 else 0,
      nextTailId: if (CONFIG == "admit-wait" or CONFIG == "admit-partial") 1 else 0,
      bypassNonce: 0,
      admitSeq: if (CONFIG == "admit-partial") 1 else 0,
      slots: SLOTS.mapBy(i => if (CONFIG == "admit-partial" and i == 0) ADMIT_PARTIAL_SLOT0 else emptySlot(i)),
      fifoQ: EMPTY_FIFO,
      fifoActiveSeqs: 0,
      fifoPages: [],
      pressureCeiling: false,
      oomExpand: false,
      opensDone: 0,
      decodeSteps: 0,
      spillsDone: 0,
      shrinksDone: 0,
      forksDone: 0,
      faultsDone: 0,
      corruptsDone: 0,
      badTenantRead: false,
      badContentRead: false,
      badCheckpoint: false,
      badLifo: false,
      badUselessPause: false,
      badMissedPause: false,
      badCowOnDecode: false,
      badReloadLeak: false,
      badFreeOrder: false,
      badCkptCap: false,
      wit: Set(),
    }
  }

  // Action 1: Hy4FlashPagedKvManager::OpenSequence (hy4flash_paged_kv.h:349-374)
  // + PagedKvCoordinator::AdmitAndBind (paged_kv_coordinator.h:358-425)
  action openSeq(
    slot: int, branch: int, promptLen: int, baseTenant: int, policy: int,
    imgMode: int, cacheCtrl: str, exactMode: bool, allowHit: bool, injectRestoreFail: bool
  ): bool = all {
    st.opensDone < MAX_OPENS,
    not(st.slots.get(slot).active),
    not(st.slots.get(slot).bindDirty),
    ((CONFIG != "ckpt-cap" and CONFIG != "spill-reload") or slot == 0),
    // Symmetry reduction for TLC exhaustive checks (disabled during trace generation)
    (TRACK_WITNESSES or CONFIG != "core" or (
      not(baseTenant == 1 and policy == 1) and
      not(cacheCtrl == "bypass" and (baseTenant == 1 or policy == 1)) and
      (st.opensDone > 0 or (baseTenant == 0 and policy == 0 and cacheCtrl == "auto"))
    )),
    (not(TRACK_WITNESSES) or st.pendingSpills.keys() == Set()),
    // Canonical lowest-free-slot symmetry reduction for TLC speed
    SLOTS.forall(other => other >= slot or st.slots.get(other).active),
    st' = letSt(st, s0 => {
      val sInc = { ...s0, opensDone: s0.opensDone + 1 }
      val nextNonce = if (cacheCtrl == "bypass") sInc.bypassNonce + 1 else sInc.bypassNonce
      val effTenant =
        if (cacheCtrl == "bypass") bypassTenant(nextNonce)
        else policyTenant(baseTenant, policy, exactMode)
      val sTen = { ...sInc, bypassNonce: nextNonce }
      val effImgMode = if (promptLen >= IMG_END) imgMode else 0
      val canHit = allowHit and promptLen > 1 and cacheCtrl != "bypass" and cacheCtrl != "refresh"
      val totalPagesNeeded = pagesForTokens(promptLen)
      // Reload + Find (hy4flash_paged_kv.h:364-369)
      val sReloaded =
        if (canHit and ALLOW_SPILL and totalPagesNeeded <= MAX_PAGES)
          reloadSpilledPrefix(sTen, effTenant, branch, effImgMode, promptLen - 1)
        else sTen
      val found =
        if (canHit and totalPagesNeeded <= MAX_PAGES)
          findBestMatch(sReloaded, effTenant, branch, effImgMode, promptLen - 1, true)
        else { st: sReloaded, tokens: 0, gridId: 0, tailId: 0 }
      val s1 = found.st
      // AdmitAndBind (paged_kv_coordinator.h:358-425)
      if (totalPagesNeeded > MAX_PAGES) {
        { ...s1, wit: noteWit(s1.wit, "open-refused-capacity", true) }
      } else {
        val rawPlan1 = planPrefix(s1, effTenant, branch, effImgMode, found.tokens)
        val trunc1 = FIX_ADMIT_PRIVATE_UNMATCHED and rawPlan1.nodes.length() < found.tokens / PAGE_TOKENS
        val matchTok1 = if (trunc1) 0 else found.tokens
        val plan1 = if (trunc1) { nodes: [], pids: [], coldMatched: 0 } else rawPlan1
        val newNeed1 = totalPagesNeeded - plan1.nodes.length()
        val sExp1 = expandToFit(s1, newNeed1, plan1.coldMatched)
        val fifoBlocks1 = sExp1.fifoQ.present and activeSlotCount(sExp1) > 0
        val room1 = allocatableFreePages(sExp1) + maxInt(0, coldCachedCount(sExp1) - plan1.coldMatched)
        val canOpen1 = not(fifoBlocks1) and room1 >= newNeed1
        // If blocked and spills are pending: WaitForAdmissionSpills drains pending spills!
        val waitRes =
          if (not(canOpen1) and ALLOW_SPILL and spillingCount(sExp1) > 0) {
            val sDrained = sExp1.pendingSpills.keys().fold(sExp1, (cur, pid) => completeOneSpill(cur, pid, true))
            val rawPlan2 = planPrefix(sDrained, effTenant, branch, effImgMode, matchTok1)
            val trunc2 = FIX_ADMIT_PRIVATE_UNMATCHED and rawPlan2.nodes.length() < matchTok1 / PAGE_TOKENS
            val matchTok2 = if (trunc2) 0 else matchTok1
            val plan2 = if (trunc2) { nodes: [], pids: [], coldMatched: 0 } else rawPlan2
            val usePlan = if (FIX_ADMIT_MATCH_CHECK) plan2 else plan1
            val need2 = totalPagesNeeded - usePlan.nodes.length()
            val sExp2 = ensurePagesOrExpand(sDrained, need2, usePlan.coldMatched)
            val fifoBlocks2 = sExp2.fifoQ.present and activeSlotCount(sExp2) > 0
            val room2 = allocatableFreePages(sExp2) + maxInt(0, coldCachedCount(sExp2) - usePlan.coldMatched)
            { st: sExp2, ok: not(fifoBlocks2) and room2 >= need2, waited: true, matchTok: matchTok2 }
          } else { st: sExp1, ok: canOpen1, waited: false, matchTok: matchTok1 }
        if (not(waitRes.ok)) {
          { ...waitRes.st, wit: noteWit(waitRes.st.wit, "open-refused-busy", true) }
        } else {
          // KvPagePool::OpenSequence always recomputes PlanPrefix internally (kv_page_pool.h:311-335)
          val livePlan = planPrefix(waitRes.st, effTenant, branch, effImgMode, waitRes.matchTok)
          val liveNeed = totalPagesNeeded - livePlan.nodes.length()
          val liveRoom = allocatableFreePages(waitRes.st) + maxInt(0, coldCachedCount(waitRes.st) - livePlan.coldMatched)
          if (liveRoom < liveNeed) {
            waitRes.st
          } else {
            // Pin matched prefix nodes FIRST, then allocate fresh pages
            val sPinned = livePlan.nodes.foldl(waitRes.st, (cur, nid) => pinTreeNodeActive(cur, nid, true))
            val alloc = allocateUrgentPages(sPinned, liveNeed)
            if (alloc.pids.length() < liveNeed) alloc.st else {
            val allPids = livePlan.pids.concat(alloc.pids)
            val partialToks = promptLen % PAGE_TOKENS
            val sTailMeta =
              if (partialToks > 0) {
                val tailPid = allPids.nth(allPids.length() - 1)
                { ...alloc.st, pages: alloc.st.pages.set(tailPid, { ...alloc.st.pages.get(tailPid), partialLen: partialToks }) }
              } else alloc.st
            val newOrder = sTailMeta.admitSeq + 1
            // Check H1: did livePlan match all full blocks that waitRes.matchTok depends on?
            val reqFullBlocks = waitRes.matchTok / PAGE_TOKENS
            val prefixIntact = livePlan.nodes.length() >= reqFullBlocks
            val effMatched =
              if (FIX_ADMIT_MATCH_CHECK and not(prefixIntact)) 0
              else waitRes.matchTok
            // Attach + BindSlotPages
            val sBound = bindSlotPages(sTailMeta, slot, allPids, false).st
            // Restore checkpoint if effMatched > 0 (hy4flash_paged_kv.h:510-523)
            if (effMatched > 0 and injectRestoreFail) {
              // OpenRollback (paged_kv_coordinator.h:430-444): release with keep_in_cache=false, prune, detach!
              val sRoll1 = releasePagesReverse(sBound, allPids, false)
              val sRoll2 = pruneOrphans({ ...sRoll1, pruneRecheck: true })
              val sRoll3 = bindSlotPages(sRoll2, slot, [], false).st
              { ...sRoll3, wit: noteWit(sRoll3.wit, "open-restore-rollback", true) }
            } else {
              val gridPresent = found.gridId > 0 and sBound.gridCkpts.keys().contains(found.gridId)
              val tailFoundList = sBound.tailCkpts.foldl([], (acc, e) => if (e.id == found.tailId) acc.append(e) else acc)
              val tailPresent = found.tailId > 0 and tailFoundList.length() > 0
              val missingGrid = effMatched > 0 and found.tailId == 0 and not(gridPresent)
              if (missingGrid and not(FIX_ADMIT_MATCH_CHECK)) {
                // Unfixed H1 on grid ckpt: throws logic_error after admission!
                val sRoll1 = releasePagesReverse(sBound, allPids, false)
                val sRoll2 = bindSlotPages(sRoll1, slot, [], false).st
                { ...sRoll2, badCheckpoint: true }
              } else if (missingGrid and FIX_ADMIT_PRIVATE_UNMATCHED and livePlan.nodes.length() > 0) {
                // H1b fix (paged_kv_coordinator.h:412-422): release shared pages (keep_in_cache=true),
                // detach slot, and reopen cleanly with matched=0 private pages (or refuse busy).
                val sRel = releasePagesReverse(sBound, allPids, true)
                val sDet = bindSlotPages(sRel, slot, [], false).st
                val sExpP = ensurePagesOrExpand(sDet, totalPagesNeeded, 0)
                val roomP = allocatableFreePages(sExpP) + coldCachedCount(sExpP)
                if (roomP < totalPagesNeeded) {
                  { ...sExpP, wit: noteWit(sExpP.wit, "open-refused-busy", true) }
                } else {
                  val allocP = allocateUrgentPages(sExpP, totalPagesNeeded)
                  if (allocP.pids.length() < totalPagesNeeded) allocP.st
                  else {
                    val sTailP =
                      if (partialToks > 0) {
                        val tp = allocP.pids.nth(allocP.pids.length() - 1)
                        { ...allocP.st, pages: allocP.st.pages.set(tp, { ...allocP.st.pages.get(tp), partialLen: partialToks }) }
                      } else allocP.st
                    val sBindP = bindSlotPages(sTailP, slot, allocP.pids, false).st
                    val slOldP = sBindP.slots.get(slot)
                    val slPriv: SlotEntry = {
                      active: true, seqId: 1, admitOrder: newOrder,
                      tenant: effTenant, baseTenant: baseTenant, policy: policy,
                      exactMode: exactMode, cacheCtrl: cacheCtrl, branch: branch, imgMode: effImgMode,
                      promptLen: promptLen, tokenCount: promptLen, writtenTokens: 0, matchedTokens: 0,
                      pageIds: allocP.pids, canonBlocks: 0, partialTokens: partialToks,
                      hostShadowIds: slOldP.hostShadowIds, hostUsed: slOldP.hostUsed,
                      devPageIds: slOldP.devPageIds, bindDirty: slOldP.bindDirty,
                      historyLen: 0, restoredPos: 0, restoredTenant: -1, restoredBranch: -1, restoredImgMode: 0,
                      overflowWritten: 0,
                    }
                    { ...sBindP, admitSeq: newOrder, slots: sBindP.slots.set(slot, slPriv) }
                  }
                }
              } else {
                val finalMatched = if (missingGrid) 0 else effMatched
                // If tail checkpoint is restored, copy its partial rows into page[blocks]
                val sRestored =
                  if (finalMatched > 0 and found.tailId > 0 and tailPresent) {
                    val te = tailFoundList.nth(0)
                    val tailPageIdx = finalMatched / PAGE_TOKENS
                    val tailPid = allPids.nth(tailPageIdx)
                    val rem = finalMatched % PAGE_TOKENS
                    val kvTail: KvContent = {
                      written: rem, tenant: te.tailWrittenTenant, branch: te.tailWrittenBranch,
                      blockIdx: tailPageIdx, imgMode: te.tailWrittenImgMode,
                    }
                    val sCopy = {
                      ...sBound,
                      pages: sBound.pages.set(tailPid, { ...sBound.pages.get(tailPid), kv: kvTail }),
                      tailCkpts: touchTailById(sBound.tailCkpts, te.id),
                      wit: noteWit(sBound.wit, "restored-tail-ckpt", true),
                    }
                    sCopy
                  } else if (finalMatched > 0 and gridPresent) {
                    val sTouch = touchGridCkpt(sBound, found.gridId)
                    { ...sTouch, wit: noteWit(sTouch.wit, "restored-grid-ckpt", true) }
                  } else sBound
                // Verify EVERY full page [0..finalMatched/64) actually holds matching tenant/branch/imgMode KV!
                val badFullPages = range(0, finalMatched / PAGE_TOKENS).indices().exists(b => {
                  val kv = sRestored.pages.get(allPids.nth(b)).kv
                  kv.written < PAGE_TOKENS or kv.tenant != effTenant or
                  not(branchesAgreeAt(kv.branch, branch, b)) or
                  blockImageTag(kv.imgMode, b * PAGE_TOKENS, PAGE_TOKENS) != blockImageTag(effImgMode, b * PAGE_TOKENS, PAGE_TOKENS)
                })
                val restoredMeta =
                  if (finalMatched > 0 and found.tailId > 0 and tailPresent) {
                    val te = tailFoundList.nth(0)
                    { ten: te.tenant, br: te.branch, im: te.imgMode }
                  } else if (finalMatched > 0 and gridPresent) {
                    val gc = sRestored.gridCkpts.get(found.gridId)
                    { ten: gc.tenant, br: gc.branch, im: gc.imgMode }
                  } else { ten: -1, br: -1, im: 0 }
                val slOld = sRestored.slots.get(slot)
                val slNew: SlotEntry = {
                  active: true,
                  seqId: 1,
                  admitOrder: newOrder,
                  tenant: effTenant,
                  baseTenant: baseTenant,
                  policy: policy,
                  exactMode: exactMode,
                  cacheCtrl: cacheCtrl,
                  branch: branch,
                  imgMode: effImgMode,
                  promptLen: promptLen,
                  tokenCount: promptLen,
                  writtenTokens: finalMatched,
                  matchedTokens: finalMatched,
                  pageIds: allPids,
                  canonBlocks: livePlan.nodes.length(),
                  partialTokens: partialToks,
                  hostShadowIds: slOld.hostShadowIds,
                  hostUsed: slOld.hostUsed,
                  devPageIds: slOld.devPageIds,
                  bindDirty: slOld.bindDirty,
                  historyLen: finalMatched,
                  restoredPos: finalMatched,
                  restoredTenant: restoredMeta.ten,
                  restoredBranch: restoredMeta.br,
                  restoredImgMode: restoredMeta.im,
                  overflowWritten: 0,
                }
                {
                  ...sRestored,
                  admitSeq: newOrder,
                  slots: sRestored.slots.set(slot, slNew),
                  badTenantRead: sRestored.badTenantRead or (finalMatched > 0 and (badFullPages or restoredMeta.ten != effTenant)),
                  badContentRead: sRestored.badContentRead or badFullPages,
                  wit: noteWit(sRestored.wit, "admit-wait-fallback", waitRes.waited and not(prefixIntact) and finalMatched == 0),
                }
              }
            }
            }
          }
        }
      }
    }),
  }

  // Action 2: Prefill write + MarkWrittenTokens + CanonicalizeCompletedBlocks
  // (paged_kv_coordinator.h:158-167, hy4flash_backend.h:471-472)
  action prefillWrite(slot: int, targetTokens: int, doCanon: bool): bool = all {
    st.slots.get(slot).active,
    not(st.slots.get(slot).bindDirty),
    targetTokens > st.slots.get(slot).writtenTokens,
    targetTokens <= st.slots.get(slot).promptLen,
    st' = letSt(st, s0 => {
      val sl = s0.slots.get(slot)
      // Write KV rows [writtenTokens .. targetTokens) into the slot's pages
      val firstPage = sl.writtenTokens / PAGE_TOKENS
      val lastPage = (targetTokens - 1) / PAGE_TOKENS
      val trueTen = if (sl.cacheCtrl == "bypass") sl.tenant else sl.baseTenant * 4 + sl.policy * 2 + (if (sl.exactMode) 1 else 0)
      val sWritten = range(firstPage, lastPage + 1).foldl(s0, (cur, b) => {
        val pid = sl.pageIds.nth(b)
        val p = cur.pages.get(pid)
        val rowEnd = minInt(PAGE_TOKENS, targetTokens - b * PAGE_TOKENS)
        val kvNew: KvContent = {
          written: maxInt(if (p.kv.tenant == trueTen and p.kv.blockIdx == b) p.kv.written else 0, rowEnd),
          tenant: trueTen,
          branch: sl.branch,
          blockIdx: b,
          imgMode: sl.imgMode,
        }
        { ...cur, pages: cur.pages.set(pid, { ...p, kv: kvNew }) }
      })
      val slUpd = { ...sWritten.slots.get(slot), writtenTokens: targetTokens, historyLen: targetTokens }
      val sMark = { ...sWritten, slots: sWritten.slots.set(slot, slUpd) }
      if (doCanon and sl.cacheCtrl != "bypass") canonicalizeBlocks(sMark, slot, sl.tokenCount / PAGE_TOKENS)
      else sMark
    }),
  }

  // Action 3: Hy4FlashPagedKvManager::CaptureCheckpoint (hy4flash_paged_kv.h:392-417, 449-467)
  action captureCheckpoint(slot: int): bool = all {
    st.slots.get(slot).active,
    not(st.slots.get(slot).bindDirty),
    st.slots.get(slot).writtenTokens > 0,
    st.slots.get(slot).cacheCtrl != "bypass",
    st' = letSt(st, s0 => {
      val sl = s0.slots.get(slot)
      val n = sl.writtenTokens
      val blocks = n / PAGE_TOKENS
      val rem = n % PAGE_TOKENS
      val refresh = sl.cacheCtrl == "refresh"
      val exactBlocked = sl.exactMode and n < sl.tokenCount
      val safePos = prefixSafe(n, sl.imgMode)
      val histOk = sl.historyLen == n
      val parentCanonical = blocks == 0 or blocks <= sl.canonBlocks
      if (exactBlocked or not(safePos) or not(histOk) or not(parentCanonical)) {
        { ...s0, wit: noteWit(s0.wit, "ckpt-refused-unsafe", not(safePos) or exactBlocked) }
      } else {
        val sPruned = pruneOrphans(s0)
        if (rem > 0) {
          // CaptureTail (hy4flash_paged_kv.h:449-467)
          val hasParent = blocks > 0
          val parentKey = if (hasParent) sPruned.nodes.get(sPruned.pages.get(sl.pageIds.nth(blocks - 1)).node).key else EMPTY_KEY
          val priorList = sPruned.tailCkpts.foldl([], (acc, e) =>
            if (e.tenant == sl.tenant and e.tokens == n and branchesAgreePrefix(e.branch, sl.branch, n) and
                blockImageTag(e.imgMode, blocks * PAGE_TOKENS, rem) == blockImageTag(sl.imgMode, blocks * PAGE_TOKENS, rem) and
                (not(hasParent) or (e.hasParentKey and e.parentKey == parentKey)))
              acc.append(e)
            else acc
          )
          if (priorList.length() > 0 and (not(refresh) or priorList.nth(0).version >= 2)) {
            { ...sPruned, tailCkpts: touchTailById(sPruned.tailCkpts, priorList.nth(0).id) }
          } else {
            val sRmPrior = if (priorList.length() > 0) { ...sPruned, tailCkpts: removeTailById(sPruned.tailCkpts, priorList.nth(0).id) } else sPruned
            val tailBudget = maxInt(CACHE_BUDGET, TAIL_BUDGET_FLOOR)
            val sEv = evictFor(sRmPrior, TAIL_BYTES, tailBudget, false, 0)
            val tid = sEv.nextTailId + 1
            val tailKv = sEv.pages.get(sl.pageIds.nth(blocks)).kv
            val newTail: TailCkpt = {
              id: tid,
              hasParentKey: hasParent,
              parentKey: parentKey,
              tenant: sl.tenant,
              branch: sl.branch,
              imgMode: sl.imgMode,
              exactMode: sl.exactMode,
              tokens: n,
              version: if (refresh) 2 else 1,
              charge: TAIL_BYTES,
              tailWrittenTenant: tailKv.tenant,
              tailWrittenBranch: tailKv.branch,
              tailWrittenImgMode: tailKv.imgMode,
            }
            {
              ...sEv,
              nextTailId: tid,
              tailCkpts: [newTail].concat(sEv.tailCkpts),
              wit: noteWit(sEv.wit, "captured-tail-ckpt", true),
            }
          }
        } else {
          // Grid checkpoint at block boundary (hy4flash_paged_kv.h:403-416)
          val nid = sPruned.pages.get(sl.pageIds.nth(blocks - 1)).node
          val node = sPruned.nodes.get(nid)
          val prevCid = node.ckptId
          if (prevCid > 0 and sPruned.gridCkpts.keys().contains(prevCid) and
              (not(refresh) or sPruned.gridCkpts.get(prevCid).version >= 2)) {
            sPruned
          } else {
            val newCid = sPruned.nextCkptId + 1
            val payload: GridCkpt = {
              tenant: sl.tenant, branch: sl.branch, imgMode: sl.imgMode,
              exactMode: sl.exactMode, tokenPos: n, version: if (refresh) 2 else 1,
            }
            val stored = storeGridCkpt({ ...sPruned, nextCkptId: newCid }, newCid, payload, false, 0)
            val sAtt = {
              ...stored.st,
              nodes: stored.st.nodes.set(nid, { ...stored.st.nodes.get(nid), ckptId: newCid, ckptPos: n }),
            }
            val sEr = if (prevCid > 0) eraseGridCkpt(sAtt, prevCid) else sAtt
            val sUpg = if (refresh and ALLOW_SPILL) { ...sEr, upgradedCkpts: sEr.upgradedCkpts.union(Set(newCid)) } else sEr
            { ...sUpg, wit: noteWit(sUpg.wit, if (refresh) "captured-grid-refresh" else "captured-grid-ckpt", true) }
          }
        }
      }
    }),
  }

  // Action 4: EnsureCapacityForStep + CommitDecodeTokens (paged_kv_coordinator.h:213-273)
  action decodeStep(slot: int, addTokens: int, allowPreempt: bool): bool = all {
    st.decodeSteps < MAX_DECODE_STEPS,
    st.slots.get(slot).active,
    not(st.slots.get(slot).bindDirty),
    st.slots.get(slot).writtenTokens == st.slots.get(slot).tokenCount,
    addTokens > 0,
    addTokens <= PAGE_TOKENS,
    st' = letSt(st, s0 => {
      val sStep = { ...s0, decodeSteps: s0.decodeSteps + 1 }
      val sl = sStep.slots.get(slot)
      val prevTokens = sl.tokenCount
      val prevPages = sl.pageIds.length()
      val nextTokens = prevTokens + addTokens
      val finalPages = pagesForTokens(nextTokens)
      val tailShared = sl.partialTokens > 0 and (
        sStep.pages.get(sl.pageIds.nth(prevPages - 1)).ref > 1 or
        sStep.pages.get(sl.pageIds.nth(prevPages - 1)).node >= 0
      )
      val needPages = (if (tailShared) 1 else 0) + maxInt(0, finalPages - prevPages)
      // 1. EnsureCapacityForStep (paged_kv_coordinator.h:213-231): check MaxTotalPages BEFORE ExpandIfLow
      val capRes =
        if (needPages == 0) { st: sStep, outcome: "Ok" }
        else if (FIX_LIFO_MAX_POOL_CAP and finalPages > MAX_PAGES) {
          { st: { ...sStep, wit: noteWit(sStep.wit, "single-session-ceiling-no-pause", true) }, outcome: "SingleSessionCeiling" }
        } else {
          val sExp0 = expandToFit(sStep, needPages, 0)
          val fits0 = allocatableFreePages(sExp0) + coldCachedCount(sExp0) >= needPages and finalPages <= totalPagesOf(sExp0)
          val sExp =
            if (not(fits0) and ALLOW_SPILL and spillingCount(sExp0) > 0) {
              val sDr = sExp0.pendingSpills.keys().fold(sExp0, (cur, pid) => completeOneSpill(cur, pid, true))
              ensurePagesOrExpand(sDr, needPages, 0)
            } else sExp0
          val fitsNow = allocatableFreePages(sExp) + coldCachedCount(sExp) >= needPages and finalPages <= totalPagesOf(sExp)
          if (fitsNow) { st: sExp, outcome: "Ok" }
          else runAtCeiling(sExp, slot, needPages, finalPages, allowPreempt)
        }
      if (capRes.outcome != "Ok") {
        // Check that SingleSessionCeiling was not returned while a fittable slot could pause a peer
        val missed = capRes.outcome == "SingleSessionCeiling" and allowPreempt and
                     activeSlotCount(capRes.st) > 1 and finalPages <= totalPagesOf(capRes.st)
        { ...capRes.st, badMissedPause: capRes.st.badMissedPause or missed }
      } else {
        // 2. MakeTailPrivate if tail was shared (hy4flash_paged_kv.h:378-388)
        val sPriv =
          if (tailShared) {
            val allocCow = allocateUrgentPages(capRes.st, 1)
            val cowPid = allocCow.pids.nth(0)
            val oldTail = allocCow.st.slots.get(slot).pageIds.nth(prevPages - 1)
            val srcKv = allocCow.st.pages.get(oldTail).kv
            val sCopy = {
              ...allocCow.st,
              pages: allocCow.st.pages.set(cowPid, { ...allocCow.st.pages.get(cowPid), partialLen: sl.partialTokens, kv: srcKv }),
            }
            val newPids = sCopy.slots.get(slot).pageIds.replaceAt(prevPages - 1, cowPid)
            val sSwap = { ...sCopy, slots: sCopy.slots.set(slot, { ...sCopy.slots.get(slot), pageIds: newPids }) }
            val sRelOld = releaseActivePage(sSwap, oldTail, true)
            bindSlotPages(sRelOld, slot, newPids, false).st
          } else capRes.st
        // 3. CommitDecodeTokens (paged_kv_coordinator.h:233-273)
        val sl1 = sPriv.slots.get(slot)
        val extraPages = finalPages - prevPages
        // Check Hy4FlashPagedKvPolicy::OnDecodeCowCopy guard: tail must be private before decode write!
        val tailStillShared = sl1.partialTokens > 0 and sPriv.pages.get(sl1.pageIds.nth(prevPages - 1)).ref > 1
        if (tailStillShared) {
          { ...sPriv, badCowOnDecode: true }
        } else {
          val allocNew = if (extraPages > 0) allocateUrgentPages(sPriv, extraPages) else { st: sPriv, pids: [] }
          val allPids = sl1.pageIds.concat(allocNew.pids)
          val newPartial = nextTokens % PAGE_TOKENS
          // Write tail rows + copy overflow to new page
          val sKv = range(prevPages - (if (sl1.partialTokens > 0) 1 else 0), finalPages).foldl(allocNew.st, (cur, b) => {
            val pid = allPids.nth(b)
            val p = cur.pages.get(pid)
            val rowEnd = minInt(PAGE_TOKENS, nextTokens - b * PAGE_TOKENS)
            val kvNew: KvContent = { written: rowEnd, tenant: sl1.tenant, branch: sl1.branch, blockIdx: b, imgMode: sl1.imgMode }
            { ...cur, pages: cur.pages.set(pid, { ...p, partialLen: if (b == finalPages - 1 and newPartial > 0) newPartial else 0, kv: kvNew }) }
          })
          val sl2 = {
            ...sKv.slots.get(slot),
            tokenCount: nextTokens,
            writtenTokens: nextTokens,
            historyLen: nextTokens,
            pageIds: allPids,
            partialTokens: newPartial,
          }
          val sUpd = { ...sKv, slots: sKv.slots.set(slot, sl2) }
          // Canonicalize newly completed block AFTER overflow copy (paged_kv_coordinator.h:269-272)
          val sCanon =
            if (sl1.cacheCtrl != "bypass" and (nextTokens / PAGE_TOKENS) > (prevTokens / PAGE_TOKENS))
              canonicalizeBlocks(sUpd, slot, nextTokens / PAGE_TOKENS)
            else sUpd
          // kBindOnGrowthOnly: bind on growth or dedup (paged_kv_coordinator.h:268-273)
          val sBound =
            if (finalPages != prevPages) bindSlotPages(sCanon, slot, sCanon.slots.get(slot).pageIds, false).st
            else sCanon
          { ...sBound, wit: noteWit(sBound.wit, "decode-crossed-page", finalPages > prevPages) }
        }
      }
    }),
  }

  // Action 5: Fork an active sequence onto a free slot (kv_page_pool.h:421-445)
  action forkSeq(srcSlot: int, dstSlot: int): bool = all {
    ALLOW_FORK,
    st.forksDone < (if (TRACK_WITNESSES) 2 else 1),
    srcSlot != dstSlot,
    st.slots.get(srcSlot).active,
    not(st.slots.get(srcSlot).bindDirty),
    not(st.slots.get(dstSlot).active),
    not(st.slots.get(dstSlot).bindDirty),
    // ForkSequence requires all full blocks canonicalized (kv_page_pool.h:428)
    st.slots.get(srcSlot).canonBlocks == st.slots.get(srcSlot).tokenCount / PAGE_TOKENS,
    st' = letSt(st, s0 => {
      val src = s0.slots.get(srcSlot)
      // Increment active_ref on every page and promote indexed nodes
      val sRef = src.pageIds.foldl(s0, (cur, pid) => {
        val p = cur.pages.get(pid)
        val c1 = { ...cur, pages: cur.pages.set(pid, { ...p, ref: p.ref + 1 }) }
        if (p.node >= 0) promoteNode(c1, p.node) else c1
      })
      val newOrder = sRef.admitSeq + 1
      val dstOld = sRef.slots.get(dstSlot)
      val dstNew: SlotEntry = {
        ...src,
        seqId: 1,
        admitOrder: newOrder,
        hostShadowIds: dstOld.hostShadowIds,
        hostUsed: dstOld.hostUsed,
        devPageIds: dstOld.devPageIds,
        bindDirty: false,
      }
      val sIns = { ...sRef, admitSeq: newOrder, forksDone: sRef.forksDone + 1, slots: sRef.slots.set(dstSlot, dstNew) }
      val sBound = bindSlotPages(sIns, dstSlot, src.pageIds, false).st
      { ...sBound, wit: noteWit(sBound.wit, "forked-sequence", true) }
    }),
  }

  // Action 6: Hy4FlashPagedKvManager::ReleaseSequence (paged_kv_coordinator.h:282-288)
  action releaseSeq(slot: int, keepInCache: bool): bool = all {
    st.slots.get(slot).active,
    not(st.slots.get(slot).bindDirty),
    (CONFIG != "admit-partial" or slot != 0),
    st' = letSt(st, s0 => {
      val sl = s0.slots.get(slot)
      val sRel = releasePagesReverse(s0, sl.pageIds, keepInCache)
      val sFlag = if (not(keepInCache)) { ...sRel, pruneRecheck: true } else sRel
      val sBound = bindSlotPages(sFlag, slot, [], false).st
      val slReset = { ...emptySlot(slot), hostShadowIds: sBound.slots.get(slot).hostShadowIds,
                      hostUsed: sBound.slots.get(slot).hostUsed, devPageIds: sBound.slots.get(slot).devPageIds }
      val sClr = { ...sBound, slots: sBound.slots.set(slot, slReset) }
      val sNorm = if (activeSlotCount(sClr) == 0) { ...sClr, admitSeq: 0 } else sClr
      pruneOrphans(sNorm)
    }),
  }

  // Action 7: Release FIFO-admitted sequence (only in admit-wait config)
  action releaseFifoSeq: bool = all {
    ALLOW_FIFO_QUEUE,
    st.fifoActiveSeqs > 0,
    st' = letSt(st, s0 => {
      val sRel = releasePagesReverse(s0, s0.fifoPages, false)
      { ...sRel, fifoActiveSeqs: 0, fifoPages: [] }
    }),
  }

  // Action 8: Submit a 2-page queued request to FifoAdmissionController (admit-wait config, exercises H1!)
  action queueFifoReq(baseTenant: int, branch: int): bool = all {
    ALLOW_FIFO_QUEUE,
    not(st.fifoQ.present),
    st.fifoActiveSeqs == 0,
    spillingCount(st) > 0,
    allocatableFreePages(st) + coldCachedCount(st) < 2,
    st' = {
      ...st,
      fifoQ: {
        present: true, reqId: 50, tenant: policyTenant(baseTenant, 0, false),
        branch: branch, promptLen: 2 * PAGE_TOKENS, imgMode: 0,
      },
    },
  }

  // Action 9: Hy4FlashPagedKvManager::SpillColdPages (paged_kv_coordinator.h:290-292, kv_segment_controller.h:535-550)
  pure def spillOneCold(s0: State, injectReadFail: bool): State = {
    val ev = evictOneColdLeaf(s0, true)
    if (not(ev.evicted)) s0
    else {
      val sCount = { ...ev.st, faultsDone: ev.st.faultsDone + (if (injectReadFail) 1 else 0) }
      val hasCkpt = ev.ckptId > 0 and sCount.gridCkpts.keys().contains(ev.ckptId)
      if (injectReadFail) {
        // KvSpillWriter::Evicted catch (kv_spill_policy.h:119-121): returns page to Free & reclaims ckpt!
        val sBack = transitionToFree(sCount, ev.pid)
        val sRecl = if (ev.ckptId > 0) eraseGridCkpt(sBack, ev.ckptId) else sBack
        { ...sRecl, wit: noteWit(sRecl.wit, "spill-read-fail-recovered", true) }
      } else {
        val ckptInfo =
          if (hasCkpt) {
            val gc = sCount.gridCkpts.get(ev.ckptId)
            { exact: gc.exactMode, pos: gc.tokenPos, ver: gc.version, rep: sCount.upgradedCkpts.contains(ev.ckptId) }
          } else { exact: false, pos: 0, ver: 0, rep: false }
        val ps: PendingSpill = {
          key: ev.key, branch: ev.kv.branch, imgMode: ev.kv.imgMode,
          hasCkpt: hasCkpt, ckptId: ev.ckptId, ckptExact: ckptInfo.exact,
          ckptPos: ckptInfo.pos, ckptVersion: ckptInfo.ver, replaceCkpt: ckptInfo.rep,
        }
        val sPend = { ...sCount, pendingSpills: sCount.pendingSpills.put(ev.pid, ps) }
        val sRecl = if (ev.ckptId > 0) eraseGridCkpt(sPend, ev.ckptId) else sPend
        { ...sRecl, wit: noteWit(sRecl.wit, "spill-enqueued", true) }
      }
    }
  }

  action spillCold(injectReadFail: bool): bool = all {
    ALLOW_SPILL,
    st.spillsDone < (if (CONFIG == "admit-wait" or CONFIG == "admit-partial") 1 else 2),
    (not(TRACK_WITNESSES) or st.pendingSpills.keys() == Set()),
    (if (CONFIG == "admit-wait" or CONFIG == "admit-partial") st.probationLru.length() > 0 else (st.probationLru.length() > 0 or st.protectedLru.length() > 0)),
    (not(injectReadFail) or (ALLOW_FAULT_INJECT and st.faultsDone < 1)),
    st' = letSt({ ...st, spillsDone: st.spillsDone + 1 }, s0 =>
      if (CONFIG == "admit-partial")
        range(0, 4).foldl(s0, (cur, _) => if (cur.probationLru.length() > 0) spillOneCold(cur, false) else cur)
      else if (CONFIG == "admit-wait")
        range(0, 3).foldl(s0, (cur, _) => if (cur.probationLru.length() > 0) spillOneCold(cur, false) else cur)
      else spillOneCold(s0, injectReadFail)
    ),
  }

  // Action 10: Complete a pending SSD spill (DrainSpillCompletions)
  action completeSpill(pid: int): bool = all {
    ALLOW_SPILL,
    st.pendingSpills.keys().contains(pid),
    st' = completeOneSpill(st, pid, true),
  }

  // Action 11a/11b: Disk corruption on SSD (.kvp or .gdp bitflip)
  action corruptDiskPage(key: BlockKey): bool = all {
    ALLOW_CORRUPT_DISK,
    st.corruptsDone < (if (TRACK_WITNESSES) 2 else 1),
    st.diskPages.keys().contains(key),
    not(st.diskPages.get(key).corrupt),
    st' = { ...st, corruptsDone: st.corruptsDone + 1, diskPages: st.diskPages.set(key, { ...st.diskPages.get(key), corrupt: true }) },
  }

  action corruptDiskCkpt(key: BlockKey): bool = all {
    ALLOW_CORRUPT_DISK,
    st.corruptsDone < (if (TRACK_WITNESSES) 2 else 1),
    st.diskCkpts.keys().contains(key),
    not(st.diskCkpts.get(key).corrupt),
    st' = { ...st, corruptsDone: st.corruptsDone + 1, diskCkpts: st.diskCkpts.set(key, { ...st.diskCkpts.get(key), corrupt: true }) },
  }

  // Action 12: KvSegmentController::ShrinkTailSegmentNow (kv_segment_controller.h:443-470)
  action shrinkTail(allowSpillCold: bool, injectBindFail: bool, injectFreeFail: bool, injectTableFail: bool): bool = all {
    ALLOW_SHRINK,
    st.shrinksDone < 2,
    (not(TRACK_WITNESSES) or st.pendingSpills.keys() == Set()),
    (not(injectBindFail) and not(injectFreeFail) and not(injectTableFail)) or
      (ALLOW_FAULT_INJECT and st.faultsDone < 1 and
       not(injectBindFail and injectFreeFail) and
       not(injectBindFail and injectTableFail) and
       not(injectFreeFail and injectTableFail)),
    canShrinkTailSegment(st) or canFinalizeRetiring(st),
    st' = letSt(st, s0 => {
      val sCnt = {
        ...s0,
        shrinksDone: s0.shrinksDone + 1,
        faultsDone: s0.faultsDone + (if (injectBindFail or injectFreeFail or injectTableFail) 1 else 0),
      }
      if (canFinalizeRetiring(sCnt)) {
        finalizeRetiringSegment(sCnt, injectFreeFail, injectTableFail)
      } else {
        val tailSeg = sCnt.allocSegs - 1
        val segStart = tailSeg * PAGES_PER_SEG
        val segEnd = segStart + PAGES_PER_SEG
        val sRet = { ...sCnt, retiringSeg: tailSeg }
        // Step 1: Evict all ColdCached pages in tail segment (and their subtrees, matching EvictColdSubtree)
        val evRes = range(segStart, segEnd).foldl({ st: sRet, pending: [] }, (acc, pid) =>
          if (acc.st.pages.get(pid).st != "ColdCached") acc
          else {
            val nid = acc.st.pages.get(pid).node
            val n = acc.st.nodes.get(nid)
            // Post-order detach cold children first (kv_page_pool_segments.h:168-198)
            val childRes = n.children.fold({ st: acc.st, pending: acc.pending }, (cAcc, cid) => {
              val cn = cAcc.st.nodes.get(cid)
              val cpid = cn.pageId
              val ckv = cAcc.st.pages.get(cpid).kv
              val ckey = cn.key
              val cDoSpill = segOfPage(cpid) == tailSeg and allowSpillCold and ALLOW_SPILL
              val detC = detachColdLeafNode(cAcc.st, cid, not(cDoSpill))
              val cs1 = { ...detC.st, evictedSincePrune: true }
              if (not(cDoSpill)) {
                { ...cAcc, st: transitionToFree(cs1, cpid) }
              } else {
                val cp = cs1.pages.get(cpid)
                val cs2 = { ...cs1, pages: cs1.pages.set(cpid, { ...cp, st: "Spilling", ref: 0, node: -1, partialLen: 0 }) }
                val cHasCkpt = detC.ckptId > 0 and cs2.gridCkpts.keys().contains(detC.ckptId)
                val cgc = if (cHasCkpt) cs2.gridCkpts.get(detC.ckptId) else { tenant: 0, branch: 0, imgMode: 0, exactMode: false, tokenPos: 0, version: 0 }
                val cps: PendingSpill = {
                  key: ckey, branch: ckv.branch, imgMode: ckv.imgMode,
                  hasCkpt: cHasCkpt, ckptId: detC.ckptId, ckptExact: cgc.exactMode,
                  ckptPos: cgc.tokenPos, ckptVersion: cgc.version, replaceCkpt: cs2.upgradedCkpts.contains(detC.ckptId),
                }
                { st: cs2, pending: cAcc.pending.append({ pid: cpid, ps: cps, ckptId: detC.ckptId }) }
              }
            })
            val sLeafFirst = childRes.st
            val kv = sLeafFirst.pages.get(pid).kv
            val key = sLeafFirst.nodes.get(nid).key
            val doSpill = allowSpillCold and ALLOW_SPILL
            val det = detachColdLeafNode(sLeafFirst, nid, not(doSpill))
            val s1 = { ...det.st, evictedSincePrune: true }
            if (not(doSpill)) {
              { st: transitionToFree(s1, pid), pending: childRes.pending }
            } else {
              val p = s1.pages.get(pid)
              val s2 = { ...s1, pages: s1.pages.set(pid, { ...p, st: "Spilling", ref: 0, node: -1, partialLen: 0 }) }
              val hasCkpt = det.ckptId > 0 and s2.gridCkpts.keys().contains(det.ckptId)
              val gc = if (hasCkpt) s2.gridCkpts.get(det.ckptId) else { tenant: 0, branch: 0, imgMode: 0, exactMode: false, tokenPos: 0, version: 0 }
              val ps: PendingSpill = {
                key: key, branch: kv.branch, imgMode: kv.imgMode,
                hasCkpt: hasCkpt, ckptId: det.ckptId, ckptExact: gc.exactMode,
                ckptPos: gc.tokenPos, ckptVersion: gc.version, replaceCkpt: s2.upgradedCkpts.contains(det.ckptId),
              }
              { st: s2, pending: childRes.pending.append({ pid: pid, ps: ps, ckptId: det.ckptId }) }
            }
          }
        )
        // Step 2: Relocate every Active page in tail segment into segments < tailSeg
        val relRes = range(segStart, segEnd).foldl({ st: evRes.st, remapped: Set() }, (acc, srcPid) =>
          if (acc.st.pages.get(srcPid).st != "Active") acc
          else {
            val alloc = allocateUrgentPages(acc.st, 1)
            val dstPid = alloc.pids.nth(0)
            val srcPage = alloc.st.pages.get(srcPid)
            val sMovePage = { ...alloc.st, pages: alloc.st.pages.set(dstPid, srcPage) }
            val sMoveNode =
              if (srcPage.node >= 0) {
                val nd = sMovePage.nodes.get(srcPage.node)
                { ...sMovePage, nodes: sMovePage.nodes.set(srcPage.node, { ...nd, pageId: dstPid }) }
              } else sMovePage
            val slotRemap = SLOTS.fold({ st: sMoveNode, remapped: acc.remapped }, (sa, slIdx) => {
              val sl = sa.st.slots.get(slIdx)
              if (not(sl.active) or not(listContains(sl.pageIds, srcPid))) sa
              else {
                val newPids = sl.pageIds.foldl([], (ps, id) => ps.append(if (id == srcPid) dstPid else id))
                { st: { ...sa.st, slots: sa.st.slots.set(slIdx, { ...sl, pageIds: newPids }) }, remapped: sa.remapped.union(Set(slIdx)) }
              }
            })
            val sFreeSrc = transitionToFree(slotRemap.st, srcPid)
            { st: { ...sFreeSrc, wit: noteWit(sFreeSrc.wit, "shrink-relocated-active", true) }, remapped: slotRemap.remapped }
          }
        )
        // Step 3: RebindSequences BEFORE WriteEvictedPages (kv_segment_controller.h:460-465)
        // If BindSlotPages throws on one remapped slot, remaining remapped slots are also un-rebound (bindDirty).
        val bindRes = relRes.remapped.fold({ st: relRes.st, threw: false }, (ba, slIdx) =>
          if (ba.threw) {
            val sl = ba.st.slots.get(slIdx)
            { st: { ...ba.st, slots: ba.st.slots.set(slIdx, { ...sl, bindDirty: true }) }, threw: true }
          } else {
            val br = bindSlotPages(ba.st, slIdx, ba.st.slots.get(slIdx).pageIds, injectBindFail)
            { st: br.st, threw: br.threw }
          }
        )
        if (bindRes.threw) {
          // ReturnEnqueuedSpills + ReclaimEvicted on catch (kv_segment_controller.h:462-464)
          val sRetSpills = evRes.pending.foldl(bindRes.st, (cur, entry) => {
            val sF = transitionToFree(cur, entry.pid)
            if (entry.ckptId > 0) eraseGridCkpt(sF, entry.ckptId) else sF
          })
          { ...sRetSpills, wit: noteWit(sRetSpills.wit, "shrink-bind-fail", true) }
        } else {
          // Step 4: WriteEvictedPages + ReclaimEvicted
          val sEnq = evRes.pending.foldl(bindRes.st, (cur, entry) => {
            val sP = { ...cur, pendingSpills: cur.pendingSpills.put(entry.pid, entry.ps) }
            if (entry.ckptId > 0) eraseGridCkpt(sP, entry.ckptId) else sP
          })
          // Step 5: Finalize immediately if ready
          if (canFinalizeRetiring(sEnq)) finalizeRetiringSegment(sEnq, injectFreeFail, injectTableFail)
          else sEnq
        }
      }
    }),
  }

  // Action 13: Retry BindSlotPages on a dirty slot after a failed Upload (faults config, exercises H3!)
  action retryBind(slot: int): bool = all {
    ALLOW_FAULT_INJECT,
    st.slots.get(slot).active,
    st.slots.get(slot).bindDirty,
    st' = bindSlotPages(st, slot, st.slots.get(slot).pageIds, false).st,
  }

  // Action 14: Toggle host OOM for expand failure testing (lifo-cap config)
  action toggleOom: bool = all {
    ALLOW_EXPAND_FAIL,
    st' = { ...st, oomExpand: not(st.oomExpand) },
  }

  action rest: bool = all { st' = st }

  // ---- Step relation ----
  pure val PROMPT_LENS: Set[int] =
    if (TRACK_WITNESSES) Set(64, 66, 128)
    else if (CONFIG == "admit-partial") Set(130, 256)
    else if (CONFIG == "admit-wait") Set(67, 192)
    else if (CONFIG == "lifo-cap") Set(64, 128)
    else if (CONFIG == "faults") Set(64, 128)
    else if (CONFIG == "spill-reload") Set(66, 128)
    else if (CONFIG == "ckpt-cap") Set(64, 66)
    else Set(66, 128)

  pure val BRANCHES: Set[int] =
    if (TRACK_WITNESSES) Set(0, 1)
    else Set(0)

  pure val BASE_TENANTS: Set[int] =
    if (TRACK_WITNESSES or CONFIG == "core" or CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "ckpt-cap") Set(0, 1)
    else Set(0)

  pure val POLICIES: Set[int] =
    if (CONFIG == "core" or TRACK_WITNESSES) Set(0, 1)
    else Set(0)

  pure val IMG_MODES: Set[int] =
    if (ALLOW_IMAGES) Set(0, 1)
    else Set(0)

  pure val CACHE_CTRLS: Set[str] =
    if (TRACK_WITNESSES) Set("auto", "refresh", "bypass")
    else if (CONFIG == "core") Set("auto", "bypass")
    else if (CONFIG == "spill-reload") Set("auto", "refresh")
    else Set("auto")

  pure val EXACT_MODES: Set[bool] =
    if (ALLOW_EXACT) Set(false, true)
    else Set(false)

  action step = any {
    nondet slot = SLOTS.oneOf()
    nondet branch = BRANCHES.oneOf()
    nondet promptLen = PROMPT_LENS.oneOf()
    nondet baseTenant = BASE_TENANTS.oneOf()
    nondet policy = POLICIES.oneOf()
    nondet imgMode = IMG_MODES.oneOf()
    nondet cacheCtrl = CACHE_CTRLS.oneOf()
    nondet exactMode = EXACT_MODES.oneOf()
    nondet allowHit = Set(true).oneOf()
    nondet injectRestoreFail = (if (ALLOW_RESTORE_FAIL and (TRACK_WITNESSES or st.faultsDone < 1)) Set(false, true) else Set(false)).oneOf()
    openSeq(slot, branch, promptLen, baseTenant, policy, imgMode, cacheCtrl, exactMode, allowHit, injectRestoreFail),

    nondet slot = SLOTS.oneOf()
    nondet targetTokens = (
      if (TRACK_WITNESSES) Set(64, 66, 70, 128)
      else if (CONFIG == "admit-partial") Set(130, 256)
      else if (CONFIG == "admit-wait") Set(67, 192)
      else if (CONFIG == "spill-reload") Set(64, 66, 128)
      else if (CONFIG == "ckpt-cap") Set(64, 66)
      else if (CONFIG == "core") Set(64, 66, 128)
      else Set(64, 128)
    ).oneOf()
    nondet doCanon = (if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "ckpt-cap" or CONFIG == "spill-reload") Set(true) else Set(true, false)).oneOf()
    prefillWrite(slot, targetTokens, doCanon),

    nondet slot = SLOTS.oneOf()
    captureCheckpoint(slot),

    nondet slot = SLOTS.oneOf()
    nondet addTokens = (if (CONFIG == "lifo-cap") Set(1, 64) else Set(2)).oneOf()
    nondet allowPreempt = Set(true, false).oneOf()
    decodeStep(slot, addTokens, allowPreempt),

    nondet srcSlot = SLOTS.oneOf()
    nondet dstSlot = SLOTS.oneOf()
    forkSeq(srcSlot, dstSlot),

    nondet slot = SLOTS.oneOf()
    nondet keepInCache = (if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "spill-reload") Set(true) else Set(true, false)).oneOf()
    releaseSeq(slot, keepInCache),

    releaseFifoSeq,

    nondet baseTenant = (if (CONFIG == "admit-wait" or CONFIG == "admit-partial") Set(1) else BASE_TENANTS).oneOf()
    nondet branch = Set(0).oneOf()
    queueFifoReq(baseTenant, branch),

    nondet injectReadFail = (if (ALLOW_FAULT_INJECT) Set(false, true) else Set(false)).oneOf()
    spillCold(injectReadFail),

    all {
      st.pendingSpills.keys() != Set(),
      nondet pid = st.pendingSpills.keys().oneOf()
      completeSpill(pid),
    },

    all {
      st.diskPages.keys() != Set(),
      nondet key = st.diskPages.keys().oneOf()
      corruptDiskPage(key),
    },

    all {
      st.diskCkpts.keys() != Set(),
      nondet key = st.diskCkpts.keys().oneOf()
      corruptDiskCkpt(key),
    },

    nondet allowSpillCold = (if (ALLOW_SPILL) Set(false, true) else Set(false)).oneOf()
    nondet injectBindFail = (if (ALLOW_FAULT_INJECT) Set(false, true) else Set(false)).oneOf()
    nondet injectFreeFail = (if (ALLOW_FAULT_INJECT) Set(false, true) else Set(false)).oneOf()
    nondet injectTableFail = (if (ALLOW_FAULT_INJECT) Set(false, true) else Set(false)).oneOf()
    shrinkTail(allowSpillCold, injectBindFail, injectFreeFail, injectTableFail),

    nondet slot = SLOTS.oneOf()
    retryBind(slot),

    toggleOom,

    rest,
  }

  // ---- Safety Invariants ----

  // 1. Tenant isolation & KV content integrity:
  //    No slot or checkpoint restore can read pages or checkpoints belonging to a different
  //    effective tenant (baseTenant, policy, exactMode, or bypass nonce) or mismatched image/tokens.
  val tenantIsolation: bool = and {
    not(st.badTenantRead),
    not(st.badContentRead),
    SLOTS.forall(i => {
      val sl = st.slots.get(i)
      not(sl.active) or and {
        // Every canonical page in the slot's page table belongs to sl.tenant & matches sl.imgMode
        range(0, sl.canonBlocks).indices().forall(b => {
          val pid = sl.pageIds.nth(b)
          val nid = st.pages.get(pid).node
          nid >= 0 and st.nodes.get(nid).alive and
          st.nodes.get(nid).key == makeBlockKey(sl.tenant, sl.branch, b, sl.imgMode)
        }),
        // Every written page row matches sl's true tenant (baseTenant + policy + exactMode) and sl.branch
        range(0, sl.writtenTokens / PAGE_TOKENS).indices().forall(b => {
          val kv = st.pages.get(sl.pageIds.nth(b)).kv
          val expTen = if (sl.cacheCtrl == "bypass") sl.tenant else sl.baseTenant * 4 + sl.policy * 2 + (if (sl.exactMode) 1 else 0)
          kv.written == PAGE_TOKENS and kv.tenant == expTen and branchesAgreeAt(kv.branch, sl.branch, b)
        }),
        // Restored turn checkpoint matches effective tenant and image mode
        sl.restoredPos == 0 or (sl.restoredTenant == sl.tenant and branchesAgreePrefix(sl.restoredBranch, sl.branch, sl.restoredPos)),
      }
    }),
  }

  // 2. Page conservation & segment capacity budget:
  //    free + active + cold + spilling == allocSegs * PAGES_PER_SEG <= MAX_PAGES,
  //    and pool/storage/table segment sets stay coherent.
  val pageConservation: bool = and {
    st.allocSegs >= MIN_SEGS,
    st.allocSegs <= MAX_SEGS,
    totalPagesOf(st) <= MAX_PAGES,
    freeCount(st) + activeUniqueCount(st) + coldCachedCount(st) + spillingCount(st) == totalPagesOf(st),
    st.storageSegs == 0.to(st.allocSegs - 1),
    st.tableSegs == st.storageSegs,
    st.devTableSegs == st.storageSegs,
    range(0, st.allocSegs).indices().forall(seg => {
      val fl = st.segFree.get(seg)
      fl.length() == segCountInState(st, seg, "Free") and
      fl.indices().forall(i => {
        val pid = fl.nth(i)
        segOfPage(pid) == seg and st.pages.get(pid).st == "Free" and
        fl.indices().forall(j => j == i or fl.nth(j) != pid)
      })
    }),
  }

  // 3. Reference count exactness:
  //    Every physical page's active_ref equals the exact number of active slot + FIFO page-table references.
  pure def computedRefs(s: State, pid: int): int =
    SLOTS.fold(0, (acc, i) => {
      val sl = s.slots.get(i)
      if (sl.active and listContains(sl.pageIds, pid)) acc + 1 else acc
    }) + (if (s.fifoActiveSeqs > 0 and listContains(s.fifoPages, pid)) 1 else 0)

  val refcountExact: bool =
    PAGE_IDS.forall(pid =>
      pid >= totalPagesOf(st) or {
        val p = st.pages.get(pid)
        val refs = computedRefs(st, pid)
        p.ref == refs and
        (p.st == "Active") == (refs > 0)
      }
    )

  // 4. No use-after-free & valid device page-table bounds:
  //    No active slot's pool or device page table references a non-Active page or unallocated segment
  //    (when no upload failure is pending retry).
  val noUseAfterFree: bool =
    SLOTS.forall(i => {
      val sl = st.slots.get(i)
      not(sl.active) or and {
        sl.pageIds.indices().forall(j => {
          val pid = sl.pageIds.nth(j)
          pid >= 0 and pid < totalPagesOf(st) and st.pages.get(pid).st == "Active" and
          sl.pageIds.indices().forall(k => k == j or sl.pageIds.nth(k) != pid)
        }),
        sl.bindDirty or sl.devPageIds.indices().forall(j => {
          val gpuId = sl.devPageIds.nth(j)
          if (j < sl.pageIds.length()) {
            val seg = gpuId / SEG_SHIFT
            val local = gpuId % SEG_SHIFT
            val pid = seg * PAGES_PER_SEG + local
            st.storageSegs.contains(seg) and local < PAGES_PER_SEG and
            st.pages.get(pid).st == "Active"
          } else {
            gpuId == overflowGpuPageId(i)
          }
        }),
      }
    })

  // 5. Host shadow cache & device page table coherence (catches Finding H3!):
  //    hostShadowIds must ALWAYS equal devPageIds; whenever bindDirty is false, devPageIds == expectedDevTable.
  val bindingMatchesPageTable: bool =
    SLOTS.forall(i => {
      val sl = st.slots.get(i)
      and {
        sl.hostShadowIds == sl.devPageIds,
        sl.bindDirty or (sl.devPageIds == expectedDevTable(i, if (sl.active) sl.pageIds else [])),
      }
    })

  // 6. Private partial tail & decode CoW protection:
  //    Unindexed partial tail pages are never in the prefix tree and decode never writes a shared tail.
  val privatePartialTail: bool = and {
    not(st.badCowOnDecode),
    SLOTS.forall(i => {
      val sl = st.slots.get(i)
      not(sl.active) or sl.partialTokens == 0 or {
        val tailPid = sl.pageIds.nth(sl.pageIds.length() - 1)
        st.pages.get(tailPid).node == -1 and st.pages.get(tailPid).partialLen == sl.partialTokens
      }
    }),
  }

  // 7. No unwritten canonical pages & safe checkpoint positions:
  val noUnwrittenCanonicalPage: bool = and {
    SLOTS.forall(i => {
      val sl = st.slots.get(i)
      not(sl.active) or sl.canonBlocks <= sl.writtenTokens / PAGE_TOKENS
    }),
    NODE_IDS.forall(nid => {
      val n = st.nodes.get(nid)
      not(n.alive) or {
        val p = st.pages.get(n.pageId)
        p.kv.written == PAGE_TOKENS and p.kv.tenant == n.key.tenant
      }
    }),
  }

  // 8. Checkpoint soundness & host budget cap:
  val checkpointSoundness: bool = and {
    not(st.badCheckpoint),
    not(st.badCkptCap),
    // Total checkpoint store charge respects budget ceiling
    storeTotalBytes(st) <= maxInt(maxInt(CACHE_BUDGET, GRID_BUDGET_FLOOR), TAIL_BUDGET_FLOOR),
    // Grid LRU and map stay exact 1-to-1
    st.gridLru.length() == st.gridCkpts.keys().size(),
    st.gridLru.indices().forall(i => st.gridCkpts.keys().contains(st.gridLru.nth(i))),
    // Every grid checkpoint is at an image-safe grid boundary
    st.gridCkpts.keys().forall(cid => {
      val gc = st.gridCkpts.get(cid)
      gc.tokenPos > 0 and gc.tokenPos % PAGE_TOKENS == 0 and prefixSafe(gc.tokenPos, gc.imgMode)
    }),
    // Every tail checkpoint is at an image-safe off-grid position with matching tail bytes
    st.tailCkpts.indices().forall(i => {
      val tc = st.tailCkpts.nth(i)
      tc.tokens > 0 and tc.tokens % PAGE_TOKENS != 0 and prefixSafe(tc.tokens, tc.imgMode) and
      tc.tailWrittenTenant == tc.tenant and branchesAgreePrefix(tc.tailWrittenBranch, tc.branch, tc.tokens)
    }),
  }

  // 9. Spill & retiring segment soundness:
  val spillAndRetiringSound: bool = and {
    not(st.badReloadLeak),
    not(st.badFreeOrder),
    // Every Spilling page has a matching pending spill entry (no leaked Spilling page!)
    PAGE_IDS.forall(pid =>
      pid >= totalPagesOf(st) or (st.pages.get(pid).st == "Spilling") == st.pendingSpills.keys().contains(pid)
    ),
    // Retiring segment has 0 active pages and 0 cold pages so it can always finalize once spills finish
    st.retiringSeg < 0 or (
      st.retiringSeg == st.allocSegs - 1 and
      segCountInState(st, st.retiringSeg, "Active") == 0 and
      segCountInState(st, st.retiringSeg, "ColdCached") == 0
    ),
  }

  // 10. Prefix tree & cold-leaf eviction list soundness:
  val treeAndEvictionSound: bool = and {
    NODE_IDS.forall(nid => {
      val n = st.nodes.get(nid)
      not(n.alive) or {
        val p = st.pages.get(n.pageId)
        val isLeaf = p.st == "ColdCached" and n.children == Set()
        p.node == nid and (p.st == "Active" or p.st == "ColdCached") and
        (n.parent < 0 or (st.nodes.get(n.parent).alive and st.nodes.get(n.parent).children.contains(nid))) and
        n.children.forall(cid => st.nodes.get(cid).alive and st.nodes.get(cid).parent == nid) and
        (if (isLeaf) (if (n.proven) n.tier == "Protected" else n.tier == "Probation") else n.tier == "None")
      }
    }),
    st.probationLru.indices().forall(i => {
      val nid = st.probationLru.nth(i)
      st.nodes.get(nid).alive and st.nodes.get(nid).tier == "Probation"
    }),
    st.protectedLru.indices().forall(i => {
      val nid = st.protectedLru.nth(i)
      st.nodes.get(nid).alive and st.nodes.get(nid).tier == "Protected"
    }),
    // If any ColdCached page exists, at least one cold leaf is evictable
    coldCachedCount(st) == 0 or (st.probationLru.length() + st.protectedLru.length() > 0),
  }

  // 11. LIFO preemption soundness (catches Finding H2!):
  val lifoPauseOrderValid: bool = and {
    not(st.badLifo),
    not(st.badUselessPause),
    not(st.badMissedPause),
  }

  // ---- Witness invariants (must be violated by quint run --mbt to generate rich traces) ----
  val witnessRestoredGrid = not(st.wit.contains("restored-grid-ckpt"))
  val witnessRestoredTail = not(st.wit.contains("restored-tail-ckpt"))
  val witnessCapturedTail = not(st.wit.contains("captured-tail-ckpt"))
  val witnessCapturedRefresh = not(st.wit.contains("captured-grid-refresh"))
  val witnessCkptRefusedUnsafe = not(st.wit.contains("ckpt-refused-unsafe"))
  val witnessDedupCanon = not(st.wit.contains("dedup-canonical-block"))
  val witnessDecodeCrossedPage = not(st.wit.contains("decode-crossed-page"))
  val witnessForked = not(st.wit.contains("forked-sequence"))
  val witnessOpenRollback = not(st.wit.contains("open-restore-rollback"))
  val witnessSpillAndReload = not(st.wit.contains("reloaded-page-from-ssd"))
  val witnessReloadedGridCkpt = not(st.wit.contains("reloaded-grid-ckpt"))
  val witnessCorruptKvp = not(st.wit.contains("corrupt-kvp-rejected"))
  val witnessCorruptGdp = not(st.wit.contains("corrupt-gdp-rejected"))
  val witnessShrinkReloc = not(st.wit.contains("shrink-relocated-active"))
  val witnessLifoPaused = not(st.wit.contains("lifo-paused"))
}
