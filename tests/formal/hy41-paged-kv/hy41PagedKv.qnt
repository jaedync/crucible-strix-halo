// Formal Quint model of the Hy4.1-flash unified paged KV pool, 12-source storage binding,
// turn checkpoints (grid and off-grid partial tail), multimodal image boundaries, tenant/policy
// isolation, SSD spill/reload with corruption handling, dynamic segments, and LIFO preemption.
//
// Covered headers at e4dc421, with the changes of #297 and #375 to the eviction of cold pages:
//   engine/ffi/hy4flash_paged_kv.h          Hy4FlashPagedStorage, Hy4FlashPagedKvPolicy, Hy4FlashPagedKvManager
//   engine/model/hy4flash/kv_pool_layout.h  EncodeHy4FlashGpuPageId, Hy4FlashOverflowGpuPageId
//   engine/runtime/paged_kv_coordinator.h   SlotMappedStorage, PagedKvCoordinator (AdmitAndBind, EnsureCapacityForStep,
//                                           CommitDecodeTokens, AtCeiling, PauseSequence, ReleaseSequence)
//   engine/runtime/host_checkpoint_store.h  HostCheckpointStore (StoreGrid, EvictFor, Rank, EvictForOffGrid, InsertOffGrid,
//                                           EraseGrid, EraseOffGrid, TouchGrid, TouchOffGrid, PruneOrphans, OffGridNodes)
//   engine/runtime/kv_segment_controller.h  KvSegmentController (ExpandIfLow, ShrinkTailSegmentNow,
//                                           TryFinalizeRetiringSegment, MaybeContractSegments, EvictColdPages,
//                                           RestoreSpilledPages)
//   engine/runtime/kv_page_pool.h           KvPagePool (PlanPrefix, OpenSequence, ForkSequence, MakeTailPrivate,
//                                           AppendTokens, CanonicalizeCompletedBlocks, AttachGdpCheckpoint,
//                                           RestoreColdPageAfter, ReleaseSequence, EvictOneColdLeaf, CompleteSpill)
//   engine/runtime/kv_page_pool_types.h     the hash of a page key
//   engine/runtime/kv_page_pool_segments.h  BeginShrinkTailSegment, EvictColdSubtree, FinalizeShrinkTailSegment,
//                                           RelocateActivePage, RelocateColdPage, ExpireStrandedPages, ExpireColdPages
//   engine/runtime/kv_page_pool_admission.h FifoAdmissionController (Submit, TryAdmitFront, CompleteSpill)
//   engine/runtime/kv_spill_policy.h        PruneOrphanedOffGridCheckpoints, KvSpillWriter, WaitForAdmissionSpills,
//                                           PlanSpilledPrefix, CompleteSpills
module hy41PagedKv {
  // ---- Config selector and bounds (override via fv.json replacements) ----
  pure val CONFIG = "core"          // "core" | "admit-wait" | "admit-partial" | "lifo-cap" | "faults" | "spill-reload" | "ckpt-cap"
                                    // | "ckpt-cost" | "ckpt-disk" | "ckpt-image" | "idle-shrink"
  pure val MAX_OPENS_OVR = 0        // 0 uses CONFIG default
  pure val MAX_DECODE_OVR = 0       // 0 uses CONFIG default
  pure val TRACK_WITNESSES = false  // true only during trace/witness generation so TLC merges states

  // ---- Fix switches: true is fixed code; false reproduces discovered findings on base e031e31 / R1 ----
  // H1 (CRITICAL): PagedKvCoordinator::AdmitAndBind (paged_kv_coordinator.h:358-427) recomputes plan after
  // WaitForAdmissionSpills and checks matched prefix integrity so a checkpoint is never restored onto evicted pages.
  pure val FIX_ADMIT_MATCH_CHECK = true
  // H1b (HIGH, R1): PagedKvCoordinator::AdmitAndBind (paged_kv_coordinator.h:364-370, 389-390, 412-421) truncates partial
  // prefix plans to 0 before OpenSequence and reopens private pages if Restore returns false on shared prefix blocks.
  pure val FIX_ADMIT_PRIVATE_UNMATCHED = true
  // H2 (HIGH): PagedKvCoordinator::EnsureCapacityForStep and CommitDecodeTokens (paged_kv_coordinator.h:213-258)
  // check final_pages > MaxTotalPages() before calling AtCeiling so no peer pauses for an ungrowable sequence.
  pure val FIX_LIFO_MAX_POOL_CAP = true
  // H3 (HIGH): Hy4FlashPagedStorage::BindSlotPages (hy4flash_paged_kv.h:110-129) validates all page IDs and
  // completes Upload before mutating host shadow cache b.gpu_ids / b.used.
  pure val FIX_BIND_ATOMIC_DIFF = true
  // H3b (HIGH): Hy4FlashPagedStorage::SetSegment (hy4flash_paged_kv.h:202-220) restores host_ table pointers
  // if Upload(tables_, ...) fails so HasSegment(id) stays coherent with the device segment table.
  pure val FIX_SET_SEGMENT_ATOMIC = true
  // #375, fixed by #491: both kinds of checkpoint share one budget and the cheapest one leaves first (host_checkpoint_store.h).
  // false is the victim before it: the kind over half of the budget first, and in it the oldest use.
  pure val FIX_COST_RANKED = true
  // Links (#474, #491). FIX_PASS_LINK: the checkpoint after one that leaves links to the one before it (PassLinkOn).
  // FIX_DISK_LINK: a tail whose page is on the disk keeps the link of the last save (LinkWithoutPages). The review of #491
  // found the store without it.
  pure val FIX_PASS_LINK = true
  pure val FIX_DISK_LINK = true
  // #297: a contraction moves the cold pages of the last segment (kv_page_pool_segments.h:109-129, 143-152). false is the
  // code before it: a pressure contraction evicts each of them, also when other segments have free pages.
  pure val FIX_SHRINK_MOVES_COLD = true
  // #375: the cold leaves are in the order of last use (kv_page_pool.h:1117-1125). false is the code before it: the parent of an
  // evicted leaf goes to the end, so a full pool takes the last page of each conversation in turn.
  pure val FIX_LEAVES_BY_USE = true

  // ---- Exact code geometry constants ----
  pure val PAGE_TOKENS = 64         // kv_pool_layout.h:18 kHy4FlashKvPageTokens
  pure val SEG_SHIFT = 1024         // kv_pool_layout.h:20 1 << kHy4FlashKvSegShift
  pure val OVERFLOW_SEG = 256       // kv_pool_layout.h:25 kHy4FlashKvOverflowSeg
  pure val IMG_START = 60           // multimodal image span [60, 65) straddling block 0/1 boundary (64)
  pure val IMG_END = 65
  pure val MAX_NODES = 6            // bounded prefix tree node slots (alive nodes <= MAX_PAGES <= 6)

  // The bytes of a grid payload and of a tail. The TLC checks use small weights, because TLC has 32-bit numbers. The traces
  // use the exact bytes of the code (EXACT_BYTES), so the replay can compare byte counts.
  // The shared-start configuration has two tenants and the same token sequence.
  pure val SHARED_HINTS = TRACK_WITNESSES
  pure val EXACT_BYTES = TRACK_WITNESSES
  pure val GRID_BYTES: int = if (EXACT_BYTES) 17713176 else 2   // Hy4TurnCheckpointBytes(false) (arena_plan.h:39-42)
  pure val TAIL_BYTES = 3
  pure val TAIL_ENTRY_BYTES = 264                               // sizeof(Hy4FlashTailCheckpoint) (hy4flash_paged_kv.h:275-284)
  pure val MAX_TAIL_ROWS = 16                                   // the longest tail in the last page of a trace
  pure val HALF_COST_TOKENS = 2048                              // host_checkpoint_store.h:259 kHalfCostTokens

  // ---- Derived bounds per CONFIG ----
  pure val STORE_CONFIG: bool = CONFIG == "ckpt-cap" or CONFIG == "ckpt-cost" or CONFIG == "ckpt-disk" or CONFIG == "ckpt-image"
  pure val NUM_SLOTS: int = 2
  pure val SLOTS: Set[int] = 0.to(NUM_SLOTS - 1)

  pure val PAGES_PER_SEG: int =
    if (CONFIG == "admit-partial") 6
    else if (CONFIG == "ckpt-cost" or CONFIG == "ckpt-image") 6
    else if (CONFIG == "admit-wait" or CONFIG == "ckpt-cap" or CONFIG == "ckpt-disk") 4
    else if (CONFIG == "core" and not(TRACK_WITNESSES)) 3
    else if (CONFIG == "lifo-cap") 1
    else 2
  pure val MIN_SEGS: int = 1
  pure val MAX_SEGS: int =
    if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or STORE_CONFIG or ((CONFIG == "core" or CONFIG == "spill-reload") and not(TRACK_WITNESSES))) 1
    else if (TRACK_WITNESSES) 3
    else 2
  pure val MAX_PAGES: int = MAX_SEGS * PAGES_PER_SEG
  pure val TABLE_LEN: int = MAX_PAGES + 1  // kHy4PageTableEntries always has >= 1 overflow sentinel
  pure val PAGE_IDS: Set[int] = 0.to(MAX_PAGES - 1)
  pure val NODE_IDS: Set[int] = 0.to(MAX_NODES - 1)

  // The configured budget of the store (cache_budget_bytes_). Each trace takes one of three: more than a trace can fill, no
  // budget (then only the floors apply), and room for five checkpoints with two tails.
  pure val LARGE_BUDGET = 536870912
  pure val CACHE_BUDGETS: Set[int] =
    if (TRACK_WITNESSES) Set(LARGE_BUDGET, 0, 5 * GRID_BYTES + 2 * (TAIL_ENTRY_BYTES + 2 * (12 * 1152 + 4)))
    else if (CONFIG == "ckpt-cap") Set(5, 6)  // 6: 3 grid or 2 tail. 5: 2 grid, or the floor of 2 tail
    else if (CONFIG == "ckpt-cost") Set(7)    // the floor of 4 grid (8) for a grid payload, and 7 for a tail
    else if (CONFIG == "ckpt-disk") (if (ONE_TEXT) Set(6) else Set(7))
    else if (CONFIG == "ckpt-image") Set(7)
    else Set(100)
  // A store with a small budget still holds 4 grid payloads (host_checkpoint_store.h:156) or 2 tails (:192). ckpt-cap has a
  // smaller floor: with the floor of the code, two pinned payloads always leave room, so no optional payload is refused.
  // ckpt-disk-tail has the same floor: then a payload from the disk needs the room of a matched tail in few steps.
  pure val GRID_BUDGET_FLOOR: int = if (CONFIG == "ckpt-cap" or ONE_TEXT) 4 else 4 * GRID_BYTES
  // The saves since a use have no effect while the budget holds each checkpoint, so only these configurations count them.
  pure val TRACK_AGES: bool = STORE_CONFIG or TRACK_WITNESSES
  pure val MAX_EVICTIONS: int = if (TRACK_WITNESSES) 12 else 6
  // KvSegmentController::ExpandLowWater (kv_segment_controller.h:535)
  pure val EXPAND_LOW_WATER: int = maxInt(1, PAGES_PER_SEG / 4)

  pure val MAX_OPENS: int =
    if (MAX_OPENS_OVR > 0) MAX_OPENS_OVR
    else if (CONFIG == "ckpt-cost") 4
    else if ((STORE_CONFIG and CONFIG != "ckpt-image") or CONFIG == "idle-shrink") 3
    else 2
  pure val MAX_DECODE_STEPS: int =
    if (MAX_DECODE_OVR > 0) MAX_DECODE_OVR
    else if (CONFIG == "lifo-cap") 2
    else if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "faults" or CONFIG == "spill-reload" or CONFIG == "idle-shrink" or STORE_CONFIG) 0
    else 1

  pure val ALLOW_SPILL: bool =
    CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "faults" or CONFIG == "spill-reload" or CONFIG == "ckpt-disk" or CONFIG == "ckpt-image" or TRACK_WITNESSES
  pure val ALLOW_CORRUPT_DISK: bool = CONFIG == "spill-reload" or TRACK_WITNESSES
  // Each trace has a disk or none. The scan for stranded pages runs only without one.
  pure val DISKS: Set[bool] = if (TRACK_WITNESSES) Set(true, false) else Set(ALLOW_SPILL)
  pure val ALLOW_SHRINK: bool = CONFIG == "faults" or CONFIG == "idle-shrink" or TRACK_WITNESSES
  pure val ALLOW_STRANDED_SCAN: bool = CONFIG == "idle-shrink" or CONFIG == "ckpt-disk" or TRACK_WITNESSES
  pure val ALLOW_AGE_LIMIT: bool = CONFIG == "idle-shrink" or TRACK_WITNESSES
  pure val ALLOW_FAULT_INJECT: bool = CONFIG == "faults"
  pure val ALLOW_FIFO_QUEUE: bool = CONFIG == "admit-wait" or CONFIG == "admit-partial"
  pure val ALLOW_FORK: bool = CONFIG == "core" or CONFIG == "lifo-cap" or TRACK_WITNESSES
  pure val ALLOW_IMAGES: bool = CONFIG == "spill-reload" or CONFIG == "ckpt-image" or TRACK_WITNESSES
  pure val ALLOW_EXACT: bool = CONFIG == "ckpt-cap" and not(TRACK_WITNESSES)
  pure val ALLOW_BYPASS_REFRESH: bool = CONFIG == "core" or CONFIG == "spill-reload" or TRACK_WITNESSES
  pure val ALLOW_RESTORE_FAIL: bool = CONFIG == "faults" or TRACK_WITNESSES
  pure val ALLOW_EXPAND_FAIL: bool = CONFIG == "lifo-cap"
  // A refresh of a payload that is already new gives the same state with a higher number, so the TLC checks leave it out.
  pure val MAX_VERSION: int = if (TRACK_WITNESSES) 3 else 2
  pure val MAX_OPTIONALS: int = if (TRACK_WITNESSES) 4 else if (CONFIG == "ckpt-cap" or CONFIG == "ckpt-image" or CONFIG == "idle-shrink") 1 else 0

  // ---- Types ----
  type BlockKey = {
    tenant: int,
    depth: int,
    tag: int,        // blockTokenTag(branch, depth)
    imgTag: int,     // the image rows in this block: PageKey::image_digest
    prefixImg: int,  // the image rows from the start of the text to the end of this block: PageKey::prefix_block_hash has them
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
    ref: int,        // PageDesc::active_ref (kv_page_pool.h:1042)
    node: int,       // PageDesc::tree_node (-1 = kInvalidTreeNode)
    partialLen: int, // PageDesc::partial_len
    expiry: str,     // PageDesc::expired is not "No": "Stranded" (ExpireStrandedPages) or "Aged" (ExpireColdPages)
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
    lastUse: int,    // TreeNode::last_use (kv_page_pool.h:1060) of a cold page, as its rank (normUse). 0: stranded
  }

  type GridCkpt = {
    tenant: int,
    branch: int,
    imgMode: int,
    exactMode: bool,
    tokenPos: int,
    version: int,    // incremented on refresh
    node: int,       // GridEntry::node (host_checkpoint_store.h:64)
    before: int,     // CheckpointRecord::before: the checkpoint before it in its text at the last save. 0: none
    age: int,        // the saves since the last use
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
    before: int,     // as in GridCkpt
    age: int,
    late: Set[int],  // ghost: the checkpoints that the store saved while the page of this one was not in the tree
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
    useClock: int,           // use_clock_ (kv_page_pool.h:1440), on the scale of normUse
    disk: bool,              // spill_store_ != nullptr
    pendingSpills: int -> PendingSpill,
    leakedSpilling: Set[int],
    diskPages: BlockKey -> DiskPage,
    diskCkpts: BlockKey -> DiskCkpt,
    gridCkpts: int -> GridCkpt,
    sharedLru: List[int],    // explicit hints only, newest first (host_checkpoint_store.h:98-104)
    useLru: List[int],       // both kinds, the oldest use first (CheckpointUse::order, host_checkpoint_store.h:33-36)
    cacheBudget: int,        // cache_budget_bytes_ (host_checkpoint_store.h:433)
    upgradedCkpts: Set[int],
    tailCkpts: List[TailCkpt], // most recently used first (host_checkpoint_store.h:68)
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
    optionalsDone: int,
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
    badShared: bool,         // the byte reserve or the priority of a marked checkpoint was wrong
    badPinned: bool,         // a pinned or protected checkpoint left
    badBudget: bool,         // a checkpoint left while the new one had room, or a new one went over the budget
    badEvictOrder: bool,     // a checkpoint left while another one that may leave costs less
    badUse: bool,            // a resume did not count as a use
    badUseOrder: bool,       // a released, reloaded or resumed text has not the newest pages
    badIdleEvict: bool,      // an idle contraction evicted a usable cold page
    badPressureEvict: bool,  // a pressure contraction evicted more or fewer pages than the deficit, or not the oldest use
    wit: Set[str],
    ranks: int -> RankView,  // what Rank() gives now, only in the traces
  }

  var st: State

  // ---- Pure helper primitives ----
  pure def letSt(x: State, f: (State) => State): State =
    [0].foldl(x, (v, _) => withRanks(normUse(f(v))))
  pure def minInt(a: int, b: int): int = if (a < b) a else b
  pure def maxInt(a: int, b: int): int = if (a > b) a else b

  pure def noteWit(w: Set[str], tag: str, cond: bool): Set[str] =
    if (TRACK_WITNESSES and cond) w.union(Set(tag)) else w

  // KvPagePool::PagesForTokens (kv_page_pool.h:1033-1035)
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

  // PolicyTenant(base, policy) with exact_mode in identity_ (hy4flash_paged_kv.h:445-451)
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

  // ComputeBlockImageDigest (kv_page_pool_types.h:182-203) for image span [IMG_START, IMG_END) = [60, 65)
  // imgMode == 0: text-only; imgMode == 1: digest A at [60, 65); imgMode == 2: digest B at [60, 65)
  pure def blockImageTag(imgMode: int, start: int, len: int): int =
    if (imgMode == 0 or len <= 0) 0
    else if (IMG_END <= start or IMG_START >= start + len) 0
    else imgMode

  // Prefix::Safe (hy4flash_paged_kv.h:320-324): refuses checkpoints strictly inside an image span
  pure def prefixSafe(n: int, imgMode: int): bool =
    not(imgMode > 0 and IMG_START < n and n < IMG_END)

  // The images from the start of the text to the end of a block. The rows of the block depend on all of them.
  pure def prefixImageTag(imgMode: int, blockIdx: int): int = blockImageTag(imgMode, 0, (blockIdx + 1) * PAGE_TOKENS)

  // PageKey (kv_page_pool.h:221-224, 1243-1246). Its hash chains the hash of the block before it, so the key names the whole
  // text up to the end of the block, with the images. Here tag names the tokens up to there, and prefixImg the images.
  pure def makeBlockKey(tenant: int, branch: int, depth: int, imgMode: int): BlockKey = {
    tenant: tenant,
    depth: depth,
    tag: blockTokenTag(branch, depth),
    imgTag: blockImageTag(imgMode, depth * PAGE_TOKENS, PAGE_TOKENS),
    prefixImg: prefixImageTag(imgMode, depth),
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

  pure val EMPTY_KEY: BlockKey = { tenant: -1, depth: -1, tag: -1, imgTag: -1, prefixImg: -1 }
  pure val EMPTY_KV: KvContent = { written: 0, tenant: -1, branch: -1, blockIdx: -1, imgMode: 0 }
  pure val EMPTY_PAGE_UNALLOC: PageDesc = { st: "Unallocated", ref: 0, node: -1, partialLen: 0, expiry: "No", kv: EMPTY_KV }
  pure val EMPTY_PAGE_FREE: PageDesc = { st: "Free", ref: 0, node: -1, partialLen: 0, expiry: "No", kv: EMPTY_KV }
  pure val EMPTY_NODE: TreeNode = {
    alive: false, proven: false, pageId: -1, parent: -1, key: EMPTY_KEY,
    children: Set(), ckptId: 0, ckptPos: 0, tier: "None", lastUse: 0,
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

  // KvPagePool::CanShrinkTailSegment (kv_page_pool_segments.h:81-90)
  pure def canShrinkTailSegment(s: State): bool =
    if (s.retiringSeg >= 0 or s.allocSegs <= MIN_SEGS) false
    else {
      val tailId = s.allocSegs - 1
      val remainingCap = tailId * PAGES_PER_SEG
      val spillingOutside = spillingCount(s) - segCountInState(s, tailId, "Spilling")
      activeUniqueCount(s) + spillingOutside <= remainingCap
    }

  pure def isExpired(p: PageDesc): bool = p.expiry != "No"

  // The cold pages of the segments segs that are expired (part of pages_expired) or usable.
  pure def coldCount(s: State, segs: Set[int], expired: bool): int =
    PAGE_IDS.filter(pid => {
      val p = s.pages.get(pid)
      pid < totalPagesOf(s) and segs.contains(segOfPage(pid)) and p.st == "ColdCached" and isExpired(p) == expired
    }).size()

  // KvPagePool::WithinIdleShrinkCap (kv_page_pool.h:108-111) and CanIdleShrinkTailSegment (kv_page_pool_segments.h:8-15)
  pure def canIdleShrinkTail(s: State): bool =
    if (s.retiringSeg >= 0 or s.allocSegs <= MIN_SEGS) false
    else {
      val tailId = s.allocSegs - 1
      val outside = 0.to(tailId - 1)
      val occupied = activeUniqueCount(s) + coldCount(s, 0.to(tailId), false)
      val room = freeCount(s) - segCountInState(s, tailId, "Free") + coldCount(s, outside, true)
      occupied <= tailId * PAGES_PER_SEG / 2 and
      room >= segCountInState(s, tailId, "Active") + coldCount(s, Set(tailId), false)
    }

  // KvPagePool::CanFinalizeRetiringSegment (kv_page_pool.h:70-75)
  pure def canFinalizeRetiring(s: State): bool =
    if (s.retiringSeg < 0 or s.retiringSeg != s.allocSegs - 1) false
    else {
      val tailSeg = s.retiringSeg
      segCountInState(s, tailSeg, "Active") == 0 and
      segCountInState(s, tailSeg, "ColdCached") == 0 and
      segCountInState(s, tailSeg, "Spilling") == 0 and
      segCountInState(s, tailSeg, "Free") == PAGES_PER_SEG
    }

  // ---- HostCheckpointStore (host_checkpoint_store.h) ----
  // Grid and off-grid checkpoints share one byte budget, and the one that costs least to lose leaves first. The model names
  // each checkpoint with one number: a grid payload has the ID that the pool holds, and a tail has TAIL_UID plus its number.
  // A record of the code (CheckpointRecord, :38-43) has the number of its save, of its last use and of the checkpoint before
  // it. The code reads only their order and the saves since the last use, so the model keeps useLru, age and before.
  pure val TAIL_UID = 1000
  pure def tailUid(tid: int): int = TAIL_UID + tid

  // CheckpointPlace (:26-31). The branch, the image mode and tokens % 64 give the tokens after the last full page.
  type Place = { node: int, tokens: int, branch: int, imgMode: int }
  pure val NO_PLACE: Place = { node: -1, tokens: 0, branch: 0, imgMode: 0 }

  // HostCheckpointStore::Ranked (:241-256). age is the number of saves since the last use, and -1 for the incoming one.
  type Ranked = { at: Place, stored: int, age: int, bytes: int, before: int, toEnd: int }

  // The charge of a tail with rem rows in its last page (hy4flash_paged_kv.h:464-467).
  pure def tailCharge(rem: int): int =
    if (EXACT_BYTES) TAIL_ENTRY_BYTES + GRID_BYTES + rem * (12 * 1152 + 4) + (rem / 4) * (12 * 512) else TAIL_BYTES

  pure def tailBytesTotal(tails: List[TailCkpt]): int =
    tails.foldl(0, (acc, t) => acc + t.charge)

  // TotalBytes (:80)
  pure def storeTotalBytes(s: State): int =
    s.gridCkpts.keys().size() * GRID_BYTES + tailBytesTotal(s.tailCkpts)

  pure def removeTailById(tails: List[TailCkpt], tid: int): List[TailCkpt] =
    tails.foldl([], (acc, e) => if (e.id == tid) acc else acc.append(e))

  pure def tailUids(s: State): Set[int] = s.tailCkpts.foldl(Set(), (acc, e) => acc.union(Set(tailUid(e.id))))
  pure def storedUids(s: State): Set[int] = s.gridCkpts.keys().union(tailUids(s))

  // PassLinkOn (:304-310): the checkpoints after the one that leaves link to the one before it.
  // known is the same checkpoint, found in the texts (knownBefore).
  pure def passLinkOn(s: State, gone: int, before: int, known: int): State = {
    ...s,
    sharedLru: listRemove(s.sharedLru, gone),
    gridCkpts: s.gridCkpts.keys().mapBy(cid => {
      val g = s.gridCkpts.get(cid)
      { ...g, before: if (FIX_PASS_LINK and g.before == gone) before else g.before }
    }),
    tailCkpts: s.tailCkpts.foldl([], (acc, e) =>
      acc.append({ ...e,
        before: if (FIX_PASS_LINK and e.before == gone) before else e.before,
        // This tail now depends on the checkpoint before the one that left, so that one is no longer unknown to it.
        late: if (e.before == gone) e.late.exclude(Set(gone, known)) else e.late.exclude(Set(gone)) })),
    wit: noteWit(s.wit, "pass-link-on", before > 0 and (
      s.gridCkpts.keys().exists(cid => s.gridCkpts.get(cid).before == gone) or
      s.tailCkpts.indices().exists(i => s.tailCkpts.nth(i).before == gone))),
  }

  // EraseGrid (:134-144)
  pure def eraseGridCkpt(s: State, cid: int): State = {
    val s0 = { ...s, upgradedCkpts: s.upgradedCkpts.exclude(Set(cid)) }
    if (not(s0.gridCkpts.keys().contains(cid))) s0
    else {
      val s1 = { ...s0, gridCkpts: mapRemoveGrid(s0.gridCkpts, cid), useLru: listRemove(s0.useLru, cid) }
      passLinkOn(s1, cid, s0.gridCkpts.get(cid).before, knownBefore(s0, cid))
    }
  }

  // EraseOffGrid (:202-209), and the drop of PruneOrphans (:282-285)
  pure def eraseTailCkpt(s: State, tid: int): State = {
    val gone = s.tailCkpts.foldl(0, (acc, e) => if (e.id == tid) e.before else acc)
    val s1 = { ...s, tailCkpts: removeTailById(s.tailCkpts, tid), useLru: listRemove(s.useLru, tailUid(tid)) }
    passLinkOn(s1, tailUid(tid), gone, knownBefore(s, tailUid(tid)))
  }

  // TouchGrid (:94-96)
  pure def touchGridCkpt(s: State, cid: int): State =
    if (s.gridCkpts.keys().contains(cid)) {
      ...s,
      gridCkpts: s.gridCkpts.set(cid, { ...s.gridCkpts.get(cid), age: 0 }),
      useLru: listRemove(s.useLru, cid).append(cid),
    } else s

  // TouchOffGrid (:181-185)
  pure def touchTailCkpt(s: State, tid: int): State = {
    val found = s.tailCkpts.foldl([], (acc, e) => if (e.id == tid) acc.append({ ...e, age: 0 }) else acc)
    if (found.length() == 0) s
    else {
      ...s,
      tailCkpts: found.concat(removeTailById(s.tailCkpts, tid)),
      useLru: listRemove(s.useLru, tailUid(tid)).append(tailUid(tid)),
    }
  }

  // KvPagePool::FindNode (kv_page_pool.h:709-712)
  pure def findNode(s: State, key: BlockKey): int =
    NODE_IDS.fold(-1, (found, nid) => if (s.nodes.get(nid).alive and s.nodes.get(nid).key == key) nid else found)

  // Equal tokens of two texts in [start, start + len) of one page. Each image has the same placeholder token.
  pure def sameTokens(tag1: int, img1: int, tag2: int, img2: int, start: int, len: int): bool = {
    val imgLen = maxInt(0, minInt(IMG_END, start + len) - maxInt(IMG_START, start))
    if (len == 0) true
    else if (imgLen == 0) tag1 == tag2
    else if (img1 > 0 and img2 > 0) tag1 == tag2 or imgLen == len
    else img1 == 0 and img2 == 0 and tag1 == tag2
  }

  // GridPlace (:323-330): no place when the page names another checkpoint, or when the incoming one replaces this one.
  pure def gridPlace(s: State, cid: int, incoming: Place): Place = {
    val g = s.gridCkpts.get(cid)
    val n = s.nodes.get(g.node)
    val replaced = incoming.node == g.node and incoming.tokens % PAGE_TOKENS == 0
    if (not(n.alive) or n.ckptId != cid or replaced) NO_PLACE
    else { node: g.node, tokens: n.ckptPos, branch: g.branch, imgMode: g.imgMode }
  }

  // PlaceAfter (:187-189, 319-322)
  pure def tailPlace(s: State, e: TailCkpt): Place =
    { node: if (e.hasParentKey) findNode(s, e.parentKey) else -1, tokens: e.tokens, branch: e.branch, imgMode: e.imgMode }

  // Collect (:331-345)
  pure def collectRanked(s: State, uid: int, incoming: Place): int -> Ranked = {
    val grids = s.gridCkpts.keys().mapBy(cid => {
      val g = s.gridCkpts.get(cid)
      { at: gridPlace(s, cid, incoming), stored: g.before, age: g.age, bytes: GRID_BYTES, before: 0, toEnd: 0 }
    })
    val ranked = s.tailCkpts.foldl(grids, (m, e) =>
      m.put(tailUid(e.id), { at: tailPlace(s, e), stored: e.before, age: e.age, bytes: e.charge, before: 0, toEnd: 0 }))
    if (incoming.tokens == 0) ranked
    else ranked.put(uid, { at: incoming, stored: 0, age: -1, bytes: 1, before: 0, toEnd: 0 })
  }

  // last_in (:355-365): the last checkpoint after `node` whose tokens start the page with `tag` and `img`.
  pure def lastIn(ranked: int -> Ranked, node: int, tag: int, img: int, limit: int): int =
    ranked.keys().fold(0, (last, u) => {
      val at = ranked.get(u).at
      val len = at.tokens % PAGE_TOKENS
      if (at.node != node or len >= limit) last
      else if (last != 0 and len <= ranked.get(last).at.tokens % PAGE_TOKENS) last
      else if (sameTokens(at.branch, at.imgMode, tag, img, at.tokens - len, len)) u
      else last
    })

  // LinkToNearest (:350-388): the nearest checkpoint on the path from the page to the root of the tree.
  pure def linkToNearest(s: State, ranked: int -> Ranked): int -> Ranked =
    ranked.keys().mapBy(u => {
      val c = ranked.get(u)
      if (c.at.node < 0) c
      else {
        val own = lastIn(ranked, c.at.node, c.at.branch, c.at.imgMode, c.at.tokens % PAGE_TOKENS)
        val walk = range(0, MAX_NODES).foldl({ found: own, page: c.at.node }, (acc, _) =>
          if (acc.found != 0 or s.nodes.get(acc.page).parent < 0) acc
          else {
            val n = s.nodes.get(acc.page)
            { found: lastIn(ranked, n.parent, n.key.tag, n.key.imgTag, PAGE_TOKENS), page: n.parent }
          }
        )
        { ...c, before: walk.found }
      }
    })

  // LinkWithoutPages (:390-403): a tail whose page is not in the tree keeps the link of the last save.
  pure def linkWithoutPages(ranked: int -> Ranked): int -> Ranked =
    ranked.keys().mapBy(u => {
      val c = ranked.get(u)
      if (not(FIX_DISK_LINK) or c.at.node >= 0 or c.at.tokens == 0 or c.stored == 0) c
      else {
        val at = range(0, ranked.keys().size()).foldl(c.stored, (b, _) =>
          if (ranked.keys().contains(b) and ranked.get(b).at.tokens == 0) ranked.get(b).stored else b)
        { ...c, before: if (ranked.keys().contains(at)) at else 0 }
      }
    })

  pure def continuedBy(ranked: int -> Ranked, u: int): int = ranked.keys().filter(k => ranked.get(k).before == u).size()
  pure def isTextEnd(ranked: int -> Ranked, shared: List[int], u: int): bool =
    continuedBy(ranked, u) != 1 or listContains(shared, u)

  // MeasureEnds (:421-429): a client may also return to a marked start with one continuation.
  pure def measureEnds(ranked: int -> Ranked, shared: List[int]): int -> Ranked =
    ranked.keys().filter(u => isTextEnd(ranked, shared, u)).fold(ranked, (m, e) =>
      range(0, ranked.keys().size()).foldl({ at: ranked.get(e).before, rk: m }, (acc, _) =>
        if (acc.at == 0) acc
        else if (isTextEnd(ranked, shared, acc.at)) { ...acc, at: 0 }
        else {
          val c = acc.rk.get(acc.at)
          { at: c.before, rk: acc.rk.set(acc.at, { ...c, toEnd: ranked.get(e).at.tokens - c.at.tokens }) }
        }
      ).rk
    )

  // Rank (:264-278)
  pure def rankCkpts(s: State, uid: int, incoming: Place): int -> Ranked =
    measureEnds(linkWithoutPages(linkToNearest(s, collectRanked(s, uid, incoming))), s.sharedLru)

  pure def savedTokens(ranked: int -> Ranked, u: int): int = {
    val c = ranked.get(u)
    c.at.tokens - (if (c.before == 0) 0 else ranked.get(c.before).at.tokens)
  }

  // The cost (:273-275) is saved * 2048 / (2048 + toEnd) / (age + 2) / bytes. This compares whole numbers.
  pure def costLess(ranked: int -> Ranked, a: int, b: int): bool = {
    val ca = ranked.get(a)
    val cb = ranked.get(b)
    val sideA = savedTokens(ranked, a) * (HALF_COST_TOKENS + cb.toEnd) * (cb.age + 2) * cb.bytes
    val sideB = savedTokens(ranked, b) * (HALF_COST_TOKENS + ca.toEnd) * (ca.age + 2) * ca.bytes
    sideA < sideB
  }

  // ReserveSharedStarts (:407-418): skip replaced payloads and tails too large for the remaining bytes.
  pure def sharedReserve(s: State, ranked: int -> Ranked, budget: int): Set[int] =
    s.sharedLru.foldl({ room: budget / 4, keep: Set() }, (acc, u) => {
      val c = ranked.get(u)
      if (c.at.tokens == 0 or c.bytes > acc.room) acc
      else { room: acc.room - c.bytes, keep: acc.keep.union(Set(u)) }
    }).keep

  // EvictFor (:217-238): the cheapest unreserved entry first. A mark is not a pin.
  pure def cheapestVictim(s: State, ranked: int -> Ranked, pinned: Set[int], protectedUid: int, reserved: Set[int]): int = {
    def cheapest(skip) = s.useLru.foldl(0, (best, u) => {
      val keeps = pinned.contains(u) or u == protectedUid
      if (keeps or skip.contains(u)) best
      else if (best == 0 or costLess(ranked, u, best)) u
      else best
    })
    val ordinary = cheapest(reserved)
    if (ordinary == 0) cheapest(Set()) else ordinary
  }

  // The victim before #491: the kind that held more than half of the budget gave way first, and in it the oldest use. A grid
  // payload preferred to push out a tail, and a tail preferred to push out a grid payload.
  pure def splitLruVictim(s: State, budget: int, forGrid: bool, pinned: Set[int], protectedUid: int): int = {
    def oldest(grid) = s.useLru.foldl(0, (best, u) =>
      if (best != 0 or (u < TAIL_UID) != grid or pinned.contains(u) or u == protectedUid) best else u)
    val gridBytes = s.gridCkpts.keys().size() * GRID_BYTES
    val firstGrid = if (forGrid) tailBytesTotal(s.tailCkpts) <= budget / 2 else gridBytes > budget / 2
    if (oldest(firstGrid) != 0) oldest(firstGrid) else oldest(not(firstGrid))
  }

  // ---- The promise of the store, over whole texts and without the tree ----
  type Text = { uid: int, tenant: int, branch: int, imgMode: int, tokens: int, late: Set[int], age: int, bytes: int }

  pure def gridText(s: State, cid: int): Text = {
    val g = s.gridCkpts.get(cid)
    { uid: cid, tenant: g.tenant, branch: g.branch, imgMode: g.imgMode, tokens: g.tokenPos, late: Set(), age: g.age, bytes: GRID_BYTES }
  }
  pure def tailText(e: TailCkpt, late: Set[int]): Text = {
    uid: tailUid(e.id), tenant: e.tenant, branch: e.branch, imgMode: e.imgMode, tokens: e.tokens, late: late, age: e.age, bytes: e.charge
  }

  pure def replacedBy(s: State, cid: int, incoming: Place): bool =
    s.gridCkpts.keys().contains(cid) and incoming.node == s.gridCkpts.get(cid).node and incoming.tokens % PAGE_TOKENS == 0

  // The nearest checkpoint before the stored checkpoint uid in its text, as of the last save.
  pure def knownBefore(s: State, uid: int): int =
    if (s.tailCkpts.indices().forall(i => s.tailCkpts.nth(i).late == Set())) 0  // no tail needs it
    else {
      val texts = s.tailCkpts.foldl(s.gridCkpts.keys().map(cid => gridText(s, cid)), (acc, e) => acc.union(Set(tailText(e, e.late))))
      texts.fold(0, (b, c) => if (c.uid == uid) textBefore(texts, c) else b)
    }

  // The checkpoints that a tail does not know, while the checkpoint uid comes in. A tail whose page is not in the tree
  // knows no checkpoint that came after the page left. When the incoming one replaces the payload that the tail links to, the
  // tail takes over the link of that payload.
  pure def unknownTo(s: State, e: TailCkpt, uid: int, incoming: Place): Set[int] =
    if (findNode(s, e.parentKey) >= 0) Set()
    else if (replacedBy(s, e.before, incoming)) e.late.union(Set(uid)).exclude(Set(knownBefore(s, e.before)))
    else e.late.union(Set(uid))

  // The checkpoints that a request can reach: not the payload that the incoming one replaces.
  pure def storedTexts(s: State, uid: int, incoming: Place): Set[Text] =
    s.tailCkpts.foldl(s.gridCkpts.keys().filter(cid => not(replacedBy(s, cid, incoming))).map(cid => gridText(s, cid)),
      (acc, e) => acc.union(Set(tailText(e, unknownTo(s, e, uid, incoming)))))

  // The text of d starts the text of c: equal full blocks with equal images, and equal tokens after them.
  pure def startsText(d: Text, c: Text): bool = {
    val blocks = d.tokens / PAGE_TOKENS
    d.tenant == c.tenant and d.tokens < c.tokens and
    range(0, blocks).indices().forall(b =>
      makeBlockKey(d.tenant, d.branch, b, d.imgMode) == makeBlockKey(c.tenant, c.branch, b, c.imgMode)) and
    sameTokens(blockTokenTag(d.branch, blocks), d.imgMode, blockTokenTag(c.branch, blocks), c.imgMode,
               blocks * PAGE_TOKENS, d.tokens % PAGE_TOKENS)
  }

  // The nearest checkpoint before c in its text. late holds the ones that were saved while the page of c was not in the
  // tree, and c links to them at the next save after its page is back. A tail with no full page has no link.
  pure def textBefore(texts: Set[Text], c: Text): int =
    texts.fold({ uid: 0, tokens: 0 }, (best, d) =>
      if (d.tokens > best.tokens and d.tokens >= PAGE_TOKENS and not(c.late.contains(d.uid)) and startsText(d, c))
        { uid: d.uid, tokens: d.tokens }
      else best
    ).uid

  type TextCost = { saved: int, toEnd: int, age: int, bytes: int }
  pure def textCost(links: int -> int, tokens: int -> int, shared: List[int], c: Text): TextCost = {
    val end = range(0, links.keys().size()).foldl(c.uid, (at, _) => {
      val after = links.keys().filter(k => links.get(k) == at)
      if (after.size() == 1 and not(listContains(shared, at))) after.fold(at, (_, k) => k) else at
    })
    {
      saved: c.tokens - (if (links.get(c.uid) == 0) 0 else tokens.get(links.get(c.uid))),
      toEnd: tokens.get(end) - c.tokens, age: c.age, bytes: c.bytes,
    }
  }
  pure def textCostLess(a: TextCost, b: TextCost): bool =
    a.saved * (HALF_COST_TOKENS + b.toEnd) * (b.age + 2) * b.bytes < b.saved * (HALF_COST_TOKENS + a.toEnd) * (a.age + 2) * a.bytes

  // The victim is a payload that nothing can reach, or no other one that may leave costs less, or costs the same with an
  // older use.
  pure def victimIsCheapest(s: State, incoming: Text, place: Place, may: Set[int], victim: int): bool = {
    val stored = storedTexts(s, incoming.uid, place)
    val texts = if (incoming.tokens == 0) stored else stored.union(Set(incoming))
    val links = texts.map(c => c.uid).mapBy(u => texts.fold(0, (b, c) => if (c.uid == u) textBefore(texts, c) else b))
    val tokens = links.keys().mapBy(u => texts.fold(0, (t, c) => if (c.uid == u) c.tokens else t))
    val gone = may.filter(u => not(links.keys().contains(u)))
    def older(a, b) = s.useLru.indices().exists(i => s.useLru.nth(i) == a and
      s.useLru.indices().exists(j => i < j and s.useLru.nth(j) == b))
    val cost = links.keys().mapBy(u => texts.fold({ saved: 0, toEnd: 0, age: 0, bytes: 1 }, (x, c) =>
      if (c.uid == u) textCost(links, tokens, s.sharedLru, c) else x))
    if (gone != Set()) gone.contains(victim)
    else may.forall(u => u == victim or textCostLess(cost.get(victim), cost.get(u)) or
      (not(textCostLess(cost.get(u), cost.get(victim))) and older(victim, u)))
  }

  // What a caller gives to EvictFor besides the store: the number, the text and the place of the incoming checkpoint.
  type Incoming = { text: Text, place: Place, forGrid: bool }

  // Independent check over whole texts, not ranks. Each marked live entry fits exactly when
  // it and the newer reserved entries together cost at most one quarter of the budget.
  pure def reserveSound(s: State, inc: Incoming, budget: int, reserved: Set[int]): bool = {
    val texts = storedTexts(s, inc.text.uid, inc.place)
    val sizes = texts.map(c => c.uid).mapBy(u => texts.fold(0, (b, c) => if (c.uid == u) c.bytes else b))
    reserved.forall(u => sizes.keys().contains(u) and listContains(s.sharedLru, u)) and
    s.sharedLru.indices().forall(i => {
      val u = s.sharedLru.nth(i)
      val newer = s.sharedLru.indices().filter(j => j < i).map(j => s.sharedLru.nth(j))
      val used = newer.intersect(reserved).fold(0, (b, v) => b + sizes.get(v))
      not(sizes.keys().contains(u)) or reserved.contains(u) == (4 * (used + sizes.get(u)) <= budget)
    })
  }

  // One turn of the loop in EvictFor (:217-238)
  pure def evictForOneStep(s: State, bytes: int, budget: int, inc: Incoming, pinned: Set[int], protectedUid: int): State = {
    if (storeTotalBytes(s) + bytes <= budget) s
    else {
      val ranked = rankCkpts(s, inc.text.uid, inc.place)
      val split = splitLruVictim(s, budget, inc.forGrid, pinned, protectedUid)
      val reserved = sharedReserve(s, ranked, budget)
      val victim = if (FIX_COST_RANKED) cheapestVictim(s, ranked, pinned, protectedUid, reserved) else split
      val may = storedUids(s).filter(u => not(pinned.contains(u)) and u != protectedUid)
      val ordinary = may.exclude(reserved)
      val eligible = if (ordinary == Set()) may else ordinary
      if (victim == 0) { ...s, badBudget: s.badBudget or may != Set() }
      else {
        val w1 = noteWit(s.wit, "evicted-against-split-lru", victim != split)
        val w2 = noteWit(w1, "evicted-tail-by-cost", victim > TAIL_UID and victim != split)
        val w3 = noteWit(w2, "evict-reads-disk-link", s.tailCkpts.indices().exists(i => {
          val u = tailUid(s.tailCkpts.nth(i).id)
          ranked.get(u).at.node < 0 and ranked.get(u).before > 0 }))
        val w4 = noteWit(w3, "evict-keeps-fork", ranked.keys().exists(u => u != victim and continuedBy(ranked, u) > 1))
        val w5 = noteWit(w4, "evict-skips-kept", s.useLru.indices().exists(i => {
          val u = s.useLru.nth(i)
          not(may.contains(u)) and costLess(ranked, u, victim) }))
        val sFlag = {
          ...s, wit: noteWit(w5, "shared-reserve", reserved != Set() and ordinary != Set()),
          badShared: s.badShared or (reserved.contains(victim) and ordinary != Set()) or
            (SHARED_HINTS and not(reserveSound(s, inc, budget, reserved))),
          badPinned: s.badPinned or not(may.contains(victim)),
          // The whole budget is for both kinds, and a small one still has room for 4 grid payloads or 2 tails.
          badBudget: s.badBudget or
            storeTotalBytes(s) + inc.text.bytes <= maxInt(s.cacheBudget, if (inc.forGrid) GRID_BUDGET_FLOOR else 2 * inc.text.bytes),
          badEvictOrder: s.badEvictOrder or (eligible.contains(victim) and not(victimIsCheapest(s, inc.text, inc.place, eligible, victim))),
        }
        if (victim < TAIL_UID) eraseGridCkpt(sFlag, victim) else eraseTailCkpt(sFlag, victim - TAIL_UID)
      }
    }
  }

  pure def evictFor(s: State, bytes: int, budget: int, inc: Incoming, pinned: Set[int], protectedUid: int): State =
    range(0, MAX_EVICTIONS).foldl(s, (cur, _) => evictForOneStep(cur, bytes, budget, inc, pinned, protectedUid))

  // NewRecord and EndSave (:291-303). The caller has put the new checkpoint `uid` into the store. Each checkpoint with a
  // place gets its new link, and each other one is one save older.
  pure def endSave(s: State, ranked: int -> Ranked, uid: int): State = {
    def older(age) = if (TRACK_AGES) age + 1 else 0
    val relinks = ranked.keys().exists(u => u != uid and ranked.get(u).before == uid)
    {
      ...s,
      gridCkpts: s.gridCkpts.keys().mapBy(cid => {
        val g = s.gridCkpts.get(cid)
        val linked = { ...g, before: if (ranked.get(cid).at.tokens > 0) ranked.get(cid).before else g.before }
        if (cid == uid) { ...linked, age: 0 } else { ...linked, age: older(g.age) }
      }),
      tailCkpts: s.tailCkpts.foldl([], (acc, e) => {
        val c = ranked.get(tailUid(e.id))
        val late = if (c.at.node >= 0 or not(e.hasParentKey)) Set() else unknownTo(s, e, uid, ranked.get(uid).at)
        val linked = { ...e, before: c.before, late: late }
        acc.append(if (tailUid(e.id) == uid) { ...linked, age: 0 } else { ...linked, age: older(e.age) })
      }),
      useLru: s.useLru.append(uid),
      wit: noteWit(s.wit, "save-before-stored", relinks),
    }
  }

  // StoreGrid (:152-164). ok is false only for an optional payload that does not fit next to the ones that must stay.
  pure def storeGridCkpt(s: State, cid: int, ckpt: GridCkpt, optional: bool, pinned: Set[int], protectedUid: int): { st: State, ok: bool } = {
    val s0 = eraseGridCkpt(s, cid)
    val budget = maxInt(s.cacheBudget, GRID_BUDGET_FLOOR)
    val place = { node: ckpt.node, tokens: ckpt.tokenPos, branch: ckpt.branch, imgMode: ckpt.imgMode }
    val inc = { place: place, forGrid: true, text: { uid: cid, tenant: ckpt.tenant, branch: ckpt.branch,
                imgMode: ckpt.imgMode, tokens: ckpt.tokenPos, late: Set(), age: 0, bytes: GRID_BYTES } }
    val s1 = evictFor(s0, GRID_BYTES, budget, inc, pinned, protectedUid)
    if (optional and storeTotalBytes(s1) + GRID_BYTES > budget) { st: { ...s1, wit: noteWit(s1.wit, "optional-refused", true) }, ok: false }
    else {
      val ranked = rankCkpts(s1, cid, place)
      val over = storeTotalBytes(s1) + GRID_BYTES > maxInt(s.cacheBudget, GRID_BUDGET_FLOOR)
      { st: endSave({ ...s1, gridCkpts: s1.gridCkpts.put(cid, ckpt), badBudget: s1.badBudget or over }, ranked, cid), ok: true }
    }
  }

  // EvictForOffGrid and InsertOffGrid (:191-201)
  pure def insertTailCkpt(s: State, entry: TailCkpt): State = {
    val uid = tailUid(entry.id)
    val budget = maxInt(s.cacheBudget, 2 * entry.charge)
    val inc = { place: tailPlace(s, entry), forGrid: false, text: { uid: uid, tenant: entry.tenant, branch: entry.branch,
                imgMode: entry.imgMode, tokens: entry.tokens, late: Set(), age: 0, bytes: entry.charge } }
    val s1 = evictFor(s, entry.charge, budget, inc, Set(), 0)
    val ranked = rankCkpts(s1, uid, tailPlace(s1, entry))
    val over = storeTotalBytes(s1) + entry.charge > maxInt(s.cacheBudget, 2 * entry.charge)
    endSave({ ...s1, tailCkpts: [entry].concat(s1.tailCkpts), badBudget: s1.badBudget or over }, ranked, uid)
  }

  // What Rank() gives for each stored checkpoint. The conformance replay compares it after each step.
  type RankView = { before: int, saved: int, toEnd: int }
  pure def rankView(s: State): int -> RankView = {
    val ranked = rankCkpts(s, 0, NO_PLACE)
    ranked.keys().mapBy(u => { before: ranked.get(u).before, saved: savedTokens(ranked, u), toEnd: ranked.get(u).toEnd })
  }

  pure def withRanks(s: State): State = if (TRACK_WITNESSES) { ...s, ranks: rankView(s) } else s

  // ---- Prefix tree helpers (kv_page_pool.h:207-243, 1183-1403) ----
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

  // The node and each node above it.
  pure def pathOf(s: State, nid: int): Set[int] =
    range(0, MAX_NODES).foldl({ path: Set(), at: nid }, (acc, _) =>
      if (acc.at < 0) acc else { path: acc.path.union(Set(acc.at)), at: s.nodes.get(acc.at).parent }).path

  pure def coldNodes(s: State): Set[int] =
    NODE_IDS.filter(nid => s.nodes.get(nid).alive and s.pages.get(s.nodes.get(nid).pageId).st == "ColdCached")

  // The code compares the use stamps of cold pages only, with each other and with use_clock_. So the model keeps their ranks:
  // the oldest stamp is 1, and 0 is a stranded page. The stamp of an active page changes before anything reads it.
  pure def normUse(s: State): State = {
    val cold = coldNodes(s)
    val stamps = cold.map(nid => s.nodes.get(nid).lastUse).exclude(Set(0))
    {
      ...s,
      nodes: s.nodes.keys().mapBy(nid => {
        val n = s.nodes.get(nid)
        { ...n, lastUse: if (cold.contains(nid)) stamps.filter(u => u <= n.lastUse).size() else 0 }
      }),
      useClock: if (stamps.contains(s.useClock)) stamps.size() else stamps.size() + 1,
    }
  }

  // The insertion of AddToEvictionListIfColdLeaf (kv_page_pool.h:1117-1125): the oldest use first. Of equal uses the new leaf
  // goes first, or last when no leaf has a newer use.
  pure def insertByUse(s: State, leaves: List[int], nid: int): List[int] = {
    val use = s.nodes.get(nid).lastUse
    if (not(FIX_LEAVES_BY_USE) or leaves.length() == 0 or s.nodes.get(leaves.nth(leaves.length() - 1)).lastUse <= use) leaves.append(nid)
    else {
      val at = range(0, leaves.length()).foldl(-1, (found, i) =>
        if (found >= 0) found else if (s.nodes.get(leaves.nth(i)).lastUse >= use) i else -1)
      leaves.slice(0, at).append(nid).concat(leaves.slice(at, leaves.length()))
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
        protectedLru: insertByUse(s, s.protectedLru, nid),
        nodes: s.nodes.set(nid, { ...n, tier: "Protected" }),
      } else {
        ...s,
        probationLru: insertByUse(s, s.probationLru, nid),
        nodes: s.nodes.set(nid, { ...n, tier: "Probation" }),
      }
    }
  }

  // KvPagePool::RestartUse (kv_page_pool.h:1103-1110)
  pure def restartUse(s: State, nid: int): State =
    if (nid < 0 or s.nodes.get(nid).lastUse == s.useClock) s
    else {
      val up = range(0, MAX_NODES).foldl({ st: removeFromEvictList(s, nid), at: nid }, (acc, _) =>
        if (acc.at < 0 or acc.st.nodes.get(acc.at).lastUse >= acc.st.useClock) { ...acc, at: -1 }
        else {
          val n = acc.st.nodes.get(acc.at)
          { st: { ...acc.st, nodes: acc.st.nodes.set(acc.at, { ...n, lastUse: acc.st.useClock }) }, at: n.parent }
        })
      addToEvictListIfColdLeaf(up.st, nid)
    }

  // KvPagePool::RestartColdAge (kv_page_pool.h:1329-1335): the page and its ancestors are not expired any more.
  pure def restartColdAge(s: State, nid: int): State =
    pathOf(s, nid).fold(s, (cur, up) => {
      val pid = cur.nodes.get(up).pageId
      { ...cur, pages: cur.pages.set(pid, { ...cur.pages.get(pid), expiry: "No" }) }
    })

  // The promise of the use stamps: after a text was used, each of its cold pages has a newer use than each other cold page,
  // and no page has an older use than the page after it. A release has a stamp of its own. A reload and a resume take the
  // stamp of the last release, so the pages of that release can be equal.
  pure def noteUseOrder(s: State, used: Set[int], ownStamp: bool): State = {
    val cold = coldNodes(s)
    def use(nid) = s.nodes.get(nid).lastUse
    val newest = cold.intersect(used).forall(a => cold.exclude(used).forall(b =>
      use(a) > use(b) or (not(ownStamp) and use(a) == use(b))))
    val pathInOrder = cold.intersect(used).forall(a => {
      val up = s.nodes.get(a).parent
      not(cold.contains(up)) or use(up) >= use(a)
    })
    { ...s, badUseOrder: s.badUseOrder or not(newest and pathInOrder) }
  }

  // AttachGdpCheckpointByKey (kv_page_pool.h:742-743) after the attach: a resume can use the page and its ancestors again.
  pure def useAttachedPage(s: State, nid: int): State = {
    val sAge = restartColdAge(s, nid)
    noteUseOrder(restartUse(sAge, nid), pathOf(s, nid), false)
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

  // KvPagePool::PinTreeNodeActive (kv_page_pool.h:1183-1198)
  pure def pinTreeNodeActive(s: State, nid: int, promote: bool): State = {
    val s1 = removeFromEvictList(s, nid)
    val s2 = if (promote) promoteNode(s1, nid) else s1
    val pid = s2.nodes.get(nid).pageId
    val p = s2.pages.get(pid)
    {
      ...s2,
      pages: s2.pages.set(pid, { ...p, st: "Active", ref: p.ref + 1, expiry: "No" }),
    }
  }

  // KvPagePool::DetachColdLeafNode + ReclaimEvicted (kv_page_pool.h:1286-1315, host_checkpoint_store.h:129-131)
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

  // The node and all nodes below it, each one after its children.
  pure def subtreeLeavesFirst(s: State, nid: int): List[int] = {
    val down = range(0, MAX_NODES).foldl([nid], (acc, i) =>
      if (i >= acc.length()) acc else s.nodes.get(acc.nth(i)).children.fold(acc, (xs, c) => xs.append(c)))
    down.foldl([], (acc, n) => [n].concat(acc))
  }

  // KvPagePool::EvictColdLeafOfSegment (kv_page_pool_segments.h:248-281): one node of a subtree, after its children left. Only a page of the
  // retiring segment goes to the disk.
  type Evicting = { st: State, pending: List[{ pid: int, ps: PendingSpill, ckptId: int }] }
  pure def evictColdPage(acc: Evicting, nid: int, retiringSeg: int, allowSpill: bool): Evicting = {
    val pid = acc.st.nodes.get(nid).pageId
    val key = acc.st.nodes.get(nid).key
    val kv = acc.st.pages.get(pid).kv
    val doSpill = allowSpill and segOfPage(pid) == retiringSeg
    val det = detachColdLeafNode(acc.st, nid, not(doSpill))
    val s1 = { ...det.st, evictedSincePrune: true }
    if (not(doSpill)) { ...acc, st: transitionToFree(s1, pid) }
    else {
      val s2 = { ...s1, pages: s1.pages.set(pid, { ...s1.pages.get(pid), st: "Spilling", ref: 0, node: -1, partialLen: 0, expiry: "No" }) }
      val hasCkpt = det.ckptId > 0 and s2.gridCkpts.keys().contains(det.ckptId)
      val gc = if (hasCkpt) s2.gridCkpts.get(det.ckptId) else { tenant: 0, branch: 0, imgMode: 0, exactMode: false, tokenPos: 0, version: 0, node: -1, before: 0, age: 0 }
      val ps: PendingSpill = {
        key: key, branch: kv.branch, imgMode: kv.imgMode,
        hasCkpt: hasCkpt, ckptId: det.ckptId, ckptExact: gc.exactMode,
        ckptPos: gc.tokenPos, ckptVersion: gc.version, replaceCkpt: s2.upgradedCkpts.contains(det.ckptId),
      }
      { st: s2, pending: acc.pending.append({ pid: pid, ps: ps, ckptId: det.ckptId }) }
    }
  }

  // KvPagePool::AttachFullPageToTree (kv_page_pool.h:1212-1233)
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
      children: Set(), ckptId: 0, ckptPos: 0, tier: "None", lastUse: 0,
    }
    val s3 = {
      ...s2,
      nodes: s2.nodes.set(nid, newNode),
      pages: s2.pages.set(pid, { ...p, node: nid, partialLen: 0 }),
    }
    { st: s3, nid: nid }
  }

  // KvPagePool::TransitionColdToFree (kv_page_pool.h:1337-1350)
  // Note: preserves p.kv to catch any stale-page read after realloc!
  pure def transitionToFree(s: State, pid: int): State = {
    val seg = segOfPage(pid)
    val p = s.pages.get(pid)
    {
      ...s,
      pages: s.pages.set(pid, { ...p, st: "Free", ref: 0, node: -1, partialLen: 0, expiry: "No" }),
      segFree: s.segFree.set(seg, s.segFree.get(seg).append(pid)),
    }
  }

  // KvPagePool::ReleaseActivePage (kv_page_pool.h:1365-1403)
  pure def releaseActivePage(s: State, pid: int, keepInCache: bool): State = {
    val p = s.pages.get(pid)
    if (p.ref <= 0) s
    else if (p.ref > 1) {
      ...s,
      pages: s.pages.set(pid, { ...p, ref: p.ref - 1 }),
    } else if (p.node >= 0) {
      val nid = p.node
      if (keepInCache or s.nodes.get(nid).children != Set()) {
        val s1 = {
          ...s,
          pages: s.pages.set(pid, { ...p, st: "ColdCached", ref: 0 }),
          nodes: s.nodes.set(nid, { ...s.nodes.get(nid), lastUse: s.useClock }),
        }
        addToEvictListIfColdLeaf(s1, nid)
      } else {
        val det = detachColdLeafNode(s, nid, true)
        transitionToFree(det.st, pid)
      }
    } else {
      transitionToFree(s, pid)
    }
  }

  // KvPagePool::ReleaseSequence (kv_page_pool.h:827-838): one use stamp for each released sequence.
  pure def releasePagesReverse(s: State, pids: List[int], keepInCache: bool): State = {
    val n = pids.length()
    val used = pids.foldl(Set(), (acc, pid) => acc.union(Set(s.pages.get(pid).node)))
    val sUse = { ...s, useClock: s.useClock + 1 }
    noteUseOrder(range(0, n).foldl(sUse, (cur, i) => releaseActivePage(cur, pids.nth(n - 1 - i), keepInCache)), used, true)
  }

  // PruneOrphanedOffGridCheckpoints (kv_spill_policy.h:34-61)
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
      val kept = res.kept.foldl(Set(), (acc, e) => acc.union(Set(e.id)))
      // on_drop passes the link of each dropped tail on (host_checkpoint_store.h:258-261)
      val sDrop = s.tailCkpts.foldl(s, (cur, e) => if (kept.contains(e.id)) cur else eraseTailCkpt(cur, e.id))
      { ...sDrop, evictedSincePrune: false, pruneRecheck: res.recheck }
    }

  // KvPagePool::RecoveryPrice. All leaves fit in the 32-candidate window in this model.
  // Each off-grid state needs its last full page. Use the page payload and actual tail charges
  // for the conformance replay, and small weights for TLC, as in the host budget model.
  // partial is false only for the witness of an eviction that depends on a tail before the leaf (evictOneColdLeaf).
  pure def recoveryPrice(s: State, nid: int, partial: bool): { work: int, bytes: int } = {
    def live(n) = s.gridCkpts.keys().contains(s.nodes.get(n).ckptId)
    val grid = live(nid)
    val deps = s.tailCkpts.foldl({ count: 0, extra: 0, charge: 0 }, (acc, e) =>
      if (e.hasParentKey and e.parentKey == s.nodes.get(nid).key)
        { count: acc.count + 1, extra: acc.extra + e.tokens % PAGE_TOKENS, charge: acc.charge + e.charge }
      else acc)
    if (not(grid) and deps.count == 0) { work: 0, bytes: 1 }
    else {
      val path = range(0, MAX_NODES).foldl({ at: s.nodes.get(nid).parent, nodes: [nid], pages: 1 }, (p, _) =>
        if (p.at < 0 or live(p.at)) p
        else {
          val node = s.nodes.get(p.at)
          val own = p.pages == p.nodes.length() and node.children.size() == 1 and s.pages.get(node.pageId).ref == 0
          { at: node.parent, nodes: p.nodes.append(p.at), pages: if (own) p.pages + 1 else p.pages }
        }
      )
      // A tail on an earlier page of the path keeps this page and the ones before it. The replay starts after its tokens
      // when they start the next page of the path (TailState).
      val near = s.tailCkpts.foldl({ rows: path.nodes.length() * PAGE_TOKENS, pages: path.pages }, (acc, e) => {
        val back = s.nodes.get(nid).key.depth + 1 - e.tokens / PAGE_TOKENS
        if (not(partial) or not(e.hasParentKey) or back <= 0 or back >= path.nodes.length()) acc
        else if (path.nodes.nth(back) != findNode(s, e.parentKey)) acc
        else {
          val len = e.tokens % PAGE_TOKENS
          val page = s.nodes.get(path.nodes.nth(back - 1)).key
          val resumes = sameTokens(e.branch, e.imgMode, page.tag, page.imgTag, e.tokens - len, len)
          { rows: if (resumes) minInt(acc.rows, back * PAGE_TOKENS - len) else acc.rows,
            pages: minInt(acc.pages, back) }
        }
      })
      val pageBytes = if (EXACT_BYTES) 983040 else 1
      { work: near.rows * (deps.count + (if (grid) 1 else 0)) + deps.extra,
        bytes: near.pages * pageBytes + deps.charge + (if (grid) GRID_BYTES else 0) }
    }
  }

  pure def cheaperLeaf(s: State, a: int, b: int, partial: bool): bool = {
    val x = recoveryPrice(s, a, partial)
    val y = recoveryPrice(s, b, partial)
    x.work * y.bytes < y.work * x.bytes
  }

  pure def allocationVictim(s: State, leaves: List[int], partial: bool): int = {
    val first = leaves.nth(0)
    if (leaves.length() == 1 or s.pages.get(s.nodes.get(first).pageId).expiry != "No") first
    else leaves.foldl(first, (best, n) => if (cheaperLeaf(s, n, best, partial)) n else best)
  }

  // KvPagePool::EvictOneColdLeaf (kv_page_pool.h:901-959)
  // byUse is EvictOrder::LeastRecentlyUsed, the order of a contraction. An allocation takes the unproven leaves first.
  // NextVictimIsUnproven (kv_page_pool.h:1086-1090): of two equal uses the unproven leaf goes first.
  pure def evictOneColdLeaf(s: State, allowSpill: bool, byUse: bool): { st: State, evicted: bool, pid: int, key: BlockKey, ckptId: int, kv: KvContent } = {
    def useOf(id) = s.nodes.get(id).lastUse
    def byPrice(partial) = allocationVictim(s, if (s.probationLru.length() > 0) s.probationLru else s.protectedLru, partial)
    val nid =
      if (s.probationLru.length() == 0 and s.protectedLru.length() == 0) -1
      else if (not(byUse)) byPrice(true)
      else if (s.probationLru.length() == 0) s.protectedLru.nth(0)
      else if (s.protectedLru.length() == 0) s.probationLru.nth(0)
      else if (not(byUse) or useOf(s.probationLru.nth(0)) <= useOf(s.protectedLru.nth(0))) s.probationLru.nth(0)
      else s.protectedLru.nth(0)
    if (nid < 0) { st: s, evicted: false, pid: -1, key: EMPTY_KEY, ckptId: 0, kv: EMPTY_KV }
    else {
      val n = s.nodes.get(nid)
      val pid = n.pageId
      val key = n.key
      val kv = s.pages.get(pid).kv
      val det = detachColdLeafNode(s, nid, not(allowSpill))
      val s1 = { ...det.st, evictedSincePrune: true,
        wit: noteWit(det.st.wit, "price-reads-tail", TRACK_WITNESSES and not(byUse) and byPrice(false) != nid) }
      if (not(allowSpill)) {
        { st: transitionToFree(s1, pid), evicted: true, pid: pid, key: key, ckptId: det.ckptId, kv: kv }
      } else {
        val p = s1.pages.get(pid)
        val s2 = {
          ...s1,
          pages: s1.pages.set(pid, { ...p, st: "Spilling", ref: 0, node: -1, partialLen: 0, expiry: "No" }),
        }
        { st: s2, evicted: true, pid: pid, key: key, ckptId: det.ckptId, kv: kv }
      }
    }
  }

  // KvPagePool::PopLowestFreePage (kv_page_pool_segments.h:283-293)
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

  // KvPagePool::AllocateUrgentPages (kv_page_pool.h:1409-1430)
  pure def allocateUrgentPages(s: State, count: int): { st: State, pids: List[int] } = {
    val sEv = range(0, MAX_PAGES).foldl(s, (cur, _) =>
      if (allocatableFreePages(cur) >= count) cur
      else {
        val ev = evictOneColdLeaf(cur, false, false)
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

  // ---- Hy4FlashPagedStorage::BindSlotPages (hy4flash_paged_kv.h:110-129) ----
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

  // ---- KvSegmentController::ExpandIfLow / EnsurePagesOrExpand (kv_segment_controller.h:190-228) ----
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

  // ---- Prefix matching (KvPagePool::PlanPrefix, kv_page_pool.h:207-243) ----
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

  // ---- Tail checkpoint matching (Hy4FlashPagedKvManager::Prefix::Matches, hy4flash_paged_kv.h:325-327) ----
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
  // hy4flash_paged_kv.h:469-479, paged_kv_coordinator.h:324-333, kv_segment_controller.h:400-422, kv_page_pool.h:776-823
  pure def reloadSpilledPrefix(s: State, tenant: int, branch: int, imgMode: int, prefixLen: int): State =
    if (not(ALLOW_SPILL) or prefixLen < PAGE_TOKENS) s
    else if (freeCount(s) == 0 and coldCachedCount(s) == 0 and not(canExpandSegment(s))) s
    else {
      val plan0 = planPrefix(s, tenant, branch, imgMode, prefixLen)
      val maxBlocks = prefixLen / PAGE_TOKENS
      // PlanSpilledPrefix (kv_spill_policy.h:292-314): find contiguous disk suffix up to last usable checkpoint/tail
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
      // RestoreSpilledPages loop (kv_segment_controller.h:406-421)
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
              // RestoreColdPageAfter (kv_page_pool.h:777-823): pin parent if no free pages so ancestors survive eviction!
              // RestartColdAge and RestartUse come before the pin, which would give the parent alone a new use.
              val pinParent = acc.parent >= 0 and allocatableFreePages(sExp) == 0
              val sUsed = restartUse(restartColdAge(sExp, acc.parent), acc.parent)
              val sPin = if (pinParent) pinTreeNodeActive(sUsed, acc.parent, false) else sUsed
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
                val sFresh = releaseActivePage(att.st, pid, true)
                val sCold = noteUseOrder(sFresh, pathOf(sFresh, att.nid), false)
                val sWit = { ...sCold, wit: noteWit(sCold.wit, "reloaded-page-from-ssd", true) }
                { st: sWit, parent: att.nid, stopped: false }
              }
            }
          }
        }
      ).st
    }

  // ---- Hy4FlashPagedKvManager::Find (hy4flash_paged_kv.h:480-510) ----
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
                  exactMode: dc.exactMode, tokenPos: n, version: dc.version, node: nid, before: 0, age: 0,
                }
                val sId = { ...acc.st, nextCkptId: newCid }
                // Protect shorter host tail until reload + attach succeed (hy4flash_paged_kv.h:502-507)
                val room = storeGridCkpt(sId, newCid, payload, true, Set(), if (acc.tailId > 0) tailUid(acc.tailId) else 0)
                val tailLeft = acc.tailId > 0 and not(tailUids(room.st).contains(tailUid(acc.tailId)))
                val stored = { ...room, st: { ...room.st, badPinned: room.st.badPinned or tailLeft } }
                if (not(stored.ok)) { ...acc, st: stored.st }
                else {
                  val sAtt = {
                    ...stored.st,
                    nodes: stored.st.nodes.set(nid, { ...stored.st.nodes.get(nid), ckptId: newCid, ckptPos: n }),
                    wit: noteWit(stored.st.wit, "reloaded-grid-ckpt", true),
                  }
                  { st: useAttachedPage(sAtt, nid), tokens: n, gridId: newCid, tailId: 0, done: true }
                }
              }
            }
          }
        }
      }
    )
    { st: r.st, tokens: r.tokens, gridId: r.gridId, tailId: r.tailId }
  }

  // ---- FifoAdmissionController::TryAdmitFront (kv_page_pool_admission.h:208-233) ----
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

  // ---- TryFinalizeRetiringSegment (kv_segment_controller.h:254-268) ----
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

  // ---- Complete one pending spill (kv_page_pool.h:1004-1025, kv_spill_policy.h:221-257) ----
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
      // TryFinalizeRetiringSegment if retiring segment is now completely free (kv_segment_controller.h:351)
      if (canFinalizeRetiring(sFifo)) finalizeRetiringSegment(sFifo, false, false) else sFifo
    }

  // ---- KvPagePool::CanonicalizeCompletedBlocks (kv_page_pool.h:626-636, 1237-1267) ----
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

  // ---- Pause / Release slot helpers (paged_kv_coordinator.h:277-288) ----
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

  // ---- Newest active slot (KvPagePool::NewestActiveSequence, kv_page_pool.h:855-866) ----
  pure def newestActiveSlot(s: State): int =
    SLOTS.fold(-1, (best, i) =>
      if (not(s.slots.get(i).active)) best
      else if (best < 0 or s.slots.get(i).admitOrder > s.slots.get(best).admitOrder) i
      else best
    )

  // ---- PagedKvCoordinator::AtCeiling (paged_kv_coordinator.h:460-473) ----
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
    children: Set(), ckptId: 0, ckptPos: 0, tier: "Protected", lastUse: 1,
  }
  pure val ADMIT_WAIT_PAGE0: PageDesc = {
    st: "ColdCached", ref: 0, node: 0, partialLen: 0, expiry: "No",
    kv: { written: PAGE_TOKENS, tenant: policyTenant(0, 0, false), branch: 0, blockIdx: 0, imgMode: 0 },
  }
  pure val ADMIT_WAIT_TAIL: TailCkpt = {
    id: 1, hasParentKey: true, parentKey: ADMIT_WAIT_KEY,
    tenant: policyTenant(0, 0, false), branch: 0, imgMode: 0, exactMode: false,
    tokens: 66, version: 1, charge: TAIL_BYTES,
    tailWrittenTenant: policyTenant(0, 0, false), tailWrittenBranch: 0, tailWrittenImgMode: 0,
    before: 0, age: 0, late: Set(),
  }

  // Initial reachable state for admit-partial (H1b): 2-block prefix B0 -> B1 where slot 0 pins B0 active
  // (ref=1) and B1 is ColdCached Protected with a tail checkpoint at 130 tokens; 4 pages free.
  pure val ADMIT_PARTIAL_B1_KEY: BlockKey = makeBlockKey(policyTenant(0, 0, false), 0, 1, 0)
  pure val ADMIT_PARTIAL_NODE0: TreeNode = {
    alive: true, proven: true, pageId: 0, parent: -1, key: ADMIT_WAIT_KEY,
    children: Set(1), ckptId: 0, ckptPos: 0, tier: "None", lastUse: 0,
  }
  pure val ADMIT_PARTIAL_NODE1: TreeNode = {
    alive: true, proven: true, pageId: 1, parent: 0, key: ADMIT_PARTIAL_B1_KEY,
    children: Set(), ckptId: 1, ckptPos: 128, tier: "Protected", lastUse: 1,
  }
  pure val ADMIT_PARTIAL_PAGE0: PageDesc = {
    st: "Active", ref: 1, node: 0, partialLen: 0, expiry: "No",
    kv: { written: PAGE_TOKENS, tenant: policyTenant(0, 0, false), branch: 0, blockIdx: 0, imgMode: 0 },
  }
  pure val ADMIT_PARTIAL_PAGE1: PageDesc = {
    st: "ColdCached", ref: 0, node: 1, partialLen: 0, expiry: "No",
    kv: { written: PAGE_TOKENS, tenant: policyTenant(0, 0, false), branch: 0, blockIdx: 1, imgMode: 0 },
  }
  pure val ADMIT_PARTIAL_GRID1: GridCkpt = {
    tenant: policyTenant(0, 0, false), branch: 0, imgMode: 0, exactMode: false, tokenPos: 128, version: 1,
    node: 1, before: 0, age: 0,
  }
  pure val ADMIT_PARTIAL_TAIL: TailCkpt = {
    id: 1, hasParentKey: true, parentKey: ADMIT_PARTIAL_B1_KEY,
    tenant: policyTenant(0, 0, false), branch: 0, imgMode: 0, exactMode: false,
    tokens: 130, version: 1, charge: TAIL_BYTES,
    tailWrittenTenant: policyTenant(0, 0, false), tailWrittenBranch: 0, tailWrittenImgMode: 0,
    before: 1, age: 0, late: Set(),   // the grid payload at 128 tokens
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

  action init = {
    nondet cacheBudget = CACHE_BUDGETS.oneOf()
    nondet disk = DISKS.oneOf()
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
      useClock: 1,
      disk: disk,
      pendingSpills: Map(),
      leakedSpilling: Set(),
      diskPages: Map(),
      diskCkpts: Map(),
      gridCkpts: if (CONFIG == "admit-partial") Map(1 -> ADMIT_PARTIAL_GRID1) else Map(),
      sharedLru: [],
      useLru: if (CONFIG == "admit-partial") [1, tailUid(1)] else if (CONFIG == "admit-wait") [tailUid(1)] else [],
      cacheBudget: cacheBudget,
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
      optionalsDone: 0,
      badTenantRead: false,
      badContentRead: false,
      badCheckpoint: false,
      badLifo: false,
      badUselessPause: false,
      badMissedPause: false,
      badCowOnDecode: false,
      badReloadLeak: false,
      badFreeOrder: false,
      badShared: false,
      badPinned: false,
      badBudget: false,
      badEvictOrder: false,
      badUse: false,
      badUseOrder: false,
      badIdleEvict: false,
      badPressureEvict: false,
      wit: Set(),
      ranks: Map(),
    }
  }

  // Action 1: Hy4FlashPagedKvManager::OpenSequence (hy4flash_paged_kv.h:348-374)
  // + PagedKvCoordinator::AdmitAndBind (paged_kv_coordinator.h:358-427)
  action openSeq(
    slot: int, branch: int, promptLen: int, baseTenant: int, policy: int,
    imgMode: int, cacheCtrl: str, exactMode: bool, allowHit: bool, injectRestoreFail: bool
  ): bool = all {
    st.opensDone < MAX_OPENS,
    not(st.slots.get(slot).active),
    not(st.slots.get(slot).bindDirty),
    ((not(STORE_CONFIG) and CONFIG != "spill-reload" and CONFIG != "idle-shrink") or slot == 0),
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
      // Reload + Find (hy4flash_paged_kv.h:363-368)
      val sReloaded =
        if (canHit and ALLOW_SPILL and totalPagesNeeded <= MAX_PAGES)
          reloadSpilledPrefix(sTen, effTenant, branch, effImgMode, promptLen - 1)
        else sTen
      val found =
        if (canHit and totalPagesNeeded <= MAX_PAGES)
          findBestMatch(sReloaded, effTenant, branch, effImgMode, promptLen - 1, true)
        else { st: sReloaded, tokens: 0, gridId: 0, tailId: 0 }
      val s1 = found.st
      // AdmitAndBind (paged_kv_coordinator.h:358-427)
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
          // KvPagePool::OpenSequence always recomputes PlanPrefix internally (kv_page_pool.h:334-337)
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
            // Restore checkpoint if effMatched > 0 (hy4flash_paged_kv.h:511-524)
            if (effMatched > 0 and injectRestoreFail) {
              // OpenRollback (paged_kv_coordinator.h:430-443): release with keep_in_cache=false, prune, detach!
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
                // H1b fix (paged_kv_coordinator.h:412-421): release shared pages (keep_in_cache=true),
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
                    val sTouchT = touchTailCkpt(sBound, te.id)
                    val sCopy = {
                      ...sTouchT,
                      pages: sTouchT.pages.set(tailPid, { ...sTouchT.pages.get(tailPid), kv: kvTail }),
                      wit: noteWit(sTouchT.wit, "restored-tail-ckpt", true),
                    }
                    sCopy
                  } else if (finalMatched > 0 and gridPresent) {
                    val sTouch = touchGridCkpt(sBound, found.gridId)
                    { ...sTouch, wit: noteWit(sTouch.wit, "restored-grid-ckpt", true) }
                  } else sBound
                // A resume is a use: the checkpoint is now the one with the last use, and no save is newer
                val usedUid = if (finalMatched == 0) 0 else if (found.tailId > 0) tailUid(found.tailId) else found.gridId
                val usedAge = if (usedUid == 0) 0 else if (usedUid < TAIL_UID) sRestored.gridCkpts.get(usedUid).age
                              else sRestored.tailCkpts.foldl(-1, (acc, e) => if (tailUid(e.id) == usedUid) e.age else acc)
                val notUsed = usedUid > 0 and (usedAge != 0 or sRestored.useLru.nth(sRestored.useLru.length() - 1) != usedUid)
                // Verify EVERY full page [0..finalMatched/64) actually holds matching tenant/branch/imgMode KV!
                val badFullPages = range(0, finalMatched / PAGE_TOKENS).indices().exists(b => {
                  val kv = sRestored.pages.get(allPids.nth(b)).kv
                  kv.written < PAGE_TOKENS or kv.tenant != effTenant or
                  not(branchesAgreeAt(kv.branch, branch, b)) or
                  prefixImageTag(kv.imgMode, b) != prefixImageTag(effImgMode, b)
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
                // A longer hit skips capture at the hinted page (hy4flash_paged_kv.h:374).
                // Only a resident checkpoint on this sequence can receive the hint.
                val hinted = if (SHARED_HINTS and finalMatched >= PAGE_TOKENS and promptLen > PAGE_TOKENS and imgMode == 0)
                  sRestored.nodes.get(sRestored.pages.get(allPids.nth(0)).node).ckptId else 0
                val resident = sRestored.gridCkpts.keys().contains(hinted)
                val promoted = if (resident) markShared(sRestored, hinted, PAGE_TOKENS) else sRestored
                {
                  ...promoted,
                  badShared: sRestored.badShared or (resident and (promoted.sharedLru.length() == 0 or
                    promoted.sharedLru.nth(0) != hinted or sRestored.gridCkpts.get(hinted).tenant != effTenant)),
                  admitSeq: newOrder,
                  slots: sRestored.slots.set(slot, slNew),
                  badTenantRead: sRestored.badTenantRead or (finalMatched > 0 and (badFullPages or restoredMeta.ten != effTenant)),
                  badContentRead: sRestored.badContentRead or badFullPages,
                  badUse: sRestored.badUse or notUsed,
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
  // (paged_kv_coordinator.h:158-167, hy4flash_backend.h:487-488)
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

  // MarkSharedGrid and MarkSharedOffGrid (host_checkpoint_store.h:98-104). The traces supply
  // a hint at 64 or 66 tokens. Capture selects the tenant-specific payload before marking it.
  // Only grid hints apply at Hy4.1 open. The tail hint exercises the other families' store path.
  pure def markShared(s: State, u: int, n: int): State =
    if (SHARED_HINTS and (n == 64 or n == 66)) { ...s, sharedLru: [u].concat(listRemove(s.sharedLru, u)) }
    else s

  // Action 3: Hy4FlashPagedKvManager::CaptureCheckpoint (hy4flash_paged_kv.h:391-414, 448-468)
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
          // CaptureTail (hy4flash_paged_kv.h:448-468)
          val hasParent = blocks > 0
          val parentKey = if (hasParent) sPruned.nodes.get(sPruned.pages.get(sl.pageIds.nth(blocks - 1)).node).key else EMPTY_KEY
          val priorList = sPruned.tailCkpts.foldl([], (acc, e) =>
            if (e.tenant == sl.tenant and e.tokens == n and branchesAgreePrefix(e.branch, sl.branch, n) and
                blockImageTag(e.imgMode, blocks * PAGE_TOKENS, rem) == blockImageTag(sl.imgMode, blocks * PAGE_TOKENS, rem) and
                (not(hasParent) or (e.hasParentKey and e.parentKey == parentKey)))
              acc.append(e)
            else acc
          )
          if (priorList.length() > 0 and refresh and priorList.nth(0).version >= MAX_VERSION) s0
          else if (priorList.length() > 0 and not(refresh)) {
            markShared(touchTailCkpt(sPruned, priorList.nth(0).id), tailUid(priorList.nth(0).id), n)
          } else {
            val sRmPrior = if (priorList.length() > 0) eraseTailCkpt(sPruned, priorList.nth(0).id) else sPruned
            val tid = sRmPrior.nextTailId + 1
            val tailKv = sRmPrior.pages.get(sl.pageIds.nth(blocks)).kv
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
              charge: tailCharge(rem),
              tailWrittenTenant: tailKv.tenant,
              tailWrittenBranch: tailKv.branch,
              tailWrittenImgMode: tailKv.imgMode,
              before: 0, age: 0, late: Set(),
            }
            val sIns = insertTailCkpt({ ...sRmPrior, nextTailId: tid }, newTail)
            markShared({ ...sIns, wit: noteWit(sIns.wit, "captured-tail-ckpt", true) }, tailUid(tid), n)
          }
        } else {
          // Grid checkpoint at block boundary (hy4flash_paged_kv.h:402-413)
          val nid = sPruned.pages.get(sl.pageIds.nth(blocks - 1)).node
          val node = sPruned.nodes.get(nid)
          val prevCid = node.ckptId
          if (prevCid > 0 and sPruned.gridCkpts.keys().contains(prevCid) and
              (not(refresh) or sPruned.gridCkpts.get(prevCid).version >= MAX_VERSION)) {
            markShared(sPruned, prevCid, n)
          } else {
            val newCid = sPruned.nextCkptId + 1
            val payload: GridCkpt = {
              tenant: sl.tenant, branch: sl.branch, imgMode: sl.imgMode,
              exactMode: sl.exactMode, tokenPos: n, version: if (refresh) 2 else 1, node: nid, before: 0, age: 0,
            }
            val stored = storeGridCkpt({ ...sPruned, nextCkptId: newCid }, newCid, payload, false, Set(), 0)
            val sAtt = {
              ...stored.st,
              nodes: stored.st.nodes.set(nid, { ...stored.st.nodes.get(nid), ckptId: newCid, ckptPos: n }),
            }
            val sEr = if (prevCid > 0) eraseGridCkpt(sAtt, prevCid) else sAtt
            val sUpg = if (refresh and s0.disk) { ...sEr, upgradedCkpts: sEr.upgradedCkpts.union(Set(newCid)) } else sEr
            markShared({ ...sUpg, wit: noteWit(sUpg.wit, if (refresh) "captured-grid-refresh" else "captured-grid-ckpt", true) }, newCid, n)
          }
        }
      }
    }),
  }

  // Action 3b: StoreGrid with pinned payloads, as DeepSeek-V4.1 calls it for a state from the disk
  // (deepseekv41_paged_kv.h:550-564). The page can already have a payload, and that one and the match so far must stay until
  // the new one has its place. The match so far is a tail (keepTail) or a grid payload. Hy4.1 has the same store.
  action storeOptional(nid: int, keepTail: bool): bool = all {
    st.optionalsDone < MAX_OPTIONALS,
    st.nodes.get(nid).alive,
    prefixSafe((st.nodes.get(nid).key.depth + 1) * PAGE_TOKENS, st.pages.get(st.nodes.get(nid).pageId).kv.imgMode),
    (not(keepTail) or st.tailCkpts.length() > 0),
    st' = letSt({ ...st, optionalsDone: st.optionalsDone + 1 }, s0 => {
      val n = s0.nodes.get(nid)
      val kv = s0.pages.get(n.pageId).kv
      val pos = (n.key.depth + 1) * PAGE_TOKENS
      val resident = if (s0.gridCkpts.keys().contains(n.ckptId)) n.ckptId else 0
      val best = s0.useLru.foldl(0, (b, u) => if (u < TAIL_UID and u != resident) u else b)
      val pinned = if (keepTail) Set(resident) else Set(best, resident)
      val keep = if (keepTail) tailUid(s0.tailCkpts.nth(0).id) else 0
      val cid = s0.nextCkptId + 1
      val payload: GridCkpt = {
        tenant: n.key.tenant, branch: n.key.tag, imgMode: kv.imgMode, exactMode: n.key.tenant % 2 == 1, tokenPos: pos,
        version: 1, node: nid, before: 0, age: 0,
      }
      val stored = storeGridCkpt({ ...s0, nextCkptId: cid }, cid, payload, true, pinned.exclude(Set(0)), keep)
      if (not(stored.ok)) stored.st
      else {
        val sAtt = { ...stored.st, nodes: stored.st.nodes.set(nid, { ...stored.st.nodes.get(nid), ckptId: cid, ckptPos: pos }) }
        val sUsed = useAttachedPage(sAtt, nid)
        val sEr = if (resident > 0) eraseGridCkpt(sUsed, resident) else sUsed
        val w = noteWit(sEr.wit, "optional-stored", true)
        { ...sEr, wit: noteWit(w, "optional-stored-after-image", kv.imgMode > 0 and n.key.imgTag == 0 and sEr.gridCkpts.get(cid).before > 0) }
      }
    }),
  }

  // Action 4: EnsureCapacityForStep + CommitDecodeTokens (paged_kv_coordinator.h:213-273)
  action decodeStep(slot: int, addTokens: int, allowPreempt: bool): bool = all {
    st.decodeSteps < MAX_DECODE_STEPS,
    st.slots.get(slot).active,
    not(st.slots.get(slot).bindDirty),
    st.slots.get(slot).writtenTokens == st.slots.get(slot).tokenCount,
    // A step that needs a page drains the finished writes (paged_kv_coordinator.h:221, 243). Which ones finished depends on
    // the writer thread, so a trace completes them in a step of its own first.
    (not(TRACK_WITNESSES) or st.pendingSpills.keys() == Set()),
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
      // 1. EnsureCapacityForStep (paged_kv_coordinator.h:213-228): check MaxTotalPages BEFORE ExpandIfLow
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
        // 2. MakeTailPrivate if tail was shared (hy4flash_paged_kv.h:377-387)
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
          // Canonicalize newly completed block AFTER overflow copy (paged_kv_coordinator.h:268-271)
          val sCanon =
            if (sl1.cacheCtrl != "bypass" and (nextTokens / PAGE_TOKENS) > (prevTokens / PAGE_TOKENS))
              canonicalizeBlocks(sUpd, slot, nextTokens / PAGE_TOKENS)
            else sUpd
          // kBindOnGrowthOnly: bind on growth or dedup (paged_kv_coordinator.h:266-271)
          val sBound =
            if (finalPages != prevPages) bindSlotPages(sCanon, slot, sCanon.slots.get(slot).pageIds, false).st
            else sCanon
          { ...sBound, wit: noteWit(sBound.wit, "decode-crossed-page", finalPages > prevPages) }
        }
      }
    }),
  }

  // Action 5: Fork an active sequence onto a free slot (kv_page_pool.h:423-445)
  action forkSeq(srcSlot: int, dstSlot: int): bool = all {
    ALLOW_FORK,
    st.forksDone < (if (TRACK_WITNESSES) 2 else 1),
    srcSlot != dstSlot,
    st.slots.get(srcSlot).active,
    not(st.slots.get(srcSlot).bindDirty),
    not(st.slots.get(dstSlot).active),
    not(st.slots.get(dstSlot).bindDirty),
    // ForkSequence requires all full blocks canonicalized (kv_page_pool.h:429-431)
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

  // Action 9: Hy4FlashPagedKvManager::SpillColdPages (paged_kv_coordinator.h:290-292, kv_segment_controller.h:372-385)
  pure def spillOneCold(s0: State, injectReadFail: bool): State = {
    val ev = evictOneColdLeaf(s0, true, false)
    if (not(ev.evicted)) s0
    else {
      val sCount = { ...ev.st, faultsDone: ev.st.faultsDone + (if (injectReadFail) 1 else 0) }
      val hasCkpt = ev.ckptId > 0 and sCount.gridCkpts.keys().contains(ev.ckptId)
      if (injectReadFail) {
        // KvSpillWriter::Evicted catch (kv_spill_policy.h:129-132): returns page to Free & reclaims ckpt!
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
    st.disk,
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
    // The replay flushes the writer, so in a trace each pending write completes in this step.
    st' = letSt(st, s0 =>
      if (TRACK_WITNESSES) s0.pendingSpills.keys().fold(s0, (cur, p) => completeOneSpill(cur, p, true))
      else completeOneSpill(s0, pid, true)),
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

  // A stored checkpoint, in RAM or on the disk, that a request can resume from and whose text has the page of key. This reads
  // the texts, and ExpireStrandedPages walks the tree.
  pure def resumesThrough(s: State, key: BlockKey): bool = {
    def through(tenant, branch, imgMode, tokens) =
      tokens / PAGE_TOKENS > key.depth and makeBlockKey(tenant, branch, key.depth, imgMode) == key
    or {
      s.gridCkpts.keys().exists(cid => {
        val g = s.gridCkpts.get(cid)
        through(g.tenant, g.branch, g.imgMode, g.tokenPos)
      }),
      s.tailCkpts.indices().exists(i => {
        val e = s.tailCkpts.nth(i)
        through(e.tenant, e.branch, e.imgMode, e.tokens) and (hasPrefixKey(s, e.parentKey) or hasDiskOrPendingPage(s, e.parentKey))
      }),
      s.diskCkpts.keys().exists(k => {
        val d = s.diskCkpts.get(k)
        through(k.tenant, d.branch, d.imgMode, d.tokenPos)
      }),
      s.pendingSpills.keys().exists(pid => {
        val p = s.pendingSpills.get(pid)
        p.hasCkpt and through(p.key.tenant, p.branch, p.imgMode, p.ckptPos)
      }),
    }
  }

  // KvPagePool::ExpireStrandedPages (kv_page_pool_segments.h:22-62): marks the path from each stored checkpoint to the root.
  // The cold pages without a mark expire, and they go first in the eviction order. A page that expired by age goes there too:
  // its parent can be usable by age, so the parent would get an older use than the page.
  pure def expireStranded(s: State): State = {
    // HostCheckpointStore::OffGridNodes (host_checkpoint_store.h:150-161)
    val offGrid = s.tailCkpts.foldl(Set(), (acc, e) => if (e.hasParentKey) acc.union(Set(findNode(s, e.parentKey))) else acc)
    val stored = NODE_IDS.filter(nid => {
      val n = s.nodes.get(nid)
      n.alive and n.ckptId > 0 and s.gridCkpts.keys().contains(n.ckptId)
    })
    val reached = stored.union(offGrid.exclude(Set(-1))).fold(Set(), (acc, nid) => acc.union(pathOf(s, nid)))
    range(0, totalPagesOf(s)).foldl(s, (cur, pid) => {
      val p = cur.pages.get(pid)
      if (p.st != "ColdCached" or reached.contains(p.node)) cur
      else {
        val old = cur.nodes.get(p.node)
        val w1 = noteWit(cur.wit, "stranded-expired", not(isExpired(p)))
        val w2 = noteWit(w1, "stranded-after-age", p.expiry == "Aged" and old.lastUse > 0)
        val sMark = { ...cur, pages: cur.pages.set(pid, { ...p, expiry: "Stranded" }), wit: w2 }
        if (old.lastUse == 0 and not(old.proven)) sMark
        else {
          val sOut = removeFromEvictList(sMark, p.node)
          val sOld = { ...sOut, nodes: sOut.nodes.set(p.node, { ...sOut.nodes.get(p.node), lastUse: 0, proven: false }) }
          addToEvictListIfColdLeaf(sOld, p.node)
        }
      }
    })
  }

  // The uses of the usable cold pages.
  pure def usableUses(s: State): Set[int] =
    coldNodes(s).filter(nid => not(isExpired(s.pages.get(s.nodes.get(nid).pageId)))).map(nid => s.nodes.get(nid).lastUse)

  // Action 12a: KvSegmentController::MaybeContractSegments without pressure and without an idle contraction
  // (kv_segment_controller.h:312-316). With a disk it runs no scan: the disk can have a checkpoint after a page that has none in RAM.
  action expireStrandedPages: bool = all {
    ALLOW_STRANDED_SCAN,
    st.retiringSeg < 0,
    coldCachedCount(st) > 0,
    (not(TRACK_WITNESSES) or st.pendingSpills.keys() == Set()),
    // OffGridNodes gives nothing while a tail does not know its page (hasParentKey), so the scan does not run then.
    st' = letSt(st, s0 =>
      if (s0.disk or s0.tailCkpts.indices().exists(i => not(s0.tailCkpts.nth(i).hasParentKey) and s0.tailCkpts.nth(i).tokens >= 64)) s0
      else expireStranded(s0)),
  }

  // Action 12b: KvPagePool::ExpireColdPages (kv_page_pool_segments.h:67-79). A page with an older use is cold for a longer time, so
  // the pages up to one use go over the age limit. The eviction order stays the same.
  action expireAgedPages(upTo: int): bool = all {
    ALLOW_AGE_LIMIT,
    st' = letSt(st, s0 => coldNodes(s0).fold(s0, (cur, nid) => {
      val pid = cur.nodes.get(nid).pageId
      val p = cur.pages.get(pid)
      if (isExpired(p) or cur.nodes.get(nid).lastUse > upTo) cur
      else { ...cur, pages: cur.pages.set(pid, { ...p, expiry: "Aged" }), wit: noteWit(cur.wit, "aged-expired", true) }
    })),
  }

  // evict_from in BeginShrinkTailSegment (kv_page_pool_segments.h:111-116): a cold page and its descendants leave.
  pure def evictSubtreeAt(acc: Evicting, pid: int, tailSeg: int, allowSpill: bool): Evicting = {
    val nid = acc.st.pages.get(pid).node
    val order = subtreeLeavesFirst(acc.st, nid)
    val deep = acc.st.nodes.get(order.nth(0)).key.depth > acc.st.nodes.get(nid).key.depth + 1
    val sW = { ...acc.st, wit: noteWit(acc.st.wit, "shrink-evicts-three-levels", deep) }
    order.foldl({ ...acc, st: sW }, (cur, n) => evictColdPage(cur, n, tailSeg, allowSpill))
  }

  // The loop that makes room for the kept pages of the last segment (kv_page_pool_segments.h:121-129): expired pages first, then the
  // least recently used leaf of the pool. An idle contraction evicts only expired pages.
  pure def makeRoomForTail(from: Evicting, tailSeg: int, idle: bool, allowSpill: bool): Evicting =
    range(0, MAX_PAGES).foldl({ ev: from, done: false }, (acc, _) => {
      val s = acc.ev.st
      val need = segCountInState(s, tailSeg, "Active") + segCountInState(s, tailSeg, "ColdCached")
      if (acc.done or allocatableFreePages(s) >= need) { ...acc, done: true }
      else {
        val expired = range(0, tailSeg * PAGES_PER_SEG).foldl(-1, (found, pid) => {
          val p = s.pages.get(pid)
          if (found >= 0) found else if (p.st == "ColdCached" and isExpired(p)) pid else -1
        })
        if (expired >= 0) { ...acc, ev: evictSubtreeAt(acc.ev, expired, tailSeg, allowSpill) }
        else if (idle) { ...acc, done: true }
        else {
          val leaf = evictOneColdLeaf(s, false, true)
          if (leaf.evicted) { ...acc, ev: { ...acc.ev, st: leaf.st } } else { ...acc, done: true }
        }
      }
    }).ev

  // KvPagePool::RelocateColdPage (kv_page_pool_segments.h:338-351) and the copy of its rows (kv_segment_controller.h:285-287)
  pure def relocateColdPage(s: State, srcPid: int): State = {
    val pop = popLowestFreePage(s)
    val page = pop.st.pages.get(srcPid)
    val sMove = {
      ...pop.st,
      pages: pop.st.pages.set(pop.pid, page),
      nodes: pop.st.nodes.set(page.node, { ...pop.st.nodes.get(page.node), pageId: pop.pid }),
    }
    transitionToFree(sMove, srcPid)
  }

  // The promise of a contraction, over the state before it and the state after the moves.
  // Idle: each page that leaves is over the age limit, or no stored checkpoint can reach it.
  // Pressure without a disk write: the usable pages that leave are as many as the pages without room, and no kept page has an
  // older use, proven or not.
  pure def noteShrinkRules(before: State, after: State, tailSeg: int, idle: bool, spill: bool): State = {
    def pageOf(nid) = before.pages.get(before.nodes.get(nid).pageId)
    val gone = coldNodes(before).filter(nid => not(after.nodes.get(nid).alive))
    val usable = coldNodes(before).filter(nid => not(isExpired(pageOf(nid))))
    val lost = gone.intersect(usable)
    val kept = usable.exclude(gone)
    val outside = 0.to(tailSeg - 1)
    val need = segCountInState(before, tailSeg, "Active") + coldCount(before, Set(tailSeg), false)
    val room = freeCount(before) - segCountInState(before, tailSeg, "Free") + coldCount(before, outside, true)
    val oldestLeft = lost.forall(g => kept.forall(k => before.nodes.get(g).lastUse <= before.nodes.get(k).lastUse))
    val idleLoss = gone.exists(nid =>
      pageOf(nid).expiry == "No" or (pageOf(nid).expiry == "Stranded" and resumesThrough(before, before.nodes.get(nid).key)))
    val moved = after.nodes.keys().exists(nid => coldNodes(before).contains(nid) and after.nodes.get(nid).alive and
      after.nodes.get(nid).pageId != before.nodes.get(nid).pageId)
    val w1 = noteWit(after.wit, "shrink-moved-cold", moved)
    val w2 = noteWit(w1, "idle-moved-cold", idle and moved)
    {
      ...after,
      badIdleEvict: after.badIdleEvict or (idle and idleLoss),
      badPressureEvict: after.badPressureEvict or
        (not(idle) and not(spill) and not(lost.size() == maxInt(0, need - room) and oldestLeft)),
      wit: noteWit(w2, "pressure-evicts-deficit", not(idle) and not(spill) and lost != Set() and kept != Set()),
    }
  }

  // Action 12: KvSegmentController::ShrinkTailSegmentNow (kv_segment_controller.h:270-296). idle is ShrinkReason::Idle, which never
  // writes to the disk. The other reasons, Pressure and Manual, have the same rules.
  action shrinkTail(idle: bool, allowSpillCold: bool, injectBindFail: bool, injectFreeFail: bool, injectTableFail: bool): bool = all {
    ALLOW_SHRINK,
    not(idle and allowSpillCold),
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
      } else if (idle and not(canIdleShrinkTail(sCnt))) {
        s0  // BeginShrinkTailSegment starts nothing (kv_page_pool_segments.h:98)
      } else {
        val tailSeg = sCnt.allocSegs - 1
        val segStart = tailSeg * PAGES_PER_SEG
        val segEnd = segStart + PAGES_PER_SEG
        val spill = allowSpillCold and sCnt.disk
        val sRet = { ...sCnt, retiringSeg: tailSeg }
        // Step 1: The expired pages of the tail segment leave, each with its subtree. With a disk write each cold page leaves.
        val evictTail = spill or (not(FIX_SHRINK_MOVES_COLD) and not(idle))
        val evTail = range(segStart, segEnd).foldl({ st: sRet, pending: [] }, (acc, pid) => {
          val p = acc.st.pages.get(pid)
          if (p.st == "ColdCached" and (evictTail or isExpired(p))) evictSubtreeAt(acc, pid, tailSeg, spill) else acc
        })
        val evRes = makeRoomForTail(evTail, tailSeg, idle, spill)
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
        // The kept cold pages move too (kv_page_pool_segments.h:143-152). A page without room would leave.
        val coldRes = range(segStart, segEnd).foldl({ st: relRes.st, pending: evRes.pending }, (acc, srcPid) =>
          if (acc.st.pages.get(srcPid).st != "ColdCached") acc
          else if (allocatableFreePages(acc.st) == 0) evictSubtreeAt(acc, srcPid, tailSeg, spill)
          else { ...acc, st: relocateColdPage(acc.st, srcPid) }
        )
        val sMoved = noteShrinkRules(sCnt, coldRes.st, tailSeg, idle, spill)
        // Step 3: RebindSequences BEFORE WriteEvictedPages (kv_segment_controller.h:284-294)
        // If BindSlotPages throws on one remapped slot, remaining remapped slots are also un-rebound (bindDirty).
        val bindRes = relRes.remapped.fold({ st: sMoved, threw: false }, (ba, slIdx) =>
          if (ba.threw) {
            val sl = ba.st.slots.get(slIdx)
            { st: { ...ba.st, slots: ba.st.slots.set(slIdx, { ...sl, bindDirty: true }) }, threw: true }
          } else {
            val br = bindSlotPages(ba.st, slIdx, ba.st.slots.get(slIdx).pageIds, injectBindFail)
            { st: br.st, threw: br.threw }
          }
        )
        if (bindRes.threw) {
          // ReturnEnqueuedSpills + ReclaimEvicted on catch (kv_segment_controller.h:290-292)
          val sRetSpills = coldRes.pending.foldl(bindRes.st, (cur, entry) => {
            val sF = transitionToFree(cur, entry.pid)
            if (entry.ckptId > 0) eraseGridCkpt(sF, entry.ckptId) else sF
          })
          { ...sRetSpills, wit: noteWit(sRetSpills.wit, "shrink-bind-fail", true) }
        } else {
          // Step 4: WriteEvictedPages + ReclaimEvicted
          val sEnq = coldRes.pending.foldl(bindRes.st, (cur, entry) => {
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
    st' = letSt(st, s0 => bindSlotPages(s0, slot, s0.slots.get(slot).pageIds, false).st),
  }

  // Action 14: Toggle host OOM for expand failure testing (lifo-cap config)
  action toggleOom: bool = all {
    ALLOW_EXPAND_FAIL,
    st' = { ...st, oomExpand: not(st.oomExpand) },
  }

  action rest: bool = all { st' = st }

  // ---- Step relation ----
  pure val PROMPT_LENS: Set[int] =
    if (TRACK_WITNESSES) Set(64, 66, 128, 130, 192)
    else if (CONFIG == "admit-partial") Set(130, 256)
    else if (CONFIG == "admit-wait") Set(67, 192)
    else if (CONFIG == "lifo-cap") Set(64, 128)
    else if (CONFIG == "faults") Set(64, 128)
    else if (CONFIG == "spill-reload") Set(66, 128)
    else if (CONFIG == "ckpt-cap") Set(64, 66)
    else if (CONFIG == "ckpt-cost" or CONFIG == "ckpt-disk") Set(130)
    else if (CONFIG == "ckpt-image") Set(194)
    else Set(66, 128)  // core and idle-shrink

  // ckpt-disk-tail: one text that also has a tail at 66 tokens, so a request can match a tail while the disk has a longer payload
  pure val ONE_TEXT = false
  pure val BRANCHES: Set[int] =
    if (TRACK_WITNESSES or CONFIG == "ckpt-cost" or CONFIG == "idle-shrink" or (CONFIG == "ckpt-disk" and not(ONE_TEXT))) Set(0, 1)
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

  // A trace with a small budget has one tenant and no images. Then its few checkpoints share texts and compete.
  val oneTenant: bool = TRACK_WITNESSES and st.cacheBudget != LARGE_BUDGET

  action step = any {
    nondet slot = SLOTS.oneOf()
    nondet branch = BRANCHES.oneOf()
    nondet promptLen = PROMPT_LENS.oneOf()
    nondet baseTenant = (if (oneTenant) Set(0) else BASE_TENANTS).oneOf()
    nondet policy = (if (oneTenant) Set(0) else POLICIES).oneOf()
    nondet imgMode = (if (oneTenant) Set(0) else IMG_MODES).oneOf()
    nondet cacheCtrl = CACHE_CTRLS.oneOf()
    nondet exactMode = EXACT_MODES.oneOf()
    nondet allowHit = Set(true).oneOf()
    nondet injectRestoreFail = (if (ALLOW_RESTORE_FAIL and (TRACK_WITNESSES or st.faultsDone < 1)) Set(false, true) else Set(false)).oneOf()
    openSeq(slot, branch, promptLen, baseTenant, policy, imgMode, cacheCtrl, exactMode, allowHit, injectRestoreFail),

    nondet slot = SLOTS.oneOf()
    nondet targetTokens = (
      if (TRACK_WITNESSES) Set(64, 66, 70, 128, 130, 192)
      else if (CONFIG == "admit-partial") Set(130, 256)
      else if (CONFIG == "admit-wait") Set(67, 192)
      else if (CONFIG == "spill-reload") Set(64, 66, 128)
      else if (CONFIG == "ckpt-cap") Set(64, 66)
      else if (CONFIG == "ckpt-cost") Set(64, 66, 128, 130)
      else if (CONFIG == "ckpt-disk") (if (ONE_TEXT) Set(64, 66, 128, 130) else Set(64, 128, 130))
      else if (CONFIG == "ckpt-image") Set(128, 192, 194)
      else if (CONFIG == "core" or CONFIG == "idle-shrink") Set(64, 66, 128)
      else Set(64, 128)
    ).oneOf()
    nondet doCanon = (if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or STORE_CONFIG or CONFIG == "spill-reload" or CONFIG == "idle-shrink") Set(true) else Set(true, false)).oneOf()
    prefillWrite(slot, targetTokens, doCanon),

    nondet slot = SLOTS.oneOf()
    captureCheckpoint(slot),

    nondet nid = NODE_IDS.oneOf()
    nondet keepTail = Set(true, false).oneOf()
    storeOptional(nid, keepTail),

    nondet slot = SLOTS.oneOf()
    nondet addTokens = (if (CONFIG == "lifo-cap") Set(1, 64) else Set(2)).oneOf()
    nondet allowPreempt = Set(true, false).oneOf()
    decodeStep(slot, addTokens, allowPreempt),

    nondet srcSlot = SLOTS.oneOf()
    nondet dstSlot = SLOTS.oneOf()
    forkSeq(srcSlot, dstSlot),

    nondet slot = SLOTS.oneOf()
    nondet keepInCache = (if (CONFIG == "admit-wait" or CONFIG == "admit-partial" or CONFIG == "spill-reload" or CONFIG == "ckpt-cost" or CONFIG == "ckpt-disk" or CONFIG == "ckpt-image" or CONFIG == "idle-shrink") Set(true) else Set(true, false)).oneOf()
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

    expireStrandedPages,

    all {
      usableUses(st) != Set(),
      nondet upTo = usableUses(st).oneOf()
      expireAgedPages(upTo),
    },

    nondet idle = Set(true, false).oneOf()
    nondet allowSpillCold = (if (ALLOW_SPILL) Set(false, true) else Set(false)).oneOf()
    nondet injectBindFail = (if (ALLOW_FAULT_INJECT) Set(false, true) else Set(false)).oneOf()
    nondet injectFreeFail = (if (ALLOW_FAULT_INJECT) Set(false, true) else Set(false)).oneOf()
    nondet injectTableFail = (if (ALLOW_FAULT_INJECT) Set(false, true) else Set(false)).oneOf()
    shrinkTail(idle, allowSpillCold, injectBindFail, injectFreeFail, injectTableFail),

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
          kv.written == PAGE_TOKENS and kv.tenant == expTen and branchesAgreeAt(kv.branch, sl.branch, b) and
          prefixImageTag(kv.imgMode, b) == prefixImageTag(sl.imgMode, b)
        }),
        // The restored turn checkpoint has the tenant, the tokens and the images of this text up to its place
        sl.restoredPos == 0 or (sl.restoredTenant == sl.tenant and branchesAgreePrefix(sl.restoredBranch, sl.branch, sl.restoredPos) and
          blockImageTag(sl.restoredImgMode, 0, sl.restoredPos) == blockImageTag(sl.imgMode, 0, sl.restoredPos)),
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
        p.kv.written == PAGE_TOKENS and p.kv.tenant == n.key.tenant and
        blockTokenTag(p.kv.branch, n.key.depth) == n.key.tag and prefixImageTag(p.kv.imgMode, n.key.depth) == n.key.prefixImg
      }
    }),
  }

  // 8. Checkpoint soundness & host budget cap:
  val checkpointSoundness: bool = and {
    not(st.badCheckpoint),
    // The payloads fit in the configured budget, or in the room that a small budget still gives
    storeTotalBytes(st) <= maxInt(maxInt(st.cacheBudget, GRID_BUDGET_FLOOR), 2 * tailCharge(MAX_TAIL_ROWS)),
    // Each stored checkpoint has one place in the order of use, and the pages name the grid payloads
    st.useLru.length() == storedUids(st).size(),
    st.useLru.indices().forall(i => storedUids(st).contains(st.useLru.nth(i))),
    st.gridCkpts.keys().forall(cid => st.nodes.get(st.gridCkpts.get(cid).node).alive and
                                      st.nodes.get(st.gridCkpts.get(cid).node).ckptId == cid),
    // Every grid checkpoint is at an image-safe grid boundary
    st.gridCkpts.keys().forall(cid => {
      val gc = st.gridCkpts.get(cid)
      gc.tokenPos > 0 and gc.tokenPos % PAGE_TOKENS == 0 and prefixSafe(gc.tokenPos, gc.imgMode) and
      // and its page has the key of its text
      st.nodes.get(gc.node).key == makeBlockKey(gc.tenant, gc.branch, gc.tokenPos / PAGE_TOKENS - 1, gc.imgMode)
    }),
    // Every tail checkpoint is at an image-safe off-grid position with matching tail bytes
    st.tailCkpts.indices().forall(i => {
      val tc = st.tailCkpts.nth(i)
      tc.tokens > 0 and tc.tokens % PAGE_TOKENS != 0 and prefixSafe(tc.tokens, tc.imgMode) and
      tc.tailWrittenTenant == tc.tenant and branchesAgreePrefix(tc.tailWrittenBranch, tc.branch, tc.tokens) and
      blockImageTag(tc.tailWrittenImgMode, 0, tc.tokens) == blockImageTag(tc.imgMode, 0, tc.tokens) and
      // and its last full page has the images of its text
      (not(tc.hasParentKey) or tc.parentKey.prefixImg == prefixImageTag(tc.imgMode, tc.tokens / PAGE_TOKENS - 1))
    }),
  }

  // 8b. The budget of HostCheckpointStore is one budget: a checkpoint leaves only when the new one has no room in it,
  //     and a stored payload never goes over it, also not until the payload that it replaces leaves.
  val budgetIsShared: bool = not(st.badBudget)

  val sharedReserveSound: bool = not(st.badShared) and st.sharedLru.indices().forall(i => {
    val u = st.sharedLru.nth(i)
    storedUids(st).contains(u) and st.sharedLru.indices().forall(j => i == j or u != st.sharedLru.nth(j))
  })

  // 8c. The checkpoint that leaves costs least of the ones that may leave. Of equal ones the one with the oldest use leaves.
  //     The cost comes from whole texts here (victimIsCheapest), and from the tree and the links in the store.
  val cheapestCheckpointLeaves: bool = not(st.badEvictOrder)

  // 8d. A pinned payload and a protected tail never leave
  val keptCheckpointsStay: bool = not(st.badPinned)

  // 8e. A resume is a use
  val resumeCountsAsUse: bool = not(st.badUse)

  // 8f. A stored link names a stored checkpoint before this one in the same text, or none
  val storedLinksLive: bool = {
    val texts = storedTexts(st, 0, NO_PLACE)
    val links = st.tailCkpts.foldl(st.gridCkpts.keys().mapBy(cid => st.gridCkpts.get(cid).before), (m, e) =>
      m.put(tailUid(e.id), e.before))
    texts.forall(c => links.get(c.uid) == 0 or texts.exists(d => d.uid == links.get(c.uid) and startsText(d, c)))
  }

  // 8g. Rank gives each checkpoint the nearest stored one before it in its text, and the distance to the end of its text,
  //     also while the page of a tail is on the disk (then without the checkpoints of the late ghost)
  val ranksFollowTexts: bool = {
    val ranked = rankCkpts(st, 0, NO_PLACE)
    val texts = storedTexts(st, 0, NO_PLACE)
    val links = texts.map(c => c.uid).mapBy(u => texts.fold(0, (b, c) => if (c.uid == u) textBefore(texts, c) else b))
    val tokens = links.keys().mapBy(u => texts.fold(0, (t, c) => if (c.uid == u) c.tokens else t))
    ranked.keys() == links.keys() and
    texts.forall(c => ranked.get(c.uid).before == links.get(c.uid) and ranked.get(c.uid).toEnd == textCost(links, tokens, st.sharedLru, c).toEnd)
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
    // Each list is in the order of last use, and a used text has the newest pages
    not(st.badUseOrder),
    [st.probationLru, st.protectedLru].indices().forall(k => {
      val leaves = [st.probationLru, st.protectedLru].nth(k)
      leaves.indices().forall(i => i == 0 or st.nodes.get(leaves.nth(i - 1)).lastUse <= st.nodes.get(leaves.nth(i)).lastUse)
    }),
    // A cold page is at least as new as the pages after it, and it is expired only when they are, because they leave with it
    coldNodes(st).forall(nid => {
      val n = st.nodes.get(nid)
      n.children.forall(cid => {
        val c = st.nodes.get(cid)
        st.pages.get(c.pageId).st == "ColdCached" and c.lastUse <= n.lastUse and
        (not(isExpired(st.pages.get(n.pageId))) or isExpired(st.pages.get(c.pageId)))
      })
    }),
    PAGE_IDS.forall(pid => not(isExpired(st.pages.get(pid))) or st.pages.get(pid).st == "ColdCached"),
  }

  // 10b. #297: an idle contraction evicts no usable cold page. The pages that leave are over the age limit, or no stored
  //      checkpoint can reach them.
  val idleKeepsUsablePages: bool = not(st.badIdleEvict)

  // 10c. A pressure contraction without a disk write evicts only the pages that have no room, and the oldest use first.
  val pressureEvictsDeficit: bool = not(st.badPressureEvict)

  // 10d. A page that the scan marked as stranded stays out of reach: no request can resume from a checkpoint at or after it.
  val strandedStaysUnreachable: bool =
    coldNodes(st).forall(nid => {
      val n = st.nodes.get(nid)
      st.pages.get(n.pageId).expiry != "Stranded" or not(resumesThrough(st, n.key))
    })

  // 11. LIFO preemption soundness (catches Finding H2!):
  val lifoPauseOrderValid: bool = and {
    not(st.badLifo),
    not(st.badUselessPause),
    not(st.badMissedPause),
  }

  // ---- Witness invariants (must be violated by quint run --mbt to generate rich traces) ----
  val witnessRestoredGrid = not(st.wit.contains("restored-grid-ckpt"))
  val witnessRestoredTail = not(st.wit.contains("restored-tail-ckpt"))
  val witnessSharedReserve = not(st.wit.contains("shared-reserve"))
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
  val witnessEvictAgainstSplitLru = not(st.wit.contains("evicted-against-split-lru"))
  val witnessEvictTailByCost = not(st.wit.contains("evicted-tail-by-cost"))
  val witnessEvictReadsDiskLink = not(st.wit.contains("evict-reads-disk-link"))
  val witnessEvictKeepsFork = not(st.wit.contains("evict-keeps-fork"))
  val witnessEvictSkipsKept = not(st.wit.contains("evict-skips-kept"))
  val witnessSaveBeforeStored = not(st.wit.contains("save-before-stored"))
  val witnessPassLinkOn = not(st.wit.contains("pass-link-on"))
  val witnessOptionalStored = not(st.wit.contains("optional-stored"))
  val witnessOptionalAfterImage = not(st.wit.contains("optional-stored-after-image"))
  val witnessShrinkThreeLevels = not(st.wit.contains("shrink-evicts-three-levels"))
  val witnessShrinkMovedCold = not(st.wit.contains("shrink-moved-cold"))
  val witnessIdleMovedCold = not(st.wit.contains("idle-moved-cold"))
  val witnessPressureDeficit = not(st.wit.contains("pressure-evicts-deficit"))
  val witnessStrandedExpired = not(st.wit.contains("stranded-expired"))
  val witnessStrandedAfterAge = not(st.wit.contains("stranded-after-age"))
  val witnessAgedExpired = not(st.wit.contains("aged-expired"))
  val witnessPriceReadsTail = not(st.wit.contains("price-reads-tail"))
  // Two pages with equal blocks and different images before them, each in the tree or on the disk
  val witnessImagesOneBlock = {
    val pageKeys = NODE_IDS.filter(i => st.nodes.get(i).alive).map(i => st.nodes.get(i).key).union(st.diskPages.keys())
    pageKeys.map(k => { ...k, prefixImg: 0 }).size() == pageKeys.size()
  }
}
