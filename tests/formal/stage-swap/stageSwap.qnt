// Rust citations refer to rust/crucible-server/src/cli/ at the sync commit in fv.json.
// Linux rename(2), link(2), fsync(2), flock(2). A crash kills a process, not the OS.
module stageSwap {
  pure val AT_SYNC = false
  pure val mutant_old_reverse_rollback = false
  pure val mutant_ephemeral_created_list = false
  pure val mutant_unconditional_prev_adopt = false
  pure val mutant_publish_ref_before_fsync_swap = false

  // One recorded installation, two existing plugins and one addition. A retry can change tags.
  pure val OLD = "N-1"
  pure val TARGET = "N"
  pure val LATER = "N+1"
  pure val STALE = "N-2"
  pure val NONE = "absent"
  pure val RECORD = "release.json"
  pure val BIN = "crucible"
  pure val ADD = "added"
  pure val PLUGINS = Set("alpha", "beta", ADD)
  pure val FILES = PLUGINS.union(Set(RECORD, BIN))

  // self_update.rs:1089-1107,680-698. The proposal announces N before the first
  // plugin change. On rollback it restores the record last, even after a retry.
  pure val installOrder = if (AT_SYNC) List("alpha", "beta", ADD, RECORD, BIN)
                          else List(RECORD, "alpha", "beta", ADD, BIN)
  pure val undoOrder = if (AT_SYNC) List(ADD, BIN, RECORD, "beta", "alpha")
                       else if (mutant_old_reverse_rollback) List(BIN, RECORD, ADD, "beta", "alpha")
                       else List(BIN, ADD, "beta", "alpha", RECORD)
  pure val durableCreated = not(AT_SYNC or mutant_ephemeral_created_list)

  // live, prev and journal survive process exit. restoredBin is a trace-only flag.
  type Update = { pc: str, pos: int, live: str -> str, prev: str -> str, journal: bool,
                  backups: Set[str], created: bool, failed: bool, restoredBin: bool, origin: str, target: str,
                  shared: bool, adopt: bool }
  var u: Update

  // self_update.rs:1829-1849,2045-2056. A reinstall has unrelated .prev files.
  // The same alpha bytes can belong to both releases (self_update.rs:1054).
  pure def image(tag: str, shared: bool): str -> str = FILES.mapBy(f =>
    if (f == ADD and tag == OLD) NONE
    else if (f == "alpha" and shared and tag == TARGET) OLD else tag)
  def bundle(tag: str): str -> str = image(tag, u.shared)
  pure def startUpdate(seed: str): Update = {
    val tag = if (Set(TARGET, "queued").contains(seed)) TARGET else OLD
    val shared = seed == "shared"
    val prev = if (shared) image(NONE, false).set("alpha", STALE)
               else if (seed == "queued") image(OLD, false)
               else image(if (tag == TARGET) STALE else NONE, false)
    { pc: if (seed == "queued") "queued" else "stage", pos: 0, live: image(tag, shared), prev: prev,
      journal: false, backups: Set(), created: false, failed: false, restoredBin: false,
      origin: tag, target: TARGET, shared: shared, adopt: false }
  }

  // self_update.rs:715-742,841-869,960-968. Every modeled layout has a release record.
  val binary = u.live.get(BIN)
  val mismatched_release_tag = u.live.get(RECORD) != binary
  // self_update.rs:880-883,917-945. A delayed process started before a peer installed N.
  // The proposal reads the installed tag again after taking the lock.
  val installedTag = if (AT_SYNC and u.pc == "queued") OLD else binary
  val prior = FILES.filter(f => u.live.get(f) != bundle(binary).get(f) and u.prev.get(f) != NONE
                               and u.prev.get(f) == bundle(binary).get(f))

  // self_update.rs:794-817,943-974,1189-1229. Private extraction has no live effect.
  // Proposal: rebuild the entire undo list before even the first fallible swap.
  action stageBundle(changeTag: bool): bool = all {
    Set("stage", "queued", "crashed", "repair").contains(u.pc),
    // self_update.rs:762-764. A retry before the binary swap can request a different bundle.
    val retarget = changeTag and u.pc == "crashed" and binary == OLD
    val target = if (retarget) LATER else u.target
    val adoptPrev = installedTag != target or u.live.get(RECORD) != installedTag
    u' = { ...u, pc: "staged", pos: 0, origin: binary, failed: false, restoredBin: false,
           target: target, adopt: adoptPrev,
           backups: if (not(AT_SYNC) and adoptPrev) prior else Set(),
           created: adoptPrev and u.journal, journal: adoptPrev and u.journal },
  }

  // self_update.rs:1011-1033,1093-1107. The staged record has its own sync point.
  action stageMember = all {
    Set("staged", "next").contains(u.pc),
    u' = { ...u, pc: if (installOrder[u.pos] == RECORD) "stageRecord" else "inspect" },
  }
  // self_update.rs:1029-1033. Only an atomic replacement can expose these bytes.
  action stageRecord = all { u.pc == "stageRecord", u' = { ...u, pc: "inspect" } }

  val member = installOrder[u.pos]
  pure def advance(s: Update): Update =
    if (s.pos + 1 == installOrder.length()) { ...s, pc: "verify", pos: 0 }
    else { ...s, pc: "next", pos: s.pos + 1 }

  // self_update.rs:1036-1067,631-667. Copy to .prev without moving the live file.
  // For a new member, the proposed journal reaches disk before the first rename.
  action prepareFile = all {
    u.pc == "inspect",
    val live = u.live.get(member)
    val saved = u.backups.union(Set(member))
    // A digest match with the new file does not identify its .prev. Require
    // a match with the original bundle, even when an upgrade permits adoption.
    val belongs = AT_SYNC or u.prev.get(member) == bundle(u.origin).get(member)
    val adopt = u.prev.get(member) != NONE and (mutant_unconditional_prev_adopt or (u.adopt and belongs))
    // Preserve original backups on a different-tag retry. The crashed version is not a baseline.
    val tracked = u.backups.contains(member) or (member == ADD and u.created)
    u' = if (live == bundle(u.target).get(member)) advance({ ...u, backups: if (adopt) saved else u.backups })
         else if (tracked) { ...u, pc: "replace" }
         else if (live == NONE) { ...u, pc: "replace", created: true, journal: durableCreated }
         else { ...u, pc: "replace", prev: u.prev.set(member, live), backups: saved },
  }

  // self_update.rs:669-678,1067. Both rename and the sibling-copy path replace one name.
  action replaceFile = all {
    u.pc == "replace",
    u' = advance({ ...u, live: u.live.set(member, bundle(u.target).get(member)) }),
  }

  // self_update.rs:1236-1254. The hook can fail even if every file already matched.
  action verified = all { u.pc == "verify", u' = { ...u, pc: "updated", journal: false } }
  action swapFailed = all {
    Set("inspect", "replace", "stageRecord", "verify").contains(u.pc),
    u' = { ...u, pc: "undo", pos: 0 },
  }

  val restoring = undoOrder[u.pos]
  val removeAdded = restoring == ADD and u.created and u.live.get(ADD) != NONE
  val restorePrev = u.backups.contains(restoring) and u.prev.get(restoring) != NONE
  // self_update.rs:680-698. Proposed guards: if binary restore fails, stop before
  // changing its plugins. A plugin error must leave the mismatch visible.
  val keepRecord = not(AT_SYNC) and restoring == RECORD and u.failed
  val mustUndo = (removeAdded or restorePrev) and not(keepRecord)
  pure def nextUndo(s: Update): Update =
    if (s.pos + 1 == undoOrder.length()) { ...s, pc: "finishUndo", pos: 0 }
    else { ...s, pos: s.pos + 1 }

  // self_update.rs:682-697,669-678. A successful restore consumes exactly one .prev.
  action undoFile = all {
    u.pc == "undo",
    u' = nextUndo(if (not(mustUndo)) u
      else if (removeAdded) { ...u, live: u.live.set(ADD, NONE) }
      else { ...u, live: u.live.set(restoring, u.prev.get(restoring)), prev: u.prev.set(restoring, NONE),
             restoredBin: u.restoredBin or (restoring == BIN and binary == u.target) }),
  }

  // self_update.rs:684-695. A failed rename or unlink leaves the old name intact.
  action undoFailed = all {
    u.pc == "undo", mustUndo,
    val errored = { ...u, failed: true }
    u' = if (not(AT_SYNC) and restoring == BIN) { ...errored, pc: "finishUndo", pos: 0 }
         else nextUndo(errored),
  }

  // self_update.rs:1238-1250. Only a complete rollback can retire the proposed journal.
  action finishUndo = all {
    u.pc == "finishUndo",
    u' = { ...u, pc: if (u.failed) "repair" else "rolledBack", journal: u.failed and u.journal },
  }

  // self_update.rs:977-999,1236-1237. Process death releases the lock and loses both vectors.
  // Enable this from every in-flight phase, including the last rename before cleanup.
  action crashUpdate = all {
    not(Set("stage", "crashed", "rolledBack", "updated").contains(u.pc)),
    u' = { ...u, pc: "crashed", pos: 0, adopt: false, backups: Set(), created: false, failed: false, restoredBin: false },
  }

  // self_update.rs:736-742. Check the disk itself, including intermediate and crashed states.
  val pluginsMatch = PLUGINS.forall(p => u.live.get(p) == bundle(binary).get(p))
  val noSilentVersionSkew = mismatched_release_tag or pluginsMatch
  val rollbackPreservesRepairability =
    ((u.restoredBin or u.failed or u.pc == "crashed") and binary == OLD and not(pluginsMatch)) implies mismatched_release_tag
  val createdPluginsCleanedOnRollback = (u.pc == "rolledBack" and u.origin == OLD) implies u.live.get(ADD) == NONE
  val createdPluginTracked = (binary == OLD and u.live.get(ADD) != NONE) implies u.journal
  val rollbackRestoresOrigin = (u.pc == "rolledBack") implies u.live == bundle(u.origin)
  val noDowngradeToStalePrev = (u.origin != OLD) implies u.live == bundle(u.origin)
  val noStalePlugin = u.live.get("alpha") != STALE
  val queuedBinaryPreserved = (u.origin == TARGET) implies binary == TARGET
  // Isolate the post-verification rollback path even when an earlier forward fault exists.
  val restoredBinaryIsSafe = u.restoredBin implies noSilentVersionSkew
  val retriedRollbackIsClean = u.restoredBin implies createdPluginsCleanedOnRollback

  // One symbolic revision. C1 is immutable and complete. Only C2 can move.
  pure val C1 = "C1"
  pure val C2 = "C2"
  pure val VALID = "verified"
  pure val SCENARIOS = Set("cold", "oldRef", "sameRef", "unreferenced", "partial", "priorPending")
  // w and r are program counters. The shared lock has at most one owner.
  // seen is a reader's captured path. due and moved are trace-only fields.
  type Cache = { w: str, r: str, live: str, pending: str, dest: str, stage: str, old: str, seen: str, due: str, moved: bool }
  var c: Cache

  // hf_hub.rs:1344-1347,1382-1393,1418-1429. A second pull can pass the initial
  // miss before the first acquires .pull.lock. It need not see the first publication.
  pure def startPull(scenario: str): Cache = {
    w: "waiting", r: "idle", stage: NONE, old: NONE, seen: NONE, due: NONE, moved: false,
    live: if (scenario == "sameRef") C2 else if (Set("oldRef", "unreferenced").contains(scenario)) C1 else NONE,
    pending: if (scenario == "priorPending") C1 else NONE,
    dest: if (Set("sameRef", "unreferenced").contains(scenario)) VALID
          else if (scenario == "partial") "partial" else NONE
  }
  // stage_swap.rs:40-76, hf_hub.rs:464-473. Only recovery and publication need the reader lock.
  val writerOwns = not(Set("off", "waiting", "crashed", "done").contains(c.w))
  val readerOwns = Set("recover", "trimOld", "trimStage", "promote").contains(c.r)
  def complete(id: str): bool = id == C1 or (id == C2 and c.dest == VALID)
  // hf_hub.rs:769-819,1344-1357. A live ref takes precedence even if a new pull has staged a ref.
  val selected = if (c.live != NONE) c.live else c.pending
  // hf_hub.rs:571-602,630-636 and stage_swap.rs:506-509 check that a shard is
  // nonempty. The proposed recovery also checks the length of a copied shard.
  // hf_hub.rs:711-762 checks required assets, not the entire remote tree.
  pure val INCOMPLETE = Set("short", "missingTail")
  val weakHit = AT_SYNC and selected == C2 and INCOMPLETE.contains(c.dest)
  val hit = if (complete(selected) or weakHit) selected else NONE
  val expected = if (complete(c.pending)) c.pending else c.live

  // stage_swap.rs:357-424, hf_hub.rs:842-857,1423-1429. Recheck candidates under lock.
  // The two valid candidates name the same commit. Either can have the newer timestamp.
  val goodStage = Set("complete", VALID).contains(c.stage) or (AT_SYNC and INCOMPLETE.contains(c.stage))
  pure def recover(s: Cache, useStage: bool): Cache =
    if (s.dest != NONE) s
    else if (useStage) { ...s, dest: if (INCOMPLETE.contains(s.stage)) s.stage else VALID, stage: NONE }
    else if (s.old == VALID) { ...s, dest: VALID, old: NONE }
    else s
  action recoverDirectory(useStage: bool): bool = all {
    c.w == "recover" or c.r == "recover",
    val restored = recover(c, goodStage and (useStage or c.old != VALID))
    c' = if (c.w == "recover") { ...restored, w: "trimOld" } else { ...restored, r: "trimOld" },
  }
  // stage_swap.rs:418-422. Each directory removal has its own crash boundary.
  action pruneCandidate = any {
    all { c.w == "trimOld", c' = { ...c, old: NONE, w: "trimStage" } },
    all { c.w == "trimStage", c' = { ...c, stage: NONE, w: "blobs" } },
    all { c.r == "trimOld", c' = { ...c, old: NONE, r: "trimStage" } },
    all { c.r == "trimStage", c' = { ...c, stage: NONE, r: "hit", seen: hit } },
  }

  // hf_hub.rs:1418-1452,1249-1267; stage_swap.rs:128-168. A retry first reclaims
  // an interrupted swap. The private ref file sync precedes the .pending rename.
  action beginPull = all {
    Set("waiting", "crashed").contains(c.w), not(readerOwns), c.r != "settled",
    c' = { ...c, w: "recover", moved: false },
  }
  action writePending = any {
    all { c.w == "blobs", c' = { ...c, w: "refTemp" } },
    all { c.w == "refTemp", c' = { ...c, w: "writePending" } },
    all { c.w == "writePending", c' = { ...c, pending: C2,
          w: if (mutant_publish_ref_before_fsync_swap) "earlyPublish" else "mkdir" } },
  }

  // hf_hub.rs:1270-1286,1296-1327; stage_swap.rs:211-249. One normal link and one
  // regular shard, then one trailing tree entry. A crash before the last link can
  // leave a usable inventory without the full tree (hf_hub.rs:969-977,1045,1314).
  action materialize = any {
    all { c.w == "mkdir", c' = { ...c, stage: "empty", w: "symlink" } },
    all { c.w == "symlink", c' = { ...c, stage: "partial", w: "link" } },
    all { c.w == "link", c' = { ...c, stage: "missingTail", w: "tail" } },
    all { c.w == "link", nondet err = Set("EXDEV", "EMLINK").oneOf()
          c' = { ...c, w: err } },
    all { Set("EXDEV", "EMLINK").contains(c.w), c' = { ...c, w: "copying", stage: "short" } },
    all { c.w == "copying", c' = { ...c, stage: "missingTail", w: "tail" } },
    all { c.w == "tail", c' = { ...c, stage: "complete", w: "check" } },
    all { c.w == "check", c' = { ...c, stage: VALID, w: "activate" } },
  }

  // stage_swap.rs:287-354. A two-rename fallback has a gap. Proposal: if a
  // reader can name this complete commit, reuse it when exchange is unavailable.
  val pinned = selected == C2 and c.dest == VALID
  val needsBackup = AT_SYNC or not(pinned)
  action activate = any {
    all { c.w == "activate", c.dest == NONE,
          c' = { ...c, dest: c.stage, moved: true, stage: NONE, w: "syncDir" } },
    all { c.w == "activate", c.dest != NONE,
          c' = { ...c, dest: c.stage, moved: true, stage: c.dest, w: "syncDir" } },
    all { c.w == "activate", c.dest != NONE,
          c' = if (needsBackup) { ...c, old: c.dest, dest: NONE, w: "backedUp" }
               else { ...c, w: "syncDir" } },
    all { c.w == "backedUp", c' = { ...c, dest: c.stage, moved: true, stage: NONE, w: "syncDir" } },
    all { c.w == "syncDir", c' = { ...c, w: "prune" } },
    all { c.w == "prune", c' = { ...c, stage: NONE, old: NONE,
          w: if (mutant_publish_ref_before_fsync_swap) "done" else "publish" } },
  }

  // stage_swap.rs:344-349, hf_hub.rs:1333-1336,1453-1457. A failed second rename
  // can also fail to restore .old. Other link errors abort instead of copying.
  action pullError = any {
    all { Set("mkdir", "symlink", "link", "copying", "tail", "check", "activate").contains(c.w),
          c' = { ...c, w: "abort" } },
    all { c.w == "backedUp", nondet ok = Set(true, false).oneOf()
          c' = if (ok) { ...c, dest: c.old, old: NONE, w: "abort" } else { ...c, w: "abort" } },
    all { c.w == "abort", c' = { ...c, stage: NONE, w: "unlink" } },
    all { c.w == "unlink", c' = { ...c, pending: NONE, w: "done" } },
  }

  // stage_swap.rs:170-179, hf_hub.rs:1459-1462. rename replaces the ref and consumes .pending.
  action publish = any {
    all { c.w == "earlyPublish", c' = { ...c, live: c.pending, pending: NONE, w: "mkdir" } },
    all { c.w == "publish", c' = { ...c, live: c.pending, pending: NONE, w: "syncRef" } },
    all { c.w == "syncRef", c' = { ...c, w: "done" } },
  }
  // stage_swap.rs:40-76, hf_hub.rs:1419-1462. Do not run error cleanup on a crash.
  action crashWriter = all { writerOwns, c' = { ...c, w: "crashed" } }

  // hf_hub.rs:793-844,1344-1375. The precheck can race a pull. Offline hits and
  // read-only mounts need no mutation. A busy online reader can keep its checked hit.
  val candidates = selected == C2 and c.dest == NONE and (c.old != NONE or c.stage != NONE)
  action lookup = all {
    c.r == "idle",
    c' = { ...c, r: if (candidates) "candidates" else "hit", seen: hit },
  }
  action takeRecoveryLock = all {
    c.r == "candidates", not(writerOwns),
    c' = if (selected == C2) { ...c, r: "recover" } else { ...c, r: "hit", seen: hit },
  }
  action readOnly = all {
    Set("hit", "candidates").contains(c.r),
    c' = { ...c, r: "readOnly" },
  }

  // stage_swap.rs:181-209, hf_hub.rs:1351-1356. At sync, a live ref stops recovery.
  // A writable online retry also sweeps a pending miss in the proposed protocol.
  val skipLive = AT_SYNC and c.live != NONE
  val canResolve = not(AT_SYNC) or c.seen != NONE
  action online = all {
    c.r == "hit", not(writerOwns), c.pending != NONE,
    canResolve,
    c' = { ...c, r: if (skipLive) "settled" else "promote", due: expected },
  }
  // stage_swap.rs:199-208. Check the CURRENT target under lock, not the earlier
  // lookup. The proposal discards a missing target without replacing a valid ref.
  val promote = AT_SYNC or complete(c.pending)
  action resolvePending = all {
    c.r == "promote",
    val result = if (promote) c.pending else c.live
    c' = { ...c, live: result, pending: NONE, seen: if (AT_SYNC) c.seen else result, r: "settled" },
  }
  // stage_swap.rs:69-76,183-209. Check the result before another writer can run.
  action finishRead = all {
    Set("readOnly", "settled").contains(c.r),
    c' = { ...c, r: "idle", seen: NONE, due: NONE },
  }
  action crashReader = all {
    readerOwns or Set("hit", "candidates", "settled").contains(c.r),
    c' = { ...c, r: "idle", seen: NONE, due: NONE },
  }

  // hf_hub.rs:711-766,1344-1357. Absence on a cold cache is legal. A live ref is a promise.
  val exclusiveRecovery = not(writerOwns and readerOwns)
  val snapshotRefNeverDangles = c.live == NONE or complete(c.live)
  val pendingConverges = and {
    (c.r == "hit" and not(writerOwns) and c.pending != NONE) implies canResolve,
    (c.r == "settled") implies (c.pending == NONE and c.live == c.due and c.seen == c.due),
  }
  val checkedReader = Set("settled", "readOnly").contains(c.r) implies (c.seen == NONE or complete(c.seen))
  // Separate an interrupted publication from an already present C2 directory.
  val activatedPendingWins = (c.r == "settled" and c.moved and c.due == C2) implies c.live == C2
  val promotionIsSafe = (c.r == "settled" and c.live == C2 and c.seen == C1) implies snapshotRefNeverDangles
  val noMissingFilePublished = (c.live == C2) implies c.dest != "missingTail"
  val noShortCopyPublished = (c.live == C2) implies c.dest != "short"

  // self_update.rs:943-974 and hf_hub.rs:1418-1462 use different locks and trees.
  // Choose one system per run to avoid the product of independent state spaces.
  action init = any {
    nondet tag = Set(OLD, TARGET, "shared", "queued").oneOf()
    all { u' = startUpdate(tag), c' = { ...startPull("cold"), w: "off" } },
    nondet scenario = SCENARIOS.oneOf()
    all { u' = { ...startUpdate(OLD), pc: "off" }, c' = startPull(scenario) },
  }

  // self_update.rs:1236-1254; hf_hub.rs:1344-1462. Draw before picking an action:
  // a local nondet inside the fault branch would retry choices until it found zero.
  // Zero always permits a crash, so the draw affects sampling but not TLC reachability.
  action step = {
    nondet draw = 0.to(6).oneOf()
    any {
      all { c.w == "off", c' = c, any {
        nondet changeTag = Set(false, true).oneOf()
        stageBundle(changeTag),
        stageMember, stageRecord, prepareFile, replaceFile, verified, undoFile, finishUndo,
        all { draw == 0, any { crashUpdate, swapFailed, undoFailed } },
        all { Set("updated", "rolledBack").contains(u.pc), u' = u },
      } },
      all { u.pc == "off", u' = u, any {
        beginPull, writePending, materialize, activate, publish,
        nondet useStage = Set(false, true).oneOf()
        recoverDirectory(useStage),
        pruneCandidate, lookup, takeRecoveryLock, readOnly, online, resolvePending, finishRead,
        all { draw == 0, any { crashWriter, pullError, crashReader } },
      } },
    }
  }

  // Negative predicates: each ITF witness must end in a state that falsifies one.
  val witnessShared = not(u.pc == "rolledBack" and u.shared and u.restoredBin)
  val witnessInstalled = u.pc != "updated" or u.origin != OLD
  val witnessRollback = u.pc != "rolledBack" or not(u.restoredBin)
  val witnessRepair = not(u.failed and u.restoredBin and mismatched_release_tag)
  val witnessJournal = not(u.pc == "crashed" and u.journal and u.live.get(ADD) == TARGET and binary == OLD)
  val witnessReinstall = u.pc != "rolledBack" or u.origin != TARGET
  val witnessRetarget = not(u.target == LATER and u.pc == "rolledBack" and u.restoredBin)
  val witnessReadopted = not(u.pc == "staged" and u.created and u.live.get(ADD) == TARGET and u.target == LATER)
  val witnessEXDEV = c.w != "EXDEV"
  val witnessEMLINK = c.w != "EMLINK"
  val witnessCopy = c.w != "copying"
  val witnessShortCrash = not(c.w == "crashed" and c.stage == "short")
  val witnessReadOnly = not(c.r == "readOnly" and c.seen != NONE and writerOwns)
  val witnessBackup = c.w != "backedUp"
  val witnessRecovered = not(c.r == "trimOld" and c.dest == VALID and c.live == NONE)
  val witnessPromoted = not(c.r == "settled" and c.seen == C2 and c.w == "crashed" and c.moved)
  val witnessDiscarded = not(c.r == "promote" and c.live == C1 and c.pending == C2 and c.dest != VALID)
}
