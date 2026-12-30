// The paged KV spill store inside one engine: the controller thread, the worker thread, a kill and a restart.
// Code at e4dc421: engine/runtime/kv_spill_io.h (IO) and engine/runtime/kv_spill_policy.h (PO).
// One action is one critical section (mu_ or disk_mu_) or one system call on a page file. The tags [P..] name the platform
// rules that platform_probe.py checks. siblings.qnt has the folders of other engines, so siblings_->Bytes() is 0 here.
module store {
  // --- Bounds ---------------------------------------------------------------------------------------------------------
  pure val KEYS = Set("A", "B")
  pure val PROTECTED = Set("B")   // the keys whose job has is_protected (IO:790-792)
  pure val CAP = 1                // cfg_.max_disk_bytes, in files of one size
  pure val MAX_JOBS = 3           // jobs in one run
  pure val MAX_ROT = 1            // files that go bad on the disk
  pure val CAN_CRASH = true
  // The fixes of the findings: true is the code now, false is the code of commit c257703.
  // F3: renameat and RecordDiskEntryLocked are one critical section, and a failed read removes an entry only when it is the one
  // that the read began with (DiskEntry::generation).
  pure val FIX_REMOVE = true
  pure val READ_CAN_FAIL = false    // openat or read can fail on a good file (EMFILE, ENFILE, EIO)
  // F6: a read that failed for another reason than ENOENT or a wrong content removes nothing.
  pure val FIX_READ_ERROR = true
  pure val PENDING_FIRST = true   // HasPendingPage before HasPage (PO:48, PO:145)
  pure val STOP_AFTER_LOSS = false  // true: a run ends at the first wrong removal (the conformance traces)

  type Job = { id: int, key: str }
  type Worker = { pc: str, id: int, key: str, ok: bool }
  type Reader = { pc: str, key: str, got: str, changed: bool }
  type Lru = { prob: List[str], prot: List[str], gone: Set[str] }

  // The disk
  var file: str -> str            // the page file of each key: "none", "good" or "bad"
  var staged: Set[str]            // keys with a .tmp. file in the folder
  // The memory of the store
  var up: bool
  var queue: List[Job]            // queue_
  var w: Worker                   // the worker; pc "wait" is !writing_
  var lru: Lru                    // probation_lru_ and protected_lru_; together they are disk_map_. gone is always empty
  var done: List[{ id: int, ok: bool }]  // completed_
  // The controller
  var c: Reader
  var nextId: int                   // the id of the next job; the job keeps its RAM page until the completion is drained
  var freed: Set[int]             // jobs whose page went back to the pool (CompleteSpill, kv_page_pool.h:1004-1025)
  var ckpt: str                   // an off-grid checkpoint on key A: "none", "check" (the next prune looks), "clean"
  // Ghosts
  var live: Set[str]              // written, recorded, and since then not evicted by the cap and not bad on the disk
  var recorded: Set[int]          // jobs that RecordDiskEntryLocked recorded
  var rots: int
  var servedBad: bool             // a reload returned bytes that are not the page
  var wrongPrune: bool            // a prune dropped a checkpoint whose page was on disk or on its way

  pure val WAIT: Worker = { pc: "wait", id: 0, key: "", ok: false }
  pure val IDLE: Reader = { pc: "idle", key: "", got: "", changed: false }
  pure val EMPTY: Lru = { prob: [], prot: [], gone: Set() }

  pure def has(l: List[str], k: str): bool = l.indices().exists(i => l[i] == k)
  pure def inMap(q: Lru, k: str): bool = has(q.prob, k) or has(q.prot, k)
  pure def count(q: Lru): int = q.prob.length() + q.prot.length()
  pure def drop(q: Lru, k: str): Lru = { ...q, prob: q.prob.select(x => x != k), prot: q.prot.select(x => x != k) }
  // DemoteProtectedToCapLocked (IO:1090-1101): the protected part holds at most half of the cap.
  pure def demote(q: Lru): Lru = 1.to(3).fold(q, (a, _) =>
    if (2 * a.prot.length() > CAP) { ...a, prot: a.prot.tail(), prob: a.prob.append(a.prot.head()) } else a)
  // EnforceDiskCapLocked (IO:1103-1123): probation first, the oldest first. The unlink is inside disk_mu_.
  pure def enforce(q: Lru, incoming: int): Lru = 1.to(3).fold(q, (a, _) =>
    if (count(a) + incoming <= CAP or count(a) == 0) a
    else if (a.prob.length() > 0) { ...a, prob: a.prob.tail(), gone: a.gone.union(Set(a.prob.head())) }
    else { ...a, prot: a.prot.tail(), gone: a.gone.union(Set(a.prot.head())) })
  pure def push(q: Lru, k: str): Lru =
    if (PROTECTED.contains(k)) demote({ ...q, prot: q.prot.append(k) }) else { ...q, prob: q.prob.append(k) }
  // TouchDiskEntry (IO:1164-1178): protected moves to the end, probation is promoted.
  pure def touch(q: Lru, k: str): Lru =
    if (inMap(q, k)) demote({ ...drop(q, k), prot: drop(q, k).prot.append(k) }) else q
  // The truth for the property: the page of k is queued or the worker writes it. pending() is the code's answer.
  pure def onItsWay(q: List[Job], x: Worker, k: str): bool =
    Set("make", "write", "rename", "record").contains(x.pc) and x.key == k or q.indices().exists(i => q[i].key == k)
  // HasPendingPage calls HasPending with no GDP window filters (IO:852, IO:867-876).
  pure def pending(q: List[Job], x: Worker, k: str): bool =
    (x.pc != "wait" and x.pc != "exit" and x.key == k) or q.indices().exists(i => q[i].key == k)

  action keepDisk = all { file' = file, staged' = staged }
  action keepController = all { c' = c, nextId' = nextId, freed' = freed, ckpt' = ckpt }
  action keepGhosts = all { live' = live, recorded' = recorded, rots' = rots, servedBad' = servedBad, wrongPrune' = wrongPrune }

  action init = all {
    file' = KEYS.mapBy(_ => "none"), staged' = Set(),
    up' = true, queue' = [], w' = WAIT, lru' = EMPTY, done' = [],
    c' = IDLE, nextId' = 1, freed' = Set(), ckpt' = "none",
    live' = Set(), recorded' = Set(), rots' = 0, servedBad' = false, wrongPrune' = false,
  }

  // --- The controller thread ----------------------------------------------------------------------------------------------
  // Only accepted page jobs enter the queue (PO:112-124, IO:978-988). A failed extraction returns the page directly.
  // The page stays Spilling until the controller drains its completion. The eviction triggers a prune (PO:39-42).
  action enqueue(k: str): bool = all {
    up, c.pc == "idle", nextId <= MAX_JOBS,
    queue' = queue.append({ id: nextId, key: k }), nextId' = nextId + 1,
    ckpt' = if (k == "A") "check" else ckpt,
    up' = up, w' = w, lru' = lru, done' = done, c' = c, freed' = freed, keepDisk, keepGhosts,
  }
  // DrainCompleted swaps the completed jobs under mu_ (IO:812-817). CompleteSpills returns only these pages (PO:213-220).
  action drain = all {
    up, c.pc == "idle", done.length() > 0,
    done' = [], freed' = freed.union(done.indices().map(i => done[i].id)),
    up' = up, queue' = queue, w' = w, lru' = lru, c' = c, nextId' = nextId, ckpt' = ckpt, keepDisk, keepGhosts,
  }
  // TryReloadPage calls ReloadFile (IO:887-894). Step 1 saves the generation under disk_mu_ or returns a miss (IO:1193-1199).
  action readStart(k: str): bool = all {
    up, c.pc == "idle", inMap(lru, k),
    c' = { pc: "open", key: k, got: "", changed: false },
    up' = up, queue' = queue, w' = w, lru' = lru, done' = done, nextId' = nextId, freed' = freed, ckpt' = ckpt, keepDisk, keepGhosts,
  }
  // Step 2 at 0cbe605: ReadVerifiedFile runs outside disk_mu_ (IO:1338-1368). The checked openat descriptor
  // retains the inode through a rename or unlink [P4, P8]. The private buffer lease spans verification and copy.
  // Fixed I/O and buffered retry use that descriptor. A lost completion gives Unread. Only good bytes pass SHA-256.
  action readFile(error: bool): bool = all {
    up, c.pc == "open",
    error implies (READ_CAN_FAIL and file.get(c.key) == "good"),
    c' = { ...c, pc: "end", got: if (error) "error" else file.get(c.key) },
    up' = up, queue' = queue, w' = w, lru' = lru, done' = done, nextId' = nextId, freed' = freed, ckpt' = ckpt, keepDisk, keepGhosts,
  }
  // Step 3: touch a good entry or remove a missing or invalid file (IO:1202-1204). With F3, RemoveDiskEntry compares
  // the saved generation under disk_mu_ and leaves a replacement intact (IO:1182-1188).
  action readEnd = {
    val verified = c.got == "good"
    val removes = not(verified) and not(FIX_REMOVE and c.changed) and not(FIX_READ_ERROR and c.got == "error")
    all {
      up, c.pc == "end",
      lru' = if (verified) touch(lru, c.key) else if (removes) drop(lru, c.key) else lru,
      file' = if (removes) file.set(c.key, "none") else file,
      servedBad' = (servedBad or (verified and c.got != "good")),
      // key and got have no meaning here. They keep the page of a failed read that a new write replaced, for witnessNewerFileStays.
      c' = if (not(verified) and c.changed and inMap(lru, c.key)) { ...IDLE, key: c.key, got: "newer" } else IDLE,
      staged' = staged, up' = up, queue' = queue, w' = w, done' = done, nextId' = nextId, freed' = freed, ckpt' = ckpt,
      live' = live, recorded' = recorded, rots' = rots, wrongPrune' = wrongPrune,
    }
  }
  // PruneOrphanedOffGridCheckpoints (PO:32-59) for a checkpoint whose page left RAM. It returns at once when no eviction came
  // and prune_recheck is false (PO:40). First HasPendingPage under mu_ (PO:48, IO:867-876).
  action pruneStart = {
    val seen = if (PENDING_FIRST) pending(queue, w, "A") else inMap(lru, "A")
    all {
      up, c.pc == "idle", ckpt == "check",
      c' = if (seen) IDLE else { pc: "prune", key: "A", got: "", changed: false },
      ckpt' = if (seen) "check" else "clean",
      up' = up, queue' = queue, w' = w, lru' = lru, done' = done, nextId' = nextId, freed' = freed, keepDisk, keepGhosts,
    }
  }
  // Then HasPage under disk_mu_ (PO:48, IO:878-882). On disk: keep it and set prune_recheck (PO:49). Else drop it (PO:53-54).
  action pruneEnd = {
    val seen = if (PENDING_FIRST) inMap(lru, "A") else pending(queue, w, "A")
    all {
      up, c.pc == "prune",
      ckpt' = if (seen) "check" else "none",
      wrongPrune' = (wrongPrune or (not(seen) and (onItsWay(queue, w, "A") or inMap(lru, "A")))),
      c' = IDLE,
      up' = up, queue' = queue, w' = w, lru' = lru, done' = done, nextId' = nextId, freed' = freed, keepDisk,
      live' = live, recorded' = recorded, rots' = rots, servedBad' = servedBad,
    }
  }
  // ~KvPageSpillStore: stop_ under mu_ (IO:734-740), then join (IO:741).
  action stop = all {
    up, c.pc == "idle",
    c' = { ...IDLE, pc: "join" },
    up' = up, queue' = queue, w' = w, lru' = lru, done' = done, nextId' = nextId, freed' = freed, ckpt' = ckpt, keepDisk, keepGhosts,
  }
  action join = all { up, c.pc == "join", w.pc == "exit", keepDisk, gone }

  // --- The worker thread (IO:1286-1329) -------------------------------------------------------------------------------------
  // The first critical section (IO:1289-1300). WriteVerifiedFile then makes the staging file with O_EXCL (IO:1234-1238).
  action pop = all {
    up, w.pc == "wait", queue.length() > 0,
    w' = { pc: "make", id: queue.head().id, key: queue.head().key, ok: false }, queue' = queue.tail(),
    up' = up, lru' = lru, done' = done, keepDisk, keepController, keepGhosts,
  }
  // At a stop the worker returns only with an empty queue (IO:1292).
  action exit = all {
    up, w.pc == "wait", c.pc == "join",
    queue.length() == 0,
    w' = { ...WAIT, pc: "exit" },
    queue' = queue, up' = up, lru' = lru, done' = done, keepDisk, keepController, keepGhosts,
  }
  // openat(O_CREAT | O_EXCL) (IO:1236-1238). ENOSPC gives no file, and the job fails [P9].
  action makeStaging(room: bool): bool = all {
    up, w.pc == "make",
    staged' = if (room) staged.union(Set(w.key)) else staged,
    w' = { ...w, pc: if (room) "write" else "finish" },
    file' = file, up' = up, queue' = queue, lru' = lru, done' = done, keepController, keepGhosts,
  }
  // The writes and the close (IO:1239-1241). ENOSPC there: the staging file leaves at once (IO:1242-1245) [P9].
  action writeStaging(room: bool): bool = all {
    up, w.pc == "write",
    staged' = if (room) staged else staged.exclude(Set(w.key)),
    w' = { ...w, pc: if (room) "rename" else "finish" },
    file' = file, up' = up, queue' = queue, lru' = lru, done' = done, keepController, keepGhosts,
  }
  // RecordDiskEntryLocked replaces the old entry and enforces the cap before it adds the new entry (IO:1144-1162).
  pure def recordLru(q: Lru, k: str): Lru = push(enforce(drop(q, k), 1), k)
  // With F3, disk_mu_ covers both renameat and RecordDiskEntryLocked (IO:1246-1251). Each open sees one file [P8].
  action rename = {
    val q = recordLru(lru, w.key)
    val renamed = file.set(w.key, "good")
    all {
      up, w.pc == "rename",
      staged' = staged.exclude(Set(w.key)),
      c' = if (c.key == w.key) { ...c, changed: true } else c,
      if (FIX_REMOVE) all {
        file' = KEYS.mapBy(k => if (q.gone.contains(k)) "none" else renamed.get(k)),
        lru' = { ...q, gone: Set() },
        w' = { ...w, pc: "finish", ok: true },
        live' = live.exclude(q.gone).union(Set(w.key)), recorded' = recorded.union(Set(w.id)),
      } else all {
        file' = renamed, lru' = lru, w' = { ...w, pc: "record" }, live' = live, recorded' = recorded,
      },
      up' = up, queue' = queue, done' = done, nextId' = nextId, freed' = freed, ckpt' = ckpt,
      rots' = rots, servedBad' = servedBad, wrongPrune' = wrongPrune,
    }
  }
  // Only the pre-F3 code has a separate record step (c257703, IO:1217).
  action record = {
    val q = recordLru(lru, w.key)
    all {
      up, w.pc == "record",
      lru' = { ...q, gone: Set() },
      file' = KEYS.mapBy(k => if (q.gone.contains(k)) "none" else file.get(k)),
      w' = { ...w, pc: "finish", ok: true },
      live' = live.exclude(q.gone).union(if (file.get(w.key) == "good") Set(w.key) else Set()), recorded' = recorded.union(Set(w.id)),
      staged' = staged, up' = up, queue' = queue, done' = done, keepController,
      rots' = rots, servedBad' = servedBad, wrongPrune' = wrongPrune,
    }
  }
  // The second critical section (IO:1320-1326): the completion and !writing_ come together, after the disk entry.
  action finish = all {
    up, w.pc == "finish",
    done' = done.append({ id: w.id, ok: w.ok }),
    w' = WAIT,
    up' = up, queue' = queue, lru' = lru, keepDisk, keepController, keepGhosts,
  }

  // --- The environment --------------------------------------------------------------------------------------------------------
  // The memory of the process is gone; the disk stays [P12].
  action gone = all {
    up' = false, queue' = [], w' = WAIT, lru' = EMPTY, done' = [], c' = IDLE, ckpt' = "none",
    nextId' = nextId, freed' = 1.to(nextId - 1), keepGhosts,
  }
  action crash = all { CAN_CRASH, up, keepDisk, gone }
  // The constructor (IO:720-724): ScanExistingFiles removes each .tmp. file (IO:1051-1054) and takes each page file, protected
  // by the flag in its header (IO:1062-1082), in directory order. Then the two caps.
  action start(order: List[str]): bool = {
    val found = order.select(k => file.get(k) != "none")
    val q = enforce(demote({ prob: found.select(k => not(PROTECTED.contains(k))),
                             prot: found.select(k => PROTECTED.contains(k)), gone: Set() }), 0)
    all {
      not(up),
      staged' = Set(),
      up' = true, lru' = { ...q, gone: Set() },
      file' = KEYS.mapBy(k => if (q.gone.contains(k)) "none" else file.get(k)),
      live' = live.exclude(q.gone),
      queue' = queue, w' = w, done' = done, keepController,
      recorded' = recorded, rots' = rots, servedBad' = servedBad, wrongPrune' = wrongPrune,
    }
  }
  // A page file goes bad: a media error, or a power loss after the rename, because no fsync comes before it (IO:1239-1247).
  action rot(k: str): bool = all {
    rots < MAX_ROT, file.get(k) == "good",
    file' = file.set(k, "bad"), rots' = rots + 1, live' = live.exclude(Set(k)),
    staged' = staged, up' = up, queue' = queue, w' = w, lru' = lru, done' = done, keepController,
    recorded' = recorded, servedBad' = servedBad, wrongPrune' = wrongPrune,
  }

  action step = all {
    not(STOP_AFTER_LOSS and (live.exists(k => file.get(k) != "good") or KEYS.exists(k => inMap(lru, k) and file.get(k) == "none"))),
    any {
      nondet k = KEYS.oneOf()
      any { enqueue(k), readStart(k), rot(k) },
      drain, readEnd, pruneStart, pruneEnd, stop, join,
      pop, exit, rename, record, finish,
      nondet room = Set(true, false).oneOf()
      any { makeStaging(room), writeStaging(room) },
      crash,
      nondet error = Set(false, READ_CAN_FAIL).oneOf()
      readFile(error),
      nondet order = Set(["A", "B", "C"], ["C", "B", "A"]).oneOf()
      start(order.select(k => KEYS.contains(k))),
    },
  }

  // --- Properties ---------------------------------------------------------------------------------------------------------------
  // A page that the store wrote and recorded stays readable until the cap evicts it or the disk damages it.
  val committedPagesStay = live.forall(k => file.get(k) == "good" and (up implies inMap(lru, k)))
  // HasPage never names a page with no file.
  val entriesHaveFiles = KEYS.forall(k => inMap(lru, k) implies file.get(k) != "none")
  // Each page file is counted, but for the moment between the rename and its record.
  val filesAreCounted = up implies KEYS.forall(k => file.get(k) != "none" implies (inMap(lru, k) or (w.pc == "record" and w.key == k)))
  val capHolds = up implies count(lru) <= CAP
  // A job is in one place: queued, being written, completed, or drained. So each page goes back to the pool once.
  val oneCompletion = 1.to(nextId - 1).forall(i => {
    val places = queue.indices().filter(j => queue[j].id == i).size() + done.indices().filter(j => done[j].id == i).size() +
      (if (w.pc != "wait" and w.id == i) 1 else 0) + (if (freed.contains(i)) 1 else 0)
    places == 1
  })
  // A completion that says "succeeded" comes after the record of its page.
  val successMeansRecorded = done.indices().forall(i => done[i].ok implies recorded.contains(done[i].id))
  val reloadIsVerified = not(servedBad)
  // A checkpoint is dropped only when its page is not on disk and not on its way, and one that stays is looked at again.
  val pruneKeepsLivePages = not(wrongPrune)
  val keptCheckpointIsChecked = c.pc == "idle" implies ckpt != "clean"
  // The staging file belongs to the write in progress: a failed write and a restart leave none.
  val noOrphanStaging = up implies staged.forall(k => (w.pc == "write" or w.pc == "rename") and w.key == k)
  val stopFinishesJobs = w.pc == "exit" implies queue.length() == 0

  // --- Witnesses ------------------------------------------------------------------------------------------------------------------
  val witnessLostPage = live.forall(k => file.get(k) == "good")
  val witnessPhantom = entriesHaveFiles
  val witnessReadDuringRename = not(c.pc == "end" and c.got == "good" and c.changed)
  val witnessReadOfEvicted = not(c.pc == "end" and c.got == "none" and not(inMap(lru, c.key)))
  val witnessBadRemoved = not(c.pc == "end" and c.got == "bad" and not(c.changed))
  val witnessReadError = not(c.pc == "end" and c.got == "error" and not(c.changed))
  val witnessNewerFileStays = not(c.pc == "idle" and c.got == "newer" and file.get(c.key) == "good")
  val witnessNoSpace = not(w.pc == "finish" and not(w.ok) and nextId > 2)
  val witnessPruneDrops = not(c.pc == "prune" and not(inMap(lru, "A")) and nextId > 2)
  val witnessPruneKeepsDisk = not(c.pc == "prune" and inMap(lru, "A"))
  val witnessPromoted = lru.prot.length() == 0
  val witnessFullMap = not(count(lru) == CAP and w.pc == "rename" and not(inMap(lru, w.key)))
}
