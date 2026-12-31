// The counts of unused identity folders that a scan keeps and uses again.
// Code: engine/runtime/state_siblings.h (SS): Trim, Scan, ScanFolder, Walk and Remove. siblings.qnt of the state-spill suite
// has the locks and the removal in single steps. This model has one other folder, and the time stamps of its directory.
// Promise: docs/CONVERSATION_CACHE.md: --state-disk-gib limits all files in the state folder.
module sibling_counts {
  pure val CAP = 2          // files of one unit
  pure val MAX_FILES = 2
  pure val LAST_TICK = 5    // one tick is 2 s in the replay
  pure val SETTLE = 1       // kSettleNs: a directory is settled when it changed more than this many ticks ago
  // The fix: the time for the settle test comes before the fstat of the directory. false is the code of commit 6fc8a9e, which reads the clock
  // after the walk.
  pure val FIX_SETTLE = true
  // The fix: a count without the size of each file does not stay.
  pure val FIX_UNREAD = true

  // The folder of the other identity. mtime is the coarse time stamp of its directory: two changes in one tick have one time.
  type Folder = { there: bool, held: bool, files: int, mtime: int }
  type Kept = { valid: bool, mtime: int, files: int }  // walks_[name]
  // pc: the next system call of the scan. idle, clock (clock_gettime of the fix), stat (fstat of the directory), test (flock on .lock), walk (readdir),
  // keep (the settle test), remove (flock of the removal). clock: the time that the scan read before the fstat.
  type Scan = { pc: str, force: bool, need: int, own: int, reuse: bool, mtime: int, clock: int, files: int, walked: bool, whole: bool }

  var now: int
  var f: Folder
  var kept: Kept
  var s: Scan
  var bytes: int       // bytes_
  // Ghosts: no other engine changed the folder since the start of this Trim; the last Trim ended with the right count and in
  // the cap.
  var quiet: bool
  var exact: bool
  var inCap: bool
  var heldFilesLeft: bool

  pure val IDLE: Scan = { pc: "idle", force: false, need: 0, own: 0, reuse: false, mtime: 0, clock: 0, files: 0, walked: false, whole: true }
  pure val NOTHING: Kept = { valid: false, mtime: 0, files: 0 }

  action init = {
    nondet files = Set(0, 1, 2).oneOf()
    all {
      now' = 0, f' = { there: true, held: false, files: files, mtime: 0 }, kept' = NOTHING, s' = IDLE, bytes' = 0,
      quiet' = true, exact' = true, inCap' = true, heldFilesLeft' = false,
    }
  }
  pure def over(x: Scan, others: int): bool = x.own + x.need + others > CAP
  def unheldFiles(x: Folder): int = if (x.there and not(x.held)) x.files else 0

  // The end of a Trim: bytes_ gets the total.
  action endTrim(total: int, after: Folder): bool = all {
    s' = IDLE, bytes' = total,
    exact' = (quiet implies total == unheldFiles(after)),
    inCap' = (quiet implies not(over(s, unheldFiles(after)))),
  }
  // After the scan of the folder (SS:319-328): over the cap on a kept count means a second scan with full walks, and over
  // the cap on a full walk means a removal.
  action afterScan(files: int, walked: bool): bool =
    if (not(over(s, files))) endTrim(files, f)
    else all {
      s' = if (s.reuse) { ...s, pc: "clock", reuse: false, files: 0, walked: false, whole: true }
           else { ...s, pc: "remove", files: files, walked: walked },
      bytes' = bytes, exact' = exact, inCap' = inCap,
    }
  action keepRest = all { now' = now, quiet' = quiet, heldFilesLeft' = heldFilesLeft }

  // Trim up to the first system call on the folder (SS:310-313). own and need are in the cap: AdmitWriteSpace refuses others.
  action trim(own: int, need: int, force: bool): bool = {
    val x = { ...IDLE, pc: "clock", force: force, need: need, own: own }
    val start = { ...x, reuse: not(force) and not(over(x, bytes)) }
    all {
      s.pc == "idle", own + need <= CAP, f.there,
      s' = start, bytes' = bytes, exact' = exact, inCap' = inCap, f' = f, kept' = kept,
      now' = now, quiet' = true, heldFilesLeft' = heldFilesLeft,
    }
  }
  // The clock of the fix (SS:472).
  action readClock = all {
    s.pc == "clock",
    s' = { ...s, pc: "stat", clock: now },
    f' = f, kept' = kept, bytes' = bytes, exact' = exact, inCap' = inCap, keepRest,
  }
  // fstat of the directory, before the lock test (SS:472-474).
  action dirStat = all {
    s.pc == "stat",
    s' = { ...s, pc: "test", mtime: f.mtime },
    f' = f, kept' = kept, bytes' = bytes, exact' = exact, inCap' = inCap, keepRest,
  }
  // LOCK_SH on .lock, then the kept count when the directory has the same time (SS:477-493). A held folder gives no count,
  // and the end of the scan drops its kept count (SS:256-260).
  action lockTest = {
    val same = s.reuse and kept.valid and kept.mtime == s.mtime
    all {
      s.pc == "test", f' = f, keepRest,
      if (f.held) all { kept' = NOTHING, afterScan(0, true) }
      else if (same) all { kept' = kept, afterScan(kept.files, false) }
      else all { kept' = NOTHING, s' = { ...s, pc: "walk" }, bytes' = bytes, exact' = exact, inCap' = inCap },
    }
  }
  // The names and sizes (SS:495-511). An empty folder with a .lock is not Empty(), so it goes on to the settle test.
  // whole false: the fstatat of each file fails (EIO), and the walk goes on without their sizes.
  action walk(whole: bool): bool = all {
    s.pc == "walk", whole or f.files > 0,
    s' = { ...s, pc: "keep", files: if (whole) f.files else 0, walked: true, whole: whole },
    f' = f, kept' = kept, bytes' = bytes, exact' = exact, inCap' = inCap, now' = now, quiet' = (quiet and whole),
    heldFilesLeft' = heldFilesLeft,
  }
  // Settled, and the count that stays for later scans (SS:517-519).
  action keepCount = {
    val clock = if (FIX_SETTLE) s.clock else now
    val settled = clock - s.mtime > SETTLE
    all {
      s.pc == "keep", f' = f, keepRest,
      kept' = if (settled and (s.whole or not(FIX_UNREAD))) { valid: true, mtime: s.mtime, files: s.files } else NOTHING,
      afterScan(s.files, true),
    }
  }
  // Remove: the lock, then each file, .lock and the folder (SS:271-303). A live engine keeps the folder, and its bytes leave
  // the count.
  action remove = {
    val takes = not(f.held)
    val gone = { there: false, held: false, files: 0, mtime: 0 }
    all {
      s.pc == "remove", now' = now, quiet' = quiet, heldFilesLeft' = (heldFilesLeft or (takes and f.held)),
      if (takes) all { f' = gone, kept' = NOTHING, endTrim(0, gone) }
      else all { f' = f, kept' = kept, endTrim(0, f) },
    }
  }

  // Another engine of that identity. A start on an existing folder opens the old .lock and changes no directory entry.
  action outside(after: Folder): bool = all {
    f' = after, quiet' = false, now' = now, kept' = kept, s' = s, bytes' = bytes, exact' = exact, inCap' = inCap,
    heldFilesLeft' = heldFilesLeft,
  }
  action engineStarts = all { not(f.held), outside({ ...f, held: true, there: true, mtime: if (f.there) f.mtime else now }) }
  action engineWrites = all { f.held, f.files < MAX_FILES, outside({ ...f, files: f.files + 1, mtime: now }) }
  action engineEvicts = all { f.held, f.files > 0, outside({ ...f, files: f.files - 1, mtime: now }) }
  action engineStops = all { f.held, outside({ ...f, held: false }) }
  action tick = all {
    now < LAST_TICK, now' = now + 1, quiet' = quiet, f' = f, kept' = kept, s' = s, bytes' = bytes, exact' = exact, inCap' = inCap,
    heldFilesLeft' = heldFilesLeft,
  }
  action step = {
    nondet own = Set(0, 1).oneOf()
    nondet need = Set(0, 1).oneOf()
    nondet force = Set(true, false).oneOf()  // for a walk: each file gave its size
    any { trim(own, need, force), readClock, dirStat, lockTest, walk(force), keepCount, remove, engineStarts, engineWrites, engineEvicts,
          engineStops, tick }
  }

  // A kept count is right for as long as the directory has the time that is with it.
  val keptCountIsExact = (kept.valid and f.there and kept.mtime == f.mtime) implies kept.files == f.files
  // A Trim that no other engine disturbs ends with the files on the disk and in the cap.
  val undisturbedCountIsExact = exact
  val capAfterTrim = inCap
  // A choice of what to remove never comes from a kept count.
  val removalNeedsWalk = s.pc == "remove" implies s.walked
  // Files of a live engine do not leave through this engine.
  val heldFilesStay = not(heldFilesLeft)

  val witnessReuse = not(s.pc == "test" and s.reuse and kept.valid and kept.mtime == s.mtime and not(f.held))
  val witnessSecondScan = not(s.pc == "clock" and not(s.force) and not(s.reuse) and kept.valid)
  val witnessHeldAtRemoval = not(s.pc == "remove" and f.held)
  val witnessRemoval = not(s.pc == "remove" and not(f.held) and f.files == 2)
  val witnessChangeInWalk = not(s.pc == "keep" and s.files != f.files and s.mtime == f.mtime)
  val witnessStaleKept = not(kept.valid and f.there and kept.mtime != f.mtime and kept.files != f.files and s.pc == "test" and s.reuse)
  val witnessLateStart = not(s.pc == "walk" and f.held)
}
