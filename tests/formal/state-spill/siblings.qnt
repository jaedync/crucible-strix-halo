// One disk cap for the identity folders of one state folder: hold, scan, trim and removal between engine processes.
// Code at e4dc421: engine/runtime/state_siblings.h (SS) and the constructor and worker of engine/runtime/kv_spill_io.h (IO).
// StateDisk uses the same hold and trim (state_disk.h:47-71,732-734). Rebuild counts local files (state_disk_index.h:69-141).
// AdmitWriteSpace trims before MakeRoom (state_disk_io.h:312-336). The slot eviction policy is outside this model.
// One action is one system call that another process can see. Two calls are one action only where a comment gives the
// reason: no other process can tell the two orders apart.
// Each platform rule has a tag [P1] to [P12]: platform_probe.py checks it on a live Linux kernel. README.md lists the sources.
module siblings {
  // --- Bounds ---------------------------------------------------------------------------------------------------------
  pure val PROCS = Set("p1", "p2")
  pure val IDS = Set("a", "b")
  // The identity of each engine process, and the one sibling folder that its Trim sees.
  pure val ID_OF = Map("p1" -> "a", "p2" -> "b", "p3" -> "c")
  pure val TARGET = Map("p1" -> "b", "p2" -> "a", "p3" -> "a")
  pure val CAP = 2                  // cfg_.max_disk_bytes, in files of one size
  pure val DIRS = 1.to(6)           // directory inodes; the kernel can use a free number again [P4]
  pure val LOCKS = 1.to(8)          // .lock inodes
  pure val DISK_CAN_FILL = true     // another program can take or give back the last free space (ENOSPC [P9])
  pure val STOP_AFTER_LOSS = false  // true: a run ends at a loss (the conformance traces)
  pure val MAX_SHOCKS = -1          // kills and changes of the free space in one run; -1: no limit
  pure val NOTE_BRANCH = false      // true: `branch` names a rare branch of the last step (the conformance traces)
  // --- The fixes of the findings: true is the code now, false is the code of commit c257703 ------------------------------
  // F1: the hold and the removal without a .lock both take flock on the folder fd, which needs no new inode [P11]. The hold
  // keeps it. A removal that finds it busy tries the .lock again, and after 250 tries it only counts the files.
  pure val FIX_FOLDER_LOCK = true
  // F2: a removal that finds the .lock busy asks with LOCK_SH. When that works, only scans hold it, and the removal waits
  // for them. After 250 tries it only counts the files.
  pure val FIX_SCAN_WAIT = true
  // F7: a removal with no lock counts the files that are there at its end, not the files of the scan before.
  pure val FIX_LEFT_COUNT = true

  // One engine process. d, l: the folder fd and the .lock fd of its own hold. td, tl: the same for the sibling folder.
  // With FIX_FOLDER_LOCK the process has flock on the folder d as long as d is set, and on td when tf is true.
  type Proc = {
    pc: str, d: int, l: int, own: int, bytes: int, td: int, tl: int, tf: bool, seen: int, cut: int, after: str, retried: bool,
    still: bool,  // ghost: no other process changed the sibling folder or its hold since this scan began
    rem: bool,    // ghost: the last trim removed the sibling folder
    high: bool,   // ghost: the last trim counted more files than the sibling folder had at that moment
  }

  var dirOf: str -> int        // the folder name in kv_pages_v1 -> its inode; 0: no such name
  var dlock: int -> int        // folder inode -> the inode that its name .lock gives; 0: no .lock
  var files: int -> int        // folder inode -> its number of page files
  var ex: int -> str           // .lock inode -> the process with flock(LOCK_EX); "": none
  var sh: int -> Set[str]      // .lock inode -> the processes with flock(LOCK_SH)
  var pr: str -> Proc
  var full: bool               // a new inode gives ENOSPC
  var shocks: int              // counts them when MAX_SHOCKS limits them, else 0
  var branch: str              // ghost: the rare branch that the last step took, for the witnesses; "" without NOTE_BRANCH
  var loss: bool               // ghost: a file left a folder that an engine holds, and the holder did not remove it

  // "off" is an engine that does not run. Its next step is the mkdirat of a start, as after a failed try of the hold.
  pure val DOWN: Proc = { pc: "off", d: 0, l: 0, own: 0, bytes: 0, td: 0, tl: 0, tf: false, seen: 0, cut: 0, after: "",
                          retried: false, still: false, rem: false, high: false }
  // The engine passed StateLockNamed (SS:167-172) and did not stop: Enabled() is true.
  def holds(p: str): bool = pr.get(p).l != 0 and pr.get(p).pc != "flock"
  def linked(d: int): bool = IDS.exists(i => dirOf.get(i) == d)
  // Not used by a name or an open fd, so the kernel can give the number to a new file [P4].
  def dirFree(d: int): bool = not(linked(d)) and PROCS.forall(p => pr.get(p).d != d and pr.get(p).td != d)
  def lockFree(l: int): bool = DIRS.forall(d => dlock.get(d) != l) and PROCS.forall(p => pr.get(p).l != l and pr.get(p).tl != l)
  def newDir: int = DIRS.fold(0, (a, d) => if (dirFree(d) and (a == 0 or d < a)) d else a)
  def newLock: int = LOCKS.fold(0, (a, l) => if (lockFree(l) and (a == 0 or l < a)) l else a)
  def heldByOther(p: str, d: int): bool = PROCS.exists(q => q != p and holds(q) and pr.get(q).d == d)
  // Another process has the flock of folder inode d.
  def folderBusy(p: str, d: int): bool = PROCS.exists(q => q != p and (pr.get(q).d == d or (pr.get(q).tf and pr.get(q).td == d)))
  // Ghost: the folder of identity i changed, so the count of each other process that scanned it can be old.
  pure def disturb(m: str -> Proc, actor: str, i: str): str -> Proc =
    PROCS.mapBy(q => if (q != actor and TARGET.get(q) == i) { ...m.get(q), still: false } else m.get(q))
  pure def need(r: Proc): int = if (r.after == "write") 1 else 0
  pure def ownArg(r: Proc): int = if (r.after == "hold") 0 else r.own
  // The own files that stay: at most `room`, and never less than none.
  pure def atMost(x: int, room: int): int = if (x < room) x else if (room > 0) room else 0

  // --- Frames -----------------------------------------------------------------------------------------------------------
  action keepFs = all { dirOf' = dirOf, dlock' = dlock, files' = files }
  action keepLocks = all { ex' = ex, sh' = sh }
  action took(b: str): bool = branch' = if (NOTE_BRANCH) b else ""
  action keepEnv = all { full' = full, loss' = loss, shocks' = shocks, took("") }
  action shock = all { MAX_SHOCKS < 0 or shocks < MAX_SHOCKS, shocks' = if (MAX_SHOCKS < 0) 0 else shocks + 1 }
  action only(p: str, r: Proc): bool = all { keepFs, keepLocks, keepEnv, pr' = pr.set(p, r) }
  action onlyIn(b: str, p: str, r: Proc): bool = all {
    keepFs, keepLocks, full' = full, loss' = loss, shocks' = shocks, took(b), pr' = pr.set(p, r),
  }

  // --- Outcomes ---------------------------------------------------------------------------------------------------------
  // HoldStateIdentity releases the folder lock before the 10 ms retry delay (SS:174-178).
  pure def again(r: Proc): Proc = { ...r, pc: "off", d: 0, l: 0 }
  // On ENOSPC, Hold trims without a hold and retries once (SS:216-220). A second ENOSPC stops the store (IO:706-710).
  pure def noSpace(r: Proc): Proc =
    if (r.retried) DOWN else { ...r, pc: "scan_open", d: 0, l: 0, after: "hold", retried: true }
  // Trim stores the count (SS:315-317). Next: retry the hold (SS:219), finish startup (IO:722-723), or write (IO:1214).
  // EnforceDiskCapLocked with room removes nothing (IO:1104-1105), so the engine is ready at once.
  pure def endTrim(r: Proc, total: int): Proc = {
    val done = { ...r, bytes: total, td: 0, tl: 0, tf: false, seen: 0, cut: 0 }
    if (r.after == "hold") { ...done, pc: "off", bytes: 0, still: false, after: "" }
    else if (r.after == "write") { ...done, pc: "put" }
    else if (r.own + total > CAP) { ...done, pc: "enforce" }
    else { ...done, pc: "idle", after: "" }
  }

  action init = all {
    // Any mix of: no folder, a folder from an engine before the lock (no .lock), and one from a stopped engine.
    nondet have = IDS.powerset().oneOf()
    nondet old = IDS.powerset().oneOf()
    nondet n = Set(1, 2).oneOf()
    nondet noRoom = Set(false, DISK_CAN_FILL).oneOf()
    val num = Map("a" -> 1, "b" -> 2, "c" -> 3)
    all {
      dirOf' = IDS.mapBy(i => if (have.contains(i)) num.get(i) else 0),
      dlock' = DIRS.mapBy(d => if (IDS.exists(i => num.get(i) == d and have.contains(i) and not(old.contains(i)))) d else 0),
      files' = DIRS.mapBy(d => if (IDS.exists(i => num.get(i) == d and have.contains(i))) n else 0),
      full' = noRoom,
    },
    ex' = LOCKS.mapBy(_ => ""),
    sh' = LOCKS.mapBy(_ => Set()),
    pr' = PROCS.mapBy(_ => DOWN),
    shocks' = 0,
    branch' = "",
    loss' = false,
  }

  // --- Hold (SS:149-179, SS:208-231) ------------------------------------------------------------------------------------
  // The engine starts (IO:697-706), or tries again. MakeOwnedFolderAt: mkdirat (SS:94). EEXIST: the folder is there. A new
  // name needs an inode [P9].
  action holdMkdir(p: str): bool = {
    val r = pr.get(p)
    val i = ID_OF.get(p)
    all {
      r.pc == "off",
      if (dirOf.get(i) != 0) only(p, { ...r, pc: "opendir" })
      else if (full) only(p, noSpace(r))
      else all {
        newDir != 0,
        dirOf' = dirOf.set(i, newDir), dlock' = dlock.set(newDir, 0), files' = files.set(newDir, 0),
        keepLocks, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "opendir" }), p, i),
      },
    }
  }

  // MakeOwnedFolderAt: openat (SS:95-101). A removal can take the name between the two calls: ENOENT, and the hold tries again.
  action holdOpen(p: str): bool = {
    val r = pr.get(p)
    val d = dirOf.get(ID_OF.get(p))
    all {
      r.pc == "opendir",
      // F1: take the folder lock (SS:157,223 [P11]). A removal between open and flock has the
      // same effect as a removal after both calls: the next openat detects it.
      only(p, if (d == 0 or (FIX_FOLDER_LOCK and folderBusy(p, d))) again(r) else { ...r, pc: "oplock", d: d }),
    }
  }

  // OpenStateLock with O_CREAT (SS:114-115, SS:161). In a removed folder it gives ENOENT [P5].
  action holdLockOpen(p: str): bool = {
    val r = pr.get(p)
    all {
      r.pc == "oplock",
      if (dlock.get(r.d) != 0) only(p, { ...r, pc: "flock", l: dlock.get(r.d) })
      else if (not(linked(r.d))) only(p, again(r))
      else if (full) only(p, noSpace(r))
      else all {
        newLock != 0,
        dlock' = dlock.set(r.d, newLock), dirOf' = dirOf, files' = files, keepLocks, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "flock", l: newLock }), p, ID_OF.get(p)),
      },
    }
  }

  // flock(LOCK_EX | LOCK_NB) (SS:164). A lock of another open file description, shared or exclusive, makes it busy [P1, P3].
  // Then StateLockNamed (SS:126-130, SS:167): the folder still names this lock file, else close, which drops the lock [P2].
  // One step: only a process with LOCK_EX on the named file unlinks it, so the answer is the same at any time after the
  // flock. With the hold, ScanExistingFiles counts the files (IO:720). Then Trim(own, 0, cap, force) (IO:721).
  action holdFlock(p: str): bool = {
    val r = pr.get(p)
    val busy = ex.get(r.l) != "" or sh.get(r.l) != Set()
    val named = dlock.get(r.d) == r.l
    all {
      r.pc == "flock",
      if (busy or not(named)) onlyIn(if (busy) "" else "hold on an old lock", p, again(r))
      else all {
        ex' = ex.set(r.l, p), sh' = sh, keepFs, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "scan_open", own: files.get(r.d), after: "start", retried: false }), p, ID_OF.get(p)),
      },
    }
  }

  // --- Scan (SS:424-470) ------------------------------------------------------------------------------------------------
  // The walk of one folder (SS:456-469), then the first decision of Trim (SS:300-306). n is folder.bytes. A folder with no
  // file and no .lock is Empty(): no rule removes it (SS:196, SS:306).
  pure def decide(r: Proc, n: int, lock: bool): Proc =
    if (ownArg(r) + n + need(r) <= CAP or (n == 0 and not(lock))) endTrim(r, n)
    else { ...r, pc: "rm_open", seen: n, td: 0, tl: 0 }

  // The names of kv_pages_v1 (SS:427), OpenOwnedFolderAt (SS:434), OpenStateLock without O_CREAT (SS:445). One step: these
  // calls change nothing, and a folder that went away between them gives the same answer as no folder (SS:435-436, SS:457-460 [P7]).
  // ENOENT for the .lock: the walk follows with no lock (SS:452-456).
  action scanOpen(p: str): bool = {
    val r = { ...pr.get(p), still: true, rem: false, high: false }
    val d = dirOf.get(TARGET.get(p))
    all {
      r.pc == "scan_open",
      only(p, if (d == 0) endTrim(r, 0)
              else if (dlock.get(d) == 0) decide(r, files.get(d), false)
              else { ...r, pc: "scan_sh", td: d, tl: dlock.get(d) }),
    }
  }
  // flock(LOCK_SH | LOCK_NB) and StateLockNamed (SS:447-448). One step: nobody gets LOCK_EX while this process has LOCK_SH.
  // A live engine, or a removal, holds it: the folder is left out (SS:437-439).
  action scanShared(p: str): bool = {
    val r = pr.get(p)
    val held = ex.get(r.tl) != ""
    all {
      r.pc == "scan_sh",
      if (held or dlock.get(r.td) != r.tl) only(p, endTrim(r, 0))
      else all { ex' = ex, sh' = sh.set(r.tl, sh.get(r.tl).union(Set(p))), keepFs, keepEnv, pr' = pr.set(p, { ...r, pc: "scan_walk" }) },
    }
  }
  // flock(LOCK_UN) (SS:449), then the walk. The code unlocks first, so that a start of that identity does not wait. In one
  // step the walk sees the folder at the unlock. A later change is the same as a change between the scan and the removal.
  action scanWalk(p: str): bool = {
    val r = pr.get(p)
    all {
      r.pc == "scan_walk",
      ex' = ex, sh' = sh.set(r.tl, sh.get(r.tl).exclude(Set(p))), keepFs, keepEnv,
      pr' = pr.set(p, if (not(linked(r.td))) endTrim(r, 0) else decide(r, files.get(r.td), true)),
    }
  }

  // --- Remove (SS:260-291) ----------------------------------------------------------------------------------------------
  // OpenOwnedFolderAt (SS:263). Gone: held = true, so nothing of it counts (SS:264, SS:309-310).
  action rmOpen(p: str): bool = {
    val r = pr.get(p)
    val d = dirOf.get(TARGET.get(p))
    all {
      r.pc == "rm_open",
      only(p, if (d == 0) endTrim(r, 0) else { ...r, pc: "rm_lock", td: d }),
    }
  }
  // OpenStateLock with O_CREAT (SS:339-342). On ENOSPC, take the folder lock first. Only the pre-F1 path skips it.
  action rmLockOpen(p: str): bool = {
    val r = pr.get(p)
    all {
      r.pc == "rm_lock",
      if (dlock.get(r.td) != 0) only(p, { ...r, pc: "rm_flock", tl: dlock.get(r.td) })
      else if (not(linked(r.td))) only(p, endTrim(r, 0))
      else if (full) only(p, { ...r, pc: if (FIX_FOLDER_LOCK) "rm_folder" else "rm_one" })
      else all {
        newLock != 0,
        dlock' = dlock.set(r.td, newLock), dirOf' = dirOf, files' = files, keepLocks, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "rm_flock", tl: newLock }), p, TARGET.get(p)),
      },
    }
  }
  // F1: try the folder lock (SS:338-345). If busy, retry from OpenStateLock.
  action rmFolder(p: str): bool = {
    val r = pr.get(p)
    all {
      r.pc == "rm_folder",
      only(p, if (folderBusy(p, r.td)) { ...r, pc: "rm_lock" } else { ...r, pc: "rm_recheck", tf: true }),
    }
  }
  // When the folder stays busy, count the files instead of removing them (SS:343, SS:270-275).
  action rmFolderGiveUp(p: str): bool = {
    val r = pr.get(p)
    all { r.pc == "rm_folder", folderBusy(p, r.td), only(p, { ...r, pc: "rm_count", still: false }) }
  }
  // Recheck .lock under the folder lock (SS:347-348). An engine can create it and stop before this lock.
  action rmRecheck(p: str): bool = {
    val r = pr.get(p)
    all {
      r.pc == "rm_recheck",
      if (dlock.get(r.td) != 0) only(p, { ...r, pc: "rm_flock", tl: dlock.get(r.td) })
      else if (not(linked(r.td))) only(p, endTrim(r, 0))
      else if (full) only(p, { ...r, pc: "rm_one" })
      else all {
        newLock != 0,
        dlock' = dlock.set(r.td, newLock), dirOf' = dirOf, files' = files, keepLocks, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "rm_flock", tl: newLock }), p, TARGET.get(p)),
      },
    }
  }
  // F7: count the remaining files again (SS:270-275, SS:386-409). A removed folder has zero files [P7].
  action rmCount(p: str): bool = {
    val r = pr.get(p)
    all { r.pc == "rm_count", only(p, endTrim(r, if (linked(r.td)) files.get(r.td) else 0)) }
  }
  // With the folder lock but no .lock file, remove at most one file (SS:349).
  action rmOne(p: str): bool = {
    val r = pr.get(p)
    val n = files.get(r.td)
    all {
      r.pc == "rm_one",
      if (FIX_FOLDER_LOCK and not(linked(r.td))) only(p, endTrim(r, 0))  // the walk gives ENOENT
      else if (n == 0) only(p, { ...r, pc: "rm_lock2" })
      else all {
        files' = files.set(r.td, n - 1), dirOf' = dirOf, dlock' = dlock, keepLocks, full' = full, shocks' = shocks, took(""),
        loss' = (loss or heldByOther(p, r.td)),
        pr' = disturb(pr.set(p, { ...r, pc: "rm_lock2", cut: 1 }), p, TARGET.get(p)),
      },
    }
  }
  // Retry OpenStateLock (SS:350-352). If the disk is still full, recount (SS:273). The pre-F7 code used the old scan.
  action rmLockAgain(p: str): bool = {
    val r = pr.get(p)
    val left = if (r.seen > r.cut) r.seen - r.cut else 0
    all {
      r.pc == "rm_lock2",
      if (dlock.get(r.td) != 0) only(p, { ...r, pc: "rm_flock", tl: dlock.get(r.td) })
      else if (not(linked(r.td))) only(p, endTrim(r, 0))
      else if (FIX_LEFT_COUNT and full) only(p, { ...r, pc: "rm_count" })
      else if (full) only(p, { ...endTrim(r, left), high: left > files.get(r.td) })
      else all {
        newLock != 0,
        dlock' = dlock.set(r.td, newLock), dirOf' = dirOf, files' = files, keepLocks, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "rm_flock", tl: newLock }), p, TARGET.get(p)),
      },
    }
  }
  // TakeUnusedLock retries for scans (SS:356-369). After five exclusive conflicts it returns EBUSY. The folder does not count
  // as unused (SS:269-276, SS:309-310). Check the lock name in the same step as flock (SS:368), as in holdFlock.
  action rmFlock(p: str): bool = {
    val r = pr.get(p)
    val busy = ex.get(r.tl) != "" or sh.get(r.tl) != Set()
    val scansOnly = ex.get(r.tl) == "" and dlock.get(r.td) == r.tl
    val named = dlock.get(r.td) == r.tl
    all {
      r.pc == "rm_flock",
      not(FIX_SCAN_WAIT and busy and scansOnly),
      if (busy)
        only(p, endTrim(r, 0))
      else if (not(named)) onlyIn("removal on an old lock", p, endTrim(r, 0))
      else all {
        ex' = ex.set(r.tl, p),
        sh' = sh, keepFs, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "rm_files" }), p, TARGET.get(p)),
      },
    }
  }
  // F2: if the shared locks persist, recount after the retry limit (SS:359-366, SS:273).
  action rmScanGiveUp(p: str): bool = {
    val r = pr.get(p)
    all {
      FIX_SCAN_WAIT, r.pc == "rm_flock", ex.get(r.tl) == "", sh.get(r.tl) != Set(), dlock.get(r.td) == r.tl,
      only(p, { ...r, pc: "rm_count", tl: 0, still: false }),
    }
  }
  // UnlinkTierFiles removes one file per unlinkat (SS:279, SS:392-402). The lock stays open through removal (SS:265-282).
  action rmFile(p: str): bool = {
    val r = pr.get(p)
    val n = files.get(r.td)
    val unlocks = false
    all {
      r.pc == "rm_files",
      n > 0,
      files' = files.set(r.td, n - 1), dirOf' = dirOf, dlock' = dlock, full' = full, shocks' = shocks, took(""),
      ex' = (if (unlocks and n == 1) ex.set(r.tl, "") else ex), sh' = sh,
      loss' = (loss or heldByOther(p, r.td)),
      pr' = disturb(pr, p, TARGET.get(p)),
    }
  }
  // unlinkat(.lock) while this process still has LOCK_EX on it (SS:280). The open fd keeps the old inode [P4].
  action rmUnlock(p: str): bool = {
    val r = pr.get(p)
    all {
      r.pc == "rm_files",
      files.get(r.td) == 0,
      dlock' = dlock.set(r.td, 0),
      dirOf' = dirOf, files' = files,
      ex' = ex, sh' = sh, keepEnv,
      pr' = disturb(pr.set(p, { ...r, pc: "rm_dir" }), p, TARGET.get(p)),
    }
  }
  // unlinkat(AT_REMOVEDIR) by name (SS:282). A folder with any name in it stays: ENOTEMPTY [P6]. Then the StateFd of the lock
  // closes (SS:265, SS:291) [P2]. One step: the .lock is unlinked, so a process that waits for this old inode fails at the
  // flock or at StateLockNamed, with the same result. left_bytes is 0.
  action rmDir(p: str): bool = {
    val r = pr.get(p)
    val i = TARGET.get(p)
    val d = dirOf.get(i)
    all {
      r.pc == "rm_dir",
      if (d != 0 and files.get(d) == 0 and dlock.get(d) == 0) dirOf' = dirOf.set(i, 0) else dirOf' = dirOf,
      dlock' = dlock, files' = files, keepEnv,
      ex' = (if (ex.get(r.tl) == p) ex.set(r.tl, "") else ex), sh' = sh,
      pr' = disturb(pr.set(p, { ...endTrim(r, 0), rem: true }), p, i),
    }
  }

  // --- The own files (IO) -----------------------------------------------------------------------------------------------
  // EnforceDiskCapLocked(0) in the constructor (IO:723, IO:1103-1123).
  action enforce(p: str): bool = {
    val r = pr.get(p)
    val keep = atMost(r.own, CAP - r.bytes)
    all {
      r.pc == "enforce",
      files' = files.set(r.d, files.get(r.d) - (r.own - keep)), dirOf' = dirOf, dlock' = dlock, keepLocks, keepEnv,
      pr' = disturb(pr.set(p, { ...r, pc: "idle", own: keep, after: "" }), p, ID_OF.get(p)),
    }
  }
  // WriteVerifiedFile calls Trim (IO:1213). Trim can reuse a recent count only when the write fits (SS:299).
  action writeScan(p: str): bool = {
    val r = pr.get(p)
    all { r.pc == "idle", only(p, { ...r, pc: "scan_open", after: "write" }) }
  }
  action writeNoScan(p: str): bool = {
    val r = pr.get(p)
    all { r.pc == "idle", r.own + r.bytes + 1 <= CAP, only(p, { ...r, pc: "put", after: "write" }) }
  }
  // IO:1214 refuses a write that cannot fit. A full disk fails it and the staging file leaves (IO:1236-1245). Else the
  // rename and RecordDiskEntryLocked (IO:1246-1251): own oldest files leave, then the new file counts. store.qnt has the threads.
  action commit(p: str): bool = {
    val r = pr.get(p)
    val keep = atMost(r.own, CAP - r.bytes - 1)
    all {
      r.pc == "put",
      if (r.bytes + 1 > CAP or full) only(p, { ...r, pc: "idle", after: "refused" })
      else all {
        files' = files.set(r.d, files.get(r.d) - (r.own - keep) + 1), dirOf' = dirOf, dlock' = dlock, keepLocks, keepEnv,
        pr' = disturb(pr.set(p, { ...r, pc: "idle", own: keep + 1, after: "" }), p, ID_OF.get(p)),
      },
    }
  }

  // --- Environment ------------------------------------------------------------------------------------------------------
  // The process ends at any step (SIGKILL, power loss, or a clean stop): the kernel drops its flocks [P2, P12].
  action crash(p: str): bool = {
    val r = pr.get(p)
    val mine = LOCKS.filter(l => ex.get(l) == p)
    all {
      r != DOWN,
      ex' = LOCKS.mapBy(l => if (ex.get(l) == p) "" else ex.get(l)),
      sh' = LOCKS.mapBy(l => sh.get(l).exclude(Set(p))),
      keepFs, full' = full, loss' = loss, shock, took(""),
      pr' = if (mine == Set()) pr.set(p, DOWN) else disturb(disturb(pr.set(p, DOWN), p, ID_OF.get(p)), p, TARGET.get(p)),
    }
  }
  action diskChanges = all {
    DISK_CAN_FILL,
    full' = not(full), loss' = loss, shock, took(""), keepFs, keepLocks,
    pr' = PROCS.mapBy(q => { ...pr.get(q), still: false }),
  }

  action step = all {
    not(STOP_AFTER_LOSS and loss),
    nondet p = PROCS.oneOf()
    any {
      holdMkdir(p), holdOpen(p), holdLockOpen(p), holdFlock(p), scanOpen(p), scanShared(p), scanWalk(p),
      rmOpen(p), rmLockOpen(p), rmFolder(p), rmFolderGiveUp(p), rmRecheck(p), rmOne(p), rmLockAgain(p), rmCount(p), rmFlock(p),
      rmScanGiveUp(p), rmFile(p), rmUnlock(p), rmDir(p),
      enforce(p), writeScan(p), writeNoScan(p), commit(p), crash(p), diskChanges,
    },
  }

  // --- Properties -------------------------------------------------------------------------------------------------------
  // At most one engine holds an identity.
  val oneHolder = PROCS.forall(p => PROCS.forall(q => p == q or ID_OF.get(p) != ID_OF.get(q) or not(holds(p) and holds(q))))
  // No split brain: the lock file and the folder of a hold are the ones that the names give, and the lock is still held.
  val holdIsNamed = PROCS.forall(p => holds(p) implies and {
    dirOf.get(ID_OF.get(p)) == pr.get(p).d, dlock.get(pr.get(p).d) == pr.get(p).l, ex.get(pr.get(p).l) == p,
  })
  // No split brain: while a process removes the files of a folder under its lock, no engine holds that folder on any lock
  // inode. heldFilesStay covers the one file that leaves without the lock (rmOne).
  val removerExcludesHolder = PROCS.forall(q => pr.get(q).pc == "rm_files" implies not(heldByOther(q, pr.get(q).td)))
  // No file leaves a held folder unless its holder removes it.
  val heldFilesStay = not(loss)
  // Each file that a running engine counts is on the disk.
  val countedFilesExist = PROCS.forall(p => holds(p) implies pr.get(p).own <= files.get(pr.get(p).d))
  // After each start and each write, the engine's own books keep the cap. One exception: when the files of another folder
  // could not leave (a full disk, SS:273) and are over the cap alone, no own file stays. A refused write removes no own
  // file, also when the folders of others grew: the next write is then over the cap in the books, so it scans again (SS:299).
  val capInBooks = PROCS.forall(p => (pr.get(p).pc == "idle" and pr.get(p).after != "refused") implies
    (pr.get(p).own + pr.get(p).bytes <= CAP or (pr.get(p).own == 0 and pr.get(p).bytes > CAP)))
  // The cap holds on the disk after one trim that no other process disturbs, also when a crash left more files than the cap
  // (check old-files-over-cap). The exception is the one of capInBooks.
  def unheld(i: str): int = {
    val d = dirOf.get(i)
    if (d == 0 or (dlock.get(d) != 0 and ex.get(dlock.get(d)) != "")) 0 else files.get(d)
  }
  val capAfterTrim = PROCS.forall(p => (pr.get(p).pc == "idle" and pr.get(p).still) implies
    (files.get(pr.get(p).d) + unheld(TARGET.get(p)) <= CAP or (files.get(pr.get(p).d) == 0 and pr.get(p).bytes > CAP)))
  // The count of the other folder is exact after a scan that no other process disturbs: a held folder counts as 0.
  val countIsExact = PROCS.forall(p => (pr.get(p).pc == "idle" and pr.get(p).still) implies
    pr.get(p).bytes == unheld(TARGET.get(p)))
  // A trim never counts files that are gone.
  val countNeverHigh = PROCS.forall(p => not(pr.get(p).high))
  // Own files leave only when no file of an unused folder is left (docs/CONVERSATION_CACHE.md, "Only then").
  val othersLeaveFirst = PROCS.forall(p => {
    val r = pr.get(p)
    ((r.pc == "enforce" or (r.pc == "put" and r.own + r.bytes + 1 > CAP)) and r.still and not(full)) implies (r.bytes == 0 and unheld(TARGET.get(p)) == 0)
  })
  // A removal that no other process disturbs leaves no .lock and no folder.
  val removalLeavesNothing = PROCS.forall(p => (pr.get(p).pc == "idle" and pr.get(p).still and pr.get(p).rem) implies
    dirOf.get(TARGET.get(p)) == 0)
  // Model check only: the inode numbers never run out.
  val inodesLeft = newDir != 0 and newLock != 0

  // --- Witnesses: rare states that the conformance traces must reach ------------------------------------------------------
  val witnessLoss = not(loss)
  val witnessFolderBusy = PROCS.forall(p => not(pr.get(p).pc == "rm_folder" and folderBusy(p, pr.get(p).td)))
  val witnessGiveUp = PROCS.forall(p => not(pr.get(p).pc == "rm_count" and not(pr.get(p).tf) and not(full)))
  val witnessRemovalStopsStart = PROCS.forall(p => not(pr.get(p).pc == "opendir" and dirOf.get(ID_OF.get(p)) != 0 and folderBusy(p, dirOf.get(ID_OF.get(p)))))
  val witnessRemoved = PROCS.forall(p => not(pr.get(p).rem and pr.get(p).pc == "idle"))
  val witnessBusyHold = PROCS.forall(p => not(pr.get(p).pc == "flock" and ex.get(pr.get(p).l) != "" and ex.get(pr.get(p).l) != p))
  val witnessHoldOnOldLock = branch != "hold on an old lock"
  val witnessRemovalOnOldLock = branch != "removal on an old lock"
  val witnessDeadFolder = PROCS.forall(p => not(pr.get(p).pc == "oplock" and not(linked(pr.get(p).d))))
  val witnessNewLockBesideOld = PROCS.forall(q => not(pr.get(q).pc == "rm_dir" and heldByOther(q, pr.get(q).td)))
  val witnessHoldTrims = PROCS.forall(p => not(pr.get(p).after == "hold" and pr.get(p).pc == "rm_files"))
  val witnessStillFull = PROCS.forall(p => not(pr.get(p).pc == "rm_lock2" and full))
  val witnessScanBusy = PROCS.forall(p => not(pr.get(p).pc == "rm_flock" and sh.get(pr.get(p).tl) != Set()))
  val witnessRemoverLostRace = PROCS.forall(p => not(pr.get(p).pc == "rm_flock" and ex.get(pr.get(p).tl) != "" and heldByOther(p, pr.get(p).td)))
}
