// The DCT3 spool: WriteDct3Spool publishes a complete file with a rename and takes no lock. Two programs write the same
// target, one reads it, and a store in the same folder runs Recover. A kill, a failed system call and a power loss can come at
// each place. Lines are of engine/runtime/tap_segment_writer.h.
module spool {
  pure val PROGRAMS = Set("p", "q")
  pure val MAX_WRITES = 3
  pure val MAX_STOPS = 2               // kills and failed system calls
  pure val MAX_LOSSES = 1
  pure val MAX_READS = 1

  // pc: the next system call, "idle", or "lost" (a rename that did not find the staging file).
  type Program = { pc: str, version: int, staging: bool, synced: bool }
  // version: the inode that the reader opened. seen: the versions of the bytes that it got.
  type Reader = { open: bool, version: int, seen: Set[int] }
  pure val IDLE: Program = { pc: "idle", version: 0, staging: false, synced: false }

  var p: str -> Program
  var target: int                      // the version behind the name. 0: no file. -1: torn bytes
  var disk: int
  var renamed: Set[int]                // each version that a rename gave since the last fsync of the folder
  var acked: bool                      // ghost: a WriteDct3Spool has returned
  var reader: Reader
  var used: { writes: int, stops: int, losses: int, reads: int }

  action init = all {
    p' = PROGRAMS.mapBy(_ => IDLE), target' = 0, disk' = 0, renamed' = Set(), acked' = false,
    reader' = { open: false, version: 0, seen: Set() }, used' = { writes: 0, stops: 0, losses: 0, reads: 0 },
  }
  action keepNames = all { target' = target, disk' = disk, renamed' = renamed }
  action become(x: str, value: Program): bool = p' = p.set(x, value)
  // The guard of AtomicPublishAt removes the staging file when the call throws before the rename.
  action throws(x: str): bool = all { become(x, IDLE), used' = { ...used, stops: used.stops + 1 }, acked' = acked, reader' = reader }
  val mayStop = used.stops < MAX_STOPS

  // WriteDct3Spool (:672), then AtomicPublishAt (:400): a staging file with a random name, with all bytes.
  action stage(x: str, ok: bool): bool = all {
    p.get(x).pc == "idle", used.writes < MAX_WRITES, ok or mayStop, keepNames,
    if (ok) all { become(x, { pc: "sync", version: used.writes + 1, staging: true, synced: false }), acked' = acked, reader' = reader,
                  used' = { ...used, writes: used.writes + 1 } }
    else throws(x),
  }
  action sync(x: str, ok: bool): bool = all {
    p.get(x).pc == "sync", ok or mayStop, keepNames,
    if (ok) all { become(x, { ...p.get(x), pc: "rename", synced: true }), acked' = acked, reader' = reader, used' = used } else throws(x),
  }
  action rename(x: str, ok: bool): bool = {
    val me = p.get(x)
    all {
      me.pc == "rename", ok or mayStop,
      if (not(ok)) all { keepNames, throws(x) }
      else if (me.staging) all {
        become(x, { ...me, pc: "nameSync", staging: false }), target' = me.version, disk' = disk,
        renamed' = renamed.union(Set(if (me.synced) me.version else -1)), acked' = acked, reader' = reader, used' = used,
      } else all { become(x, { ...IDLE, pc: "lost" }), keepNames, acked' = acked, reader' = reader, used' = used },
    }
  }
  // fsync of the folder. The call returns after it. After an error it throws, and the new file stays.
  action nameSync(x: str, ok: bool): bool = all {
    p.get(x).pc == "nameSync", ok or mayStop,
    if (ok) all { become(x, IDLE), target' = target, disk' = target, renamed' = Set(), acked' = true, reader' = reader, used' = used }
    else all { keepNames, throws(x) },
  }
  action kill(x: str): bool = all {
    p.get(x).pc != "idle", mayStop, become(x, IDLE), keepNames, acked' = acked, reader' = reader, used' = { ...used, stops: used.stops + 1 },
  }

  // Recover of a store in the same folder (:1327) removes only the staging file of the index.
  pure val RECOVER_REMOVES_ALL = false
  action recoverStore = all {
    p' = if (RECOVER_REMOVES_ALL) p.keys().mapBy(x => { ...p.get(x), staging: false }) else p,
    keepNames, acked' = acked, reader' = reader, used' = used,
  }

  // ReadDct3Spool (:651): the open file is one inode, and no writer changes it.
  action readOpen = all {
    not(reader.open), target != 0, used.reads < MAX_READS,
    reader' = { open: true, version: target, seen: Set(target) }, used' = { ...used, reads: used.reads + 1 },
    p' = p, keepNames, acked' = acked,
  }
  action readRest = all {
    reader.open, reader' = { ...reader, open: false, seen: reader.seen.union(Set(reader.version)) },
    p' = p, keepNames, acked' = acked, used' = used,
  }

  action powerLoss(left: int): bool = all {
    p' = PROGRAMS.mapBy(_ => IDLE), target' = left, disk' = left, renamed' = Set(), acked' = acked,
    reader' = { open: false, version: 0, seen: Set() }, used' = { ...used, losses: used.losses + 1 },
  }

  action step = any {
    { nondet x = PROGRAMS.oneOf() nondet ok = Set(false, true).oneOf()
      any { stage(x, ok), sync(x, ok), rename(x, ok), nameSync(x, ok), kill(x) } },
    recoverStore, readOpen, readRest,
    all { used.losses < MAX_LOSSES, nondet left = renamed.union(Set(disk)).oneOf() powerLoss(left) },
  }

  // The name gives no file or one complete spool, also after a power loss.
  val spoolIsComplete = target != -1
  // After WriteDct3Spool has returned, a complete spool is there in each case.
  val returnedSpoolStays = acked implies target > 0
  // A reader gets all its bytes from one spool.
  val readerSeesOneSpool = reader.seen.size() <= 1
  // Only a failed system call or a kill stops a write. Another program does not.
  val noWriteIsLost = PROGRAMS.forall(x => p.get(x).pc != "lost")

  val witnessLateRead = not(reader.open and reader.version != target)
  val witnessTwoStagings = not(PROGRAMS.forall(x => p.get(x).pc == "rename"))
  val witnessOldSpoolAfterLoss = not(used.losses == 1 and used.writes == 2 and target == 1)
}
