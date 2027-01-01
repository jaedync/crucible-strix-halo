// The daily write ledger that all paged engines on one state folder share (kv_pages_v1/write-ledger).
// Code: engine/runtime/kv_write_ledger.h: KvWriteLedger::Start, Charge and Stop. With the fix off, it is ReadDailyLedger and
// PersistDailyLedgerWrite in kv_spill_io.h (IO) of commit c257703. One local day, and no I/O error.
// Promise: docs/CONVERSATION_CACHE.md, "SSD wear": the count stays across restarts, and "the guard counts one state folder".
module ledger {
  pure val ENGINES = Set("e1", "e2")
  pure val MAX_WRITES = 3
  pure val MAX_CRASHES = 1
  // The fix of F4 and F5 (engine/runtime/kv_write_ledger.h): true is the code now, false is the code of commit c257703.
  // A lock file beside the ledger that no process removes. An engine takes flock(LOCK_EX) on it for the read, the add and the
  // rename. Only the holder of the lock makes a staging file, so each file that the holder finds is an orphan and leaves. A
  // start takes the same lock to read the ledger. After 250 tries of a busy lock a start only reads, and a charge keeps its
  // bytes in memory for the next charge or the stop.
  pure val FIX_LEDGER = true
  // The fix of F8 (KvWriteLedger::Stop): true is the code now, false is one charge at the stop, which loses the bytes that wait
  // when others keep the lock busy. A stop parks these bytes in the name of an empty file, which needs no lock. The next holder
  // of the lock takes them. A stop looks for parked names until it finds none or finds the lock busy.
  pure val FIX_STOP = true

  // mem: with the fix, the bytes that wait (pending_). Without it, the count of this engine.
  // pc: idle, locked and staged are the steps of a charge. A stop also has check (before it looks for parked names), lock
  // (before it tries the lock) and park (before it makes the parked name).
  type Engine = { up: bool, mem: int, seq: int, pc: str, name: int, line: int, stopping: bool }

  var total: int             // the number in write-ledger; 0: no file for today
  var staged: Set[int]       // the N of each write-ledger.tmp.N
  var parked: int            // the sum of the bytes in the parked names; 0: no parked name
  var e: str -> Engine
  var holder: str            // the engine with the ledger lock of the fix; "": none
  var written: int           // ghost: the page writes that all engines charged today
  var crashes: int
  var orphanAfterStart: bool // ghost: a start ended with a staging file that no write in progress owns

  pure val OFF: Engine = { up: false, mem: 0, seq: 1, pc: "idle", name: 0, line: 0, stopping: false }
  def owned(n: int): bool = ENGINES.exists(x => e.get(x).pc == "staged" and e.get(x).name == n)
  action keepGhosts = all { written' = written, crashes' = crashes, orphanAfterStart' = orphanAfterStart }

  action init = all { total' = 0, staged' = Set(), parked' = 0, e' = ENGINES.mapBy(_ => OFF), holder' = "", written' = 0, crashes' = 0,
                      orphanAfterStart' = false }

  // ReadDailyLedger (IO:742-761); tmp_seq_ begins at 1 in each process (IO:1292).
  action start(x: str): bool = {
    val free = FIX_LEDGER and holder == ""
    val left = if (free) Set() else staged
    all {
      not(e.get(x).up),
      e' = e.set(x, { ...OFF, up: true, mem: if (FIX_LEDGER) 0 else total,
                             // The rename of the parked bytes takes the staging name 1.
                             seq: if (free and parked > 0) 2 else 1 }),
      staged' = left,
      // A holder of the lock removes the orphans itself.
      orphanAfterStart' = (holder == "" and left.exists(n => not(owned(n)))),
      // A holder of the lock also moves the parked bytes to the file (Settle).
      total' = if (free) total + parked else total, parked' = if (free) 0 else parked,
      holder' = holder, written' = written, crashes' = crashes,
    }
  }
  // Only in the fix: flock(LOCK_EX) waits until no other engine has the lock. The kernel drops it at a kill [P1, P2].
  action lock(x: str): bool = all {
    FIX_LEDGER, e.get(x).up, e.get(x).pc == "idle", holder == "", written < MAX_WRITES,
    holder' = x, e' = e.set(x, { ...e.get(x), pc: "locked" }), total' = total, staged' = staged, parked' = parked, keepGhosts,
  }
  // Only in the fix: the lock stays busy for all 250 tries.
  action giveUp(x: str): bool = all {
    FIX_LEDGER, e.get(x).up, e.get(x).pc == "idle", holder != "", written < MAX_WRITES,
    e' = e.set(x, { ...e.get(x), mem: e.get(x).mem + 1 }), written' = written + 1,
    total' = total, staged' = staged, parked' = parked, holder' = holder, crashes' = crashes, orphanAfterStart' = orphanAfterStart,
  }
  // Charge, or PersistDailyLedgerWrite (IO:1006-1022) with the fix off: add in memory, then openat(O_CREAT | O_EXCL) of write-ledger.tmp.<seq>.
  // EEXIST: return with no write (IO:1021) [P10]. The fix first removes each orphan, takes the parked bytes (Sweep), and
  // adds to the number in the file. A stop that has the lock makes the same steps with no write of its own.
  action charge(x: str): bool = {
    val r = e.get(x)
    val add = if (r.stopping) 0 else 1
    val got = if (FIX_LEDGER) r.mem + parked else r.mem
    val now = if (FIX_LEDGER) total + got + add else r.mem + 1
    val old = if (FIX_LEDGER) Set() else staged
    all {
      r.up, r.pc == (if (FIX_LEDGER) "locked" else "idle"), written + add <= MAX_WRITES,
      written' = written + add, crashes' = crashes, orphanAfterStart' = orphanAfterStart, total' = total,
      parked' = if (FIX_LEDGER) 0 else parked,
      if (old.contains(r.seq)) all {
        staged' = old, e' = e.set(x, { ...r, mem: if (FIX_LEDGER) got else now, seq: r.seq + 1 }), holder' = holder,
      } else if (got + add == 0) all {
        // Another engine took the parked bytes between the look and the lock.
        staged' = old, e' = e.set(x, { ...r, pc: "check" }), holder' = "",
      } else all {
        staged' = old.union(Set(r.seq)), holder' = holder,
        e' = e.set(x, { ...r, mem: if (FIX_LEDGER) got else now, seq: r.seq + 1, pc: "staged", name: r.seq, line: now }),
      },
    }
  }
  // renameat over write-ledger (IO:1023): the last writer wins. The fix then closes the lock file: one step, because the
  // engine does nothing between the two calls.
  action publish(x: str): bool = {
    val r = e.get(x)
    all {
      r.up, r.pc == "staged",
      total' = r.line, staged' = staged.exclude(Set(r.name)), parked' = parked,
      e' = e.set(x, { ...r, pc: if (r.stopping) "check" else "idle", name: 0, line: 0, mem: if (FIX_LEDGER) 0 else r.mem }),
      holder' = if (holder == x) "" else holder, keepGhosts,
    }
  }
  pure def waiting(r: Engine): int = if (FIX_LEDGER) r.mem else 0
  // A clean stop comes between two writes. Without the fix of F8 it is one charge of the bytes that wait: when the lock stays
  // busy, these bytes are lost.
  action stop(x: str): bool = {
    val r = e.get(x)
    val wait = waiting(r)
    val flush = not(FIX_STOP) and wait > 0 and holder == ""
    all {
      r.up, r.pc == "idle",
      e' = e.set(x, if (FIX_LEDGER and FIX_STOP) { ...r, pc: if (wait > 0) "lock" else "check", stopping: true } else OFF),
      total' = if (flush) total + wait else total, staged' = if (flush) Set() else staged, parked' = parked,
      holder' = holder, keepGhosts,
    }
  }
  // HasParked: the engine ends when it finds no parked name.
  action check(x: str): bool = {
    val after = if (parked == 0) OFF else { ...e.get(x), pc: "lock" }
    all {
      e.get(x).up, e.get(x).pc == "check",
      e' = e.set(x, after), total' = total, staged' = staged, parked' = parked, holder' = holder, keepGhosts,
    }
  }
  action stopLock(x: str): bool = all {
    e.get(x).up, e.get(x).pc == "lock", holder == "",
    holder' = x, e' = e.set(x, { ...e.get(x), pc: "locked" }), total' = total, staged' = staged, parked' = parked, keepGhosts,
  }
  // The lock stays busy for all tries. With no bytes that wait, the engine ends: the holder still has to look for parked names.
  action stopBusy(x: str): bool = {
    val after = if (waiting(e.get(x)) > 0) { ...e.get(x), pc: "park" } else OFF
    all {
      e.get(x).up, e.get(x).pc == "lock", holder != "",
      e' = e.set(x, after), total' = total, staged' = staged, parked' = parked, holder' = holder, keepGhosts,
    }
  }
  // Park: openat(O_CREAT | O_EXCL) of a name with the bytes. The name is whole or not there, also at a kill [P10].
  action park(x: str): bool = {
    val r = e.get(x)
    all {
      r.up, r.pc == "park",
      parked' = parked + waiting(r), e' = e.set(x, { ...r, mem: 0, pc: "check" }),
      total' = total, staged' = staged, holder' = holder, keepGhosts,
    }
  }
  // A kill can come at any step: the write that it cuts and the bytes that wait are not charged.
  action kill(x: str): bool = {
    val r = e.get(x)
    all {
      r.up, r.pc != "idle" or waiting(r) > 0, crashes < MAX_CRASHES,
      e' = e.set(x, OFF), total' = total, staged' = staged, parked' = parked, holder' = if (holder == x) "" else holder,
      written' = written - waiting(r) - (if (r.pc == "staged" and not(r.stopping)) 1 else 0), crashes' = crashes + 1,
      orphanAfterStart' = orphanAfterStart,
    }
  }
  action step = {
    nondet x = ENGINES.oneOf()
    any { start(x), lock(x), giveUp(x), charge(x), publish(x), stop(x), check(x), stopLock(x), stopBusy(x), park(x), kill(x) }
  }

  // The bytes of the day that the disk or the memory of a live engine holds.
  val counted = total + parked + ENGINES.fold(0, (sum, x) => sum + waiting(e.get(x)))
  // The ledger, the parked names and the memory hold all writes of the day when no engine is in the middle of a charge.
  val ledgerCountsAllWrites = ENGINES.forall(x => e.get(x).pc != "staged") implies counted >= written
  // When all engines stopped and none was killed, the file has all writes of the day: no parked name stays.
  val stopLeavesNothingParked = (crashes == 0 and ENGINES.forall(x => not(e.get(x).up))) implies parked == 0
  // The start of an engine leaves no staging file that no live engine owns.
  val noOrphanLedgerStaging = not(orphanAfterStart)
  // No write counts twice, in the file or in the bytes that wait.
  val totalNeverAhead = counted <= written

  val witnessLostCharge = ledgerCountsAllWrites
  val witnessOrphan = noOrphanLedgerStaging
  // A holder is about to remove the orphan of a killed engine that has the name of its own next staging file.
  val witnessTakenName = ENGINES.forall(x => not(e.get(x).pc == "locked" and staged.contains(e.get(x).seq)))
  val witnessLateCharge = ENGINES.forall(x => not(e.get(x).pc == "staged" and waiting(e.get(x)) > 1))
  val witnessStopCharges = ENGINES.forall(x => not(e.get(x).pc == "lock" and waiting(e.get(x)) > 0 and holder == ""))
  // A stop parked its bytes, and the lock is free when it tries again.
  val witnessParkedTakesBack = ENGINES.forall(x => not(e.get(x).pc == "lock" and waiting(e.get(x)) == 0 and holder == "" and parked > 0))
  // A stop finds the parked bytes of the other engine after its own last charge.
  val witnessStopTakesOther = ENGINES.forall(x => not(e.get(x).pc == "staged" and e.get(x).stopping and
    ENGINES.exists(y => y != x and not(e.get(y).up)) and waiting(e.get(x)) > 1))
  // Another engine took the parked bytes between the look and the lock.
  val witnessNothingLeft = ENGINES.forall(x => not(e.get(x).pc == "locked" and e.get(x).stopping and waiting(e.get(x)) + parked == 0))
  // A parked name waits for a start after both engines ended: one was killed.
  val witnessParkedForStart = not(parked > 0 and holder == "" and ENGINES.forall(x => not(e.get(x).up)))
}
