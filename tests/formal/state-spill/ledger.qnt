// The daily write ledger that all paged engines on one state folder share (kv_pages_v1/write-ledger).
// Code: engine/runtime/kv_write_ledger.h: KvWriteLedger::Start and Charge. With the fix off, it is ReadDailyLedger and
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

  // mem: with the fix, the bytes that wait (pending_). Without it, the count of this engine.
  type Engine = { up: bool, mem: int, seq: int, pc: str, name: int, line: int }

  var total: int             // the number in write-ledger; 0: no file for today
  var staged: Set[int]       // the N of each write-ledger.tmp.N
  var e: str -> Engine
  var holder: str            // the engine with the ledger lock of the fix; "": none
  var written: int           // ghost: the page writes that all engines charged today
  var crashes: int
  var orphanAfterStart: bool // ghost: a start ended with a staging file that no write in progress owns

  pure val OFF: Engine = { up: false, mem: 0, seq: 1, pc: "idle", name: 0, line: 0 }
  def owned(n: int): bool = ENGINES.exists(x => e.get(x).pc == "staged" and e.get(x).name == n)
  action keepGhosts = all { written' = written, crashes' = crashes, orphanAfterStart' = orphanAfterStart }

  action init = all { total' = 0, staged' = Set(), e' = ENGINES.mapBy(_ => OFF), holder' = "", written' = 0, crashes' = 0,
                      orphanAfterStart' = false }

  // ReadDailyLedger (IO:742-761); tmp_seq_ begins at 1 in each process (IO:1292).
  action start(x: str): bool = {
    val left = if (FIX_LEDGER and holder == "") Set() else staged
    all {
      not(e.get(x).up),
      e' = e.set(x, { ...OFF, up: true, mem: if (FIX_LEDGER) 0 else total }),
      staged' = left,
      // A holder of the lock removes the orphans itself.
      orphanAfterStart' = (holder == "" and left.exists(n => not(owned(n)))),
      total' = total, holder' = holder, written' = written, crashes' = crashes,
    }
  }
  // Only in the fix: flock(LOCK_EX) waits until no other engine has the lock. The kernel drops it at a kill [P1, P2].
  action lock(x: str): bool = all {
    FIX_LEDGER, e.get(x).up, e.get(x).pc == "idle", holder == "", written < MAX_WRITES,
    holder' = x, e' = e.set(x, { ...e.get(x), pc: "locked" }), total' = total, staged' = staged, keepGhosts,
  }
  // Only in the fix: the lock stays busy for all 250 tries.
  action giveUp(x: str): bool = all {
    FIX_LEDGER, e.get(x).up, e.get(x).pc == "idle", holder != "", written < MAX_WRITES,
    e' = e.set(x, { ...e.get(x), mem: e.get(x).mem + 1 }), written' = written + 1,
    total' = total, staged' = staged, holder' = holder, crashes' = crashes, orphanAfterStart' = orphanAfterStart,
  }
  // Charge, or PersistDailyLedgerWrite (IO:1006-1022) with the fix off: add in memory, then openat(O_CREAT | O_EXCL) of write-ledger.tmp.<seq>.
  // EEXIST: return with no write (IO:1021) [P10]. The fix first removes each orphan, and adds to the number in the file.
  action charge(x: str): bool = {
    val r = e.get(x)
    val now = if (FIX_LEDGER) total + r.mem + 1 else r.mem + 1
    val old = if (FIX_LEDGER) Set() else staged
    all {
      r.up, r.pc == (if (FIX_LEDGER) "locked" else "idle"), written < MAX_WRITES,
      written' = written + 1, crashes' = crashes, orphanAfterStart' = orphanAfterStart, total' = total, holder' = holder,
      if (old.contains(r.seq)) all {
        staged' = old, e' = e.set(x, { ...r, mem: if (FIX_LEDGER) r.mem else now, seq: r.seq + 1 }),
      } else all {
        staged' = old.union(Set(r.seq)),
        e' = e.set(x, { ...r, mem: if (FIX_LEDGER) r.mem else now, seq: r.seq + 1, pc: "staged", name: r.seq, line: now }),
      },
    }
  }
  // renameat over write-ledger (IO:1023): the last writer wins. The fix then closes the lock file: one step, because the
  // engine does nothing between the two calls.
  action publish(x: str): bool = {
    val r = e.get(x)
    all {
      r.up, r.pc == "staged",
      total' = r.line, staged' = staged.exclude(Set(r.name)),
      e' = e.set(x, { ...r, pc: "idle", name: 0, line: 0, mem: if (FIX_LEDGER) 0 else r.mem }),
      holder' = if (holder == x) "" else holder, keepGhosts,
    }
  }
  pure def waiting(r: Engine): int = if (FIX_LEDGER) r.mem else 0
  // A clean stop comes between two writes. With the fix it charges the bytes that wait, in one step: the lock is free. When the
  // lock stays busy also then, these bytes do not reach the file. A kill can come at any step: the write that it cuts and the
  // bytes that wait are not charged.
  action stop(x: str): bool = {
    val wait = waiting(e.get(x))
    val flush = wait > 0 and holder == ""
    all {
      e.get(x).up, e.get(x).pc == "idle",
      e' = e.set(x, OFF), holder' = holder, crashes' = crashes, orphanAfterStart' = orphanAfterStart,
      total' = if (flush) total + wait else total, staged' = if (flush) Set() else staged,
      written' = if (flush) written else written - wait,
    }
  }
  action kill(x: str): bool = all {
    e.get(x).up, e.get(x).pc != "idle" or waiting(e.get(x)) > 0, crashes < MAX_CRASHES,
    e' = e.set(x, OFF), total' = total, staged' = staged, holder' = if (holder == x) "" else holder,
    written' = written - waiting(e.get(x)) - (if (e.get(x).pc == "staged") 1 else 0), crashes' = crashes + 1,
    orphanAfterStart' = orphanAfterStart,
  }
  action step = {
    nondet x = ENGINES.oneOf()
    any { start(x), lock(x), giveUp(x), charge(x), publish(x), stop(x), kill(x) }
  }

  // The ledger holds all writes of the day when no engine is in the middle of a charge, but for the bytes that wait in memory.
  val ledgerCountsAllWrites = ENGINES.forall(x => e.get(x).pc == "idle") implies
    total + ENGINES.fold(0, (sum, x) => sum + waiting(e.get(x))) >= written
  // The start of an engine leaves no staging file that no live engine owns.
  val noOrphanLedgerStaging = not(orphanAfterStart)
  // The ledger never counts a write twice.
  val totalNeverAhead = total <= written

  val witnessLostCharge = ledgerCountsAllWrites
  val witnessOrphan = noOrphanLedgerStaging
  // A holder is about to remove the orphan of a killed engine that has the name of its own next staging file.
  val witnessTakenName = ENGINES.forall(x => not(e.get(x).pc == "locked" and staged.contains(e.get(x).seq)))
  val witnessLateCharge = ENGINES.forall(x => not(e.get(x).pc == "staged" and waiting(e.get(x)) > 1))
  val witnessStopCharges = ENGINES.forall(x => not(e.get(x).up and e.get(x).pc == "idle" and waiting(e.get(x)) > 0 and holder == ""))
}
