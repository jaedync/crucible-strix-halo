// Grouped charges of the daily write ledger of one StateDisk.
// Code: engine/runtime/charge_group.h (CG) and engine/runtime/state_disk.h (SD): Charge, LedgerUpdate, RollDay, StopThreads.
// Promise: docs/CONVERSATION_CACHE.md, "SSD wear": the ledger keeps the count across restarts, and a caller of Run comes
// back only after an update that holds its bytes.
module charges {
  pure val THREADS = Set("t1", "t2", "t3")
  pure val MAX_CHARGES = 4
  pure val MAX_FAULTS = 2   // updates that fail or throw
  pure val MAX_OTHERS = 1   // charges of another engine on the same state folder
  pure val LAST_DAY = 1
  // The four fixes. false is the code of commit 6fc8a9e.
  pure val FIX_OWED = true  // bytes of a failed update wait in memory for the next update or the stop
  pure val FIX_STOP = true  // a stopping store still tries the ledger one time
  pure val FIX_LATE = true  // an update leaves the waiting bytes of a later day alone
  pure val FIX_DAY = true   // an update reads the day again when it holds the lock of the ledger

  // Charge number n has 2^n bytes, so a total names its charges.
  pure def bytesOf(n: int): int = if (n == 0) 1 else if (n == 1) 2 else if (n == 2) 4 else if (n == 3) 8 else 16
  pure val OTHER_BYTES = 32
  pure def max(a: int, b: int): int = if (a > b) a else b
  pure def min(a: int, b: int): int = if (a < b) a else b

  // state: none, open, running, done, failed (CG:45). members is a ghost.
  type Group = { state: str, bytes: int, total: int, day: int, members: Set[int] }
  // pc: idle; asleep and awake in a wait of Run; charging: it has the turn, before the file update; paying: the file has
  // the waiting bytes that the update took, and memory still has them too; charged: before the end of the turn; returned: Run gave its result or exception. second: the wait after a failed group (CG:28).
  type Thread = { pc: str, g: int, second: bool, solo: bool, bytes: int, sum: int, owed: int, owedDay: int, ok: bool, threw: bool,
                  total: int, day: int, joined: int }
  type Engine = { day: int, written: int, mine: int, owed: int }  // day_, day_written_, day_local_written_, day_owed_
  type File = { day: int, total: int }

  var t: str -> Thread
  var groups: int -> Group
  var open: int      // open_; 0: null
  var busy: bool     // busy_
  var e: Engine
  var file: File     // write-ledger
  var today: int
  var stopping: bool
  var closed: bool
  var charges: int
  var faults: int
  var others: int
  // Ghosts: the bytes of the charges that began and ended today, the bytes of other engines today, the part of them that a
  // good update of this engine could see, the bytes that can be in the count of today, the charges in the file, and a last
  // update that failed at the stop.
  var done: int
  var otherToday: int
  var otherSeen: int
  var entered: int
  var filed: Set[int]
  var closeFailed: bool

  pure val IDLE: Thread = { pc: "idle", g: 0, second: false, solo: false, bytes: 0, sum: 0, owed: 0, owedDay: 0, ok: false, threw: false,
                            total: 0, day: 0, joined: 0 }
  pure val NONE: Group = { state: "none", bytes: 0, total: 0, day: 0, members: Set() }
  pure val GIDS = 1.to(MAX_CHARGES)

  action init = all {
    t' = THREADS.mapBy(_ => IDLE), groups' = GIDS.mapBy(_ => NONE), open' = 0, busy' = false,
    e' = { day: 0, written: 0, mine: 0, owed: 0 }, file' = { day: 0, total: 0 }, today' = 0, stopping' = false, closed' = false,
    charges' = 0, faults' = 0, others' = 0, done' = 0, otherToday' = 0, otherSeen' = 0, entered' = 0, filed' = Set(),
    closeFailed' = false,
  }
  // RollDay (SD:638-643).
  pure def roll(x: Engine, now: int): Engine = if (x.day == now) x else { day: now, written: 0, mine: 0, owed: 0 }

  action keepOutside = all { file' = file, today' = today, stopping' = stopping, closed' = closed, faults' = faults,
                             others' = others, otherToday' = otherToday, otherSeen' = otherSeen, filed' = filed,
                             closeFailed' = closeFailed }

  // The thread takes the turn: open_.reset() for a group (CG:32-35), or its own update after a failed group (CG:29-30). The
  // update of the fix first reads the bytes that wait (SD Charge).
  action takeTurn(x: str, me: Thread, g: Group, solo: bool): bool = {
    val now = if (FIX_OWED) roll(e, today) else e
    all {
      t' = t.set(x, { ...me, pc: "charging", solo: solo, second: false, day: today, sum: if (solo) me.bytes else g.bytes,
                      owed: if (FIX_OWED) now.owed else 0, owedDay: today }),
      groups' = groups.set(me.g, if (solo) g else { ...g, state: "running" }),
      open' = if (solo) open else 0,
      busy' = true, e' = now,
    }
  }
  // The start of Run up to the first wait (CG:21-25).
  action enter(x: str): bool = {
    val id = if (open == 0) charges + 1 else open
    val old = groups.get(id)
    val bytes = bytesOf(charges)
    val g = { ...old, state: if (open == 0) "open" else old.state, bytes: old.bytes + bytes, members: old.members.union(Set(bytes)) }
    val me = { ...IDLE, g: id, bytes: bytes, joined: today }
    all {
      not(closed), t.get(x).pc == "idle", charges < MAX_CHARGES,
      charges' = charges + 1, entered' = entered + bytes, done' = done, keepOutside,
      if (not(busy)) takeTurn(x, me, g, false)
      else all { t' = t.set(x, { ...me, pc: "asleep" }), groups' = groups.set(id, g), open' = id, busy' = busy, e' = e },
    }
  }
  // A thread that a notify woke looks at its condition again (CG:25-36).
  action wake(x: str): bool = {
    val me = t.get(x)
    val g = groups.get(me.g)
    all {
      me.pc == "awake", charges' = charges, entered' = entered, done' = done, keepOutside,
      if (me.second or g.state == "failed") {
        if (busy) all { t' = t.set(x, { ...me, pc: "asleep", second: true }), groups' = groups, open' = open, busy' = busy, e' = e }
        else takeTurn(x, me, g, true)
      }
      else if (g.state == "done") all {
        t' = t.set(x, { ...me, pc: "returned", ok: true, total: g.total, day: g.day }),
        groups' = groups, open' = open, busy' = busy, e' = e,
      }
      else if (g.state == "open" and not(busy)) takeTurn(x, me, g, false)
      else all { t' = t.set(x, { ...me, pc: "asleep" }), groups' = groups, open' = open, busy' = busy, e' = e },
    }
  }
  // LedgerUpdate (SD:652-735): one step, because flock on the ledger covers the read, the add and the rename. The state-spill
  // suite has the steps of such an update. "fail" is a result with ok false (a busy lock); "throw" is no memory. An update that
  // fails after the lock has the day of today, as a throw. me.day is the day at the start of the update.
  action ledger(x: str, outcome: str): bool = {
    val me = t.get(x)
    val skips = stopping and not(FIX_STOP)
    val good = outcome == "ok"
    val day = if (FIX_DAY and good) today else me.day
    val before = if (file.day == day) file.total else 0
    val total = before + me.sum + me.owed
    all {
      me.pc == "charging", if (skips) outcome == "fail" else true, good or skips or faults < MAX_FAULTS,
      faults' = if (good or skips) faults else faults + 1,
      t' = t.set(x, { ...me, pc: if (good and me.owed > 0) "paying" else "charged", ok: good, threw: outcome == "throw", total: if (good) total else 0, day: day }),
      file' = if (good) { day: day, total: total } else file,
      e' = e,
      filed' = if (good) filed.union(if (me.solo) Set(me.bytes) else groups.get(me.g).members) else filed,
      otherSeen' = if (good) otherToday else otherSeen,
      groups' = groups, open' = open, busy' = busy, today' = today, stopping' = stopping, closed' = closed, charges' = charges,
      others' = others, otherToday' = otherToday, entered' = entered, done' = done, closeFailed' = closeFailed,
    }
  }
  // The waiting bytes that the update took leave memory (SD:748-753, ChargeOwed). After midnight, RollDay dropped them already.
  action pay(x: str): bool = {
    val me = t.get(x)
    val now = if (FIX_LATE) roll(e, today) else e
    all {
      me.pc == "paying",
      t' = t.set(x, { ...me, pc: "charged" }),
      e' = if (FIX_LATE and now.day != me.owedDay) now else { ...now, owed: now.owed - min(me.owed, now.owed) },
      groups' = groups, open' = open, busy' = busy, charges' = charges, entered' = entered, done' = done, keepOutside,
    }
  }
  // Finish and the end of Turn (CG:60-65, CG:69-74): one critical section.
  action finish(x: str): bool = {
    val me = t.get(x)
    val g = groups.get(me.g)
    val after = if (me.solo) g else if (me.ok) { ...g, state: "done", total: me.total, day: me.day } else { ...g, state: "failed" }
    all {
      me.pc == "charged",
      groups' = groups.set(me.g, after), busy' = false, open' = open,
      t' = THREADS.mapBy(y => if (y == x) { ...me, pc: "returned" }
                              else if (t.get(y).pc == "asleep") { ...t.get(y), pc: "awake" } else t.get(y)),
      e' = e, charges' = charges, entered' = entered, done' = done, keepOutside,
    }
  }
  // The day count of Charge (SD:780-793). Without the fix, an exception of Run skips it.
  action count(x: str): bool = {
    val me = t.get(x)
    val now = roll(e, today)
    val sameDay = me.threw or me.day == today
    val mine = now.mine + me.bytes
    val seen = me.total + (if (FIX_OWED) now.owed else 0)
    all {
      me.pc == "returned",
      t' = t.set(x, IDLE),
      e' = if (me.threw and not(FIX_OWED)) e
           else if (not(sameDay)) now
           else if (me.ok) { ...now, mine: mine, written: max(max(now.written, seen), mine) }
           else { ...now, mine: mine, written: now.written + me.bytes, owed: if (FIX_OWED) now.owed + me.bytes else 0 },
      // A failed charge from before midnight can be in the count of the new day. Its bytes then wait there.
      done' = if (me.joined == today or (FIX_OWED and not(me.ok) and sameDay)) done + me.bytes else done,
      groups' = groups, open' = open, busy' = busy, charges' = charges, entered' = entered, keepOutside,
    }
  }
  val allIdle = THREADS.forall(x => t.get(x).pc == "idle")
  // AdmitWriteSpace reads the ledger between two writes (state_disk_io.h:299-304). The writer thread has no charge then.
  action admit = {
    val now = roll(e, today)
    val total = (if (file.day == today) file.total else 0) + (if (FIX_OWED) now.owed else 0)
    all {
      allIdle, not(stopping), others > 0, otherSeen != otherToday,
      e' = { ...now, written: max(now.written, total) }, otherSeen' = otherToday,
      t' = t, groups' = groups, open' = open, busy' = busy, file' = file, today' = today, stopping' = stopping, closed' = closed,
      charges' = charges, faults' = faults, others' = others, done' = done, otherToday' = otherToday, entered' = entered,
      filed' = filed, closeFailed' = closeFailed,
    }
  }
  // Another engine adds a write to the same file.
  action otherCharge = all {
    others < MAX_OTHERS, not(closed),
    others' = others + 1, otherToday' = otherToday + OTHER_BYTES,
    file' = { day: today, total: (if (file.day == today) file.total else 0) + OTHER_BYTES },
    t' = t, groups' = groups, open' = open, busy' = busy, e' = e, today' = today, stopping' = stopping, closed' = closed,
    charges' = charges, faults' = faults, done' = done, otherSeen' = otherSeen, entered' = entered, filed' = filed,
    closeFailed' = closeFailed,
  }
  action midnight = all {
    today < LAST_DAY, not(closed),
    today' = today + 1, done' = 0, otherToday' = 0, otherSeen' = 0,
    // A charge in progress can land in the new day, with the waiting bytes that its update took.
    entered' = THREADS.fold(0, (s, x) => s + (if (t.get(x).pc == "idle") 0 else t.get(x).bytes + t.get(x).owed)),
    t' = t, groups' = groups, open' = open, busy' = busy, e' = e, file' = file, stopping' = stopping, closed' = closed,
    charges' = charges, faults' = faults, others' = others, filed' = filed, closeFailed' = closeFailed,
  }
  // StopThreads sets stopping_ first (SD:567). The write in progress still charges its files: a state file with new blocks
  // does not stop (state_disk_io.h:134-135).
  action stop = all {
    not(stopping), stopping' = true,
    t' = t, groups' = groups, open' = open, busy' = busy, e' = e, file' = file, today' = today, closed' = closed,
    charges' = charges, faults' = faults, others' = others, done' = done, otherToday' = otherToday, otherSeen' = otherSeen,
    entered' = entered, filed' = filed, closeFailed' = closeFailed,
  }
  // The end of the store, after the join of the writer. The fix charges the bytes that wait.
  action close(works: bool): bool = {
    val now = if (FIX_OWED) roll(e, today) else e
    val tries = FIX_OWED and now.owed > 0
    val good = tries and FIX_STOP and works
    all {
      stopping, not(closed), allIdle, works or faults < MAX_FAULTS, works or tries,
      closed' = true, closeFailed' = (tries and not(works)), faults' = if (works) faults else faults + 1,
      file' = if (good) { day: today, total: (if (file.day == today) file.total else 0) + now.owed } else file,
      e' = if (good) { ...now, owed: 0 } else now,
      t' = t, groups' = groups, open' = open, busy' = busy, today' = today, stopping' = stopping, charges' = charges,
      others' = others, done' = done, otherToday' = otherToday, otherSeen' = otherSeen, entered' = entered, filed' = filed,
    }
  }
  action threadStep = {
    nondet x = THREADS.oneOf()
    nondet outcome = Set("ok", "fail", "throw").oneOf()
    any { enter(x), wake(x), ledger(x, outcome), pay(x), finish(x), count(x) }
  }
  action step = {
    nondet works = Set(true, false).oneOf()
    any { threadStep, admit, otherCharge, midnight, stop, close(works) }
  }

  val fileToday = if (file.day == today) file.total else 0
  val owedToday = if (e.day == today) e.owed else 0
  val writtenToday = if (e.day == today) e.written else 0
  // Each byte of a charge that ended today is in the file or waits in memory, and the bytes of the other engine stay.
  val everyByteCounts = fileToday + owedToday >= done + otherToday
  // No byte is in the count of today two times. While an update pays, its waiting bytes are in the file and in memory.
  val paying = THREADS.fold(0, (s, x) => s + (if (t.get(x).pc == "paying" and t.get(x).owedDay == today) t.get(x).owed else 0))
  val noByteTwice = fileToday + owedToday - paying <= entered + otherToday
  // DayWritten covers the writes of this engine and the writes of others that it could see. The daily limit uses it.
  val dayCountCoversWrites = allIdle implies writtenToday >= done + otherSeen
  val dayCountNotAhead = allIdle implies writtenToday <= entered + otherToday
  // Run returns with ok only after an update that holds the bytes of the caller.
  val okMeansFiled = THREADS.forall(x => (t.get(x).pc == "returned" and t.get(x).ok) implies filed.contains(t.get(x).bytes))
  val oneUpdate = THREADS.filter(x => Set("charging", "paying", "charged").contains(t.get(x).pc)).size() == (if (busy) 1 else 0)
  // A thread sleeps only while its condition is false, so the next notify finds it.
  val noLostWakeup = THREADS.forall(x => {
    val me = t.get(x)
    val g = groups.get(me.g).state
    me.pc == "asleep" implies (if (me.second) busy else if (g == "open") busy else g == "running")
  })
  // After a stop with a ledger that works, the file has each byte. The next start reads only the file.
  val stopKeepsCount = (closed and not(closeFailed)) implies fileToday >= done + otherToday

  // Each Run ends: no thread waits for ever (temporal.py).
  temporal everyChargeReturns = weakFair(threadStep, (t, groups, open, busy, e, file, charges, faults)) implies
    THREADS.forall(x => always(t.get(x).pc != "idle" implies eventually(t.get(x).pc == "idle")))

  val witnessThreeInGroup = GIDS.forall(g => groups.get(g).members.size() < 3)
  val witnessFailedGroupRetries = THREADS.forall(x => not(t.get(x).solo and t.get(x).pc == "charged" and t.get(x).ok))
  val witnessSecondWait = THREADS.forall(x => not(t.get(x).pc == "asleep" and t.get(x).second))
  val witnessOwedInNextUpdate = THREADS.forall(x => not(t.get(x).pc == "charged" and t.get(x).ok and t.get(x).owed > 0))
  val witnessThrowInGroup = THREADS.forall(x => not(t.get(x).threw and groups.get(max(t.get(x).g, 1)).members.size() > 1))
  val witnessStopWrites = not(stopping and THREADS.exists(x => t.get(x).pc == "charged" and t.get(x).ok))
  val witnessCloseCharges = not(closed and closeFailed)
  val witnessLateDay = THREADS.forall(x => not(t.get(x).pc == "returned" and t.get(x).day != today))
  // Charge 0 failed and ended before midnight, and charge 1 is the first update of the new day.
  val witnessNewDayDropsOwed = not(e.day == 1 and entered == 2 and charges == 2 and filed == Set() and
                                   THREADS.exists(x => t.get(x).pc == "charging" and t.get(x).bytes == 2))
  val witnessGroupBesideRetry = not(open != 0 and THREADS.exists(x => t.get(x).solo and t.get(x).pc == "charging"))
  // The update wrote the file before midnight, and a failed charge got its count after midnight, before the update paid.
  val witnessLateFailure = THREADS.forall(x => not(t.get(x).pc == "charged" and t.get(x).ok and t.get(x).owed > 0 and
                                                   t.get(x).day == 0 and e.day == 1 and e.mine > 0))
  // Only an admission can have read the other bytes here: a good update adds its own bytes to the file.
  val witnessAdmitWithOwed = not(allIdle and e.owed > 0 and otherSeen == OTHER_BYTES and fileToday == OTHER_BYTES)
}
