// tools/spec_train at the revision in fv.json. One profile, one promotion and an optional rejected predecessor.
// Each publish is one visible rename (files.py:48-70); a process can die between them.
module torchspecPromoteWatchdog {
  pure val AT_SYNC = true
  pure val TURNS = 50
  pure val SETTLE = 10
  pure val DEADLINE = 300
  pure val RELOAD_WAIT = 600
  pure val ATTEMPTS = 3
  pure val A = "previous"
  pure val B = "candidate"
  pure val faults = Set("gain", "nonce", "digest", "parity", "temperature", "kl", "wave",
    "al", "confidence", "speed", "tail", "dataset", "path", "sha", "copy", "same", "short",
    "pendingBase", "priorRun", "inactive", "badId", "busy")
  pure val complete = Set("boundary", "drop", "young", "engine", "gateway", "invalid",
    "restart", "failed", "stop", "unavailable", "retryRead")

  // The first 49 joined completions have 20 rounds and 3 hits each. A join displaces
  // completion 50 with an earlier 100-round turn. age is relative to the first
  // pending poll, not the newest row. -1 means no durable settling timestamp.
  type Window = { sample: str, count: int, rounds: int, hits: int, seconds: int, age: int }
  pure val empty = { sample: "", count: 0, rounds: 0, hits: 0, seconds: 0, age: -1 }
  type State = { pc: str, input: str, active: str, previous: str, status: str, id: str,
    window: Window, turns: int, cause: str, stopped: bool, attempts: int, acks: int,
    interrupted: bool, notified: bool, lateBase: bool, prior: bool, stoppedUnit: bool,
    served: str, started: bool, lost: bool, changedId: bool }
  var s: State
  // drafts.py:92-104. A is initialized. attempts and acks count rollback calls
  // and successful switch effects separately, even if an ID read fails.
  action init = s' = { pc: "start", input: "", active: A, previous: "", status: "", id: "",
    window: empty, turns: 0, cause: "", stopped: false, attempts: 0, acks: 0,
    interrupted: false, notified: false, lateBase: false, prior: false, stoppedUnit: false,
    served: A, started: false, lost: false, changedId: false }

  // gate.py:27-53, offline.py:157-190, serving.py:46-99,129-177. Each fault
  // represents one failed predicate. The lock excludes observers until a cut.
  // Use hundredths for gain and cross products for speed and p95. The
  // measurements stand for one representative per side, not a float proof.
  pure def eligible(f: str): bool = {
    val gain = if (f == "gain") 4 else 5
    val alOk = f != "al"
    val lower = if (f == "confidence") 0 else 1
    val speed = if (f == "speed") 100 else 106
    val p95 = if (f == "tail") 1051 else 1000
    and {
    f != "busy", gain >= 5, f != "nonce", f != "digest", f != "parity",
    AT_SYNC or f != "temperature", f != "kl", f != "wave", alOk,
    lower > 0, speed >= 101, p95 <= 1050, f != "dataset",
    // drafts.py:51-64,106-121; watchdog.py:36-48,118-134.
    f != "path", f != "sha", f != "copy", f != "same", f != "short",
    AT_SYNC or f != "pendingBase", AT_SYNC or f != "priorRun", f != "inactive", f != "badId",
    }
  }
  // drafts.py:58-60. If the copy guard is lost, verify() still refuses
  // activation, but the corrupt run was published under its immutable name.
  pure val rejectCopy = true
  action screen(f: str): bool = all { s.pc == "start",
    s' = { ...s, input: f, prior: f == "priorRun", lateBase: f == "pendingBase", pc: if (eligible(f)) "checked"
      else if (f == "copy" and rejectCopy) "refused" else if (f == "copy") "badInstall" else "refused" } }
  // watchdog.py:135-138. Forget the input label after testing admission.
  action backup = all { s.pc == "checked", s' = { ...s, input: "", pc: "backup", previous: s.active } }
  action prepare = all { s.pc == "backup", s' = { ...s, pc: "prepared", status: "prepared" } }
  action swap = all { s.pc == "prepared", s' = { ...s, pc: "swapped", active: B } }
  // watchdog.py:138-145. Failure of replace leaves A intact. A failed command
  // need not have changed the initial invocation. A timeout is a separate cut.
  action failActivation = all { Set("prepared", "swapped").contains(s.pc),
    s' = { ...s, pc: "undo", cause: "activation failed" } }
  // watchdog.py:25-27,139-145. A cancelled Kiln switch fails immediately
  // (dash/app.py:1565-1573). It never enters the invocation wait.
  action cancel = all { s.pc == "swapped",
    s' = { ...s, pc: "undo", input: "cancelled", cause: "activation failed",
           served: "", stoppedUnit: true, stopped: not(AT_SYNC) } }
  action request = all { s.pc == "swapped", s' = { ...s, pc: "requested" } }
  // watchdog.py:140-145. The ID has changed, but publishing watching fails.
  // The updated dict is still in memory when _restore journals rolling_back.
  action failArm = all { s.pc == "requested",
    s' = { ...s, pc: "undo", served: B, input: "publish", cause: "activation failed" } }
  // watchdog.py:60-69,139-142. Collapse consecutive unchanged reads up to
  // the deadline. The active ID test precedes the deadline test.
  action observe(unit: str, elapsed: int): bool = all {
    Set("requested", "delay").contains(s.pc),
    s.pc != "delay" or elapsed == RELOAD_WAIT,
    val running = unit != "activating" and unit != "failed" and unit != "inactive"
    val fresh = running and unit != "old"
    s' = if (fresh) { ...s, pc: "watching", status: "watching", served: B, id: unit, input: "" }
         else if (elapsed >= RELOAD_WAIT) { ...s, pc: "undo", input: unit, cause: "activation failed",
           stoppedUnit: unit == "inactive", stopped: not(AT_SYNC) and unit == "inactive",
           served: if (unit == "old") A else "" }
         else { ...s, pc: "delay", input: unit },
  }

  // watchdog.py:113-115,158-160,173-184. One competing operation under a
  // busy lock, stale handle or pointer, or damaged previous payload. The
  // environment removes the fault after the rejected operation.
  action conflict(kind: str): bool = all { s.pc == "watching",
    val handle = if (kind == "oldRun") A else B
    val live = if (kind == "foreign") "other" else s.active
    val prev = if (kind == "changed") "other" else s.previous
    val refuse = or { kind == "overlap" and s.status == "watching", handle != B,
                      prev != A, kind == "damaged", live != B }
    s' = { ...s, pc: if (refuse) "protected" else "clobber", input: kind },
  }
  // watchdog.py:72-110. One committed WAL batch. Decoys for other profiles,
  // old starts and later completions fall outside the ordered LIMIT.
  pure def batch(kind: str): Window = {
    val partial = kind == "partial"
    val n = if (partial) TURNS - 1 else TURNS
    { sample: kind, count: n, rounds: 20 * n, hits: if (kind == "prior") n else 3 * n - (if (kind == "drop") 1 else 0),
      seconds: if (kind == "young") SETTLE - 1 else SETTLE, age: -1 }
  }
  action commitRows(kind: str): bool = all {
    Set("watching", "protected", "shortPoll").contains(s.pc),
    kind != "partial" or s.pc != "shortPoll",
    (kind == "prior") == s.prior,
    s' = { ...s, pc: "sample", input: "", window: batch(kind) },
  }
  val w = s.window
  val pending = Set("engine", "gateway").contains(w.sample)
  // watchdog.py:72-81,196-202. The next snapshot can see a late join, or
  // still see the gap. The time limit applies only while the gap persists.
  action advance(joined: bool, age: int): bool = all {
    s.pc == "settling", age > w.age, pending or not(joined),
    val later = if (joined) { ...w, sample: "joined", rounds: 1080, hits: 147, age: age }
               else { ...w, seconds: w.seconds + age - w.age, age: age }
    s' = { ...s, pc: "sample", window: later },
  }
  // watchdog.py:185-209. 1 + hits/rounds versus 13/10 - 15/100.
  // The transient partial result is not a watch.json write.
  val settled = not(pending) and w.seconds >= SETTLE
  val enough = w.count == TURNS
  // watchdog.py:95-97. After a rejected draft, the newest profile turns
  // can all come from that draft (AL 1.10), rather than A (AL 1.30).
  val drop = if (s.prior) w.hits * 100 < -5 * w.rounds else w.hits * 100 < 15 * w.rounds
  // watchdog.py:186-195. A service change can precede even a partial or
  // pending verdict, independently of the SQL snapshot.
  action restartEarly(phase: str): bool = all { s.pc == "sample", not(enough and settled), not(s.changedId),
    s' = { ...s, changedId: true, input: phase, served: if (phase == "restart") s.served else "" } }
  val checkId = (not(enough) and w.count > 0) or (enough and not(settled))
  val reason = if (Set("invalid", "unavailable").contains(w.sample)) "telemetry or unit unavailable"
    else if (s.changedId and checkId) (if (s.input == "inactive") "service stopped" else "service restart")
    else if (w.sample == "stop") "service stopped"
    else if (Set("restart", "failed").contains(w.sample)) "service restart"
    else if (enough and not(settled) and w.age >= DEADLINE) "unsettled telemetry"
    else if (enough and settled and drop) "acceptance drop"
    else ""
  action poll = all { s.pc == "sample",
    s' = if (reason != "") { ...s, pc: "undo", cause: reason, stopped: reason == "service stopped",
      served: if (Set("failed", "stop").contains(w.sample)) "" else s.served }
         else if (not(enough)) { ...s, pc: "shortPoll" }
         else if (not(settled)) { ...s, pc: "settling", turns: TURNS,
           window: { ...w, age: if (w.age < 0) 0 else w.age } }
         else { ...s, pc: "final", status: "accepted", turns: w.count },
  }

  // watchdog.py:135-145,161-169,181-182. Death after a rename preserves
  // the last journal. A crash before prepare leaves no resumable operation.
  action crash = all {
    not(s.interrupted), not(s.stoppedUnit), not(s.lost), Set("backup", "prepared", "swapped", "requested", "delay",
      "rolling", "restored", "reloaded").contains(s.pc),
    s' = { ...s, interrupted: true, input: "", pc: if (s.pc == "backup") "orphan" else "resume" },
  }
  // watchdog.py:155-165,181-182. Restore checks both pointers and verifies A
  // before journaling. A previous rollback can need a reload even on A.
  val recovering = Set("resume", "undo").contains(s.pc)
  val needRestore = s.active == B or s.status == "rolling_back"
  val why = if (s.cause == "") "interrupted activation" else s.cause
  val readError = s.cause == "telemetry or unit unavailable"
  action mark = all { recovering, needRestore,
    s' = { ...s, pc: "rolling", status: "rolling_back", cause: why, input: if (s.stoppedUnit) s.input else "",
           id: if (s.input == "publish") "new" else s.id,
           turns: if (readError) s.turns else w.count } }
  // watchdog.py:163-166. ExecStart reads the pointer before the rename.
  // The persisted stopped flag survives a process interruption.
  action startAgain = all { s.pc == "rolling", s.active == B, s.stopped, not(s.started),
    s' = { ...s, served: s.active, started: true, stoppedUnit: false } }
  action restore = all { s.pc == "rolling", s' = { ...s, active: s.previous, pc: "restored" } }
  // watchdog.py:51-57,148-152,166-167. A clean stop suppresses reload. The
  // proposed fix assumes a durable, run-keyed receipt from the reload provider.
  val reloadNeeded = (not(s.stopped) or (not(AT_SYNC) and s.started)) and (AT_SYNC or s.acks == 0)
  // watchdog.py:51-57,148-152. The command succeeds; the ID check times out.
  // A retry must not repeat the effect if the provider has a durable receipt.
  action loseReply = all { s.pc == "restored", reloadNeeded, s.id == "new", not(s.lost),
    s.attempts == 0, not(s.interrupted), not(s.stopped),
    s' = { ...s, attempts: 1, acks: 1, served: A, lost: true } }
  // watchdog.py:143-145,161-169. Three refused reloads leave the journal
  // pending until an operator makes the profile available again.
  action park = all { s.pc == "restored", reloadNeeded, s.stoppedUnit,
    s' = { ...s, pc: "parked", attempts: ATTEMPTS, interrupted: true } }
  action returnToService = all { s.pc == "parked", s' = { ...s, pc: "resume", served: A, stoppedUnit: false } }
  action reload(tries: int): bool = all { s.pc == "restored", reloadNeeded, not(s.stoppedUnit),
    not(s.lost) or tries < ATTEMPTS,
    s' = { ...s, pc: "reloaded", served: A, attempts: s.attempts + tries, acks: s.acks + 1 } }
  action exhausted = all { s.pc == "restored", reloadNeeded, not(s.interrupted), not(s.stoppedUnit), not(s.lost),
    s' = { ...s, pc: "resume", interrupted: true, attempts: s.attempts + ATTEMPTS } }
  // watchdog.py:168-170. A prepared journal without a swap needs no switch.
  action finish = all { (recovering and not(needRestore)) or s.pc == "reloaded"
      or (s.pc == "restored" and not(reloadNeeded)),
    s' = { ...s, pc: "final", status: "rolled_back", cause: why } }
  // watchdog.py:175-180. Exercise a second caller even for an accepted run.
  val cached = Set("accepted", "rolled_back").contains(s.status)
  action repeatPoll = all { s.pc == "final",
    s' = { ...s, pc: if (cached) "done" else "rejected", notified: true } }
  val terminal = Set("refused", "orphan", "done", "clobber", "badInstall", "rejected").contains(s.pc)
  // gate.py:31-54,57-71. Fair work assumes a caller resumes, operations
  // return, time advances, and enough completions eventually reach SQLite.
  action work = any {
    screen("ok"), all { s.pc == "start", nondet f = faults.oneOf() screen(f) },
    backup, prepare, swap, failActivation, cancel, request, failArm,
    observe("new", RELOAD_WAIT),
    all { Set("requested", "delay").contains(s.pc),
      nondet unit = Set("old", "activating", "failed", "inactive").oneOf()
      nondet elapsed = Set(0, RELOAD_WAIT).oneOf()
      observe(unit, elapsed) },
    all { s.pc == "watching", nondet issue = Set("overlap", "oldRun", "changed", "damaged", "foreign").oneOf()
      conflict(issue) },
    commitRows("prior"), commitRows("partial"), all { Set("watching", "protected", "shortPoll").contains(s.pc),
      nondet kind = complete.oneOf() commitRows(kind) },
    all { s.pc == "settling", nondet joined = Bool.oneOf()
      nondet age = Set(DEADLINE - 1, DEADLINE).oneOf() advance(joined, age) },
    all { s.pc == "sample", nondet phase = Set("restart", "failed", "inactive").oneOf() restartEarly(phase) },
    poll, crash, mark, startAgain, restore, loseReply, park, returnToService,
    all { s.pc == "restored", nondet tries = 1.to(ATTEMPTS).oneOf() reload(tries) },
    exhausted, finish, repeatPoll,
  }
  // gate.py:59-71. An idle caller adds no new observable state.
  action idle = all { terminal or Set("resume", "parked").contains(s.pc), s' = s }
  action step = any { work, idle }
  temporal completes = weakFair(work, s) implies eventually(terminal)

  val gateClosed = s.pc != "badInstall" and (s.pc != "checked" or
    Set("ok", "temperature", "pendingBase", "priorRun").contains(s.input))
  val numericTemperature = not(s.pc == "checked" and s.input == "temperature")
  // watchdog.py:95-105. A pending pre-switch 60/20 replaces 6/20 on join.
  // Its actual reference is 1.354 instead of the frozen 1.300.
  val stableBaseline = (s.lateBase and s.status == "accepted") implies
    1000 * w.hits >= 204 * w.rounds
  val writeAhead = s.active != B or (s.previous == A and s.status != "")
  val freshInvocation = not(Set("watching", "accepted").contains(s.status)) or s.id == "new"
  val guarded = s.pc != "clobber"
  val accepted = s.status == "accepted"
  val liveWindow = accepted implies and { s.active == B, s.turns == 50, w.count == 50,
    not(Set("engine", "gateway", "stop", "restart", "failed", "invalid", "unavailable").contains(w.sample)),
    w.seconds >= 10, 20 * w.hits >= (if (s.prior) -1 else 3) * w.rounds }
  val exactBoundary = (w.sample == "boundary" and s.pc != "sample") implies accepted
  val waitBound = s.pc != "settling" or w.age < 300
  val restored = s.status == "rolled_back" implies and { s.active == A,
    ((s.attempts > 0 or s.id == "new") and not(s.stopped)) implies s.acks > 0 }
  val noWake = s.cause != "service stopped" or s.started or s.attempts == 0
  val noThrash = s.acks <= 1
  val stopRace = s.status != "rolled_back" or s.served != B
  val baselineOwner = not(accepted and s.prior and 20 * w.hits < 3 * w.rounds)
  val lostOnce = not(s.lost) or s.acks <= 1
  val stopProgress = s.pc != "parked"
  val checkEarly = not(s.changedId) or s.pc == "sample" or Set("service restart", "service stopped").contains(s.cause)
  val protectArm = s.input != "publish" or s.pc == "undo"
  val finalStable = not(s.notified) or (s.pc == "done" and ((s.status == "accepted" and s.active == B) or
    (s.status == "rolled_back" and s.active == A)))

  val noCrossRun = not(accepted and s.prior)
  val noStartRace = not(s.notified and s.started and s.served == B)
  val noLostReply = not(s.notified and s.lost and s.acks == 2)
  val noRefusal = not(s.pc == "parked" and s.input == "inactive")
  val noCancel = not(s.pc == "parked" and s.input == "cancelled")
  val noEarlyStop = not(s.changedId and s.pc == "undo" and s.input == "inactive")
  val noEarlyFailure = not(s.changedId and s.pc == "undo" and s.input == "failed")
  val noArmFailure = not(s.notified and s.cause == "activation failed" and s.id == "new")
  val noEarlyRestart = not(s.changedId and s.pc == "undo" and s.input == "restart" and not(enough))
  val noPendingRestart = not(s.changedId and s.pc == "undo" and s.input == "restart" and pending)
  val noBadCounters = w.sample != "invalid" or s.cause == ""
  val noBusyRead = not(s.notified and w.sample == "unavailable")
  val noTransient = not(accepted and w.sample == "retryRead")
  val noFailure = not(s.notified and w.sample == "failed")
  val noLateBaseline = not(accepted and s.lateBase and w.sample == "boundary")
  val noOverlap = not(s.pc == "protected" and s.input == "overlap")
  val noChanged = not(s.pc == "protected" and s.input == "changed")
  val noDamage = not(s.pc == "protected" and s.input == "damaged")
  val noForeign = not(s.pc == "protected" and s.input == "foreign")
  val noShort = s.pc != "shortPoll"
  val noStopped = not(s.notified and w.sample == "stop" and not(s.started))
  val noRestart = not(s.notified and w.sample == "restart")
  val noLow = not(s.notified and w.sample == "drop" and not(s.lost))
  val noEngine = not(s.pc == "settling" and w.sample == "engine")
  val noGateway = not(s.pc == "settling" and w.sample == "gateway")
  val noYoung = not(s.pc == "settling" and w.sample == "young")
  val noSuperseded = not(s.pc == "protected" and s.input == "oldRun")
  val noBoundary = not(accepted and w.sample == "boundary" and s.notified)
  val noLateJoin = not(s.notified and w.sample == "joined" and s.cause == "acceptance drop")
  val noDeadline = not(s.notified and s.cause == "unsettled telemetry")
  val noDuplicate = s.lost or s.acks < 2
  val noRetry = not(s.notified and s.attempts > ATTEMPTS and s.acks == 1 and s.id == "new" and not(s.started))
  val noCut = not(s.pc == "resume" and s.attempts == 0 and s.active == A and s.status == "rolling_back")
  val noDelay = s.pc != "delay"
  val noTimeout = not(s.pc == "undo" and s.input == "old")
}
