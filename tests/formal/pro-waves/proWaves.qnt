// Paths are relative to rust/crucible-server/src at e4dc421.
module proWaves {
  pure val SCOUTS = 4
  pure val WIDTHS = Set(4, 8, 16)
  pure val LIMITS = Set(63, 64, 16384)
  pure val MIN_BUDGET = 64
  pure val OPENING = 2
  pure val EXTRA = 18
  pure val FULL = 20000
  pure val BUSY = 0
  pure val HIGH = 4
  pure val STRIDE = 512
  pure val SLOTS = 0.to(3)

  // best is the seed (1-based) of the representative, zero for no candidate.
  type Group = { best: int, support: int, complete: int }
  pure val empty = { best: 0, support: 0, complete: 0 }
  type Search = {
    pc: str, phase: str, width: int, limit: int, code: bool, waves: int,
    budget: int, cap: int, reserve: int, room: int, live: int, appended: int,
    issued: int, closed: int, billed: int, directIds: int,
    group: Group, critique: bool, last: str, status: int, winner: int, cause: str, lifted: int,
  }
  var s: Search
  // recycle.rs is a separate API. A request does not call Planner.
  var p: { live: Set[int], donor: int, generation: int, checkpoint: int, valid: bool, late: bool }

  // handler.rs:924-952; pro/recycle.rs:34-42. Before either entry point.
  action init = all {
    s' = { pc: "new", phase: "", width: 0, limit: 0, code: false, waves: 0,
           budget: 0, cap: 0, reserve: 0, room: 0, live: 0, appended: 0,
           issued: 0, closed: 0, billed: 0, directIds: 0,
           group: empty, critique: false, last: "", status: 0, winner: 0, cause: "", lifted: 0 },
    p' = { live: Set(), donor: 0, generation: 0, checkpoint: 0, valid: false, late: false },
  }
  pure def smaller(a: int, b: int): int = if (a < b) a else b
  pure def sampling(phase: str): bool = phase == "Scout" or phase == "Deep"

  // pro/escalate.rs:20-44,83-98; pro/adversarial.rs:6,44-59.
  pure def ceiling(phase: str): int =
    if (phase == "Scout") 8192 else if (phase == "Deep") 16384 else if (phase == "Probe") 1024 else 2048
  val count = if (s.phase == "Scout") SCOUTS else if (s.phase == "Deep") smaller(s.width, 12) else 1
  pure def think(phase: str, b: int): int = {
    val answer = if (phase == "Probe") 512
      else if (phase == "Synthesis") (if (b > 1536) b - 1024 else 512)
      else if (b <= 4096) 1024 else if (b <= 8192) 1228 else 1536
    b - smaller(answer, b / 2)
  }
  // pro/mod.rs:62-70. TLC uses signed 32-bit integers. Clip distance to
  // i64::MAX at FULL: every reachable budget has at least this much slack.
  pure def opening(b: int, extra: int, slack: int): int = b + smaller(extra, slack)
  val extra = if (sampling(s.phase)) EXTRA else 0

  // handler.rs:946-952; handler/pro.rs:314-333; pro/recipe.rs:65-115;
  // pro/strategy.rs:16-55. The ready host has 16 slots. Stop at prompt encoding.
  action begin(w: int, maxTokens: int, isCode: bool): bool = all {
    s.pc == "new",
    s' = { ...s, pc: "plan", phase: "Scout", width: w, limit: maxTokens, code: isCode },
  }
  pure def finish(x: Search, status: int, winner: int): Search =
    { ...x, pc: "done", status: status, winner: winner }
  // pro/escalate.rs:64-73. Only NO_ROOM and an incomplete synthesis permit reuse.
  pure def fallback(x: Search, reuse: bool, status: int, winner: int): Search =
    if (reuse and x.group.best != 0) finish(x, 200, x.group.best) else finish(x, status, winner)

  // pro/mod.rs:102-154; service.rs:528-557,592-594,645-652. Explicit maximum,
  // clamping off. A later wave refits the budget after the prompt and cue.
  // handler/pro.rs:386-428; sched/batch_backend.rs:943-979; sched/admission.rs:39-46.
  action submit(space: int): bool = all {
    s.pc == "plan",
    {
      val room = if (space == BUSY) FULL else space
      val b = smaller(smaller(s.limit, ceiling(s.phase)), room)
      val plan = { ...s, directIds: 0, room: room, budget: b, cap: think(s.phase, b), reserve: opening(b, extra, FULL) }
      s' = if (b < MIN_BUDGET) fallback(plan, s.phase != "Scout", 400, 0)
        else if (space == BUSY) finish({ ...plan, cause: "busy" }, 503, 0)
        else { ...plan, pc: "reading", live: count, waves: s.waves + 1, issued: s.issued + count }
    },
  }
  // handler/pro.rs:60-72,116-159; handler.rs:287-293. Each direct row closes
  // thought at token two. sched/append.rs:89-101,120-150 lifts that hold or
  // transfers the session to the follow-up job and cancels the opener.
  action openRows(direct: int): bool = all {
    s.pc == "reading", sampling(s.phase),
    {
      val appended = s.live - direct
      s' = { ...s, pc: "derive", appended: appended, lifted: direct,
             issued: s.issued + appended, closed: s.closed + appended }
    },
  }
  // handler/pro.rs:20-25,73-85,412-428,460-485; handler/choices.rs:32-46.
  // A continuation adds a job, not a slot. Count each cancel flag only once.
  val drained = { ...s, live: 0, appended: 0, lifted: 0, closed: s.closed + s.live }
  // active_requests.rs:156-171; handler.rs:176-218,621-625,821-848.
  action abortWave(cancel: bool): bool = all {
    s.live > 0,
    {
      val failed = { ...drained, cause: if (cancel) "cancel" else "error" }
      s' = fallback(failed, false, if (cancel) 499 else 503, 0)
    },
  }

  // pro/mod.rs:41-45; pro/synthesize.rs:75-104. Fixed answer classes:
  // A,A,A,B with scores 4,6,5,10 at the boundary; split has A,A,B,B.
  // partial caps the third A. A capped or blank sample contributes no vote.
  pure def complete(k: str): bool = k != "blank" and k != "cut" and k != "over"
  pure def scouts(k: str): Group = {
    val partial = k == "partial"
    val split = k == "split"
    val a = if (split or partial) 2 else 3
    val b = if (split) 2 else 1
    val firstWeight = if (a == 2) 10 else if (k == "two") 13 else 15
    val otherWeight = if (split) 15 else if (k == "two") 2 else if (k == "missing") 0 else if (k == "heavy") 11 else 10
    val preferB = b > a or (b == a and otherWeight > firstWeight)
    if (not(complete(k))) empty
    else { best: if (preferB) 4 else 2, support: if (preferB) b else a, complete: a + b }
  }
  // pro/escalate.rs:47-55. Use 5*weight >= 3*total for these integer scores.
  // The fourth row and a capped third row still enter total.
  pure def agreed(k: str, g: Group): bool = {
    val third = if (k == "two") 3 else 5
    val minority = if (k == "two") 2 else if (k == "missing") 0 else if (k == "heavy") 11 else 10
    val votes = if (g.support == 3 and third >= HIGH) 3 else smaller(2, g.support)
    val weight = if (g.best == 4) third + minority else if (g.support == 3) 10 + third else 10
    minority > 0 and votes >= 3 and 5 * weight >= 3 * (10 + third + minority)
  }
  // pro/escalate.rs:58-98. The deep rows share a fresh answer, so any complete
  // deep group beats the scouts on support. Seed 5 is the first tied maximum.
  pure def advance(x: Search, k: str, n: int): Search = {
    val g = if (x.phase == "Scout") scouts(k)
      else if (x.phase == "Deep" and complete(k)) { best: 5, support: n, complete: n + x.group.complete }
      else x.group
    val y = { ...x, group: g, last: k }
    if (x.phase == "Synthesis") fallback(y, not(complete(k)), 200, 18)
    else if (x.phase == "Probe") { ...y, pc: "plan", phase: "Synthesis", critique: k == "case" }
    else if (x.phase == "Scout" and agreed(k, g)) finish(y, 200, g.best)
    else if (x.phase == "Scout" and x.width > SCOUTS) { ...y, pc: "plan", phase: "Deep" }
    else if (x.code and g.best != 0) { ...y, pc: "plan", phase: "Probe" }
    else { ...y, pc: "plan", phase: "Synthesis" }
  }
  // handler/pro.rs:64-96,258-272,332-375; pro/transport.rs:18-45,139-148.
  // sched/batch/events.rs:163-175,490-503: include the stop ID except on
  // length finishes (pool limit or direct cap). partial cuts only the third A.
  // directIds counts reads on the first direct row, even an extra read that
  // service.rs:275-281 rejects before it can enter the output or usage.
  action collect(k: str): bool = all {
    s.pc == "derive" or (s.pc == "reading" and not(sampling(s.phase))),
    {
      val answer = if (k == "blank") 0 else 1
      val suffixIds = answer + (if (k == "over" or k == "cut") 0 else 1)
      val direct = if (k == "over") smaller(s.reserve, s.budget) else OPENING + suffixIds
      val bill = if (sampling(s.phase)) (s.live - s.appended) * direct + s.appended * (3 + suffixIds)
        - (if (k == "partial") 1 else 0) else 1 + suffixIds
      val ids = if (sampling(s.phase) and s.live > s.appended) direct else 0
      val joined = { ...drained, directIds: ids }
      s' = if (ids > s.budget) finish(joined, 500, 0)
           else advance({ ...joined, billed: s.billed + bill }, k, s.live)
    },
  }

  // pro/recycle.rs:34-64. Slots 1 and 2 may donate. Slot 1 has higher
  // confidence, with peak entropy at 512 and a later observation at 1024.
  action planner = all {
    s.pc == "new", s' = { ...s, pc: "observe" }, p' = { ...p, live: SLOTS },
  }
  action observe(ready: bool): bool = all {
    s.pc == "observe", s' = { ...s, pc: "prune" },
    p' = { ...p, donor: if (ready) 1 else 0, checkpoint: if (ready) STRIDE else 0 },
  }
  // pro/recycle.rs:67-94. Only a confirmed prune of slot 0 permits a replacement.
  action prune = all {
    s.pc == "prune", s' = { ...s, pc: "late" },
    p' = if (p.donor == 0) { ...p, live: p.live.exclude(Set(0)) }
      else { ...p, generation: p.generation + 1, valid: true },
  }
  // pro/recycle.rs:44-57,68-80. Try old-generation observe, finish and prune.
  action stale = all {
    s.pc == "late", s' = { ...s, pc: if (p.valid) "fork" else "release" },
    p' = { ...p, late: p.live.contains(0) and p.generation == 0 },
  }
  // pro/recycle.rs:55-74,96-102. Consume by progress, lose the donor,
  // or return the failed fork's lease. All three invalidate the plan.
  action resolveFork(event: str): bool = all {
    s.pc == "fork", s' = { ...s, pc: "release", last: event },
    p' = { ...p, valid: false, live: if (event == "consume") p.live
           else p.live.exclude(Set(if (event == "failed") 0 else p.donor)) },
  }
  // pro/recycle.rs:67-74. The caller returns every remaining generation.
  action release = all {
    s.pc == "release", s' = { ...s, pc: "done" }, p' = { ...p, live: Set() },
  }

  // pro/escalate.rs:58-105; pro/adversarial.rs:61-90. Concrete input classes.
  val outcomes =
    if (s.phase == "Scout") Set("agree", "two", "heavy", "missing", "partial", "split", "blank", "cut")
      .union(if (s.appended == 0 and s.budget == 64) Set("over") else Set())
    else if (s.phase == "Deep") Set("deep", "blank", "cut")
    else if (s.phase == "Probe") Set("case", "unknown", "cut")
    else Set("final", "blank", "cut")
  // handler/pro.rs:328-346,386-428. Bias the simulator toward full walks;
  // the fault-enabled choice keeps all error edges in TLC's transition graph.
  action progress(fault: bool): bool = any {
    all { p' = p, any {
      nondet w = WIDTHS.oneOf()
      nondet maxTokens = LIMITS.oneOf()
      nondet isCode = Bool.oneOf()
      begin(w, maxTokens, isCode),
      nondet space = (if (not(fault)) Set(FULL) else if (s.phase == "Scout") Set(FULL, BUSY)
        else Set(FULL, BUSY, 63, 64)).oneOf()
      submit(space),
      nondet direct = Set(0, 1, s.live).oneOf()
      openRows(direct),
      nondet k = outcomes.oneOf()
      collect(k),
      nondet cancel = Bool.oneOf()
      all { fault, abortWave(cancel) },
    } },
    all { fault, planner },
    nondet ready = Bool.oneOf()
    observe(ready),
    prune, stale,
    nondet event = Set("consume", "failed", "donor").oneOf()
    resolveFork(event),
    release,
  }
  // handler.rs:341-353; pro/recycle.rs:67-74. No more work after return.
  action idle = all { s.pc == "done", s' = s, p' = p }
  action step = {
    nondet draw = 0.to(3).oneOf()
    any { progress(draw == 0), idle }
  }

  val waveBound = and {
    s.waves <= 4, s.issued <= 34, s.billed <= 4 * 8192 + 12 * 16384 + 1024 + 2048,
    s.live > 0 implies s.live == (if (s.phase == "Scout") 4
      else if (s.phase == "Deep") (if (s.width == 16) 12 else s.width) else 1),
    s.phase == "Deep" implies (s.width > 4 and s.waves <= 2),
  }
  val fits = s.live == 0 or and {
    64 <= s.budget, s.budget <= s.limit, s.budget <= s.room,
    s.reserve == s.budget + (if (sampling(s.phase)) EXTRA else 0),
    s.cap > OPENING, s.cap < s.budget,
    s.phase == "Scout" implies s.budget <= 8192,
    s.phase == "Probe" implies s.budget <= 1024,
    s.phase == "Synthesis" implies (s.budget <= 2048 and s.cap <= 1024),
  }
  val directBound = s.directIds <= s.limit and s.directIds <= s.budget
  val noLeak = and {
    s.issued - s.closed == s.live, s.appended <= s.live, s.live <= s.width,
    Set("plan", "done").contains(s.pc) implies s.live == 0,
    s.pc == "done" implies p.live == Set(),
  }
  val holdsReleased = (s.pc == "derive") implies s.lifted + s.appended == s.live
  val failClosed = and {
    s.cause == "cancel" implies s.status == 499,
    Set("busy", "error").contains(s.cause) implies s.status == 503,
    s.cause != "" implies (s.winner == 0 and s.pc == "done"),
  }
  val certified = and {
    (s.last == "agree") == (s.status == 200 and s.waves == 1 and s.phase == "Scout"),
    s.last == "agree" implies s.winner == 2,
  }
  val evidence = and {
    Set("blank", "cut", "over").contains(s.last) and s.waves == 1 implies s.group == empty,
    s.last == "partial" implies (s.group.complete == 3 and s.group.support == 2),
    s.last == "split" implies s.group.best == 4,
    s.last == "deep" implies s.group.best == 5,
  }
  val probeGate = and {
    s.phase == "Probe" implies (s.code and s.group.best != 0),
    s.phase == "Synthesis" and s.code and s.group.best != 0 and s.pc == "plan"
      implies Set("case", "unknown", "cut").contains(s.last),
    s.phase == "Synthesis" and s.pc == "plan" implies
      s.waves == 1 + (if (s.width > 4) 1 else 0) + (if (s.code and s.group.best != 0) 1 else 0),
    s.last == "case" implies s.critique,
    s.pc == "plan" and s.critique implies s.last == "case",
  }
  val selected = and {
    (s.status == 200) == (s.winner != 0),
    s.status == 200 implies (s.winner == s.group.best or s.winner == 18),
    s.last == "final" implies s.winner == 18,
    s.phase == "Synthesis" and s.status == 200 and s.last != "final" and s.group.best != 0
      implies s.winner == s.group.best,
    s.pc == "done" and s.room == 63 and s.group.best != 0 implies s.winner == s.group.best,
  }
  val leaseIdentity = and {
    not(p.late), p.generation <= 1,
    s.pc == "fork" implies p.valid,
    p.valid implies (p.live == SLOTS and p.generation == 1 and p.donor == 1 and p.checkpoint == STRIDE),
    s.pc == "release" implies not(p.valid),
  }
  // Assume the backend returns or fails each pending read. This graph has no
  // nonterminal cycle. Weak fairness excludes an infinite wait at a live gate.
  action work = progress(true)
  temporal returns = weakFair(work, (s, p)) implies eventually(s.pc == "done")
  // End-state witnesses also let the threaded replay join every handler.
  val done = s.pc == "done"
  val witnessAgree = not(done and s.last == "agree")
  val witnessHeavy = not(done and s.last == "heavy" and s.room == 63)
  val witnessMissing = not(done and s.last == "missing" and s.room == 63)
  val witnessTwo = not(done and s.last == "two" and s.room == 63)
  val witnessSplit = not(done and s.last == "split" and s.room == 63)
  val witnessPartial = not(done and s.last == "partial" and s.room == 63)
  val witnessMin = not(done and s.limit == 63 and s.status == 400)
  val witnessNoGroup = not(done and s.room == 63 and s.status == 400)
  val witnessDeep = not(done and s.last == "deep" and s.room == 63)
  val witnessRefit = not(done and s.room == 64 and s.limit > 64 and s.winner == 18)
  val witnessFull = not(done and s.waves == 4 and s.last == "final" and s.critique and s.limit == 16384)
  val witnessCapped = not(done and s.last == "cut" and s.phase == "Synthesis" and s.winner == 5)
  val witnessEmpty = not(done and s.last == "blank" and s.phase == "Synthesis" and s.winner == 2)
  val witnessDirect = not(done and s.billed >= 256 and s.limit == 64 and s.winner == 18)
  val witnessBlank = not(done and s.winner == 18 and s.last == "blank")
  val witnessNoFallback = not(done and s.winner == 18 and s.last == "cut")
  val witnessBusy = not(done and s.cause == "busy" and s.waves > 0)
  val witnessCancel = not(done and s.status == 499 and s.phase == "Scout" and s.issued > 4)
  val witnessFailure = not(done and s.cause == "error" and s.phase == "Deep")
  val witnessProbeError = not(done and s.cause == "error" and s.phase == "Probe")
  val witnessFinalCancel = not(done and s.status == 499 and s.phase == "Synthesis")
  val witnessConsume = not(done and s.last == "consume")
  val witnessFailed = not(done and s.last == "failed")
  val witnessDonor = not(done and s.last == "donor")
  val witnessNoDonor = not(done and s.width == 0 and p.generation == 0)
}
