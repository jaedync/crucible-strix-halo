// One execution lane, greedy one-token passes, and prompt + replay in one chunk.
// Open and close always succeed. No holds, client stalls or engine pressure pauses.
module pagedRotation {
  pure val QUANTUM = 8
  pure val LIMIT = 40
  pure val JOBS = Set(0, 1, 2)
  pure val MAX_WAIT = 16 // two peers can run one turn each
  type State = {
    line: List[int], sent: int -> int, waited: int -> int, lane: int, used: int,
    nextJob: int, cancelled: int, last: int, total: int
  }
  var s: State

  // sched/fork.rs:60-74. Orders 0 and 1 arrive together. Job 2 can arrive in any pass.
  action init = s' = {line: [0, 1], sent: JOBS.mapBy(_ => 0), waited: JOBS.mapBy(_ => 0),
                      lane: -1, used: 0, nextJob: 2, cancelled: -1, last: -1, total: 0}

  // sched/batch.rs:906-945, batch/admit.rs:228-285. A new arrival follows all older tickets.
  // Cancel one front request before the worker opens the next lease or steps an active one.
  action pass(arrive: bool, dropHead: bool): bool = all {
    not(arrive) or s.nextJob == 2,
    s.line.length() > 0,
    not(dropHead) or (s.cancelled == -1 and s.line.length() > 1),
    val waiting = if (arrive) s.line.append(2) else s.line
    val live = if (dropHead) waiting.tail() else waiting
    val j = live[0]
    val used = if (s.lane == j) s.used + 1 else 1
    // batch/events.rs:504-570 and batch/rotation.rs. Finish, rotate, or keep this lease.
    val sent = s.sent.set(j, s.sent.get(j) + 1)
    val finished = sent.get(j) == LIMIT
    val rotate = used >= QUANTUM and live.length() > 1
    val release = finished or rotate
    val line = if (finished) live.tail() else if (rotate) live.tail().append(j) else live
    val waited = JOBS.mapBy(i => if (live.indices().exists(k => live[k] == i) and i != j) s.waited.get(i) + 1 else 0)
    s' = {line: line, sent: sent, waited: waited, lane: if (release) -1 else j,
          used: if (release) 0 else used, nextJob: if (arrive) 3 else s.nextJob,
          cancelled: if (dropHead) waiting[0] else s.cancelled, last: j, total: s.total + 1}
  }
  action step = any {
    nondet arrive = Set(false, true).oneOf()
    nondet dropHead = Set(false, true).oneOf()
    pass(arrive, dropHead),
    all { s.line.length() == 0, s' = s },
  }
  val boundedWait = JOBS.forall(i => s.waited.get(i) <= MAX_WAIT)
  val tokensConserved = s.total == JOBS.fold(0, (sum, i) => sum + s.sent.get(i))
  val oneOwner = (s.lane == -1 or (s.line.length() > 0 and s.line[0] == s.lane)) and
    JOBS.forall(i => s.line.indices().filter(k => s.line[k] == i).size() ==
      (if (i < s.nextJob and s.sent.get(i) < LIMIT and i != s.cancelled) 1 else 0))
}
