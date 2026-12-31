// Who writes an HTTP reply, and what each exit gives back. Paths: rust/crucible-server/src unless a prefix names another folder.
module httpReplyOwnership {
  pure val REQS = Set(1, 2) // Two requests of one client address. Request 2 is a plain whole reply.
  pure val N = 1 // The choices of request 1. 2 in the choices checks, with REQS = Set(1).
  pure val TOKENS = Map(1 -> 2, 2 -> 1) // The most token events of a job of each request.
  pure val STRESSED = Set(1) // The requests that a cancel, a client that leaves, a timeout, a refusal, a fault or a panic can hit.
  pure val SLOTS = 1 // --streams
  pure val WAITING = 2 // handler/choices.rs:16-17. The code has 64.
  pure val GATE = "rows" // "rows": the code, after the engine opened a job. "event": the code before issue 694. "accepted": the design of issue 379.
  pure val PANICS = true // listener.rs:277-278. A handler thread can unwind.
  pure val HEAD_FAILS = false // true: the connection can break between the status line and the end of the headers.
  pure val PLACE_GUARD = true // true: Tracked::drop cancels jobs and releases ClientPermit on unwind.
  pure val EARLY_RELEASE = true // true: Tracked::settle releases ClientPermit before final reply bytes.
  pure val GUARD_RESPONSE_STARTED = true // true: end_cancelled and send_api_error skip JSON when response_started is true.

  // st: none, queued, compiling (refused open, waits), leased (holds a slot), over (the scheduler forgot it).
  type Job = { st: str, grammar: bool, joined: bool, cancelled: bool, accepted: bool, sent: int, events: List[str] }
  // pc: the segment of the handler thread. reg: the place in GET /v1/requests. head: CompletionResponse::headers_sent.
  // heads, status, body, ends: what the connection got. The status is the first one. Ghosts: loose, late, full, unfair, crashed.
  type Req = {
    pc: str, stream: bool, grammar: str, valid: bool, err: str, reg: str, sweep: bool, told: bool, place: bool, here: bool,
    head: bool, heads: int, status: int, body: bool, ends: int, loose: bool, late: bool, full: bool, unfair: bool, crashed: bool,
    jobs: int -> Job, threads: int -> str, frames: List[str], left: int, gone: bool
  }
  var q: int -> Req
  // calm: a scenario switch for the traces. 0: a disturbance can come at any time. 1: only after the first token.
  // 2: none. Level 0 has each behavior of the other two, so the switch removes nothing.
  var sys: { down: bool, places: int, calm: int }

  pure val CHOICES = 0.to(N - 1)
  pure val NOJOB: Job = { st: "none", grammar: false, joined: false, cancelled: false, accepted: false, sent: 0, events: [] }
  pure val FRESH: Req = {
    pc: "new", stream: false, grammar: "none", valid: true, err: "", reg: "none", sweep: false, told: false, place: false, here: true,
    head: false, heads: 0, status: 0, body: false, ends: 0, loose: false, late: false, full: false, unfair: false, crashed: false,
    jobs: CHOICES.mapBy(_ => NOJOB), threads: CHOICES.mapBy(_ => "none"), frames: [], left: N, gone: false
  }

  // handler.rs:812-822 starts each request with no job, no output and no place. sys.places: --max-requests-per-client.
  action init = {
    nondet places = Set(1, 2).oneOf()
    nondet calm = Set(0, 1, 2).oneOf()
    all { q' = REQS.mapBy(_ => FRESH), sys' = { down: false, places: places, calm: calm } }
  }
  action become(r: int, x: Req): bool = all { q' = q.set(r, x), sys' = sys }

  // wire.rs:27-33: a status line. A client reads the first one only.
  pure def status(x: Req, code: int): Req = { ...x, heads: x.heads + 1, status: if (x.heads == 0) code else x.status }
  // wire.rs:46-48,93-97: body bytes.
  pure def say(x: Req): Req = { ...x, body: true, loose: x.loose or x.heads == 0, late: x.late or x.ends > 0 }
  // The end of a reply: [DONE], or a whole JSON body (wire.rs:51-64). Tracked::settle returns the place first (handler/requests.rs:147-148).
  pure def finishReply(x: Req): Req = { ...say(x), ends: x.ends + 1, place: x.place and not(EARLY_RELEASE) }
  // response.rs:421-439: the 200 of a stream, one time.
  pure def startStream(x: Req): Req =
    if (x.stream and not(x.head)) { ...status(x, 200), head: true } else x
  // response.rs:448-458: start() sends the head and the role chunk. A whole reply sends nothing.
  pure def show(x: Req): Req = if (x.stream) say(startStream(x)) else x
  pure def fails(x: Req, err: str): Req = { ...x, pc: "fail", err: err }
  // handler/requests.rs:130-135: Tracked::check.
  pure def seen(x: Req): bool = x.reg == "cancelled"
  pure def live(j: Job): bool = Set("queued", "compiling", "leased").contains(j.st)
  pure def setJob(x: Req, i: int, j: Job): Req = { ...x, jobs: x.jobs.set(i, j) }
  def hit(r: int): bool = STRESSED.contains(r) and (sys.calm == 0 or (sys.calm == 1 and q.get(r).jobs.get(0).sent > 0))
  pure def stopJobs(x: Req): Req = { ...x, jobs: CHOICES.mapBy(i => { ...x.jobs.get(i), cancelled: true }) }

  // service.rs:454-469; handler.rs:902-903,949; handler/requests.rs:158-178. 429, or a place and an entry in the list.
  action admit(r: int, stream: bool, grammar: str, valid: bool): bool = {
    val held = REQS.filter(o => q.get(o).place)
    val x = { ...q.get(r), stream: stream, grammar: grammar, valid: valid }
    all {
      q.get(r).pc == "new",
      valid or grammar != "none",
      r == 1 or (not(stream) and grammar == "none"),
      become(r, if (held.size() >= sys.places)
          { ...fails(x, "e429"), unfair: not(held.exists(o => q.get(o).ends == 0 and q.get(o).pc != "closed")) }
        else { ...x, pc: "track", place: true, reg: "listed" }),
    }
  }

  // handler.rs:1000-1011; handler/requests.rs:138-144; sched/backend/shared.rs:369-393. A cancel, a closed engine or a full queue refuses.
  action submit(r: int, full: bool): bool = {
    val x = q.get(r)
    all {
      x.pc == "track", not(full) or hit(r),
      become(r, if (seen(x)) fails(x, "gone") else if (sys.down or full) fails(x, "e503")
        else { ...x, pc: "submitted", jobs: CHOICES.mapBy(i => { ...NOJOB, st: "queued", grammar: x.grammar != "none" }) }),
    }
  }

  // handler.rs:287-293,1012; active_requests.rs:49-56. A cancel that came first stops the job here.
  action join(r: int): bool = {
    val x = q.get(r)
    all {
      x.pc == "submitted",
      become(r, { ...x, pc: "joined", jobs: CHOICES.mapBy(i =>
        { ...x.jobs.get(i), joined: true, cancelled: x.jobs.get(i).cancelled or seen(x) }) }),
    }
  }

  // handler.rs:1015-1025; handler/choices.rs:167-198; structured/implicit.rs:15-17. Only a grammar of the client holds the head back.
  action openHead(r: int): bool = {
    val x = q.get(r)
    val early = x.grammar != "explicit"
    val y = if (early) startStream(x) else x
    all {
      x.pc == "joined",
      become(r, { ...y, pc: if (N == 1) "wait" else "relay", threads: CHOICES.mapBy(_ => "run") }),
    }
  }

  // handler.rs:1030 and handler/choices.rs:171. A cancellation observed at check() wins
  // before the first write. openHead also covers cancellation after that check, during send.
  action cancelBeforeHead(r: int): bool = {
    val x = q.get(r)
    all { x.pc == "joined", seen(x), become(r, fails(x, "gone")) }
  }

  // handler/choices.rs:202,229. Stop before starting another thread or writing the next frame.
  // The group joins started threads. A thread that never started has no output to drain.
  action cancelBeforeChoiceWrite(r: int): bool = {
    val x = q.get(r)
    all {
      x.pc == "relay", seen(x),
      become(r, { ...stopJobs(x), pc: "fanin", err: "gone", gone: true, frames: [] }),
    }
  }

  // handler/waiting.rs, opened. The scheduler shows an admitted job before the engine answers the open, so only prompt rows
  // or a token count. The model sets the mark with the open. The code sees it at the first rows, which come later.
  def opened(x: Req): bool = GATE != "event" and CHOICES.exists(i => x.jobs.get(i).accepted)

  // response.rs:429-436. The status line went out, and the next write fails. headers_sent stays false.
  action brokenHead(r: int): bool = {
    val x = q.get(r)
    all {
      HEAD_FAILS, x.stream, not(x.head), not(x.here),
      (x.pc == "joined" and x.grammar != "explicit") or (x.pc == "wait" and opened(x) and not(seen(x))),
      become(r, fails(status(x, 200), "gone")),
    }
  }

  // handler/waiting.rs, idle and keepalive. The wire is silent for a time, so the owner writes a comment. A cancel ends the poll before that.
  action keepalive(r: int): bool = {
    val x = q.get(r)
    val allowed = x.head
    all { Set("wait", "relay").contains(x.pc), not(seen(x)), allowed, not(x.body), become(r, say(x)) }
  }

  // handler/waiting.rs, keepalive. The idle poll opens the stream with a comment when the engine took the grammar.
  action openAccepted(r: int): bool = {
    val x = q.get(r)
    all {
      Set("wait", "relay").contains(x.pc), not(seen(x)), x.stream, not(x.head), opened(x),
      become(r, say(startStream(x))),
    }
  }

  // handler/waiting.rs, idle, between two events: an API cancel, or a client that left. After relay() the receiver is closed.
  action poll(r: int): bool = {
    val x = q.get(r)
    all {
      (x.pc == "wait" and x.jobs.get(0).events == []) or (x.pc == "relay" and x.frames == []),
      seen(x) or not(x.here),
      become(r, if (x.pc == "wait") fails(x, "gone") else { ...stopJobs(x), pc: "fanin", err: "gone", gone: true }),
    }
  }

  // handler.rs:185-200. No event before the deadline.
  action timeout(r: int): bool = {
    val x = q.get(r)
    all { hit(r), x.pc == "wait", x.jobs.get(0).events == [], become(r, fails(x, "e503")) }
  }

  // handler.rs:204-219,654-666,1027-1175. An error event ends the wait before the client check. noticed: the write or the
  // rate-limited check (handler.rs:630-641) finds that the client left. stop: a stop string ends the reply first (handler.rs:1118-1120).
  action take(r: int, stop: bool, noticed: bool): bool = {
    val x = q.get(r)
    val j = x.jobs.get(0)
    all {
      x.pc == "wait", j.events != [],
      val event = j.events[0]
      val y = setJob(x, 0, { ...j, events: j.events.tail() })
      all {
        not(stop) or (event == "token" and x.grammar == "none"),
        not(noticed) or not(x.here),
        become(r, if (not(Set("token", "done").contains(event))) fails(y, event)
          else if (seen(x) or noticed) fails(y, "gone")
          else { ...show(y), pc: if (stop or event == "done") "concluded" else "wait" }),
      }
    }
  }

  // handler/choices.rs:141-150; handler.rs:1027-1190. One choice thread reads its own job. Its frames go into the channel
  // (handler/choices.rs:54-68), and its last chunk travels with its end. A closed channel or group ends it.
  action choose(r: int, i: int): bool = {
    val x = q.get(r)
    val j = x.jobs.get(i)
    all {
      N > 1, x.threads.get(i) == "run", x.gone or seen(x) or j.events != [], x.gone or x.frames.length() < WAITING,
      val event = if (j.events == []) "" else j.events[0]
      val stopped = x.gone or (seen(x) and Set("", "token", "done").contains(event))
      val y = if (stopped) x else setJob(x, i, { ...j, events: j.events.tail() })
      val sends = if (x.gone) [] else if (stopped) ["gone"] else if (event == "token") (if (x.stream) ["frame"] else [])
        else if (event == "done") ["end"] else [event]
      become(r, { ...y, frames: y.frames.concat(sends),
        threads: y.threads.set(i, if (event == "token" and not(stopped)) "run" else "over") }),
    }
  }

  // handler/choices.rs:223-241. The request thread is the only writer. The first error ends the relay and stops all jobs.
  action relay(r: int, noticed: bool): bool = {
    val x = q.get(r)
    all {
      x.pc == "relay", x.frames != [], not(noticed) or not(x.here),
      val m = x.frames[0]
      val y = { ...x, frames: x.frames.tail() }
      val z = if (m == "frame" or m == "end") show(y) else y
      val w = if (m == "end") { ...z, left: z.left - 1 } else z
      val err = if (m != "frame" and m != "end") m else if (seen(x) or noticed) "gone" else ""
      become(r, if (err != "") { ...stopJobs(w), pc: "fanin", err: err, gone: true, frames: [] }
        else { ...w, pc: if (w.left == 0) "concluded" else "relay" }),
    }
  }

  // handler/choices.rs:199-219. The scope waits for each thread.
  action fanJoin(r: int): bool = {
    val x = q.get(r)
    all { x.pc == "fanin", CHOICES.forall(i => x.threads.get(i) == "over"), become(r, { ...x, pc: "fail" }) }
  }

  // handler.rs:1183,1230; handler/choices.rs:242; handler/requests.rs; active_requests.rs:185-188.
  // The entry and the client permit leave before the end of the reply.
  action settle(r: int): bool = {
    val x = q.get(r)
    val released = { ...x, place: x.place and not(EARLY_RELEASE) }
    all {
      x.pc == "concluded",
      become(r, if (seen(x)) fails(released, "gone") else { ...released, pc: "deliver", reg: "settled" }),
    }
  }

  // handler.rs:1189,1233; response.rs:955-1093,1112-1148; response/choices.rs:53-79. broken: the write fails.
  // bad: the reply cannot be made (response.rs:960-1006), a 500 after the entry has gone.
  action deliver(r: int, how: str): bool = {
    val x = q.get(r)
    all {
      x.pc == "deliver", how != "broken" or not(x.here), how != "bad" or (N == 1 and STRESSED.contains(r)),
      become(r, if (how == "bad") fails(x, "e500")
        else if (how == "broken") fails(if (x.stream) x else status(x, 200), "gone")
        else { ...finishReply(if (x.stream) x else status(x, 200)), pc: "closing", full: true }),
    }
  }

  // handler.rs:824-844; handler/requests.rs. The error is in hand. A cancel that came first decides the reply.
  action failSettle(r: int): bool = {
    val x = q.get(r)
    val fault = x.err == "fault"
    all {
      x.pc == "fail",
      become(r, { ...x, reg: if (x.reg == "listed") "settled" else x.reg,
        place: x.place and not(EARLY_RELEASE),
        err: if (seen(x) and not(fault)) "e499" else x.err, pc: if (fault and not(seen(x))) "closing" else "reply" }),
    }
  }

  pure val CODES = Map("e400" -> 400, "e429" -> 429, "e499" -> 499, "e500" -> 500, "e503" -> 503)
  // handler.rs:424-457,824; handler/requests.rs. JSON with a status, or an error in the open stream.
  action reply(r: int): bool = {
    val x = q.get(r)
    val started = x.head
    val replyFresh = x.heads == 0 or not(GUARD_RESPONSE_STARTED)
    all {
      x.pc == "reply",
      become(r, { ...(if (not(CODES.keys().contains(x.err))) x else if (started) finishReply(x)
        else if (replyFresh) finishReply(status(x, CODES.get(x.err))) else x), pc: "closing" }),
    }
  }

  // handler.rs:845-847. Nobody reads the events of the jobs any more, so the model drops them.
  action cancelJobs(r: int): bool = {
    val x = q.get(r)
    all { x.pc == "closing", become(r, { ...x, pc: "untrack", frames: [],
      jobs: CHOICES.mapBy(i => { ...x.jobs.get(i), cancelled: true, events: [] }) }) }
  }

  // handler.rs:848-853; service.rs:471-479.
  action release(r: int): bool = {
    val x = q.get(r)
    all { x.pc == "untrack", become(r, { ...x, place: false, pc: if (x.err == "fault") "last" else "closed" }) }
  }

  // handler.rs:333-335,355-379. An unexpected failure: 500, or an error in the open stream.
  action lastResort(r: int): bool = {
    val x = q.get(r)
    val fresh = x.heads == 0
    all {
      x.pc == "last",
      become(r, { ...(if (fresh) finishReply(status(x, 500)) else if (x.head) finishReply(x) else x), pc: "closed" }),
    }
  }

  // listener.rs:277-304; active_requests.rs:191-196. The thread unwinds. Drop returns the connection slot and the entry,
  // and Tracked::drop releases ClientPermit and cancels unstopped jobs when PLACE_GUARD is true (handler/requests.rs:60-71; handler.rs:225-227).
  action panic(r: int): bool = {
    val x = q.get(r)
    all {
      PANICS, N == 1, hit(r), Set("track", "joined", "wait", "concluded", "deliver").contains(x.pc),
      become(r, { ...(if (x.reg == "listed" or PLACE_GUARD) stopJobs(x) else x), pc: "closed", crashed: true,
        reg: if (x.reg == "listed") "settled" else x.reg, place: x.place and not(PLACE_GUARD) }),
    }
  }

  // active_requests.rs:158-167; handler/requests.rs:254-262. The flag is set under the lock of the list. The API answers 200.
  action apiCancel(r: int): bool = {
    val x = q.get(r)
    all { hit(r), x.reg == "listed", become(r, { ...x, reg: "cancelled", told: true, sweep: true }) }
  }

  // active_requests.rs:79-81,168-169. After the lock: stop the jobs that the entry has.
  action sweep(r: int): bool = {
    val x = q.get(r)
    all {
      x.sweep,
      become(r, { ...x, sweep: false, jobs: CHOICES.mapBy(i => { ...x.jobs.get(i), cancelled: x.jobs.get(i).cancelled or x.jobs.get(i).joined }) }),
    }
  }

  // conn.rs client_gone. The client closes its side at any time.
  action leave(r: int): bool = {
    val x = q.get(r)
    all { hit(r), x.here, not(Set("new", "closed").contains(x.pc)), become(r, { ...x, here: false }) }
  }

  // sched/batch/admit.rs:219-267,485-519; sched/batch/command.rs:375-445; sched/job.rs:199-206. An open needs a free slot.
  // pending: the grammar compiles. busy: the compile queue is full. pool: the KV pool is full, which the engine finds after the grammar check.
  action openJob(r: int, i: int, answer: str): bool = {
    val x = q.get(r)
    val j = x.jobs.get(i)
    val hard = x.grammar == "explicit"
    val bare = { ...j, st: "queued", grammar: false }
    all {
      Set("queued", "compiling").contains(j.st), not(j.cancelled),
      REQS.map(o => CHOICES.filter(k => q.get(o).jobs.get(k).st == "leased").size()).forall(n => n < SLOTS) or N > 1,
      answer == "open" or (j.grammar and (answer != "pending" or j.st == "queued")) or (answer == "pool" and GATE == "accepted" and not(j.accepted)),
      answer != "pool" or (GATE == "accepted" and not(j.accepted)),
      become(r, setJob(x, i,
        if (answer == "pending") { ...j, st: "compiling" }
        else if (answer == "busy" and j.accepted) { ...j, st: "compiling" }
        else if (answer == "busy") (if (hard) { ...j, st: "over", events: j.events.append("e503") } else bare)
        else if (j.grammar and not(x.valid)) (if (hard) { ...j, st: "over", events: j.events.append("e400") } else bare)
        else if (answer == "pool") { ...j, st: "queued", accepted: true }
        else { ...j, st: "leased", accepted: GATE != "event" })),
    }
  }

  // sched/batch/events.rs; sched/backend/shared.rs:417-427. A cancelled job gets no event.
  action emitToken(r: int, i: int): bool = {
    val x = q.get(r)
    val j = x.jobs.get(i)
    all {
      j.st == "leased", not(j.cancelled), j.sent < TOKENS.get(r),
      become(r, setJob(x, i, { ...j, sent: j.sent + 1, events: j.events.append("token") })),
    }
  }

  // sched/batch/events.rs:548-572. done, e503 (a grammar dead end, or a full KV pool in the decode), or fault: an event that is no object (handler.rs:201-203).
  action endJob(r: int, i: int, event: str): bool = {
    val x = q.get(r)
    val j = x.jobs.get(i)
    all {
      j.st == "leased", not(j.cancelled), event != "done" or j.sent > 0, event != "e503" or x.grammar == "explicit" or j.sent > 0,
      event != "fault" or (hit(r) and N == 1),
      become(r, setJob(x, i, { ...j, st: "over", events: j.events.append(event) })),
    }
  }

  // sched/batch/admit.rs:274-299,680-723. The worker drops a cancelled job, or closes its lease.
  action reap(r: int, i: int): bool = {
    val x = q.get(r)
    val j = x.jobs.get(i)
    all { live(j), j.cancelled, become(r, setJob(x, i, { ...j, st: "over" })) }
  }

  // sched/backend/shared.rs:452-471. Each job that the scheduler owns gets a last error.
  action shutdown = all {
    not(sys.down), hit(1),
    sys' = { ...sys, down: true },
    q' = REQS.mapBy(r => { ...q.get(r), jobs: CHOICES.mapBy(i => {
      val j = q.get(r).jobs.get(i)
      if (live(j)) { ...j, st: "over", cancelled: true, events: j.events.append("e503") } else j
    }) }),
  }

  // Each thread owns one action at a time. The worker and the API act between any two of them.
  action step = {
    nondet r = REQS.oneOf()
    nondet i = CHOICES.oneOf()
    any {
      nondet stream = Set(false, true).oneOf()
      nondet grammar = Set("none", "implicit", "explicit").oneOf()
      nondet valid = Set(false, true).oneOf()
      admit(r, stream, grammar, valid),
      nondet full = Set(false, true).oneOf()
      submit(r, full),
      join(r), openHead(r), cancelBeforeHead(r), brokenHead(r), keepalive(r), openAccepted(r), poll(r), timeout(r),
      cancelBeforeChoiceWrite(r),
      nondet stop = Set(false, true).oneOf()
      nondet noticed = Set(false, true).oneOf()
      take(r, stop, noticed),
      choose(r, i),
      nondet saw = Set(false, true).oneOf()
      relay(r, saw),
      fanJoin(r), settle(r),
      nondet how = Set("ok", "broken", "bad").oneOf()
      deliver(r, how),
      failSettle(r), reply(r), cancelJobs(r), release(r), lastResort(r), panic(r), apiCancel(r), sweep(r), leave(r),
      nondet answer = Set("open", "pending", "busy", "pool").oneOf()
      openJob(r, i, answer),
      emitToken(r, i),
      nondet event = Set("done", "e503", "fault").oneOf()
      endJob(r, i, event),
      reap(r, i), shutdown,
      all { q' = q, sys' = sys }, // Nothing happens. Without this step, a random run ends when its request r can only wait.
    }
  }

  def each(p: Req => bool): bool = REQS.forall(r => p(q.get(r)))
  def over(x: Req): bool = x.pc == "closed"
  // The connection.
  val oneHead = each(x => x.heads <= 1)
  val oneEnd = each(x => x.ends <= 1)
  val headFirst = each(x => not(x.loose))
  val endLast = each(x => not(x.late))
  val answered = each(x => (over(x) and x.here and not(x.crashed)) implies (x.heads == 1 and x.ends == 1))
  // The grammar.
  val noFalse200 = each(x => (x.grammar == "explicit" and not(x.valid)) implies x.status != 200)
  val only400ForGrammar = each(x => x.status == 400 implies (x.grammar == "explicit" and not(x.valid)))
  // An implicit grammar refuses nothing: before its first token, only a fault or a stop ends the job.
  val implicitGoesOn = each(x => x.grammar == "implicit" implies CHOICES.forall(i => {
    val j = x.jobs.get(i)
    (j.st == "over" and not(j.cancelled) and j.sent == 0) implies (x.err == "fault" or j.events == ["fault"])
  }))
  // The cancel.
  val cancelHolds = each(x => x.told implies not(x.full))
  val cancelAnswer = each(x => (over(x) and x.told and x.here and not(x.crashed) and x.err != "fault") implies (x.err == "e499" and (x.status == 499 or x.head)))
  // After the API call, each job that the entry has is stopped (active_requests.rs:49-56,168-169).
  val cancelReachesAll = each(x => (x.told and not(x.sweep)) implies CHOICES.forall(i => x.jobs.get(i).joined implies x.jobs.get(i).cancelled))
  // What each exit gives back.
  val noStrand = each(x => CHOICES.forall(i => {
    val j = x.jobs.get(i)
    val reads = x.pc == "wait" or (N > 1 and x.threads.get(i) == "run")
    (reads and j.events == [] and j.st == "over") implies (seen(x) or x.gone)
  }))
  val siblingsStop = each(x => x.pc == "fanin" implies CHOICES.forall(i => x.jobs.get(i).cancelled))
  val unlisted = each(x => over(x) implies x.reg != "listed")
  val noOrphanJob = each(x => over(x) implies CHOICES.forall(i => not(live(x.jobs.get(i))) or x.jobs.get(i).cancelled))
  val placeReturned = each(x => over(x) implies not(x.place))
  val fair429 = each(x => not(x.unfair))
  // A fact about the code before issue 694, not a promise: a stream with a grammar of the client sends no byte before its first event.
  val silentUntilEvent = each(x => (x.grammar == "explicit" and x.head) implies (x.body and x.jobs.get(0).sent > 0 or N > 1))

  // Witnesses for the traces.
  def never(p: Req => bool): bool = not(REQS.exists(r => p(q.get(r))))
  val witnessBadGrammar = never(x => over(x) and x.status == 400 and x.stream)
  val witnessImplicitDropped = never(x => over(x) and x.full and x.grammar == "implicit" and not(x.valid) and x.stream)
  val witnessConstrained = never(x => over(x) and x.full and x.grammar == "explicit" and x.stream)
  val witnessEarlyHead = never(x => over(x) and x.grammar == "explicit" and x.head and x.err == "e503" and x.jobs.get(0).sent == 0)
  val witnessCancelQueued = never(x => over(x) and x.status == 499 and x.jobs.get(0).joined and x.jobs.get(0).sent == 0)
  val witnessCancelStream = never(x => over(x) and x.told and x.head and x.jobs.get(0).sent == 2 and x.ends == 1)
  val witnessCancelBeforeJoin = never(x => x.pc == "submitted" and x.told)
  val witnessLateCancel = never(x => over(x) and x.err == "e499" and x.jobs.get(0).st == "over" and x.jobs.get(0).sent == 2)
  val witnessDeliverFails = never(x => over(x) and x.err == "e500" and x.head)
  val witnessBrokenEnd = never(x => over(x) and x.err == "gone" and x.reg == "settled" and x.heads == 1 and x.ends == 0 and not(x.stream))
  val witnessFault = never(x => over(x) and x.err == "fault" and x.status == 500)
  val witnessFaultInStream = never(x => over(x) and x.err == "fault" and x.head)
  val witnessStop = never(x => over(x) and x.full and x.jobs.get(0).st == "leased")
  val witnessShutdownQueued = not(sys.down) or never(x => over(x) and x.status == 503 and x.jobs.get(0).joined and x.jobs.get(0).sent == 0)
  val witnessShutdownStream = not(sys.down) or never(x => over(x) and x.err == "e503" and x.head and x.grammar != "explicit")
  val witnessPanicCleanup = never(x => over(x) and x.crashed and not(x.place))
  val witnessBackToBack = not(q.get(1).full and q.get(2).full and sys.places == 1)
  def idles(x: Req): bool = x.pc == "fail" and x.jobs.get(0).joined and live(x.jobs.get(0))
  val witnessCancelLive = never(x => idles(x) and x.err == "gone" and x.here)
  val witnessLeaveLive = never(x => idles(x) and x.err == "gone" and not(x.here) and x.reg == "listed")
  val witnessTimeout = never(x => idles(x) and x.err == "e503")
  val witnessQueue = not(REQS.forall(r => q.get(r).jobs.get(0).joined) and q.get(1).full and q.get(2).full)
}
