// Paths: rust/crucible-server/src unless prefixed by chat/ (rust/crucible-chat/src).
module toolLoopRetry {
  pure val MODES = Set("buffered", "eager", "whole", "implicit")
  pure val GUARDS = Set("on", "off", "exact")
  pure val SPAN = 2048 // tool_loop.rs:10-17,52-65. Twelve different tokens, period 12.
  pure val ROOM = 64 // handler/retry.rs:6-7,34-36
  pure val FIXED = true
  type State = {
    phase: str, mode: str, guard: str, retry: bool, room: int,
    slot: int, closing: bool, opens: int, releases: int, attempts: int,
    prefix: int, dropped: bool, status: int, prior: bool, answered: bool,
    exposed: bool, span: int, first: str, second: str, probeSent: bool, result: str
  }
  var s: State

  // response.rs:250-281,346-356; handler.rs:223-244. No attempt or lease yet.
  action init = s' = { phase: "new", mode: "", guard: "", retry: false, room: 0,
    slot: 0, closing: false, opens: 0, releases: 0, attempts: 0,
    prefix: 0, dropped: false, status: 0, prior: false, answered: false,
    exposed: false, span: 0, first: "", second: "", probeSent: false, result: "" }

  // service.rs:711-713; response/retry.rs:6-18; messages_api.rs:434-444; sched/batch/admit.rs:613-662.
  // The first lease starts after successful admission. The remaining room excludes the thought.
  action open(mode: str, guard: str, opt: bool, room: int): bool = all {
    s.phase == "new",
    s' = { ...s, phase: if (mode == "implicit") "decode" else "ready", mode: mode,
           guard: guard, retry: opt, room: room, slot: 1, opens: 1 },
  }

  // sched/batch/events.rs:182-211,490-509. Controls: a client grammar, or a recoverable kv_pool_busy: error with an implicit grammar.
  action control(mode: str): bool = all {
    s.phase == "new",
    s' = { ...s, phase: "decode", mode: mode, slot: 1, opens: 1 },
  }

  // sched/batch/events.rs:490-509. Coalesce two tokens before the failed draw. Neither is a stop.
  action prefixTokens = all {
    s.phase == "decode", s.prefix == 0,
    s' = { ...s, prefix: 2 },
  }

  // sched/batch/command.rs:228-246,524; sched/batch/events.rs:548-558,628-679; sched/job.rs:199-213.
  // The engine ended this lease. Only a server-added grammar may be discarded.
  // Status 503 is the job error, not a second HTTP status after stream headers (handler.rs:412-441).
  action deadEnd = all {
    s.phase == "decode",
    val soft = FIXED and s.mode == "implicit"
    s' = { ...s, phase: if (soft) "paused" else "terminal", dropped: soft,
           slot: 0, releases: s.releases + 1, status: if (soft) 0 else 503 },
  }

  // sched/batch/admit.rs:375-422,435-477; sched/payload.rs:145-150,162-194.
  action resume = all {
    s.phase == "paused",
    s' = { ...s, phase: "ready", slot: 1, opens: s.opens + 1, dropped: s.dropped },
  }

  // sched/batch/admit.rs:273-286. A client can leave between the error and the new open.
  action cancelPaused = all {
    s.phase == "paused",
    s' = { ...s, phase: "terminal", result: "gone" },
  }

  // response.rs:561-584; chat/tools/stream.rs:125-142. A complete earlier tool has gone out.
  action priorCall = all {
    s.phase == "ready", s.mode == "buffered", not(s.prior),
    s' = { ...s, prior: true, answered: true },
  }

  // messages_api.rs:438; response.rs:441-453,570-582; chat/tools/stream.rs:125-142,193-195.
  // Include the start of the string argument. Eager deltas advance call_parts at every piece.
  action startCall = all {
    s.phase == "ready",
    val live = s.mode == "eager"
    s' = { ...s, phase: "argument", exposed: live, answered: s.answered or live },
  }

  // tool_loop.rs:52-65,81-88; response/tool_loop.rs:12-28. The same period, one token short.
  action repeatPrefix = all {
    s.phase == "argument", s.room > SPAN,
    s' = { ...s, phase: "near", span: SPAN - 1 },
  }

  val guardActive = s.guard != "off" and s.guard != "exact"
  // handler.rs:1167-1175; handler/tool_loop.rs:13-27. Cancel sets a flag, not a synchronous close.
  action lastToken = all {
    s.phase == "near",
    val hit = guardActive and not(s.exposed) and s.span + 1 >= SPAN
    s' = { ...s, phase: if (hit) "decide" else "passed", span: s.span + 1,
           first: if (hit) "loop" else "", closing: hit },
  }

  // chat/tools/stream.rs:133-142; response.rs:569-584,906-920; sched/batch/events.rs:560-610,667-676.
  // The final token and done arrive together. A broken call may stop or run out of room.
  action finish(reason: str): bool = all {
    Set("argument", "near", "passed").contains(s.phase),
    reason == "valid" or (s.phase == "argument" and not(s.exposed) and not(s.prior)),
    val sent = reason == "valid" and Set("buffered", "eager").contains(s.mode)
    s' = { ...s, phase: "decide", first: reason, slot: 0, releases: s.releases + 1,
           exposed: s.exposed or sent, answered: s.answered or sent },
  }

  val retryable = s.retry and not(s.answered) and s.room >= ROOM and Set("stop", "loop").contains(s.first)
  // handler.rs:1176-1182; response/retry.rs:50-79; handler/retry.rs:24-51,97-100.
  // Submission may fail, or queue before the worker processes the first cancellation.
  action decide = all {
    s.phase == "decide",
    s' = { ...s, phase: if (retryable) "submit" else "send", attempts: if (retryable) s.attempts + 1 else s.attempts },
  }

  // handler/retry.rs:46-51,61-67; sched/admission.rs:39-46. No new lease on refusal.
  action refuse = all {
    s.phase == "submit",
    s' = { ...s, phase: "send", second: "refused" },
  }

  // sched/batch.rs:893-916; sched/batch/admit.rs:39-45,219-267,613-662. One slot only.
  action grant = all {
    s.phase == "submit", s.slot == 0,
    s' = { ...s, phase: "probe", slot: 2, opens: s.opens + 1 },
  }

  // handler/retry.rs:97-119; response/retry.rs:100-110. Even a valid prefix stays private.
  action probeCall = all {
    s.phase == "probe",
    s' = { ...s, phase: "checking", probeSent: false },
  }

  // handler/retry.rs:60-76,101-118. A loop cancels the retry. A malformed or failed probe keeps the first reply.
  action probeEnd(reason: str): bool = all {
    s.phase == "checking",
    reason != "loop" or (guardActive and s.room > SPAN),
    val looped = reason == "loop"
    s' = { ...s, phase: "send", second: reason, closing: looped,
           slot: if (looped) 2 else 0, releases: if (looped) s.releases else s.releases + 1 },
  }

  // sched/batch/admit.rs:680-723; sched/batch/events.rs:683-698. No successor holds the old lease.
  action release = all {
    s.closing,
    s' = { ...s, closing: false, slot: 0, releases: s.releases + 1 },
  }

  // handler/retry.rs:61-77; handler.rs:1183-1189; response/tool_loop.rs:56-70.
  action deliver = all {
    s.phase == "send",
    val selected = if (s.second == "valid") "rescued" else if (s.first == "valid") "first" else "fallback"
    s' = { ...s, phase: "terminal", status: 200, result: selected },
  }

  // handler.rs:1167-1189 and sched/batch.rs:893-929. Both workers have stopped at a terminal stutter.
  action step = any {
    nondet mode = MODES.oneOf()
    nondet guard = GUARDS.oneOf()
    nondet retry = Set(true, false).oneOf()
    nondet room = Set(ROOM - 1, ROOM, 4093).oneOf()
    open(mode, guard, retry, room),
    nondet kind = Set("explicit", "pool").oneOf()
    control(kind),
    prefixTokens, deadEnd, resume, cancelPaused, priorCall, startCall, repeatPrefix, lastToken,
    nondet reason = Set("valid", "stop", "length").oneOf()
    finish(reason),
    decide, refuse, grant, probeCall,
    nondet answer = Set("valid", "loop", "bad", "error").oneOf()
    probeEnd(answer),
    release, deliver,
    all { s.phase == "terminal", not(s.closing), s' = s },
  }

  val owned = Set("decode", "ready", "argument", "near", "passed", "probe", "checking").contains(s.phase)
  val leaseBalance = s.opens == s.releases + (if (s.slot == 0) 0 else 1)
  val noLeak = (s.slot != 0) == (owned or s.closing) and not(owned and s.closing)
  val bufferBoundary = not(Set("argument", "near", "passed").contains(s.phase)) or (s.exposed == (s.mode == "eager"))
  val closedCall = s.first != "valid" or s.mode != "buffered" or s.exposed
  val guardBoundary = s.span != SPAN or ((s.first == "loop") == (s.guard == "on" and s.mode != "eager"))
  val oneRetry = s.attempts <= 1
  val noCorruption = s.attempts == 0 or not(s.prior or s.exposed or s.probeSent)
  val allowedRetry = s.attempts == 0 or (s.retry and s.room >= 64 and Set("loop", "stop").contains(s.first))
  val mustRetry = not(s.phase == "terminal" and s.retry and s.room >= 64 and not(s.prior)
                    and Set("loop", "stop").contains(s.first)) or s.attempts == 1
  val quietProbe = not(s.probeSent)
  val cleanFallback = s.status != 200 or ((s.result == "fallback") == (s.first != "valid" and s.second != "valid"))
  val validWins = s.status != 200 or ((s.result == "rescued") == (s.second == "valid"))
  val implicitContinues = s.mode != "implicit" or s.status != 503
  val bareResume = s.mode != "implicit" or Set("decode", "new").contains(s.phase) or s.dropped
  val explicitFails = not(Set("explicit", "pool").contains(s.mode)) or s.phase == "decode" or (s.status == 503 and not(s.dropped))

  val witnessLateRelease = not(s.phase == "terminal" and s.closing)
  val witnessDisabled = not(not(s.retry) and s.first == "stop" and s.room >= ROOM and s.status == 200)
  val witnessBothLoop = not(s.first == "loop" and s.second == "loop" and s.status == 200 and not(s.closing))
  val witnessRoom = not(s.room == ROOM and s.second == "valid" and s.status == 200)
  val witnessLength = not(s.first == "length" and s.retry and s.room >= ROOM and s.status == 200)
  val witnessRescue = not(s.result == "rescued" and s.first == "loop" and s.mode == "buffered")
  val witnessRetryLoop = not(s.result == "fallback" and s.second == "loop" and s.mode == "buffered" and not(s.closing))
  val witnessPrior = not(s.prior and s.first == "loop" and s.status == 200 and not(s.closing))
  val witnessExact = not(s.mode == "buffered" and s.guard == "exact" and s.span == SPAN and s.status == 200)
  val witnessOff = not(s.mode == "buffered" and s.guard == "off" and s.span == SPAN and s.status == 200)
  val witnessEager = not(s.mode == "eager" and s.guard == "on" and s.span == SPAN and s.status == 200)
  val witnessNemo = not(s.mode == "implicit" and s.prefix == 2 and s.result == "rescued" and s.first == "loop")
  val witnessNoRoom = not(s.mode == "buffered" and s.first == "stop" and s.retry and s.room < ROOM and s.status == 200)
  val witnessRefused = not(s.second == "refused" and s.first == "loop" and s.status == 200 and not(s.closing))
  val witnessBad = not(s.second == "bad" and s.status == 200 and s.mode == "buffered")
  val witnessError = not(s.second == "error" and s.status == 200)
}
