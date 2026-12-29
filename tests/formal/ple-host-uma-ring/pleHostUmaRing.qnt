// Citations use engine/{engine.hip,gfx1151/uma_ring.h,model/flashnext/ple_host.h} at fv.json:syncCommit.
module pleHostUmaRing {
  pure val SLOTS = 2
  pure val FORWARDS = 2
  pure val LIMIT = 2
  pure val BATCHES = 2
  pure val PARTS = Set(0, 1)
  pure val AT_SYNC = false
  pure val joinOnThrow = not(AT_SYNC)
  pure val serializePause = not(AT_SYNC)
  pure val forgetSent = AT_SYNC
  pure val oldWait = false
  pure val lostWake = false

  // TLC has signed integers. Encode 0xfffffffd .. 0x00000000 as -3 .. 0.
  // Separate the sign bit from the low bits to model subtraction modulo 2^32
  // without forming 2^32. The forward distance in this window is at most 3.
  pure val WINDOW = Set(-3, -2, -1, 0)
  pure val OK = "clear"
  pure val PRODUCER = "producer" // 0xDEAD0011
  pure val TIMEOUT = "timeout"   // 0xDEAD0010
  // uma_ring.h:52-55. True on a nonnegative signed difference, including rollover.
  pure def reached(now: int, goal: int): bool = {
    val unsignedGE = if ((now < 0) == (goal < 0)) now >= goal else now < 0
    if ((now < 0) != (goal < 0)) not(unsignedGE) else unsignedGE
  }

  // One owner, FrontLoop (part 0), pool worker (part 1), HintLoop and stream 0.
  type Front = { pc: str, jobs: int, parts: Set[int], closing: str, duplicate: str }
  type Ring = { pc: str, old: int, ready: int -> int, sample: int, err: str, result: str, raced: bool }
  // out counts issued hints with no completion fence, even after sent.clear().
  // conflict and expired are audit facts. Neither affects scheduling.
  type Hints = { pc: str, batch: int, left: int, sent: int, out: int, conflict: bool }
  var f: Front
  var g: Ring
  var h: Hints
  var pool: str

  // uma_ring.h:86-110,188-208,230-233; ple_host.h:115-126,303-313,552-562.
  // Enter mid-stream with two pending events. Also test the public Run(callback)
  // contract directly: invalid PLE rows throw *before* dispatch (ple_host.h:348-349).
  action init = {
    nondet direct = 0.to(7).oneOf()
    all {
      f' = { pc: "idle", jobs: 0, parts: Set(), closing: "open", duplicate: "none" },
      g' = { pc: "off", old: SLOTS, ready: Map(0 -> -3, 1 -> -2), sample: -3, err: OK, result: OK, raced: false },
      h' = { pc: "idle", batch: 0, left: 0, sent: 0, out: 0, conflict: false },
      pool' = if (direct == 0) "new" else "off",
    }
  }

  val slot = f.jobs - 1
  val target = f.jobs - FORWARDS
  val paused = f.pc == "parts"
  val active = f.pc != "idle"
  val open = f.closing == "open"
  val gpuEnd = Set("consumed", "trap", "rejected").contains(g.pc)

  // uma_ring.h:201-204,230-233; engine.hip:3994-3996. Prior stream events
  // complete in order. BeginSlot waits for this slot, not for the entire stream.
  action priorConsumed = all { g.old > 0, g' = { ...g, old: g.old - 1 } }

  // engine.hip:3872-3887,3894-3912; uma_ring.h:188-208; ple_host.h:303-313.
  action start = all {
    open, not(active), f.jobs < FORWARDS, g.err == OK,
    g.old < SLOTS - f.jobs,
    f' = { ...f, pc: "started", jobs: f.jobs + 1, duplicate: "none" },
    g' = { ...g, pc: "off" },
  }

  // ple_host.h:305-306,338-343. A second public caller probes the guard once.
  // A completed but undrained job still owns the front slot.
  action tryAgain = all {
    open, active, f.duplicate == "none",
    val reject = active
    f' = { ...f, duplicate: if (reject) "refused" else "accepted" },
  }

  // ple_host.h:526-538,347-354,382-396,115-123. The proposed pause_mu_
  // excludes pause entry while HintLimited holds permission to touch a row.
  action enterParts = all {
    f.pc == "started", not(serializePause and h.pc == "grant"),
    f' = { ...f, pc: "parts", parts: PARTS },
  }
  // ple_host.h:123,130-143,393-395. Only the first two parts have rows.
  action copyPart(k: int): bool = all {
    f.parts.contains(k), f' = { ...f, parts: f.parts.exclude(Set(k)) },
  }
  // ple_host.h:124-126,273-276,353-355. Last pause release notifies waiters.
  action leaveParts = all {
    paused, f.parts == Set(), f' = { ...f, pc: "publishing" },
  }
  // ple_host.h:348-349,539-541. The error store can follow a timeout CAS.
  action failRows = all {
    f.pc == "started", f' = { ...f, pc: "failed" }, g' = { ...g, err: PRODUCER },
  }
  // ple_host.h:543-548. Both paths release the ready sequence, even on failure.
  action publish = all {
    Set("publishing", "failed").contains(f.pc),
    g' = { ...g, ready: g.ready.set(slot, target) }, f' = { ...f, pc: "done" },
  }

  // engine.hip:3915-3923,3967-3996; uma_ring.h:222-233,242-248. Model an
  // abort as a rejected launch. A successful launch records the final event.
  action enqueue = all {
    open, active, g.pc == "off",
    g' = { ...g, pc: if (g.err == OK) "queued" else "rejected" },
  }
  // uma_ring.h:60-66,127-129. Keep the last poll and split its two acquires.
  // The producer may publish between them or before the strong system CAS.
  action loadSeq = all {
    g.pc == "queued", g.old == 0,
    g' = { ...g, pc: "sampled", sample: g.ready.get(slot) },
  }
  // uma_ring.h:65-67,135-139. Before #599 the wait ignored the error word.
  action loadError = all {
    g.pc == "sampled",
    val err = if (oldWait) OK else g.err
    val outcome = if (err != OK) "trap" else if (reached(g.sample, target)) "read" else "cas"
    g' = { ...g, pc: outcome, result: err },
  }
  // uma_ring.h:67-70,130-138. Before #599 the timeout store and break let
  // the next kernel run. CAS failure returns the producer's competing value.
  action timeoutCas = all {
    g.pc == "cas",
    val winner = if (g.err == OK or oldWait) TIMEOUT else g.err
    g' = { ...g, pc: if (oldWait) "read" else "trap", err: winner, raced: g.err == PRODUCER,
           result: if (oldWait) OK else winner },
  }
  // engine.hip:3967-3996; uma_ring.h:230-233. The event follows the read.
  action consume = all { g.pc == "read", g' = { ...g, pc: "consumed" } }

  // engine.hip:1519-1527,3167-3170,3894-3912; ple_host.h:331-344,625-637.
  // Guard destruction can drain before the stream ends or without a launch.
  action finish = all {
    f.pc == "done", gpuEnd or f.closing == "guard", f' = { ...f, pc: "idle" },
  }
  // engine.hip:914-923,4947,4972-4975. An exception may skip Ple entirely.
  action shutdown = all {
    open, f.jobs > 0, f' = { ...f, closing: "guard" },
  }
  // ple_host.h:622-637; engine.hip:4972-4975. Reverse declaration order.
  action freeRows = all {
    f.closing == "guard", not(active), f' = { ...f, closing: "rows" },
  }
  // uma_ring.h:175-181. Wait for the outstanding events before releasing slots.
  action freeRing = all {
    f.closing == "rows", g.old == 0, gpuEnd or g.pc == "off",
    f' = { ...f, closing: "ring" },
  }
  // ple_host.h:228-239. Join front_ before setting hint_stop_.
  action stopHint = all {
    f.closing == "ring", f' = { ...f, closing: "stop" },
  }
  // ple_host.h:239-242,457,562-563. A grant past the stop check may still run.
  // In the proposal pause_cv_ also wakes on stop. lostWake drops both notifications.
  action joinHint = all {
    f.closing == "stop", h.pc != "grant", not(lostWake and h.pc == "wait"),
    f' = { ...f, closing: "hint" },
  }
  // ple_host.h:102-109,618. Member destruction follows the destructor body.
  action joinPool = all {
    f.closing == "hint", f' = { ...f, closing: "joined" },
  }

  // engine.hip:1618-1623; ple_host.h:320-329,556-574. One valid piece per
  // batch. A replacement during a piece is visible at the next queue check.
  action hint = all {
    open, h.batch < BATCHES, Set("idle", "boundary").contains(h.pc),
    h' = { ...h, pc: "check", batch: h.batch + 1, left: LIMIT },
  }
  // ple_host.h:561-562. Clearing the local deque is not a completion fence.
  action emptyQueue = all {
    h.pc == "boundary", h' = { ...h, pc: "idle", sent: if (forgetSent) 0 else h.sent },
  }
  // ple_host.h:457-461. Separate permission from issue. In the proposal the
  // same lock covers this check, DrainOneSent or HintRow, and pause entry.
  action checkPause = all {
    h.pc == "check", f.closing != "stop",
    h' = { ...h, pc: if (paused) "wait" else "grant" },
  }
  // ple_host.h:275,460. atomic::wait returns on a changed value, then recheck.
  action wake = all {
    h.pc == "wait", not(paused), not(lostWake), h' = { ...h, pc: "check" },
  }
  // ple_host.h:461-466. Touch both ends of the oldest row before retirement.
  action drainOneSent = all {
    h.pc == "grant", h.sent >= LIMIT,
    h' = { ...h, pc: "check", sent: h.sent - 1, out: h.out - 1 },
  }
  // ple_host.h:467-474,400-405. Count actual issues separately from sent.
  action hintRow = all {
    h.pc == "grant", h.sent < LIMIT,
    h' = { ...h, pc: if (h.left == 1) "boundary" else "check", left: h.left - 1,
           sent: h.sent + 1, out: h.out + 1, conflict: h.conflict or paused },
  }

  // ple_host.h:115-123,130-141. Isolate the public callback contract. The
  // proposal holds run_mu_ from dispatch through pending_ == 0 and rethrow.
  action runPool = all { pool == "new", pool' = "pending" }
  // ple_host.h:123-126. Throwing skips done_.wait at the sync commit.
  action throwCaller = all {
    Set("pending", "workerDone").contains(pool),
    pool' = if (pool == "workerDone") "returned" else if (joinOnThrow) "waiting" else "escaped",
  }
  // ple_host.h:139-143. A worker can load the borrowed pointer before the
  // caller unwinds, but invoke it only after the temporary has expired.
  action invokeWorker = all {
    Set("pending", "waiting", "escaped").contains(pool),
    pool' = if (pool == "escaped") "expired" else if (pool == "waiting") "returned" else "workerDone",
  }

  // engine.hip:3872-3996; ple_host.h:115-145,526-577. No ordering between
  // actors except the guards above. Neither an idle wait nor a retry is work.
  action advance(fault: bool): bool = any {
    all { pool != "off", f' = f, g' = g, h' = h, any { runPool, throwCaller, invokeWorker } },
    all { pool == "off", pool' = pool, any {
      all { h' = h, any {
        start, all { fault, failRows }, publish,
        all { g' = g, any {
          tryAgain, enterParts, leaveParts, finish, freeRows, freeRing, stopHint, joinHint, joinPool,
          all { fault or (not(active) and (f.jobs == FORWARDS or g.err != OK)), shutdown },
          nondet part = PARTS.oneOf()
          copyPart(part),
        } },
        all { f' = f, any { priorConsumed, enqueue, loadError, timeoutCas, consume,
          all { fault or f.pc == "done" or g.err != OK, loadSeq }, } },
      } },
      all { f' = f, g' = g, not(Set("hint", "joined").contains(f.closing)),
            any { hint, emptyQueue, checkPause, wake, drainOneSent, hintRow } },
    } },
  }
  val terminal = f.closing == "joined" or Set("returned", "expired").contains(pool)
  // ple_host.h:108,240. ITF traces may stutter after the last join.
  action idle = all { terminal, f' = f, g' = g, h' = h, pool' = pool }
  // engine.hip:914-923; uma_ring.h:60-70. The draw biases sampling toward
  // complete forwards. Zero enables every edge, including early shutdown,
  // producer failure and expiry of the poll budget before publication.
  action progress = advance(true)
  action step = {
    nondet draw = 0.to(5).oneOf()
    any { advance(draw == 0), idle }
  }

  val noUmaSlotDataRace = and {
    g.old <= SLOTS - f.jobs,
    (g.pc == "read") implies (g.ready.get(slot) == target and not(paused)),
    Set("ring", "stop", "hint", "joined").contains(f.closing) implies (gpuEnd or g.pc == "off"),
  }
  val noCorruptPleConsumed = g.pc != "read" or (g.err == OK and g.result == OK)
  val noHostBufferUaf = pool != "expired" and (active implies Set("open", "guard").contains(f.closing))
  val singleFrontJob = f.duplicate != "accepted"
  val inflightReadBound = not(h.conflict) and h.out <= LIMIT
  val casPreservesError = g.raced implies (g.err == PRODUCER and g.result == PRODUCER)
  val wrapSafeSequence = f.jobs == FORWARDS implies WINDOW.forall(a => WINDOW.forall(b => reached(a,b) == (a >= b)))
  // This bounded graph is acyclic except for stuttering. Weak fairness of
  // non-stuttering progress suffices: no other actor can run forever instead.
  temporal noDestructorOrHintDeadlock = weakFair(progress, (f,g,h,pool)) implies
    (eventually(terminal) and always(active implies eventually(not(active))))

  val witnessBoth = not(f.jobs == FORWARDS and g.pc == "consumed")
  val witnessWorkerFirst = f.parts != Set(0)
  val witnessCallerFirst = f.parts != Set(1)
  val witnessDuplicate = not(f.pc == "done" and f.duplicate == "refused")
  val witnessTimeout = g.result != TIMEOUT
  val witnessProducerReady = not(g.result == PRODUCER and g.sample == target)
  val witnessCasRace = not(g.raced)
  val witnessCheckError = g.pc != "rejected"
  val witnessEarlyGuard = not(f.closing == "guard" and active and g.pc == "off")
  val witnessParked = not(f.closing == "guard" and h.pc == "wait")
  val witnessIssuedDuringPause = not(h.conflict)
  val witnessForgotten = h.out <= LIMIT
  val witnessRetired = not(h.batch == 2 and h.left == 2 and h.out == 1 and h.sent == 1)
  val witnessEscaped = pool != "expired"
  val witnessWorkerReturned = pool != "workerDone"
  val witnessJoined = f.closing != "joined"
}
