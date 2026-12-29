// Citations use engine/{engine.hip,gfx1151/uma_ring.h,model/flashnext/ple_host.h} at fv.json:syncCommit.
module pleHostUmaRing {
  pure val SLOTS = 2
  pure val FORWARDS = 2
  pure val LIMIT = 2
  pure val BATCHES = 2
  pure val PARTS = Set(0, 1)
  // temporal.py toggles AT_SYNC. The synced code and fixed design now share every guard.
  pure val AT_SYNC = false
  pure val joinOnThrow = true
  pure val serializePause = true
  pure val forgetSent = false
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
  // conflict records an issue or retirement during a pause. It never affects scheduling.
  type Hints = { pc: str, batch: int, left: int, sent: int, out: int, conflict: bool }
  var f: Front
  var g: Ring
  var h: Hints
  var pool: str

  // uma_ring.h:86-110,188-208,230-233; ple_host.h:117-135,365-375,657-686.
  // Enter mid-stream with two pending events. Also test the public Run(callback)
  // contract directly: invalid PLE rows throw *before* dispatch (ple_host.h:409-410).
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

  // uma_ring.h:201-204,230-233; engine.hip:3986-3989. Prior stream events
  // complete in order. BeginSlot waits for this slot, not for the entire stream.
  action priorConsumed = all { g.old > 0, g' = { ...g, old: g.old - 1 } }

  // engine.hip:3864-3880,3886-3904; uma_ring.h:188-208; ple_host.h:365-375.
  action start = all {
    open, not(active), f.jobs < FORWARDS, g.err == OK,
    g.old < SLOTS - f.jobs,
    f' = { ...f, pc: "started", jobs: f.jobs + 1, duplicate: "none" },
    g' = { ...g, pc: "off" },
  }

  // ple_host.h:367-368,399-405. A second public caller probes the guard once.
  // A completed but undrained job still owns the front slot.
  action tryAgain = all {
    open, active, f.duplicate == "none",
    val reject = active
    f' = { ...f, duplicate: if (reject) "refused" else "accepted" },
  }

  // ple_host.h:631-643,408-416,470-487,117-135,325-327. HintLimited holds
  // pause_mu_ from check through retirement or issue. No pause can enter then.
  action enterParts = all {
    f.pc == "started", not(serializePause and h.pc == "grant"),
    f' = { ...f, pc: "parts", parts: PARTS },
  }
  // ple_host.h:126,157-170,481-484. Only the first two parts have rows.
  action copyPart(k: int): bool = all {
    f.parts.contains(k), f' = { ...f, parts: f.parts.exclude(Set(k)) },
  }
  // ple_host.h:126-134,329-332,414-416. Last pause release notifies waiters.
  action leaveParts = all {
    paused, f.parts == Set(), f' = { ...f, pc: "publishing" },
  }
  // ple_host.h:409-410,644-647. The error store can follow a timeout CAS.
  action failRows = all {
    f.pc == "started", f' = { ...f, pc: "failed" }, g' = { ...g, err: PRODUCER },
  }
  // ple_host.h:648-653. Both paths release the ready sequence, even on failure.
  action publish = all {
    Set("publishing", "failed").contains(f.pc),
    g' = { ...g, ready: g.ready.set(slot, target) }, f' = { ...f, pc: "done" },
  }

  // engine.hip:3907-3915,3959-3988; uma_ring.h:222-233,242-248. Model an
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
  // engine.hip:3959-3988; uma_ring.h:230-233. The event follows the read.
  action consume = all { g.pc == "read", g' = { ...g, pc: "consumed" } }

  // engine.hip:1515-1523,3159-3162,3886-3904; ple_host.h:393-405,760-778.
  // Guard destruction can drain before the stream ends or without a launch.
  action finish = all {
    f.pc == "done", gpuEnd or f.closing == "guard", f' = { ...f, pc: "idle" },
  }
  // engine.hip:910-919,4937,4962-4965. An exception may skip Ple entirely.
  action shutdown = all {
    open, f.jobs > 0, f' = { ...f, closing: "guard" },
  }
  // ple_host.h:760-778; engine.hip:4962-4965. Reverse declaration order.
  action freeRows = all {
    f.closing == "guard", not(active), f' = { ...f, closing: "rows" },
  }
  // uma_ring.h:175-181. Wait for the outstanding events before releasing slots.
  action freeRing = all {
    f.closing == "rows", g.old == 0, gpuEnd or g.pc == "off",
    f' = { ...f, closing: "ring" },
  }
  // ple_host.h:286-294,542-551. Join front_ first. StopHints takes pause_mu_
  // before publishing stop, so any granted operation must finish first.
  action stopHint = all {
    f.closing == "ring", h.pc != "grant", f' = { ...f, closing: "stop" },
  }
  // ple_host.h:293-294,547-550,566-569,681-682. Stop wakes both wait sites.
  // lostWake suppresses the pause notifications on last release and stop.
  action joinHint = all {
    f.closing == "stop", h.pc != "grant", not(lostWake and h.pc == "wait"),
    f' = { ...f, closing: "hint" },
  }
  // ple_host.h:110,138-146,753. Member destruction follows the destructor body.
  action joinPool = all {
    f.closing == "hint", f' = { ...f, closing: "joined" },
  }

  // engine.hip:1614-1620; ple_host.h:380-390,657-696. One valid piece per
  // batch. A replacement during a piece is visible at the next queue check.
  action hint = all {
    open, h.batch < BATCHES, Set("idle", "boundary").contains(h.pc),
    h' = { ...h, pc: "check", batch: h.batch + 1, left: LIMIT },
  }
  // ple_host.h:659,681-686. Idle preserves sent. Only the mutant clears it here.
  action emptyQueue = all {
    h.pc == "boundary", h' = { ...h, pc: "idle", sent: if (forgetSent) 0 else h.sent },
  }
  // ple_host.h:565-570. The wait releases pause_mu_; a grant retains it.
  action checkPause = all {
    h.pc == "check", f.closing != "stop",
    h' = { ...h, pc: if (paused) "wait" else "grant" },
  }
  // ple_host.h:331,547,569. After the predicate holds, release the lock and retry.
  action wake = all {
    h.pc == "wait", not(paused), not(lostWake), h' = { ...h, pc: "check" },
  }
  // ple_host.h:553-560,570-571. Touch both ends of the oldest row before retirement.
  action drainOneSent = all {
    h.pc == "grant", h.sent >= LIMIT,
    h' = { ...h, pc: "check", sent: h.sent - 1, out: h.out - 1, conflict: h.conflict or paused },
  }
  // ple_host.h:573-576,489-494. Count actual issues separately from sent.
  action hintRow = all {
    h.pc == "grant", h.sent < LIMIT,
    h' = { ...h, pc: if (h.left == 1) "boundary" else "check", left: h.left - 1,
           sent: h.sent + 1, out: h.out + 1, conflict: h.conflict or paused },
  }

  // ple_host.h:117-135,148-170. Isolate the public callback contract. PR #589
  // holds run_mu_ from dispatch through pending_ == 0 and rethrow.
  action runPool = all { pool == "new", pool' = "pending" }
  // ple_host.h:126-134,148-155. RunPart catches and Run waits on done_.wait.
  action throwCaller = all {
    Set("pending", "workerDone").contains(pool),
    pool' = if (pool == "workerDone") "returned" else if (joinOnThrow) "waiting" else "escaped",
  }
  // ple_host.h:164-169. Without joinOnThrow, a worker can invoke an expired
  // temporary after caller stack unwinding.
  action invokeWorker = all {
    Set("pending", "waiting", "escaped").contains(pool),
    pool' = if (pool == "escaped") "expired" else if (pool == "waiting") "returned" else "workerDone",
  }

  // engine.hip:3864-3988; ple_host.h:117-170,631-703. No ordering between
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
  // ple_host.h:144,294. ITF traces may stutter after the last join.
  action idle = all { terminal, f' = f, g' = g, h' = h, pool' = pool }
  // engine.hip:910-919; uma_ring.h:60-70. The draw biases sampling toward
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
  val witnessGrantedWithFront = not(f.pc == "started" and h.pc == "grant")
  val witnessRetainedIdle = not(h.pc == "idle" and h.sent == LIMIT)
  val witnessRetired = not(h.batch == 2 and h.left == 2 and h.out == 1 and h.sent == 1)
  val witnessWaitingJoin = pool != "waiting"
  val witnessWorkerReturned = pool != "workerDone"
  val witnessJoined = f.closing != "joined"
}
