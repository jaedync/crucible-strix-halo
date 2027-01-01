/// Connection admission, eviction, read deadlines and disconnect of the HTTP listener.
///
/// One action is one locked step, or the steps of one thread between two stops. The places are in
/// rust/crucible-server/src, with the lines at the syncCommit of fv.json. README.md has the reasons for each merged step.
module httpListenerConn {
  // Bounds.
  pure val N = 3 // connections, numbered in the order in which accept returns them
  pure val CAP = 1 // MAX_CONNECTIONS
  pure val LINE = 2 // MAX_UNKEYED_WAITERS
  pure val PER_ADDRESS = 1 // UNKEYED_PER_ADDRESS
  pure val ADDRESSES = Set(1, 2)
  pure val FAILURES = true // a thread spawn can fail, and a handler can panic
  pure val TIMEOUTS = true // a waiter can reach its time limit
  pure val SLEEPS = false // the sleep and the wake-up of a waiter are steps of their own
  // The fixes. false is the code before each one.
  pure val CLAIM_CUTS = true // the entry of a connection and its socket go under one lock
  pure val WAITERS_FIRST = true // the accept loop leaves a free slot to the line
  pure val ROOM_LOCKED = true // the look for a slot and the choice of a victim go under the lock of the slots
  pure val SEES_HALF_CLOSE = true // POLLRDHUP shows a close behind unread bytes
  pure val CUT_STOPS = true // a connection that the server cut gets no route

  pure val CONNS = 1.to(N)

  type Conn = {
    pc: str,
    address: int, // 0 without an entry in Unkeyed
    old: bool, // the entry is past UNKEYED_GRACE_SECONDS
    sent: int, // 0 nothing, 1 the head, 2 the head and the body
    extra: bool, // more bytes follow the body
    here: bool, // the client did not close its side
    cut: bool, // the server shut down both directions
    timer: bool, // the entry in Deadlines
    grant: bool, // the waiter got its slot
    evicted: bool, // ghost: the waiter took a victim
    job: str,
    reply: int, // the status line that the client can read
    claim: str, // before the fix: the entry is gone, and the shutdown is not done yet
    late: bool, // ghost: a shutdown came after the check that it belongs to
    missed: bool, // ghost: a look at the client did not see that it left
    wronged: bool, // ghost: a waiter gave up with a slot of its own
    wasted: bool, // ghost: a waiter with a slot of its own took a victim
  }

  var conns: int -> Conn
  var due: int // the connection that accept returns next
  var free: int // Slots::free
  var line: List[int] // Slots::line, oldest first
  var places: int // the free permits of Server::waiters
  var items: List[int] // Unkeyed::items, in the order of add
  var owned: Set[int] // ghost: the waiters that had a free slot of their own
  var asleep: Set[int] // the waiters in Condvar::wait_timeout

  pure val BLANK: Conn = {
    pc: "new", address: 0, old: false, sent: 0, extra: false, here: true, cut: false, timer: false, grant: false,
    evicted: false, job: "none", reply: 0, claim: "no", late: false, missed: false, wronged: false,
    wasted: false,
  }
  // A connection that ended. Only the ghosts stay, so that equal futures are one state.
  pure def ended(x: Conn, reply: int): Conn =
    { ...BLANK, pc: "closed", reply: reply, late: x.late, missed: x.missed, wronged: x.wronged, wasted: x.wasted }
  // The end of a handler: it reads nothing more.
  pure def over(x: Conn, reply: int): Conn =
    { ...x, pc: "end", sent: 0, extra: false, here: true, reply: if (x.cut) 0 else reply }

  pure def without(list: List[int], x: int): List[int] = list.select(y => y != x)
  pure def has(list: List[int], x: int): bool = list.select(y => y == x).length() > 0
  pure def ahead(list: List[int], x: int): int = list.indices().filter(i => list[i] == x).fold(0, (_, i) => i)
  // Slots::wait: a waiter takes a slot when more slots are free than waiters are ahead of it.
  pure def mine(f: int, list: List[int], x: int): bool = list.has(x) and f > ahead(list, x)

  /// What is free, and who waits for it.
  action pool(f: int, list: List[int]): bool = all {
    free' = f,
    line' = list,
    owned' = owned.filter(w => list.has(w)).union(list.indices().filter(i => f > i).map(i => list[i])),
  }
  action samePool = all { pool(free, line), places' = places, asleep' = asleep }
  action sameRest = all { due' = due, items' = items }
  action become(c: int, x: Conn): bool = conns' = conns.set(c, x)

  // conn.rs:554-585 (TcpConn::client_gone). A shutdown by the server shows as POLLHUP.
  pure def gone(x: Conn): bool = x.cut or (not(x.here) and (SEES_HALF_CLOSE or not(x.extra)))

  // listener.rs:295-298 (cut). The entry of x goes, and its socket with it: Unkeyed::add, Unkeyed::for_room,
  // Deadlines::expire.
  pure def claimed(x: Conn, why: str): Conn = if (CLAIM_CUTS) { ...x, cut: true } else { ...x, claim: why }

  action init = all {
    conns' = CONNS.mapBy(_ => BLANK),
    due' = 1,
    free' = CAP,
    line' = [],
    places' = LINE,
    items' = [],
    owned' = Set(),
    asleep' = Set(),
  }

  // listener.rs:583-626 (dispatch_accepted_with, called by serve), listener.rs:162-169 (Slots::acquire),
  // listener.rs:172-178 (Slots::join).
  action accept(spawned: bool): bool = {
    val c = due
    val x = conns.get(c)
    val open = if (WAITERS_FIRST) free > line.length() else free > 0
    all {
      due <= N,
      due' = due + 1,
      items' = items,
      asleep' = asleep,
      if (open) all {
        become(c, if (spawned) { ...x, pc: "begin" } else ended(x, 503)),
        pool(if (spawned) free - 1 else free, line),
        places' = places,
      } else if (places > 0) all {
        // Without a thread, WaiterPermit gives back the place, and the last one in the line leaves it.
        become(c, if (spawned) { ...x, pc: "evict" } else ended(x, 503)),
        pool(free, if (spawned) line.append(c) else line),
        places' = if (spawned) places - 1 else places,
      } else all {
        become(c, ended(x, 503)),
        pool(free, line),
        places' = places,
      },
    }
  }

  // listener.rs:349-378 (Unkeyed::for_room): the oldest of the address with the most entries, or the first one past the
  // grace time.
  def roomFor: int = {
    val first = items.foldl(0, (best, i) => {
      val a = conns.get(i).address
      val count = items.select(i => conns.get(i).address == a).length()
      val most = if (best == 0) 0 else items.select(i => conns.get(i).address == best).length()
      if (count > most) a else best
    })
    val crowd = items.select(i => conns.get(i).address == first)
    val aged = items.select(i => conns.get(i).old)
    if (crowd.length() >= 2) crowd[0] else if (aged.length() > 0) aged[0] else 0
  }

  // listener.rs:646-657 (acquire_slot_after_unkeyed_eviction), listener.rs:182-188 (Slots::unless_owned). A waiter
  // takes a victim, unless a free slot is its own. Two locked steps without ROOM_LOCKED: between them, a slot can
  // become free and an entry can become old.
  action evict(c: int): bool = {
    val x = conns.get(c)
    val served = mine(free, line, c)
    val splits = not(ROOM_LOCKED) and x.pc == "evict" and not(served)
    val victim = if (splits or (served and x.pc == "evict")) 0 else roomFor
    all {
      x.pc == "evict" or x.pc == "room",
      conns' = if (victim == 0) conns.set(c, { ...x, pc: if (splits) "room" else "line" })
        else conns.set(c, { ...x, pc: "line", evicted: true, wasted: served }).setBy(victim, v => claimed(v, "evict")),
      items' = without(items, victim),
      due' = due,
      samePool,
    }
  }

  // listener.rs:191-213 (Slots::wait): take has a slot, giveUp is at the time limit, and doze is the sleep between two
  // looks.
  action take(c: int): bool = {
    val x = conns.get(c)
    val ready = mine(free, line, c)
    all {
      x.pc == "line",
      not(asleep.contains(c)),
      ready,
      become(c, { ...x, pc: "leave", grant: true }),
      pool(free - 1, without(line, c)),
      places' = places,
      asleep' = asleep,
      sameRest,
    }
  }
  action giveUp(c: int): bool = {
    val x = conns.get(c)
    val empty = not(mine(free, line, c))
    all {
      TIMEOUTS,
      x.pc == "line",
      empty,
      become(c, { ...x, pc: "leave", wronged: mine(free, line, c) }),
      pool(free, without(line, c)),
      places' = places,
      asleep' = asleep.exclude(Set(c)),
      sameRest,
    }
  }
  action doze(c: int): bool = all {
    SLEEPS,
    conns.get(c).pc == "line",
    not(mine(free, line, c)),
    not(asleep.contains(c)),
    asleep' = asleep.union(Set(c)),
    conns' = conns,
    pool(free, line),
    places' = places,
    sameRest,
  }
  // listener.rs:439-443 (WaiterPermit::drop), listener.rs:216-223 (Slots::leave). A waiter that unwinds in its eviction
  // is still in the line.
  action leaveLine(c: int): bool = {
    val x = conns.get(c)
    val roused = if (line.has(c)) asleep else Set()
    all {
      x.pc == "leave" or (SLEEPS and x.pc == "evict"),
      become(c, if (x.grant) { ...x, pc: "begin", grant: false, evicted: false }
        else ended(x, if (x.pc == "leave") 503 else 0)),
      pool(free, without(line, c)),
      places' = places + 1,
      asleep' = asleep.exclude(roused),
      sameRest,
    }
  }

  // listener.rs:659-671 (connection_with_permit), listener.rs:323-346 (Unkeyed::add), then listener.rs:242-258
  // (Deadlines::watch).
  action begin(c: int, address: int): bool = {
    val x = conns.get(c)
    val aged = items.select(i => conns.get(i).address == address and conns.get(i).old)
    val over = aged.length() - (PER_ADDRESS - 1)
    val drop = aged.indices().filter(i => i < over).map(i => aged[i])
    all {
      x.pc == "begin",
      conns' = conns.keys().mapBy(i => if (i == c) { ...x, pc: "head", address: address, timer: true }
        else if (drop.contains(i)) claimed(conns.get(i), "evict") else conns.get(i)),
      items' = items.select(i => not(drop.contains(i))).append(c),
      due' = due,
      samePool,
    }
  }

  // listener.rs:677-765 (handle_with), conn.rs:186-279 (read_head). Bytes that came before a shutdown or a close stay
  // readable.
  action readHead(c: int): bool = {
    val x = conns.get(c)
    all {
      x.pc == "head",
      x.sent > 0 or not(x.here) or x.cut,
      become(c, if (x.sent > 0) { ...x, pc: "auth", timer: true }
        else { ...over(x, 0), timer: false }),
      samePool,
      sameRest,
    }
  }

  // handler.rs:360-370 (Handler::authorize), listener.rs:380-382 (Unkeyed::keyed).
  action auth(c: int, good: bool): bool = {
    val x = conns.get(c)
    all {
      x.pc == "auth",
      become(c, if (good) { ...x, pc: "body", address: 0, old: false } else over(x, 401)),
      items' = if (good) without(items, c) else items,
      due' = due,
      samePool,
    }
  }

  // handler.rs:574-614 (Handler::read_body), conn.rs:600-612 (read_body_budgeted), listener.rs:272-274
  // (Deadlines::done). A short body gives a 400. handler.rs:372-378 (refuse_cut) looks at the socket after the key check,
  // where the deadline stays, and again after the deadline went.
  action readBody(c: int): bool = {
    val x = conns.get(c)
    val y = { ...x, timer: false }
    val refused = CUT_STOPS and x.cut
    all {
      x.pc == "body",
      x.sent == 2 or not(x.here) or x.cut,
      become(c, if (refused) over(x, 0) else if (x.sent == 2) { ...y, pc: "submit" } else over(y, 400)),
      samePool,
      sameRest,
    }
  }

  // handler/waiting.rs:195-201 (gone_in_submit). The queue asks it before it takes the job:
  // sched/batch_backend.rs:923-928 (check_submission), sched/batch_backend.rs:931-942 (enqueue_checked).
  action submit(c: int): bool = {
    val x = conns.get(c)
    val left = gone(x)
    all {
      x.pc == "submit",
      become(c, if (left) over(x, 0) else { ...x, pc: "wait", job: "run", missed: not(x.here) or x.cut }),
      samePool,
      sameRest,
    }
  }

  // handler/waiting.rs:170-176 (Handler::idle), handler/waiting.rs:179-190 (check_client). The job stops in
  // handler.rs:765-808 (do_post).
  action poll(c: int): bool = {
    val x = conns.get(c)
    all {
      x.pc == "wait",
      become(c, if (gone(x)) { ...over(x, 0), job: "stopped" } else { ...x, missed: not(x.here) or x.cut }),
      samePool,
      sameRest,
    }
  }
  // handler/waiting.rs:179-190. The last event. check_client looks at the client once in POLL_SECONDS, so it does not
  // look at each event.
  action finish(c: int, looks: bool): bool = {
    val x = conns.get(c)
    all {
      x.pc == "wait",
      become(c, if (looks and gone(x)) { ...over(x, 0), job: "stopped" }
        else { ...over(x, 200), job: "done", missed: x.missed or (looks and not(x.here)) }),
      samePool,
      sameRest,
    }
  }
  // handler/requests.rs:61-70 (Tracked::drop) and active_requests.rs:192-195 (Registration::drop) stop the job of a
  // handler that unwinds.
  action panic(c: int): bool = {
    val x = conns.get(c)
    all {
      FAILURES,
      x.pc == "wait",
      become(c, { ...over(x, 0), job: "stopped" }),
      samePool,
      sameRest,
    }
  }

  // listener.rs:411-421 (SlotPermit::drop): the entries, then the slot with listener.rs:225-229 (Slots::release).
  action clean(c: int): bool = {
    val x = conns.get(c)
    all {
      x.pc == "end",
      become(c, { ...x, pc: "release", address: 0, old: false, timer: false }),
      items' = without(items, c),
      due' = due,
      samePool,
    }
  }
  action release(c: int): bool = {
    val woken = asleep
    all {
      conns.get(c).pc == "release",
      become(c, ended(conns.get(c), 0)),
      pool(free + 1, line),
      places' = places,
      asleep' = asleep.exclude(woken),
      sameRest,
    }
  }

  // listener.rs:262-270 (Deadlines::expire): the http-deadlines thread.
  action expire(c: int): bool = all {
    conns.get(c).timer,
    conns' = conns.setBy(c, x => claimed({ ...x, timer: false }, "timer")),
    samePool,
    sameRest,
  }
  pure val CHECKED = Set("body", "submit", "wait") // the key check is over
  pure val COMPLETE = Set("submit", "wait") // the request is complete
  // Before the fix, the shutdown was a step after the one that took the entry. Now it is listener.rs:295-298 (cut),
  // under the lock.
  action lateCut(c: int): bool = {
    val x = conns.get(c)
    all {
      x.claim != "no",
      become(c, { ...x, claim: "no", cut: true,
        late: x.late or (x.claim == "evict" and CHECKED.contains(x.pc)) or (x.claim == "timer" and COMPLETE.contains(x.pc)) }),
      samePool,
      sameRest,
    }
  }
  // The time passes unkeyed_grace_seconds: listener.rs:323-346 (Unkeyed::add), listener.rs:349-378 (Unkeyed::for_room).
  action age(c: int): bool = all {
    items.has(c),
    not(conns.get(c).old),
    conns' = conns.setBy(c, x => { ...x, old: true }),
    samePool,
    sameRest,
  }

  // The client: send, more and hangUp. conn.rs:186-279 (read_head) and conn.rs:554-585 (client_gone) see it. Nothing
  // reads a byte or a close before read_head, so an earlier one is the same as one in "head". Bytes for a socket that
  // the server shut down get a reset, and the handler never reads them.
  pure val READING = Set("head", "auth", "body")
  action send(c: int, extra: bool): bool = {
    val x = conns.get(c)
    all {
      READING.contains(x.pc),
      x.here,
      not(x.cut),
      x.sent < 2,
      become(c, { ...x, sent: x.sent + 1, extra: extra and x.sent == 1 }),
      samePool,
      sameRest,
    }
  }
  // Bytes that come after the body stay in the socket, where the handler does not read them.
  action more(c: int): bool = {
    val x = conns.get(c)
    all {
      COMPLETE.contains(x.pc),
      x.here,
      not(x.cut),
      not(x.extra),
      become(c, { ...x, extra: true }),
      samePool,
      sameRest,
    }
  }
  action hangUp(c: int): bool = {
    val x = conns.get(c)
    all {
      READING.union(COMPLETE).contains(x.pc),
      x.here,
      not(x.cut),
      become(c, { ...x, here: false }),
      samePool,
      sameRest,
    }
  }

  action settled = all {
    due > N,
    CONNS.forall(c => conns.get(c).pc == "closed"),
    conns' = conns,
    samePool,
    sameRest,
  }

  // The steps that a thread of the server makes when it can.
  action thread(c: int): bool = {
    nondet good = Bool.oneOf()
    nondet address = ADDRESSES.oneOf()
    any {
      evict(c), take(c), leaveLine(c), begin(c, address), readHead(c), auth(c, good), readBody(c), submit(c), poll(c),
      clean(c), release(c), lateCut(c),
    }
  }
  // What disturbs a request. A random run takes each branch of step with the same chance, and this is one branch, so
  // more of its requests get a job. The picks have the names of those in step, because the replay reads them.
  action trouble = {
    nondet c = CONNS.oneOf()
    nondet spawned = Set(false).oneOf()
    nondet good = Set(false).oneOf()
    any {
      all { FAILURES, accept(spawned) }, auth(c, good), panic(c), giveUp(c), expire(c), age(c), hangUp(c), more(c),
    }
  }
  action step = any {
    {
      nondet c = CONNS.oneOf()
      nondet good = Set(true).oneOf()
      nondet address = ADDRESSES.oneOf()
      nondet looks = Bool.oneOf()
      any {
        evict(c), take(c), doze(c), leaveLine(c), begin(c, address), readHead(c), auth(c, good), readBody(c), submit(c),
        poll(c), finish(c, looks), clean(c), release(c), lateCut(c),
      }
    },
    {
      nondet spawned = Set(true).oneOf()
      accept(spawned)
    },
    {
      nondet c = CONNS.oneOf()
      nondet extra = Bool.oneOf()
      send(c, extra)
    },
    trouble,
    settled,
  }

  // Properties.
  def at(pcs: Set[str]): Set[int] = CONNS.filter(c => pcs.contains(conns.get(c).pc))

  /// Each slot is free or belongs to one connection.
  val slotsBalance = free + CONNS.filter(c => {
    val x = conns.get(c)
    (x.pc == "leave" and x.grant) or
      Set("begin", "head", "auth", "body", "submit", "wait", "end", "release").contains(x.pc)
  }).size() == CAP
  /// Each place of a waiter is free or belongs to one waiter, and the line has each waiter once, oldest first.
  val lineBalance = and {
    places + at(Set("evict", "room", "line", "leave")).size() == LINE,
    line.indices().map(i => line[i]) == at(Set("evict", "room", "line")),
    line.indices().forall(i => i == 0 or line[i - 1] < line[i]),
  }
  /// A free slot of a waiter stays its own until it takes it.
  val ownedSlotStays = owned.forall(w => mine(free, line, w))
  /// A waiter gives up only without a slot of its own.
  val noVainRefusal = CONNS.forall(c => not(conns.get(c).wronged))
  /// A waiter with a slot of its own takes no victim.
  val noVainEviction = CONNS.forall(c => not(conns.get(c).wasted))
  /// A waiter does not sleep on a slot of its own.
  val noLostWake = asleep.forall(w => not(mine(free, line, w)))
  /// An eviction never cuts a connection after its key check, and a deadline never cuts a complete request.
  val validNeverCut = CONNS.forall(c => not(conns.get(c).late))
  /// No job runs for a connection that the server cut.
  val cutRunsNoJob = CONNS.forall(c => not(conns.get(c).cut and conns.get(c).job == "run"))
  /// No route starts for a connection that the server cut.
  val cutRunsNoRoute = CONNS.forall(c => not(conns.get(c).cut and COMPLETE.contains(conns.get(c).pc)))
  /// The submit and each poll see a client that left, also behind unread bytes.
  val pollSeesClose = CONNS.forall(c => not(conns.get(c).missed))
  /// A connection with its key is no victim, and a complete request has no deadline.
  val checkedHasNoEntry = CONNS.forall(c => and {
    CHECKED.contains(conns.get(c).pc) implies not(items.has(c)),
    COMPLETE.contains(conns.get(c).pc) implies not(conns.get(c).timer),
  })
  /// A connection that ended has no entry, and its job does not run.
  val closedIsClean = at(Set("release", "closed")).forall(c =>
    not(items.has(c)) and not(conns.get(c).timer) and conns.get(c).job != "run")

  // Liveness, for temporal.py. The client, the time limits and the end of a job have no fairness.
  temporal fair = and {
    weakFair(thread(1), (conns, due, free, line, places, items)),
    weakFair(thread(2), (conns, due, free, line, places, items)),
    weakFair(thread(3), (conns, due, free, line, places, items)),
  }
  def lost(c: int): bool = conns.get(c).pc == "wait" and not(conns.get(c).here)
  def waits(c: int): bool = conns.get(c).pc == "line" and conns.get(c).evicted
  /// After the client left, its job stops.
  temporal lostClientStops = fair implies CONNS.forall(c => always(lost(c) implies eventually(not(lost(c)))))
  /// A waiter that took a victim gets a slot.
  temporal evictorGetsSlot = fair implies CONNS.forall(c => always(waits(c) implies eventually(not(waits(c)))))

  // Rare states that the traces must reach.
  def some(p: Conn => bool): bool = CONNS.exists(c => p(conns.get(c)))
  val witnessEvictorServed = not(some(x => x.pc == "leave" and x.evicted and x.grant))
  val witnessEvictorRefused = not(some(x => x.pc == "leave" and x.evicted and not(x.grant)))
  val witnessLineMoves = not(line.length() == 1 and free == 1 and at(Set("begin", "leave")).size() == 1)
  val witnessLaterWaits = not(line.length() == 2 and free == 1)
  val witnessAddressLimit = not(CONNS.exists(c => conns.get(c).cut and conns.get(c).timer and not(items.has(c))
    and conns.get(c).pc == "head" and not(some(x => x.evicted))))
  val witnessCutThenChecked = not(some(x => x.pc == "end" and x.cut and x.address == 0))
  val witnessCutShort = not(some(x => x.pc == "end" and x.cut and x.job == "none" and x.timer))
  val witnessHiddenClose = not(some(x => x.pc == "wait" and not(x.here) and x.extra))
  val witnessPlainClose = not(some(x => x.pc == "wait" and not(x.here) and not(x.extra)))
  val witnessLateSubmit = not(some(x => x.pc == "submit" and not(x.here)))
  val witnessLastServed = not(conns.get(N).pc == "end" and conns.get(N).reply == 200)
  val witnessShort = not(some(x => x.reply == 400))
  val witnessNoKey = not(some(x => x.reply == 401))
}
