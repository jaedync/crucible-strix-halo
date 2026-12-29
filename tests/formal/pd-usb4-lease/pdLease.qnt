// The prefill-decode (PD) ticket and the USB4 lane lease of Crucible, on two hosts:
//   the decoder host: the Rust scheduler (rust/crucible-server/src/sched/pd.rs) and the engine with pd::Receiver;
//   the producer host: the Rust program pd-prefill (pd.rs producer) and the engine with wire::Send.
//
// Citations are file:line at the syncCommit of fv.json. The .h files are in engine/serve/. pd.rs and batch.rs are in
// rust/crucible-server/src/sched/, and admit.rs is in rust/crucible-server/src/sched/batch/.
//
// One action is one segment that no other actor can cut: a section under Receiver::mutex_, one frame, one lane
// operation, or one engine command. The platform rules (P1 to P7 in README.md) have a live check in platform_probe.py.
module pdLease {
  // ---- Bounds. A pass covers only these sizes (README.md, "Bounds"). ----
  pure val TICKETS = Set("t1", "t2")
  pure val LANES = 2             // the code has 4 lanes in the same order; lane 1 here stands for lanes 1 to 3
  pure val BUDGET = 2            // the receiver budget in tickets of equal size (pd_native.h:22-32: 2 copies)
  pure val MAX_SENDS = 2         // transfers that reach the wire
  pure val MAX_FAULTS = 1        // a lane error, a deadline, a damaged leaf or a lost control link
  pure val MAX_RESTARTS = 0      // one host restarts alone
  pure val MAX_SWEEPS = 1        // expiry sweeps that remove something
  pure val MAX_REUSE = 1         // a cancelled ticket name is reserved again (the engine API allows it, pd.rs never does)
  pure val CLIENT_LEAVES = true  // a client can leave, or a budget of the submitter can end
  pure val MAX_REPLAYS = 1       // the producer sends a ticket a second time with no new reservation
  pure val RARE = 1              // the simulator takes a cancel, a fault or an expiry in one step of RARE; TLC tries all steps

  // ---- Fix switches. The values are the code at syncCommit. false for the first two is the code before the fix. ----
  // The lease has three states, Partial, Drained and Committed. Only Partial fences. Drained starts after the
  // digest check (pd_wire.h:848-852), not after the last read: a damaged leaf must still fence.
  // Lines: pd_usb4.h:21-25 and 91, pd_wire.h:646, 670 and 822.
  pure val FIX_DRAINED = true
  // A refused commit sends an authenticated refusal in frame 7 (pd_wire.h:652-661). The producer then knows that its
  // lanes are empty (pd_wire.h:669-672).
  pure val FIX_REFUSAL = true
  // A side that ends a transfer with no final frame, or that starts new, asks the other side before new work.
  // The code has no such question: finding F3 is open.
  pure val FIX_SETTLE = false

  // ---- Types ----
  type Cmd = { op: str, t: str }
  // The Rust side of the decoder. sub is the submitter of one job:
  // idle, wait (a Reserve is in the queue), backoff, granted (waits for the producer), remote (the producer works),
  // ready (the lease is on the job), open, done, local (ordinary prefill), gone (the client left).
  type Dec = {
    sub: str -> str,
    owed: str -> bool,           // Lease::outstanding (pd.rs:437)
    ctl: List[Cmd],              // Queue::control (pd.rs:416)
    route: bool,                 // Admission::fenced (pd.rs:391)
    permit: str,                 // the front of Queue::tickets (pd.rs:413)
  }
  type Promise = { gen: int, charge: int, exp: int }         // pd_native.h:244; gen 0 is no entry
  type Item = { a: int, gen: int, exp: int }                 // Ready (pd_native.h:174-181); a is the allocation, 0 is none
  type Last = { x: int, ok: bool }
  type Rcv = {
    promised: str -> Promise,    // promised_ (pd_native.h:245)
    gen: int,                    // generation_ (pd_native.h:246)
    staged: str -> Item,         // staged_ (pd_native.h:235)
    seen: str -> int,            // seen_ (pd_native.h:259): the expiry, 0 is no entry
    base: Item,                  // base_ (pd_native.h:236)
    credits: Set[int],           // credits_ (pd_native.h:247): weak references, by allocation
    reader: str -> int,          // the allocation that an open request or a prefix cache holds
                                 // (batch_prefix_cache.h:131, paged_pd_bridge.h:153)
    poisoned: bool,              // HostStreams::poisoned (pd_usb4.h:29)
    clock: int,                  // a counter that orders the expiry times
    last: Last,                  // FIX_SETTLE only: the last lease that this side took
    boot: bool,                  // FIX_SETTLE only: this side started and did not settle
  }
  // The transfer in Receiver::Loop. pc: idle, lookup, credit, ready, bindW, bindR, move, hash, commit, ack.
  type Rx = {
    pc: str, t: str, x: int, gen: int,
    next: int, held: int,        // loop locals (pd_native.h:350): the new allocation and the delta base
    w: int, rd: int,             // proofs written and read
    got: Set[int],               // lanes with their payload read
    bad: bool,                   // ghost until the digest check: a byte is not the byte that the producer sent
  }
  // The producer. pc: idle, prefill, geo, bindW, bindR, move, await.
  type Snd = {
    pc: str, t: str, x: int, w: int, rd: int, wrote: Set[int],
    poisoned: bool,
    last: int, suspect: bool, boot: bool,     // FIX_SETTLE only
  }
  type Unit = { x: int, k: str }              // a proof or the payload of one lane in one transfer
  type Net = {
    acc: int,                    // the last link that the listener accepted
    cut: Set[int],               // links that the network lost
    f6: int, f9: int,            // the transfer whose frame 6 or 9 waits for its reader
    f7: { x: int, v: str },      // frame 7: ok, no (FIX_REFUSAL) or none
    toR: int -> List[Unit], toP: int -> List[Unit],
  }
  // Ghosts and counters. No code reads them.
  type Gho = {
    sends: int, faults: int, restarts: int, sweeps: int, reuse: int, replays: int,
    sent: Set[str],              // tickets that went to the producer
    cancelled: Set[int],         // generations that Cancel ended
    committed: Set[int], claimed: Set[str],
    lateCredit: bool,            // the second section of Prepare refused an old generation, and the name has a new one
    lateCommit: bool,            // the commit refused an old generation, and the name has a new one
    twice: bool,                 // a second commit of one reservation, or a second claim of one ticket
    knownClean: Set[str],        // a side fenced although it had the proof that its lanes were empty
    damaged: bool,               // the digest check found a damaged leaf
    badStage: bool,              // a commit with a byte that is not from the producer
  }
  type State = { d: Dec, r: Rcv, q: Rx, p: Snd, n: Net, g: Gho }

  var d: Dec
  var r: Rcv
  var q: Rx
  var p: Snd
  var n: Net
  var g: Gho
  val s: State = { d: d, r: r, q: q, p: p, n: n, g: g }
  action become(x: State): bool = all { d' = x.d, r' = x.r, q' = x.q, p' = x.p, n' = x.n, g' = x.g }

  // ---- Constants ----
  pure val LANE_IDS = 0.to(LANES - 1)
  pure val NO_FRAME = { x: 0, v: "none" }
  pure val NO_PROMISE: Promise = { gen: 0, charge: 0, exp: 0 }
  pure val NO_ITEM: Item = { a: 0, gen: 0, exp: 0 }
  pure val RX0: Rx = { pc: "idle", t: "", x: 0, gen: 0, next: 0, held: 0, w: 0, rd: 0, got: Set(), bad: false }
  pure val SND0: Snd = { pc: "idle", t: "", x: 0, w: 0, rd: 0, wrote: Set(), poisoned: false, last: 0, suspect: false, boot: false }
  pure val RCV0: Rcv = {
    promised: TICKETS.mapBy(_ => NO_PROMISE), gen: 0, staged: TICKETS.mapBy(_ => NO_ITEM), seen: TICKETS.mapBy(_ => 0),
    base: NO_ITEM, credits: Set(), reader: TICKETS.mapBy(_ => 0), poisoned: false, clock: 1,
    last: { x: 0, ok: false }, boot: false }
  pure val P_ACTIVE = Set("geo", "bindW", "bindR", "move", "await")
  pure val P_LEASED = Set("bindW", "bindR", "move", "await")
  pure val R_LEASED = Set("bindW", "bindR", "move", "hash", "commit", "ack")

  // ---- Queries ----
  pure def allocs(x: State): Set[int] =     // allocations that a shared_ptr keeps alive
    Set(x.q.next, x.q.held, x.r.base.a)
      .union(TICKETS.map(t => x.r.staged.get(t).a)).union(TICKETS.map(t => x.r.reader.get(t))).exclude(Set(0))
  // Used (pd_native.h:251-258)
  pure def used(x: State): int =
    TICKETS.fold(0, (sum, t) => sum + x.r.promised.get(t).charge) + x.r.credits.intersect(allocs(x)).size()
  // The link of the producer has no reader on the other host (P2, P3): the receiver closed it, or the network lost it.
  pure def receiverLeft(x: State): bool = x.n.acc >= x.p.x and not(x.q.pc != "idle" and x.q.x == x.p.x)
  pure def producerLeft(x: State): bool = not(P_ACTIVE.contains(x.p.pc) and x.p.x == x.q.x)
  pure def lost(x: State, link: int): bool = x.n.cut.contains(link)
  pure def rAlone(x: State): bool = producerLeft(x) or lost(x, x.q.x)
  pure def pAlone(x: State): bool = receiverLeft(x) or lost(x, x.p.x)

  // ---- Code helpers, State to State ----
  // The submitter stops and its permit goes (pd.rs:542-545, 632-633). The lease goes later, in dropLease: another
  // submitter can push its Reserve between the two (pd.rs:1097-1117).
  pure def leaveTo(x: State, t: str, end: str): State =
    { ...x, d: { ...x.d, sub: x.d.sub.set(t, end), permit: if (x.d.permit == t) "" else x.d.permit } }
  // The signed status of the producer (pd.rs:1363-1377) at the submitter (pd.rs:739-771, 619-631, 1114-1117).
  pure def status(x: State, t: str, v: str): State =
    if (x.d.sub.get(t) != "remote") x                         // the submitter left, and the frame has no reader
    else if (v == "ready")
      { ...x, d: { ...x.d, sub: x.d.sub.set(t, "ready"), permit: if (x.d.permit == t) "" else x.d.permit } }
    else {
      val y = x.leaveTo(t, "local")
      if (v == "fenced") { ...y, d: { ...y.d, route: true } } else y
    }
  // ErasePromise (pd_native.h:264-269)
  pure def erasePromise(x: State, t: str, gen: int): State =
    if (x.r.promised.get(t).gen == gen and gen != 0) { ...x, r: { ...x.r, promised: x.r.promised.set(t, NO_PROMISE) } } else x

  pure def fencedClean(x: Gho, side: str): Gho = { ...x, knownClean: x.knownClean.union(Set(side)) }
  // A throw in the receiver: ~Lease (pd_usb4.h:89-93), then the catch in Loop (pd_native.h:416-425). The loop locals
  // go at the end of the iteration, and the control link closes (pd_wire.h:195-199).
  pure def rThrow(x: State): State = {
    val leased = R_LEASED.contains(x.q.pc)
    val drained = Set("commit", "ack").contains(x.q.pc)
    val poison = leased and not(drained and FIX_DRAINED)
    // Property 1, not the code: this side has no lease, or every digest passed. It knows that its lanes are empty.
    val knows = not(Set("bindW", "bindR", "move", "hash").contains(x.q.pc))
    val y = x.erasePromise(x.q.t, x.q.gen)
    { ...y, q: RX0, n: { ...y.n, f9: 0 },                     // a frame with no reader goes with its socket
      r: { ...y.r, poisoned: y.r.poisoned or poison },
      g: { ...y.g, knownClean: if (poison and knows and not(x.r.poisoned)) y.g.knownClean.union(Set("receiver")) else y.g.knownClean } }
  }
  // A throw in wire::Send: ~Lease, then the catch in Prefill (batch_session_prefill.h:41-49). InstallExport
  // (pd_native.h:65-68) gives the session the fence flag, so a fenced side reports "USB4 group fenced".
  pure def pThrow(x: State): State = {
    val leased = P_LEASED.contains(x.p.pc)
    val poison = leased and not(FIX_SETTLE)
    val fenced = x.p.poisoned or poison
    val y = { ...x, p: { ...SND0, poisoned: fenced, last: if (FIX_SETTLE) x.p.x else 0, suspect: FIX_SETTLE, boot: x.p.boot },
                    n: { ...x.n, f6: 0, f7: NO_FRAME },
                    g: if (fenced and not(leased) and not(x.p.poisoned)) x.g.fencedClean("producer") else x.g }
    y.status(x.p.t, if (fenced) "fenced" else "refused")
  }

  // ---- The decoder: submitter threads (pd.rs) ----
  // dispatch and submit_reserved (pd.rs:1005-1007, 548-571, 609-614), then Lease::wait pushes a Reserve (pd.rs:458-473).
  action submit(t: str): bool = all {
    d.sub.get(t) == "idle",
    d.permit == "",
    t == "t1" or d.sub.get("t1") != "idle" or g.reuse + g.restarts > 0,      // the names are symmetric: t1 goes first
    if (d.route) become({ ...s, d: { ...d, sub: d.sub.set(t, "local") } })
    else become({ ...s, d: { ...d, sub: d.sub.set(t, "wait"), permit: t, owed: d.owed.set(t, true),
                          ctl: d.ctl.append({ op: "reserve", t: t }) } }),
  }
  // pd.rs:487-495: no room, so the submitter asks again after 50 ms.
  action retry(t: str): bool = all {
    d.sub.get(t) == "backoff",
    become({ ...s, d: { ...d, sub: d.sub.set(t, "wait"), owed: d.owed.set(t, true), ctl: d.ctl.append({ op: "reserve", t: t }) } }),
  }
  // Drop of pd::Lease (pd.rs:525-535): an outstanding ticket gives a Cancel, always after its Reserve.
  action dropLease(t: str): bool = all {
    d.owed.get(t), Set("gone", "local").contains(d.sub.get(t)),
    become({ ...s, d: { ...d, owed: d.owed.set(t, false), ctl: d.ctl.append({ op: "cancel", t: t }) } }),
  }
  // The client leaves or a budget of the submitter ends (pd.rs:573-578, 1128-1131, 512-519; forget_job admit.rs:522-526).
  action leave(t: str): bool = all {
    CLIENT_LEAVES,
    Set("wait", "backoff", "granted", "remote", "ready").contains(d.sub.get(t)),
    become(s.leaveTo(t, "gone")),
  }
  // Not in pd.rs: each attempt has a new random ticket (pd.rs:1098-1100). ReserveTicket accepts the name again after a
  // cancel, and the generation guards that case (pd_native.h:263-269). tests/pd_native_test.cpp:538-557 does it.
  action reuse(t: str): bool = all {
    g.reuse < MAX_REUSE,
    Set("gone", "local").contains(d.sub.get(t)),
    r.gen > 0, not(d.owed.get(t)),
    d.ctl.select(c => c.t == t) == [],                       // each Reserve has its own reply channel (pd.rs:457)
    become({ ...s, d: { ...d, sub: d.sub.set(t, "idle") }, g: { ...g, reuse: g.reuse + 1 } }),
  }

  // ---- The decoder worker: one engine command at a time (batch.rs:840-889, batch_serve_loop.h:251-261) ----
  // ReserveTicket (pd_native.h:493-518) and the reply to the submitter (pd.rs:475-494, 934-939).
  pure def reserve(x: State, t: str): State = {
    val waits = x.d.sub.get(t) == "wait"
    val refused = if (waits) x.leaveTo(t, "local") else x
    // pd.rs:480-486: None ends the wait, and outstanding is false.
    val none = if (waits) { ...refused, d: { ...refused.d, owed: x.d.owed.set(t, false) } } else x
    val held = used(x)
    val baseIsFree = x.r.base.a != 0 and not(x.r.base.a.in(Set(x.q.held, x.q.next)
      .union(TICKETS.map(u => x.r.staged.get(u).a)).union(TICKETS.map(u => x.r.reader.get(u)))))
    val dropsBase = held + 1 > BUDGET and baseIsFree and held <= BUDGET
    val room = held + 1 <= BUDGET or dropsBase
    if (x.r.poisoned) { ...none, d: { ...none.d, route: true } }                       // pd_native.h:495
    else if (x.r.seen.get(t) != 0 or x.r.promised.get(t).gen != 0) none               // pd_native.h:500
    else if (not(room))                                                              // pd_native.h:503-512
      if (waits) { ...x, d: { ...x.d, sub: x.d.sub.set(t, "backoff"), owed: x.d.owed.set(t, false) } } else x
    else { ...x,                                                                     // pd_native.h:513
      d: if (waits) { ...x.d, sub: x.d.sub.set(t, "granted") } else x.d,
      r: { ...x.r, gen: x.r.gen + 1, clock: x.r.clock + 1, base: if (dropsBase) NO_ITEM else x.r.base,
           promised: x.r.promised.set(t, { gen: x.r.gen + 1, charge: 1, exp: x.r.clock }) } }
  }
  // Cancel (pd_native.h:519-527)
  pure def cancel(x: State, t: str): State = {
    val ready = x.r.staged.get(t)
    val gens = Set(x.r.promised.get(t).gen, ready.gen).exclude(Set(0))
    val y = { ...x, r: { ...x.r, promised: x.r.promised.set(t, NO_PROMISE) },
              g: { ...x.g, cancelled: x.g.cancelled.union(gens) } }
    if (ready.a == 0) y
    else { ...y, r: { ...y.r, base: if (y.r.base.a == ready.a) NO_ITEM else y.r.base,
                      staged: y.r.staged.set(t, NO_ITEM), seen: y.r.seen.set(t, 0) } }
  }
  action control = all {
    d.ctl.length() > 0,
    not(r.boot),
    val c = d.ctl.head()
    val x = { ...s, d: { ...d, ctl: d.ctl.tail() } }
    become(if (c.op == "reserve") x.reserve(c.t) else x.cancel(c.t)),
  }
  // Open: Claim (pd_native.h:541-565, batch_session_open.h:80-112), then Lease::claim (admit.rs:556-561, pd.rs:521-523).
  // A ticket that expired gives an ordinary local open (batch_session_open.h:102-109).
  pure def claim(x: State, t: str): State = {
    val ready = x.r.staged.get(t)
    if (ready.a == 0) x
    else { ...x,
      r: { ...x.r, reader: x.r.reader.set(t, ready.a), staged: x.r.staged.set(t, NO_ITEM),
           base: if (x.r.base.a == ready.a) { ...x.r.base, exp: 0 } else x.r.base },     // now + 60 s: before all others
      g: { ...x.g, claimed: x.g.claimed.union(Set(t)), twice: x.g.twice or x.g.claimed.contains(t) } }
  }
  action open(t: str): bool = all {
    d.sub.get(t) == "ready",                                 // controls of other tickets can still wait (batch.rs:886, 908-913)
    val y = s.claim(t)
    become({ ...y, d: { ...d, sub: d.sub.set(t, "open"), owed: d.owed.set(t, false) } }),
  }
  // A second open with a used ticket (pd_native.h:546-551).
  action reopen(t: str): bool = all { d.sub.get(t) == "open", become(s.claim(t)) }
  // The last holder releases the snapshot: the request ends, or the prefix cache that kept it drops it.
  action close(t: str): bool = all {
    d.sub.get(t) == "open",
    become({ ...s, d: { ...d, sub: d.sub.set(t, "done") }, r: { ...r, reader: r.reader.set(t, 0) } }),
  }
  // Sweep (pd_native.h:428-433, 445-451): time passes one of the expiry times, and all entries up to it go.
  val expiries = TICKETS.map(t => r.promised.get(t).exp).union(TICKETS.map(t => r.staged.get(t).exp))
    .union(TICKETS.map(t => r.seen.get(t))).exclude(Set(0)).union(if (r.base.a != 0) Set(r.base.exp) else Set())
  action sweep(now: int): bool = all {
      g.sweeps < MAX_SWEEPS,
      become({ ...s, g: { ...g, sweeps: g.sweeps + 1 }, r: { ...r,
        promised: TICKETS.mapBy(t => if (r.promised.get(t).exp <= now) NO_PROMISE else r.promised.get(t)),
        staged: TICKETS.mapBy(t => if (r.staged.get(t).exp <= now) NO_ITEM else r.staged.get(t)),
        seen: TICKETS.mapBy(t => if (r.seen.get(t) <= now) 0 else r.seen.get(t)),
        base: if (r.base.exp <= now) NO_ITEM else r.base } }),
  }

  // ---- The producer host: pd-prefill and its engine ----
  // exchange, prepare_authenticated and Open (pd.rs:773-806, 1313-1322; pd/control_link.rs:22-75, 136-163; batch_session_open.h:10-11). One request at a time.
  action exchange(t: str): bool = all {
    d.sub.get(t) == "granted", p.pc == "idle",
    not(p.suspect), not(p.boot),
    val y = { ...s, d: { ...d, sub: d.sub.set(t, "remote") }, g: { ...g, sent: g.sent.union(Set(t)) } }
    val fenced = p.poisoned
    if (fenced) become(y.status(t, "fenced"))
    else become({ ...y, p: { ...p, pc: "prefill", t: t } }),
  }
  // The same ticket again with no new reservation, as in tests/pd_native_test.cpp:1129-1137.
  action replay(t: str): bool = all {
    g.replays < MAX_REPLAYS, g.sent.contains(t), p.pc == "idle",
    not(p.poisoned), not(p.suspect), not(p.boot),
    become({ ...s, p: { ...p, pc: "prefill", t: t }, g: { ...g, replays: g.replays + 1 } }),
  }
  // pd.rs:1327-1332: between two chunks the producer sees that the submitter left.
  action pQuit = all {
    p.pc == "prefill", d.sub.get(p.t) != "remote",
    become({ ...s, p: { ...p, pc: "idle", t: "" } }),
  }
  // The last chunk: Publish and Send up to Get(6) (pd_native.h:138-167, pd_wire.h:904-919, 684-688).
  action pSend = all {
    p.pc == "prefill", g.sends < MAX_SENDS,
    become({ ...s, p: { ...p, pc: "geo", x: g.sends + 1 }, g: { ...g, sends: g.sends + 1 } }),
  }
  // Get(6), then Lease and the fence check of BindStreams (pd_wire.h:687-690, 788-789, 373).
  action pLease = all {
    p.pc == "geo", n.f6 == p.x,
    val x = { ...s, p: { ...p, pc: "bindW" }, n: { ...n, f6: 0 } }
    if (p.poisoned) become(x.pThrow()) else become(x),
  }
  // BindStreams writes each proof first (pd_wire.h:390-393).
  action pProofW = all {
    p.pc == "bindW",
    become({ ...s, p: { ...p, w: p.w + 1, pc: if (p.w + 1 == LANES) "bindR" else "bindW" },
                n: { ...n, toR: n.toR.setBy(p.w, l => l.append({ x: p.x, k: "proof" })) } }),
  }
  // Then it reads and checks each proof (pd_wire.h:394-402).
  action pProofR = all {
    p.pc == "bindR", n.toP.get(p.rd).length() > 0,
    val u = n.toP.get(p.rd).head()
    val x = { ...s, n: { ...n, toP: n.toP.setBy(p.rd, l => l.tail()) } }
    val pOwn = u == { x: p.x, k: "proof" }
    if (pOwn) become({ ...x, p: { ...p, rd: p.rd + 1, pc: if (p.rd + 1 == LANES) "move" else "bindR" } })
    else become(x.pThrow()),
  }
  // One thread for each lane writes the payload (pd_wire.h:730-741). After the last lane come frame 9 (pd_wire.h:810-815)
  // and Get(7) (pd_wire.h:668).
  action pData(l: int): bool = all {
    p.pc == "move", not(p.wrote.contains(l)),
    val all_ = p.wrote.union(Set(l))
    val last = all_ == LANE_IDS
    become({ ...s, p: { ...p, wrote: all_, pc: if (last) "await" else "move" },
                n: { ...n, f9: if (last and not(pAlone(s))) p.x else n.f9,
                           toR: n.toR.setBy(l, v => v.append({ x: p.x, k: "data" })) } }),
  }
  // Frame 7 is there: the lease ends as Committed or Drained (pd_wire.h:667-675). The prompt closes, and the status is
  // READY, TRANSFER_FAILED, or REFUSED (pd.rs:1358-1377).
  action pDone = all {
    p.pc == "await", n.f7.x == p.x,
    val x = { ...s, n: { ...n, f7: NO_FRAME } }
    val fence7 = p.poisoned                                  // frame 7 says that the lanes are empty, also in a refusal
    val y = { ...x, p: { ...SND0, poisoned: fence7 },
                    g: if (fence7 and not(p.poisoned)) g.fencedClean("producer") else g }
    become(y.status(p.t, if (n.f7.v == "ok") "ready" else "refused")),
  }
  // The other host left and the frame or the lane byte that this side needs is not there (P2, P4; pd_usb4.h:113-120,
  // pd_wire.h:294). In move a write can also find a full buffer and see the closed control link.
  action pSeesEnd = all {
    P_ACTIVE.contains(p.pc), pAlone(s),
    or { p.pc == "geo" and n.f6 != p.x, p.pc == "bindR" and n.toP.get(p.rd).length() == 0,
         p.pc == "move", p.pc == "await" and n.f7.x != p.x },
    become(s.pThrow()),
  }
  // The listener is busy with an old transfer for longer than the handshake time (pd_wire.h:186-189, 318-333). The
  // producer took no lane.
  action pNoAccept = all {
    p.pc == "geo", n.acc < p.x,
    become(s.pThrow()),
  }
  // A lane error, the deadline or another local error of the producer (pd_usb4.h:102-121, pd_wire.h:200-204, 376-377).
  action pFault = all {
    P_ACTIVE.contains(p.pc), g.faults < MAX_FAULTS,
    become({ ...s, g: { ...g, faults: g.faults + 1 } }.pThrow()),
  }

  // ---- The decoder engine: Receiver::Loop (pd_native.h:348-427) ----
  // Accept, Authenticate and frame 8 (pd_wire.h:885-898). A link in the backlog waits for the loop.
  action rAccept = all {
    q.pc == "idle", p.pc == "geo", p.x > n.acc, not(lost(s, p.x)),
    become({ ...s, q: { ...RX0, pc: "lookup", t: p.t, x: p.x }, n: { ...n, acc: p.x } }),
  }
  // Prepare, first section under mutex_ (pd_native.h:272-277)
  action rLookup = all {
    q.pc == "lookup",
    val promise = r.promised.get(q.t)
    if (promise.gen == 0) become(s.rThrow())
    else become({ ...s, q: { ...q, pc: "credit", gen: promise.gen } }),
  }
  // Prepare, second section (pd_native.h:320-328), and the delta base (pd_native.h:361-364)
  action rCredit = all {
    q.pc == "credit",
    val sameCredit = r.promised.get(q.t).gen == q.gen
    if (sameCredit)
      become({ ...s, q: { ...q, pc: "ready", next: q.x, held: r.base.a },
                  r: { ...r, credits: r.credits.union(Set(q.x)), promised: r.promised.setBy(q.t, c => { ...c, charge: 0 }) } })
    else become({ ...s, g: { ...g, lateCredit: g.lateCredit or r.promised.get(q.t).gen != 0 } }.rThrow()),
  }
  // Get(5) and Put(6), then Lease and the fence check (pd_wire.h:692-704, 788-789, 373). A send on a link that the
  // other host closed can pass or fail (P1).
  action rLease(sent: bool): bool = all {
    q.pc == "ready", sent or rAlone(s),
    val x = { ...s, q: { ...q, pc: "bindW" }, r: { ...r, last: if (FIX_SETTLE) { x: q.x, ok: false } else r.last },
                    n: { ...n, f6: if (rAlone(s)) n.f6 else q.x } }
    if (not(sent)) become(s.rThrow())
    else if (r.poisoned) become(x.rThrow())
    else become(x),
  }
  action rProofW = all {
    q.pc == "bindW",
    become({ ...s, q: { ...q, w: q.w + 1, pc: if (q.w + 1 == LANES) "bindR" else "bindW" },
                n: { ...n, toP: n.toP.setBy(q.w, l => l.append({ x: q.x, k: "proof" })) } }),
  }
  action rProofR = all {
    q.pc == "bindR", n.toR.get(q.rd).length() > 0,
    val u = n.toR.get(q.rd).head()
    val x = { ...s, n: { ...n, toR: n.toR.setBy(q.rd, l => l.tail()) } }
    val rOwn = u == { x: q.x, k: "proof" }
    if (rOwn) become({ ...x, q: { ...q, rd: q.rd + 1, pc: if (q.rd + 1 == LANES) "move" else "bindR" } })
    else become(x.rThrow()),
  }
  // One thread for each lane reads the payload (pd_wire.h:730-741). A damaged leaf shows only at the digest check.
  action rData(l: int, damaged: bool): bool = all {
    q.pc == "move", not(q.got.contains(l)), n.toR.get(l).length() > 0,
    damaged implies g.faults < MAX_FAULTS,
    val u = n.toR.get(l).head()
    val all_ = q.got.union(Set(l))
    become({ ...s, q: { ...q, got: all_, bad: q.bad or damaged or u != { x: q.x, k: "data" },
                          pc: if (all_ == LANE_IDS) "hash" else "move" },
                n: { ...n, toR: n.toR.setBy(l, v => v.tail()) },
                g: if (damaged) { ...g, faults: g.faults + 1 } else g }),
  }
  // Get(9) and the digest check of each block (pd_wire.h:816-819, 848-853)
  action rHash = all {
    q.pc == "hash", n.f9 == q.x,
    val x = { ...s, n: { ...n, f9: 0 } }
    val passes = not(q.bad)
    if (passes) become({ ...x, q: { ...q, pc: "commit" }, r: { ...r, last: { ...r.last, ok: FIX_SETTLE } } })
    else become({ ...x, g: { ...g, damaged: true } }.rThrow()),
  }
  // The commit callback under mutex_ (pd_native.h:399-413, called at pd_wire.h:649-651)
  action rCommit = all {
    q.pc == "commit",
    val sameCommit = r.promised.get(q.t).gen == q.gen
    if (sameCommit) {
      val ready = { a: q.next, gen: q.gen, exp: r.clock }
      val y = s.erasePromise(q.t, q.gen)
      become({ ...y, q: { ...q, pc: "ack", next: 0, held: 0 },
        r: { ...y.r, staged: r.staged.set(q.t, ready), seen: r.seen.set(q.t, r.clock), base: ready, clock: r.clock + 1 },
        g: { ...g, committed: g.committed.union(Set(q.gen)), twice: g.twice or g.committed.contains(q.gen),
                   badStage: g.badStage or q.bad } })
    } else {
      // "PD credit cancelled" (pd_native.h:409). FIX_REFUSAL sends the refusal before the throw (pd_wire.h:652-661).
      val refusal = if (FIX_REFUSAL and not(rAlone(s))) { x: q.x, v: "no" } else n.f7
      become({ ...s, n: { ...n, f7: refusal }, g: { ...g, lateCommit: g.lateCommit or r.promised.get(q.t).gen != 0 } }.rThrow())
    },
  }
  // Put(7), then Committed (pd_wire.h:662-664). The send can pass although the producer left (P1).
  action rAck(sent: bool): bool = all {
    q.pc == "ack", sent or rAlone(s),
    if (sent) become({ ...s, q: RX0, n: { ...n, f7: if (rAlone(s)) n.f7 else { x: q.x, v: "ok" } } })
    else become(s.rThrow()),
  }
  // The other host left and the lane byte or frame that this side needs is not there (P2, P4).
  action rSeesEnd = all {
    rAlone(s),
    or { q.pc == "bindR" and n.toR.get(q.rd).length() == 0,
         q.pc == "move" and LANE_IDS.exists(l => not(q.got.contains(l)) and n.toR.get(l).length() == 0),
         q.pc == "hash" and n.f9 != q.x },
    become(s.rThrow()),
  }
  // A lane error, the deadline or another local error of the receiver. At commit it is Check (pd_wire.h:647).
  action rFault = all {
    R_LEASED.union(Set("ready")).contains(q.pc), g.faults < MAX_FAULTS,
    become({ ...s, g: { ...g, faults: g.faults + 1 } }.rThrow()),
  }

  // ---- The platform ----
  // The network loses the control link. Frames that wait for their reader can be lost with it.
  action cutLink(drop: bool): bool = all {
    P_ACTIVE.contains(p.pc), n.acc == p.x, not(lost(s, p.x)), g.faults < MAX_FAULTS,
    val m = { ...n, cut: n.cut.union(Set(p.x)) }
    become({ ...s, g: { ...g, faults: g.faults + 1 },
                n: if (drop) { ...m, f6: 0, f9: 0, f7: NO_FRAME } else m }),
  }
  // One host restarts alone. docs/PREFILL_DECODE.md:177 tells the operator to stop both and to open fresh endpoints, so
  // this is the operator error that pd_native.h:494 allows for. The worst case: unread bytes stay in the lanes.
  action restartProducer = all {
    g.restarts < MAX_RESTARTS,
    val y = { ...s, g: { ...g, restarts: g.restarts + 1 }, p: { ...SND0, boot: FIX_SETTLE } }
    become(if (p.t != "") y.status(p.t, "refused") else y),
  }
  action restartDecoder = all {
    g.restarts < MAX_RESTARTS,
    become({ ...s, q: RX0, g: { ...g, restarts: g.restarts + 1 },
      r: { ...RCV0, gen: r.gen, clock: r.clock, boot: FIX_SETTLE },
      d: { sub: TICKETS.mapBy(t => if (d.sub.get(t) == "idle") "idle" else "gone"), owed: TICKETS.mapBy(_ => false),
           ctl: [], route: false, permit: "" } }),
  }
  // FIX_SETTLE: a signed question between transfers. The receiver answers from its own record.
  action settle = all {
    FIX_SETTLE, p.pc == "idle", q.pc == "idle",
    p.suspect or p.boot or r.boot,
    val unsettled = p.suspect and not(p.boot)
    val dirty = if (p.boot and r.boot) false
                else if (r.boot) unsettled
                else unsettled and r.last.x == p.last and not(r.last.ok)
    val fenced = dirty or p.poisoned or r.poisoned
    become({ ...s, p: { ...p, poisoned: fenced, suspect: false, boot: false }, r: { ...r, poisoned: fenced, boot: false } }),
  }
  // Nothing is left to do: a stutter step, so that TLC reports only real deadlocks.
  action rest = all {
    p.pc == "idle", q.pc == "idle", d.ctl == [],
    TICKETS.forall(t => Set("done", "gone", "local").contains(d.sub.get(t)) and not(d.owed.get(t))),
    become(s),
  }

  action init = all {
    d' = { sub: TICKETS.mapBy(_ => "idle"), owed: TICKETS.mapBy(_ => false), ctl: [], route: false, permit: "" },
    r' = RCV0, q' = RX0, p' = SND0,
    n' = { acc: 0, cut: Set(), f6: 0, f9: 0, f7: NO_FRAME,
           toR: LANE_IDS.mapBy(_ => []), toP: LANE_IDS.mapBy(_ => []) },
    g' = { sends: 0, faults: 0, restarts: 0, sweeps: 0, reuse: 0, replays: 0, sent: Set(), cancelled: Set(),
           committed: Set(), claimed: Set(), lateCredit: false, lateCommit: false, twice: false, knownClean: Set(), damaged: false, badStage: false },
  }
  action common = any {
    nondet t = TICKETS.oneOf()
    any { submit(t), retry(t), dropLease(t), open(t), reopen(t), close(t), exchange(t) },
    control, pQuit, pSend, pLease, pProofW, pProofR, pDone, pSeesEnd,
    rAccept, rLookup, rCredit, rProofW, rProofR, rHash, rCommit, rSeesEnd,
    nondet l = LANE_IDS.oneOf()
    any { pData(l), rData(l, false) },
    nondet sent = Set(false, true).oneOf()
    any { rLease(sent), rAck(sent) },
    settle, rest,
  }
  action rare = any {
    nondet t = TICKETS.oneOf()
    any { leave(t), reuse(t), replay(t) },
    pNoAccept, pFault, rFault,
    nondet now = expiries.oneOf()
    sweep(now),
    nondet l = LANE_IDS.oneOf()
    rData(l, true),
    nondet drop = Set(false, true).oneOf()
    cutLink(drop),
    restartProducer, restartDecoder,
  }
  action step = {
    nondet roll = 1.to(RARE).oneOf()
    any { common, all { roll == RARE, rare } }
  }

  // ---- The five properties of the audit ----
  // 1. A side fences its lanes only when unread or unknown bytes can stay in them. The receiver knows that they are
  //    empty after the digest check. The producer knows it only from frame 7.
  val lanePoisonOnlyWhenDirty = g.knownClean == Set()
  // 2. A reservation commits at most one time, and a ticket is claimed at most one time.
  val atMostOnceCommitAndClaim = not(g.twice)
  // 3. The credit that the code counts is the sum of the live tickets: one for each reservation that has no
  //    allocation, and one for each allocation that something still holds.
  val creditConservation = {
    val open_ = TICKETS.filter(t => r.promised.get(t).gen != 0 and
      not(q.next != 0 and q.t == t and q.gen == r.promised.get(t).gen))
    used(s) == open_.size() + allocs(s).size()
  }
  // 4. A cancelled reservation is never in the ready map.
  val noCancelledStaged = TICKETS.forall(t => r.staged.get(t).a != 0 implies not(g.cancelled.contains(r.staged.get(t).gen)))
  // 5. When no transfer runs and no side has an open question, the two fence flags are equal.
  val quiet = not(P_ACTIVE.contains(p.pc)) and q.pc == "idle" and not(p.suspect) and not(p.boot) and not(r.boot)
  val fenceAgreementAtQuiescence = quiet implies p.poisoned == r.poisoned

  // ---- More properties of the protocol ----
  // 6. Bytes that stay in a lane after a transfer have a fence on at least one side. In the code as it is, a restart
  //    clears the flag, and then only the lane proofs protect the next transfer (property 7). FIX_SETTLE must hold it.
  val dirtyLanesAreFenced = {
    val dirty = LANE_IDS.exists(l => n.toR.get(l).length() > 0 or n.toP.get(l).length() > 0)
    quiet and dirty and (g.restarts == 0 or FIX_SETTLE) implies p.poisoned or r.poisoned
  }
  // 7. A committed snapshot has only the bytes that the producer sent in the same transfer.
  val stagedBytesAreVerified = not(g.badStage)
  // 8. No payload moves on lanes that a side fenced.
  val noPayloadOnFencedLanes =
    not(r.poisoned and Set("bindR", "move", "hash", "commit", "ack").contains(q.pc)) and
    not(p.poisoned and Set("bindR", "move", "await").contains(p.pc))
  // 9. The credit never exceeds the budget. pd_native.h:503 subtracts without a sign.
  val creditWithinBudget = used(s) <= BUDGET
  // 10. When nothing runs, no reservation and no staged snapshot stays without an owner.
  val noOrphanTicket = {
    val still = p.pc == "idle" and q.pc == "idle" and d.ctl == [] and
      TICKETS.forall(t => Set("idle", "open", "done", "local", "gone").contains(d.sub.get(t)) and not(d.owed.get(t)))
    still implies TICKETS.forall(t => r.promised.get(t).gen == 0 and r.staged.get(t).a == 0)
  }
  // 11. With no fault and no restart, remote prefill stays on: a client that leaves is not a fault.
  val cancelNeverFencesRoute = d.route implies g.faults + g.restarts > 0

  // ---- Witnesses for the conformance traces: each says that a branch never runs ----
  val wClaim = not(g.claimed.size() == 1 and g.replays == 0 and g.sweeps == 0)
  val wTwoClaims = not(g.claimed == TICKETS)
  val wCancelBeforeLease = not(g.cancelled != Set() and g.sends == 1 and n.acc == 1 and q.pc == "idle" and p.pc == "idle" and not(r.poisoned) and g.committed == Set() and g.sweeps == 0 and g.faults == 0)
  val wCancelBeforeDrain = not(g.cancelled != Set() and q.pc == "move" and q.got == Set() and g.sweeps == 0 and g.faults == 0)
  val wRefusedCommit = not(g.cancelled != Set() and n.f7.v == "no" and g.faults == 0 and g.sweeps == 0)
  val wRefusedThenClaim = not(g.cancelled != Set() and g.claimed != Set() and g.sends == 2 and g.committed.size() == 1 and g.replays == 0 and g.faults == 0 and g.sweeps == 0 and quiet)
  val wLostRefusal = not(quiet and p.poisoned and not(r.poisoned) and g.committed == Set() and g.cancelled != Set() and n.cut != Set())
  val wLostAckThenReserve = not(quiet and p.poisoned and not(r.poisoned) and g.committed != Set() and r.gen == 2 and r.promised.get("t2").gen == 2)
  val wLostAckOneFence = not(quiet and p.poisoned and not(r.poisoned) and g.committed != Set())
  val wOneSidedLease = not(quiet and r.poisoned and not(p.poisoned) and g.committed == Set())
  val wDamaged = not(quiet and g.damaged)
  val wSweepPromise = not(g.sweeps == 1 and q.pc == "commit" and r.promised.get(q.t).gen == 0 and g.cancelled == Set())
  val wSweepStaged = not(g.sweeps == 1 and g.committed != Set() and d.sub.get("t1") == "open" and r.reader.get("t1") == 0)
  // The commit refused an old generation, and the new reservation of the same name is still there.
  val wGenerationGuard = not(g.lateCommit and q.pc == "idle" and g.sent == Set("t1") and g.sends == 1 and g.committed == Set() and
    r.promised.get("t1").gen > 1 and g.faults == 0 and g.sweeps == 0)
  val wPrepareGuard = not(g.lateCredit)
  val wBackoff = not(d.sub.get("t2") == "backoff" or d.sub.get("t1") == "backoff")
  val wFencedOpen = not(d.route and p.poisoned and not(r.poisoned) and d.permit == "" and g.sent.size() == 2)
  val wFencedReserve = not(d.route and g.sent.size() == 1 and r.poisoned and not(p.poisoned))
  val wReplayRefused = not(g.replays == 1 and g.committed != Set() and g.sends == 2 and q.pc == "idle" and p.pc == "idle")
}
