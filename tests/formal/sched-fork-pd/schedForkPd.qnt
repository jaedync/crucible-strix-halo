// The batch scheduler of crucible-server: slot admission, n > 1 forks, think-cap appends, LIFO pauses with their
// resumes, and the PD retry. The model follows the worker phases of Batch::work_once (batch.rs). HTTP handler
// steps, time and the PD helper thread can run between two phases. Each engine command is one atomic step: the worker
// waits for its batch_end before it goes on (command.rs:531-607).
//
// Code citations are <file>:<line> at the syncCommit of fv.json. The files are in rust/crucible-server/src/sched/, and
// admit.rs, command.rs, dispatch.rs, events.rs and stage.rs are in its batch/ folder. Engine citations name
// engine/serve/<file>:<line> (qwen4_kv_pool.h is in engine/runtime/). The whole state is one record, so that the code helpers are pure functions that the actions
// chain in the order of the code.
module schedForkPd {
  // ---- Bounds. A pass covers only these sizes (README.md, "Bounds"). ----
  pure val CONFIG = "pool"       // "pool" | "append" | "kept" | "classes" | "pd" | "pdslot" | "prefix" | "banks" | "three" | "groups" | "resume" | "choices" | "implicit" | "implicitpair" | "softanswer"
  pure val MAX_BUSY = 1          // kv_pool_busy refusals
  pure val MAX_PEND = 1          // constraint_pending refusals
  pure val MAX_PAUSES = 1        // LIFO pauses
  pure val MAX_CANCELS = 1       // clients that leave
  pure val MAX_TICKS = 1         // steps of the clock
  pure val MAX_STOPS = 0         // answers that end before max_tokens
  pure val MAX_READS = 1         // disk reads that still run at a poll
  pure val MAX_CLEARS = 1        // thoughts that close at or below the cap
  pure val MAX_FULL = 0          // constraint_busy refusals (the compile queue is full)
  pure val MAX_RESERVES = 0      // requests that reserve their ID some time before they enter the queue
  pure val MAX_API = 0           // POST /v1/requests/{id}/cancel calls that find their request
  pure val MAX_SLOW = 0          // clients that keep a full output queue for OUTPUT_TIMEOUT
  pure val MAX_PARTS = 0         // prefill chunks that end before the prompt does
  pure val MAX_DEAD = 0          // leases that end because their grammar has no legal token (constraint_dead_end)
  // true: an API cancel sets its flag, reads the job list and stops each job in steps. false: one step (for the traces).
  pure val API_STEPS = true

  // ---- Fix switches. Each value is the code at syncCommit. 0 is the code of v0.57.0 (commit 8cb5bf2). ----
  // F1: 1: a grammar wait ends at the first open that the engine does not refuse for the grammar.
  pure val FIX_COMPILE_CLOCK = 1
  // F2: a full compile queue is a grammar wait. 1: for a resumed job. 2: for a continuation too. 3: for a sibling too.
  pure val FIX_FULL_QUEUE = 3
  // F3: 1: a continuation whose grammar compiles gives its slot back to kept. 2: and it opens again only after its backoff.
  pure val FIX_KEPT_SLOT = 2
  // F4: 1: the siblings of a paused leader with no output wait. 2: and its resume announces them (fork_children).
  pure val FIX_PAUSED_LEADER = 2
  // F5: 1: paused_epoch counts the leases that end in the same pass, and the pool stays blocked after that pass.
  pure val FIX_PAUSE_EPOCH = 1
  // F6: 1: a continuation does not need room under the admission limit.
  pure val FIX_ANSWER_LIMIT = 1
  // F9: 1: a dead end of an implicit grammar takes only the grammar away. 0 is the code before commit 8fbe702.
  pure val FIX_DEAD_END = 1

  // ---- Constants of the code (seconds) ----
  pure val COMPILE_POLL = 0      // 0.02 s, constraint.rs COMPILE_POLL_SECONDS: over after any tick (compare with <=)
  pure val COMPILE_WAIT = 120    // constraint.rs COMPILE_WAIT_SECONDS
  pure val IMPLICIT_WAIT = 1     // constraint.rs IMPLICIT_WAIT_SECONDS
  pure val KEEP = 2              // batch.rs:45 KEEP_SECONDS
  pure val OUTPUT_TIMEOUT = 30   // batch.rs:450 output_timeout
  pure val STAGE_BOUND = 60      // stage.rs:179-182 read_bound_of with stage_wait_seconds 30
  pure val STAGE_REFRESH = 20    // batch.rs:58 STAGE_REFRESH_SECONDS
  pure val STAGE_MIN = 5         // stage_min_tokens (batch.rs:51, 372)
  pure val PART = 2              // the rows of a prefill chunk that ends before the prompt does

  type JobId = str
  type Attr = {
    prompt: int, max: int, cap: int,      // tokens; cap 0 is no think cap
    tenant: str, mode: str,               // mode joins spec, exact, ablate, route, rope, addons (prefix_admission.rs:58-66)
    ids: int,                             // the same number is the same prompt
    constr: bool,                         // has a grammar
    soft: bool,                           // the client did not ask for the grammar (structured/implicit.rs)
    after: JobId, leader: JobId,          // continuation of, sibling of
    banks: int,                           // loop banks (job.rs loop_banks_needed)
    hint: bool,                           // the PD router set pd_threshold (pd.rs dispatch)
  }
  pure val PLAIN: Attr = { prompt: 4, max: 2, cap: 0, tenant: "a", mode: "m", ids: 1, constr: false, soft: false, after: "", leader: "",
                           banks: 0, hint: false }
  pure val LEADER: Attr = { ...PLAIN, max: 3, cap: 2 }
  // The answer phase: the old prompt, the two tokens to the cap, and one close token.
  pure val FOLLOW: Attr = { ...PLAIN, prompt: 7, ids: 2, constr: true, after: "L" }

  type Cfg = {
    jobs: JobId -> Attr,
    slots: List[int],         // the class of each engine slot, ascending
    banks: int,               // engine loop banks; 0 is a stock engine
    hold: bool,               // the engine stops at pause_at and has append (batched_serve.h:395 ready.append)
    pool: bool,               // a paged KV pool: busy refusals and LIFO pauses
    grid: bool,               // prefix_grid is set (prefix_admission.rs:83)
    disk: bool,               // state_disk (stage.rs)
    maxAppends: int,          // Shared::jobs.maxsize()
    limit: int,               // Admission::limit
    ticks: Set[int],          // the steps of the clock (seconds): each one passes a limit that this configuration can meet
  }
  pure val CFG: Cfg =
    if (CONFIG == "pool") {
      jobs: Map("L" -> LEADER, "S" -> { ...PLAIN, leader: "L" }, "F" -> FOLLOW, "X" -> { ...PLAIN, tenant: "b" }),
      slots: [8, 8], banks: 0, hold: true, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(31) }
    else if (CONFIG == "append") {
      // Two continuations of one held job, and an admission limit that can refuse a fallback.
      jobs: Map("L" -> LEADER, "F" -> FOLLOW, "G" -> FOLLOW, "X" -> { ...PLAIN, prompt: 6 }),
      slots: [8, 8], banks: 0, hold: true, pool: true, grid: false, disk: false, maxAppends: 2, limit: 12, ticks: Set(31) }
    else if (CONFIG == "kept") {
      // A continuation, a decoder and a third request on three slots.
      jobs: Map("L" -> LEADER, "F" -> FOLLOW, "X" -> { ...PLAIN, max: 3, ids: 3 }, "Y" -> { ...PLAIN, ids: 4 }),
      slots: [8, 8, 8], banks: 0, hold: true, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1, 3) }
    else if (CONFIG == "banks") {
      // No engine of today is like this: a KV pool that pauses and loop banks together (README.md, "Precondition").
      jobs: Map("X" -> { ...PLAIN, prompt: 12, constr: true, banks: 1 }, "Y" -> { ...PLAIN, ids: 3, banks: 1 }, "Z" -> { ...PLAIN, ids: 4 }),
      slots: [8, 16], banks: 1, hold: false, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1) }
    else if (CONFIG == "classes") {
      // An engine without a pool: two slot classes and loop banks. The answer does not fit a thought in the small slot.
      jobs: Map("L" -> { ...LEADER, banks: 1 }, "F" -> { ...FOLLOW, max: 4, banks: 1 }, "X" -> { ...PLAIN, prompt: 12, ids: 3 },
                "Y" -> { ...PLAIN, ids: 4, banks: 1 }),
      slots: [8, 16], banks: 1, hold: true, pool: false, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1, 3) }
    else if (CONFIG == "groups") {
      // A group (n = 2) forks while another slot is kept for an answer. The free slot is larger than both.
      jobs: Map("L" -> LEADER, "F" -> { ...FOLLOW, constr: false }, "M" -> { ...PLAIN, ids: 3 }, "S" -> { ...PLAIN, ids: 3, leader: "M" }),
      slots: [8, 8, 16], banks: 0, hold: false, pool: false, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1, 3) }
    else if (CONFIG == "choices") {
      // Two choices of one reply with a grammar, and another request. A sibling can open long after the first token of L.
      jobs: Map("L" -> { ...PLAIN, constr: true }, "S" -> { ...PLAIN, constr: true, leader: "L" }, "X" -> { ...PLAIN, ids: 3 }),
      slots: [8, 8], banks: 0, hold: false, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1) }
    else if (CONFIG == "implicit") {
      // Two requests with a grammar that the server added, and a request without one. The ticks pass the backoff or IMPLICIT_WAIT.
      jobs: Map("X" -> { ...PLAIN, max: 3, constr: true, soft: true }, "Y" -> { ...PLAIN, ids: 3, constr: true, soft: true }, "Z" -> { ...PLAIN, ids: 4 }),
      slots: [8, 8], banks: 0, hold: false, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1, 2) }
    else if (CONFIG == "implicitpair") {
      // Three decodes with implicit grammars on three slots: two of them can wait after a pause at the same time.
      jobs: Map("X" -> { ...PLAIN, constr: true, soft: true }, "Y" -> { ...PLAIN, max: 3, ids: 3, constr: true, soft: true }, "Z" -> { ...PLAIN, max: 3, ids: 4, constr: true, soft: true }),
      slots: [8, 8, 8], banks: 0, hold: false, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(2) }
    else if (CONFIG == "softanswer") {
      // A group with a think cap and its answer. The server added the grammar of all three.
      jobs: Map("L" -> { ...LEADER, constr: true, soft: true }, "S" -> { ...PLAIN, constr: true, soft: true, leader: "L" }, "F" -> { ...FOLLOW, soft: true }),
      slots: [8, 8], banks: 0, hold: true, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(2, 31) }
    else if (CONFIG == "three") {
      // Three decodes: one lease can end in the pass that pauses another one, and two jobs can wait at the same time.
      jobs: Map("X" -> { ...PLAIN, max: 3 }, "Y" -> { ...PLAIN, ids: 3 }, "Z" -> { ...PLAIN, max: 3, ids: 4 }),
      slots: [8, 8, 8], banks: 0, hold: false, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1) }
    else if (CONFIG == "pd" or CONFIG == "pdslot") {
      // A long prompt with a warm estimate that turns out wrong. "pdslot": both requests want the only slot.
      jobs: Map("P" -> { ...PLAIN, prompt: 6, constr: true, hint: true }, "X" -> { ...PLAIN, ids: 3 }),
      slots: if (CONFIG == "pd") [8, 8] else [8], banks: 0, hold: false, pool: true, grid: false, disk: true, maxAppends: 2, limit: 64, ticks: Set(1, 61) }
    else if (CONFIG == "prefix") {
      jobs: Map("A" -> PLAIN, "B" -> PLAIN, "C" -> { ...PLAIN, tenant: "b" }, "D" -> { ...PLAIN, mode: "n" }),
      slots: [8, 8], banks: 0, hold: true, pool: true, grid: true, disk: false, maxAppends: 2, limit: 64, ticks: Set(1) }
    else {
      // "resume": long decodes with grammars.
      jobs: Map("X" -> { ...PLAIN, max: 3, constr: true }, "Y" -> { ...PLAIN, max: 3, ids: 3, constr: true }),
      slots: [8, 8], banks: 0, hold: false, pool: true, grid: false, disk: false, maxAppends: 2, limit: 64, ticks: Set(1, 121) }
  pure val JOBS = CFG.jobs.keys()
  pure val CLASSES = CFG.slots.indices().map(i => CFG.slots.nth(i))

  type Retry = { kind: str, done: bool, ticket: bool }        // PdRetry (batch.rs:290-293): "none" | "preparing" | "staging"
  type Stage = { st: str, polled: int, slotFrom: int }        // StageRecord (batch.rs:239-246)
  type Job = {
    sub: bool,          // the handler sent it
    cancelled: bool,    // SchedJob::is_cancelled
    owned: bool,        // Shared::owned holds it: a client can wait for its events
    held: bool,         // SchedJob::is_held
    cap: bool,          // think_cap_value is Some
    link: JobId,        // SchedJob::successor (weak link of the last continuation that was built)
    arrived: int,       // fork.rs:69 stamp
    first: int, next: int,   // compile_waits (batch.rs:328): first refusal, next open; -1 is no entry
    pfx: int,           // prefix_waits (batch.rs:337)
    retry: Retry,       // pd_retries (batch.rs:316)
    stage: Stage,       // staging (batch.rs:326)
    hint: bool,         // pd_threshold is not 0
    own: int,           // SchedJob::request_id, the reserved ID; 0 is none
    bare: bool,         // SchedJob::constraint_dropped of this job: each later open goes without the implicit grammar
    fresh: bool,        // unused_id: no open took the reserved ID yet
    shown: int,         // turn["request_id"]: the ID in the log lines; 0 is none
    tracked: bool,      // Entry::add has it (active_requests.rs)
    // Ghosts: facts about the run that no code reads.
    left: bool,         // no client reads the events of this job: the client left, or a continuation took over
    sent: int,          // tokens that the client got
    ends: int,          // terminal events that the client got
    ticket: str,        // "none" | "issued" (the PD helper gave a payload) | "claimed" (an open took it)
    pend: int,          // start of the grammar wait that runs now; -1 is none
    lifted: bool,       // the hold ended with no answer in OUTPUT_TIMEOUT
    noPages: bool,      // the pool refused this job, and no lease ended after that
  }
  // LiveRequest (batch.rs:120-158)
  type Entry = { job: JobId, class: int, ready: bool, count: int, already: int, stepped: bool, heldAt: int, pauseAt: int,
                 max: int, orig: int, cut: bool, rows: int }
  // PausedJob (batch.rs:103-116). ended is a ghost: a lease ended after the pause.
  type Paused = { job: JobId, gen: int, orig: int, epoch: int, at: int, ended: bool }
  type Kept = { first: JobId, class: int, since: int }        // batch.rs:325
  // A lease of the engine (batch_session.h, Request). gram: a grammar masks its draws.
  type Lease = { job: JobId, class: int, count: int, held: bool, pauseAt: int, max: int, stepped: bool, kids: bool, gram: bool }

  // An accepted request: its entry in ActiveRequests (active_requests.rs) and what the handler and the caller of the cancel saw.
  type Req = {
    listed: bool,       // GET /v1/requests lists it
    flag: bool,         // Entry::cancelled
    read: bool,         // the cancel read the job list
    todo: Set[JobId],   // the jobs of that list that the cancel did not stop yet
    end: str,           // "none" | "reply" (settle gave Ok) | "499" (settle found the flag)
  }

  type State = {
    pc: str,            // the next worker phase: "held" | "cancelled" | "fork" | "admit" | "schedule" | "late"
    forked: bool,       // batch.rs:912 forked
    now: int,
    jobs: JobId -> Job,
    queue: List[JobId], appends: List[JobId], siblings: List[JobId], waiting: List[JobId],
    active: int -> Entry, paused: List[Paused], kept: List[Kept],
    free: int -> int,   // free_contexts as a count for each class
    blocked: bool,      // kv_pool_blocked
    slow: bool,         // grammars_are_slow
    epoch: int,         // completion_epoch
    nextId: int, arrivals: int, pending: int,
    counter: int,       // Shared::claim_request_id: the next free ID
    reqs: JobId -> Req, // by the first job of the request
    eng: int -> Lease,  // the engine's leases
    cont: str,          // the handler of L: "idle" | "append" | "submit" | "cancel" | "done"
    bad: Set[str],      // ghost: broken rules that one step can show
    nBusy: int, nPend: int, nFull: int, nPauses: int, nCancels: int, nTicks: int, nStops: int, nReads: int,
    nReserves: int, nApi: int, nSlow: int, nParts: int, nDead: int,
  }
  var s: State

  // ---- Helpers ----
  pure def attr(j: JobId): Attr = CFG.jobs.get(j)
  pure def need(j: JobId): int = attr(j).prompt + attr(j).max - 1          // admit.rs:26-28
  pure def minOf(a: Set[int], none: int): int = a.fold(none, (m, x) => if (m == none or x < m) x else m)
  pure def maxOf(a: Set[int], none: int): int = a.fold(none, (m, x) => if (m == none or x > m) x else m)
  pure def has(l: List[JobId], j: JobId): bool = l.indices().exists(i => l.nth(i) == j)
  pure def without(l: List[JobId], j: JobId): List[JobId] = l.select(x => x != j)
  pure def insertAt(l: List[a], i: int, x: a): List[a] =
    if (i >= l.length()) l.append(x) else l.slice(0, i).append(x).concat(l.slice(i, l.length()))
  pure def dropAt(l: List[a], i: int): List[a] = l.slice(0, i).concat(l.slice(i + 1, l.length()))
  pure def drop(m: int -> a, k: int): int -> a = m.keys().exclude(Set(k)).mapBy(x => m.get(x))
  pure def ordered(ids: Set[int], top: int): List[int] = range(1, top).select(i => ids.contains(i))
  pure def upd(x: State, j: JobId, f: (Job) => Job): State = { ...x, jobs: x.jobs.setBy(j, f) }
  pure def flag(x: State, when: bool, rule: str): State = if (when) { ...x, bad: x.bad.union(Set(rule)) } else x
  pure def addFree(x: State, c: int, n: int): State = { ...x, free: x.free.setBy(c, v => v + n) }
  pure def cancelJob(x: State, j: JobId): State = x.upd(j, o => { ...o, cancelled: true })
  // The handler or the client goes away: nobody reads the events of j any more.
  pure def leaveJob(x: State, j: JobId): State = x.upd(j, o => { ...o, cancelled: true, left: true })
  // The request of a job: its leader, or the job that it continues.
  pure def rootOf(j: JobId): JobId = if (attr(j).after != "") attr(j).after else if (attr(j).leader != "") attr(j).leader else j
  pure def group(r: JobId): Set[JobId] = JOBS.filter(j => rootOf(j) == r)
  // batch.rs LiveRequest::shown_id
  pure def shownId(x: State, id: int): int = {
    val e = x.active.get(id)
    if (e.orig != 0) e.orig else if (x.jobs.get(e.job).shown != 0) x.jobs.get(e.job).shown else id
  }
  // batch_backend.rs reserve_request_id and handler/requests.rs track: the ID and the list entry come before the queue.
  pure def reserveId(x: State, j: JobId): State =
    if (x.jobs.get(j).own != 0) x
    else {
      val y = { ...x, counter: x.counter + 1 }.upd(j, o => { ...o, own: x.counter, fresh: true, shown: x.counter })
      if (MAX_API == 0) y else { ...y, reqs: y.reqs.setBy(j, q => { ...q, listed: true }) }
    }
  type Id = { x: State, id: int }
  // admit.rs next_engine_id and backend/shared.rs claim_request_id
  pure def nextEngineId(x: State, taken: int): Id = {
    val id = if (taken != 0) taken else if (x.counter > x.nextId) x.counter else x.nextId
    // An ID that another request shows would mix two requests in the log lines and in the list.
    { x: { ...x, counter: if (taken != 0) x.counter else id + 1, nextId: if (id >= x.nextId) id + 1 else x.nextId }
        .flag(x.active.keys().contains(id) or JOBS.exists(k => x.jobs.get(k).own == id and taken != id), "idReused"),
      id: id }
  }
  pure def idOf(x: State, j: JobId): int = minOf(x.active.keys().filter(i => x.active.get(i).job == j), 0)
  pure def running(x: State, j: JobId): bool = x.idOf(j) != 0              // admit.rs:727
  // The per-turn state that two requests must share before one can use the rows of the other
  // (prefix_admission.rs:58-66, batch_session_open.h:496 SamePromptRows, batch_session_validate.h:100 CheckAppend).
  pure def sameMode(a: JobId, b: JobId): bool = attr(a).tenant == attr(b).tenant and attr(a).mode == attr(b).mode
  pure val NO_RETRY: Retry = { kind: "none", done: false, ticket: false }
  pure val NO_STAGE: Stage = { st: "none", polled: 0, slotFrom: -1 }

  // backend.rs forget_job through admit.rs:522-536
  pure def forget(x: State, j: JobId): State =
    x.upd(j, o => { ...o, held: false, owned: false, first: -1, next: -1, pfx: 0, retry: NO_RETRY, stage: NO_STAGE, pend: -1 })
  // backend/shared.rs:420 try_deliver drops the event of a cancelled job.
  pure def deliverEnd(x: State, j: JobId): State = x.upd(j, o => { ...o, ends: o.ends + (if (o.cancelled) 0 else 1) })
  // Ghost: a lease ended or gave up its slot for good, so its pages are free.
  pure def ghostEnded(x: State): State =
    { ...x, paused: x.paused.foldl([], (acc, p) => acc.append({ ...p, ended: true })),
      jobs: x.jobs.keys().mapBy(j => { ...x.jobs.get(j), noPages: false }) }

  // events.rs:683-698
  pure def release(x: State, id: int): State = {
    val e = x.active.get(id)
    val y = { ...x, active: x.active.drop(id) }.forget(e.job).addFree(e.class, 1)
    { ...y, blocked: false, epoch: y.epoch + 1 }.ghostEnded()
  }

  // admit.rs:39-45. 0 is None.
  pure def slotFor(x: State, n: int): int = {
    val best = minOf(CLASSES.filter(c => c >= n and x.free.get(c) > 0), 0)
    if (x.kept.indices().exists(i => n <= x.kept.nth(i).class and x.kept.nth(i).class < best)) 0 else best
  }
  // admit.rs:55-62
  pure def freeBanks(x: State): int =
    if (CFG.banks <= 0) 1000
    else {
      val live = x.active.keys().fold(0, (n, i) => n + attr(x.active.get(i).job).banks)
      val kept = x.kept.foldl(0, (n, k) => n + attr(k.first).banks)
      val left = CFG.banks - live - kept
      if (left > 0) left else 0
    }
  // admit.rs:303-309
  pure def waitsAtCap(x: State, p: Paused): bool =
    not(x.jobs.get(p.job).cancelled) and p.gen < attr(p.job).max and x.jobs.get(p.job).cap and attr(p.job).cap == p.gen
      and x.now - p.at < OUTPUT_TIMEOUT
  // job.rs constraint_dropped: a continuation and a sibling go without the implicit grammar that their first job lost.
  pure def dropped(x: State, j: JobId): bool = attr(j).soft and Set(j, attr(j).after, attr(j).leader).exists(k => k != "" and x.jobs.get(k).bare)
  pure def implicit(x: State, j: JobId): bool = attr(j).soft and not(x.dropped(j))          // job.rs has_implicit_constraint
  // The open or the append sends a grammar.
  pure def hasGrammar(x: State, j: JobId): bool = attr(j).constr and not(x.dropped(j))
  // compile_waits says: do not open yet. A tick of the model is longer than COMPILE_POLL_SECONDS.
  pure def backsOff(x: State, j: JobId): bool = x.jobs.get(j).first >= 0 and x.now <= x.jobs.get(j).next
  // admit.rs:314-323
  pure def pausedBlocks(x: State, slot: int): bool =
    x.paused.indices().exists(i => {
      val p = x.paused.nth(i)
      not(x.jobs.get(p.job).cancelled) and not(x.waitsAtCap(p)) and (x.implicit(p.job) or not(x.backsOff(p.job))) and need(p.job) <= slot
    })
  // admit.rs:325-331 insert_paused
  pure def insertPaused(x: State, p: Paused): State = {
    val pos = minOf(x.paused.indices().filter(i => x.paused.nth(i).orig > p.orig), x.paused.length())
    { ...x, paused: x.paused.insertAt(pos, p) }
  }
  // fork.rs:135-139
  pure def requeue(x: State, j: JobId): State = {
    val a = x.jobs.get(j).arrived
    val pos = minOf(x.waiting.indices().filter(i => x.jobs.get(x.waiting.nth(i)).arrived >= a), x.waiting.length())
    { ...x, waiting: x.waiting.insertAt(pos, j) }
  }
  // fork.rs:129-132
  pure def waitInOrder(x: State, j: JobId): State = {
    val a = x.jobs.get(j).arrived
    val last = maxOf(x.waiting.indices().filter(i => x.jobs.get(x.waiting.nth(i)).arrived <= a), -1)
    { ...x, waiting: x.waiting.insertAt(last + 1, j) }
  }
  // fork.rs:69-74
  pure def stamp(x: State, j: JobId): State = {
    val n = x.arrivals + 1
    { ...x, arrivals: n, jobs: x.jobs.keys().mapBy(k =>
        if (k == j or attr(k).leader == j) { ...x.jobs.get(k), arrived: n } else x.jobs.get(k)) }
  }
  // fork.rs:62-66
  pure def accept(x: State, j: JobId): State = {
    val y = x.stamp(j)
    { ...y, waiting: y.waiting.append(j),
      siblings: y.siblings.concat(if (JOBS.exists(k => attr(k).leader == j)) [JOBS.filter(k => attr(k).leader == j).fold("", (_, k) => k)] else []) }
  }

  // ---- The engine ----
  // batch_session_slots.h:48 FreeSlot: the smallest free class that holds the request. 0 is no free slot.
  pure def engineSlot(x: State, n: int): int =
    minOf(CLASSES.filter(c => {
      val total = CFG.slots.indices().filter(i => CFG.slots.nth(i) == c).size()
      val used = x.eng.keys().filter(i => x.eng.get(i).class == c).size()
      c >= n and used < total
    }), 0)
  pure def engineBanks(x: State): int = CFG.banks - x.eng.keys().fold(0, (n, i) => n + attr(x.eng.get(i).job).banks)
  // batch_session_open.h:512-526 ForkDonor
  pure def donorOk(x: State, from: int, j: JobId): bool =
    x.eng.keys().contains(from) and {
      val d = x.eng.get(from)
      d.kids and d.count == 1 and not(d.stepped) and not(d.held) and sameMode(d.job, j) and attr(d.job).ids == attr(j).ids
    }
  // The answer of the engine to an open (batch_session_open.h:7 Open): first a full engine, the grammar, then the slot, the loop banks and
  // the pages. want is what the checker chose: "ok" | "miss" | "busy" | "pending" | "full".
  pure def openAnswer(x: State, j: JobId, want: str): str =
    if (x.eng.keys().size() == CFG.slots.length()) "rejected"
    else if ((want == "pending" or want == "full") and x.hasGrammar(j)) want
    else if (x.engineSlot(need(j)) == 0) "rejected"
    else if (CFG.banks > 0 and attr(j).banks > x.engineBanks()) "rejected"
    else if (want == "busy" and CFG.pool) "busy"
    else if (want == "miss" and x.jobs.get(j).hint) "miss"
    else "ok"

  // The client of j got a part of its reply (the tokens of j, the thought that j continues, or a token of its first choice).
  pure def started(x: State, j: JobId): bool = x.jobs.get(j).sent > 0 or attr(j).after != ""
    or (attr(j).leader != "" and x.jobs.get(attr(j).leader).sent > 0)
  // The first job of j, when j opens on the slot that was kept for it (admit.rs:743-814).
  pure def keptBack(j: JobId, fromKept: bool): bool = FIX_KEPT_SLOT > 0 and fromKept

  // ---- Batch::open ----
  // admit.rs:485-519 after command.rs:409-419. resumed: the paused job goes back to paused (admit.rs:512-514).
  // got "drop": the refusal took the implicit grammar away (command.rs drop_implicit_constraint).
  pure def compilePending(x0: State, j: JobId, class: int, resumed: List[Paused], fromKept: bool, got: str): State = {
    val x = if (got == "drop") x0.upd(j, o => { ...o, bare: true }) else x0
    val y = x.upd(j, o => { ...o, pend: if (o.pend < 0) x.now else o.pend })
    val o = y.jobs.get(j)
    val first = if (o.first < 0) x.now else o.first
    val late = attr(j).soft and not(o.bare) and (x.slow or x.now - first > IMPLICIT_WAIT)
    val v = if (late) { ...y.upd(j, q => { ...q, bare: true }), slow: true } else y
    if (x.now - first > COMPILE_WAIT and not(v.dropped(j))) {
      // F1: the client must not get COMPILE_TIMEOUT before its grammar waited COMPILE_WAIT_SECONDS.
      val z = y.addFree(class, 1).flag(x.now - o.pend <= COMPILE_WAIT, "earlyCompileTimeout").deliverEnd(j).forget(j)
      // A request ended, as in release: a kept slot of its first job is free for the others.
      { ...z, blocked: false, epoch: z.epoch + 1 }.ghostEnded().flag(attr(j).soft, "grammarEndsTurn")
    } else {
      // A job without its grammar opens again at once.
      val z = v.upd(j, q => { ...q, first: first, next: if (v.dropped(j)) x.now - 1 else x.now + COMPILE_POLL })
      val w = if (resumed.length() > 0) z.insertPaused(resumed.nth(0)) else z.requeue(j)
      // keep_while_compiling: the slot waits for the next open of the continuation.
      if (keptBack(j, fromKept)) { ...w, kept: w.kept.append({ first: attr(j).after, class: class, since: x.now }) }
      else w.addFree(class, 1)
    }
  }
  // The refusals that are not final: a grammar wait that ends here starts again from zero with the F1 fix.
  pure def grammarDone(x: State, j: JobId): State =
    x.upd(j, o => { ...o, pend: -1, first: if (FIX_COMPILE_CLOCK > 0) -1 else o.first, next: if (FIX_COMPILE_CLOCK > 0) -1 else o.next })
  // command.rs finalize_command: a grammar that opens shows that the compiler works.
  pure def compiled(x: State, j: JobId): State = if (x.hasGrammar(j)) { ...x, slow: false } else x
  // How the server reads the answer (command.rs waits_for_grammar): constraint_busy is final (503) for a new request only.
  // It takes an implicit grammar away. The other refusals of a grammar (constraint.rs refused) do the same.
  pure def readAs(x: State, got: str, resumed: bool, j: JobId): str =
    if (got == "full" and x.implicit(j)) "drop" else if (got == "full" and ((FIX_FULL_QUEUE > 0 and resumed) or (FIX_FULL_QUEUE > 1 and attr(j).after != "")
      or (FIX_FULL_QUEUE > 2 and attr(j).leader != ""))) "pending" else got
  pure def count(x: State, got: str): State = { ...x, nBusy: x.nBusy + (if (got == "busy") 1 else 0),
    nPend: x.nPend + (if (got == "pending") 1 else 0), nFull: x.nFull + (if (got == "full") 1 else 0) }

  // prefix_admission.rs:56-79: the rows that two waiting requests share.
  pure def commonRows(x: State, a: JobId, b: JobId): bool =
    sameMode(a, b) and attr(a).ids == attr(b).ids and attr(a).after == "" and attr(b).after == ""
      and not(x.jobs.get(a).cancelled) and not(x.jobs.get(b).cancelled)
  // prefix_admission.rs:82-133 plan_prefix, without marks: a later waiter shares the prompt.
  pure def planPrefix(x: State, j: JobId): bool =
    CFG.grid and x.waiting.indices().exists(i => x.commonRows(j, x.waiting.nth(i)))
  // prefix_admission.rs:135-155. 0 is no wait, else the lease that j waits for.
  pure def prefixWait(x: State, j: JobId): int =
    if (not(CFG.grid)) 0
    else {
      val at = x.jobs.get(j).pfx
      if (at != 0 and x.active.keys().contains(at)) { if (x.active.get(at).ready) 0 else at }
      else minOf(x.active.keys().filter(i => {
        val e = x.active.get(i)
        e.cut and not(e.ready) and x.commonRows(e.job, j)
      }), 0)
    }

  type Ret = { x: State, ok: bool }

  // fork.rs:86-91 fork_children, batch_session_prefill.h:517 KeepForkOutputs
  pure def forkChildren(x: State, j: JobId): bool =
    x.siblings.indices().exists(i => attr(x.siblings.nth(i)).leader == j and not(x.jobs.get(x.siblings.nth(i)).cancelled))

  // admit.rs:603-676 open_with. ticket: prepared is Some. from: fork_from, 0 is None.
  pure def openWith(x0: State, j: JobId, class: int, prepared: bool, from: int, want: str, fromKept: bool): Ret = {
    val x1 = x0
      .flag(x0.backsOff(j), "openInBackoff")
      .flag(x0.pausedBlocks(class) and attr(j).after == "", "passedPaused")
      .flag(from != 0 and not(x0.donorOk(from, j)), "staleFork")
      .flag(from != 0 and x0.eng.keys().contains(from) and not(sameMode(x0.eng.get(from).job, j)), "crossTenant")
      .flag(x0.jobs.get(j).ticket == "issued" and not(prepared), "ticketLost")
    // take_unused_id: the first open has the reserved ID, a later one has a new ID.
    val o1 = x1.jobs.get(j)
    val n = x1.nextEngineId(if (o1.fresh) o1.own else 0)
    val id = n.id
    val cut = from == 0 and x1.planPrefix(j)
    val a = attr(j)
    val entry: Entry = { job: j, class: class, ready: false, count: 0, already: 0, stepped: false, heldAt: -1,
                         pauseAt: if (CFG.hold) a.cap else 0, max: a.max, orig: 0, cut: cut, rows: 0 }
    val x2 = { ...n.x, active: n.x.active.put(id, entry) }.addFree(class, -1)
      // A second open keeps the reserved ID, or else the ID of the first open.
      .upd(j, o => { ...o, pfx: 0, fresh: false, shown: if (o.own != 0) o.own else if (o.shown != 0) o.shown else id })
    val x3 = x2.flag(o1.shown != 0 and x2.jobs.get(j).shown != o1.shown, "idChanged")
    val raw = x3.openAnswer(j, want)
    val x = x3.count(raw)
    val got = x.readAs(raw, false, j)
    // admit.rs:663-668: a refused job keeps its remote payload while it waits.
    pure def restore(y: State): State =
      if (prepared and y.waiting.has(j)) y.upd(j, o => { ...o, retry: { kind: "staging", done: false, ticket: true } }) else y
    if (got == "pending" or got == "drop") {
      val y = { ...x, active: x.active.drop(id) }.compilePending(j, class, [], fromKept, got).restore()
      { x: y, ok: not(y.blocked) }                                                     // admit.rs:669-672
    } else if (got == "busy") {
      // command.rs:420-434
      val y = { ...x, active: x.active.drop(id) }.addFree(class, 1).requeue(j).grammarDone(j).upd(j, o => { ...o, noPages: true })
      { x: { ...y, blocked: true }.restore(), ok: false }
    } else if (got == "rejected") {
      // command.rs:435-445: a final refusal of a request that the server thought it could place.
      { x: x.flag(true, "wrongRefusal").deliverEnd(j).release(id), ok: true }
    } else if (got == "full") {
      { x: x.flag(x.started(j), "replyCut").flag(attr(j).soft, "grammarEndsTurn").deliverEnd(j).release(id), ok: true }
    } else {
      val ec = x.engineSlot(need(j))
      val lease: Lease = { job: j, class: ec, count: 0, held: false, pauseAt: entry.pauseAt, max: a.max, stepped: false, kids: x.forkChildren(j), gram: x.hasGrammar(j) }
      // A copied slot and a warm prefix start at the end of the prompt.
      val y = { ...x, eng: x.eng.put(id, lease), active: x.active.setBy(id, e => { ...e, rows: if (from != 0 or (x.jobs.get(j).hint and got != "miss")) a.prompt else 0 }) }
        .flag(ec != class, "slotMismatch").grammarDone(j).compiled(j).upd(j, o => { ...o, hint: false, ticket: if (prepared) "claimed" else o.ticket })
      if (got == "miss" and not(y.jobs.get(j).cancelled)) {
        // admit.rs:553-600: close before the prefill, keep the job, its place and its reservation.
        val z = { ...y, eng: y.eng.drop(id), active: y.active.drop(id) }.addFree(class, 1).requeue(j)
        { x: z.upd(j, o => { ...o, retry: { kind: "preparing", done: false, ticket: false } }), ok: true }
      } else { x: y, ok: true }
    }
  }
  // admit.rs:539-547 open_waiting. A sibling reserved no tokens (job.rs reserved_tokens).
  pure def reserved(j: JobId): int = if (attr(j).leader != "") 0 else attr(j).prompt
  // Ghost: an earlier job waits for its implicit grammar (some milliseconds), and j takes the slot that is free for it.
  pure def passesImplicit(x: State, j: JobId, class: int): bool = {
    val before = x.waiting.select(k => x.jobs.get(k).arrived < x.jobs.get(j).arrived and need(k) <= class and x.implicit(k) and x.backsOff(k) and not(x.keepsSlot(k)))
    (before.length() > 0 and x.free.get(class) <= before.length()) or x.paused.indices().exists(i => {
      val p = x.paused.nth(i)
      x.implicit(p.job) and x.backsOff(p.job) and not(x.waitsAtCap(p)) and need(p.job) <= class
    })
  }
  pure def openWaiting(x0: State, j: JobId, class: int, prepared: bool, want: str, fromKept: bool): Ret = {
    val x = x0.flag(not(fromKept) and x0.passesImplicit(j, class), "passedImplicit")
    val r = x.openWith(j, class, prepared, 0, want, fromKept)
    if (r.x.waiting.has(j)) r else { ...r, x: { ...r.x, pending: r.x.pending - reserved(j) } }
  }
  pure def leave(x: State, j: JobId): State =
    { ...x, waiting: x.waiting.without(j), pending: x.pending - reserved(j) }.forget(j)

  // ---- Batch::serve_held (append.rs:60-103) ----
  // append.rs:121-151 append: the follow job gets the lease.
  pure def appendTo(x: State, id: int, f: JobId): State = {
    val old = x.active.get(id)
    val e: Entry = { job: f, class: old.class, ready: false, count: 0, already: 0, stepped: old.stepped, heldAt: -1, pauseAt: 0,
                     max: attr(f).max, orig: 0, cut: false, rows: attr(old.job).prompt + old.already + old.count - 1 }
    val l = x.eng.get(id)
    val y = { ...x, active: x.active.set(id, e),
      eng: x.eng.set(id, { ...l, job: f, count: 0, held: false, pauseAt: 0, max: attr(f).max, kids: false, gram: x.hasGrammar(f) }) }
      .upd(f, o => { ...o, shown: x.shownId(id) })
    // The answer shows the ID of the request, not the one of the engine.
    y.flag(y.jobs.get(f).shown != x.jobs.get(old.job).shown, "idChanged").cancelJob(old.job).forget(old.job).grammarDone(f)
  }
  pure def serveOne(x0: State, want: str): State = {
    val f = x0.appends.nth(0)
    val first = attr(f).after
    val x = { ...x0, appends: x0.appends.slice(1, x0.appends.length()) }
    if (x.jobs.get(f).cancelled) x.cancelJob(first).forget(f)                            // append.rs:67-71
    else {
      // append.rs:55-57 holder and 25-34 extended_by
      val id = minOf(x.active.keys().filter(i => x.active.get(i).heldAt >= 0 and x.active.get(i).job == first), 0)
      val fits = id != 0 and not(x.jobs.get(first).cancelled) and {
        val e = x.active.get(id)
        e.already + e.count == attr(first).cap and need(f) <= e.class and attr(f).banks == attr(first).banks
      }
      // batch_session_open.h:581 Append and batch_session_validate.h:100 CheckAppend: the grammar and the pages can refuse, and nothing changes.
      val refused = fits and (((want == "pending" or want == "full") and x.hasGrammar(f)) or (want == "busy" and CFG.pool))
      if (fits and not(refused))
        x.flag(not(x.eng.get(id).held) or not(sameMode(first, f)), "crossTenant").appendTo(id, f)
      else {
        val y = if (refused) x.count(want) else x
        if (y.pending + reserved(f) > CFG.limit and FIX_ANSWER_LIMIT == 0)               // append.rs:79-82
          // F6: the client has the thought, and its answer ends with 503.
          y.flag(not(y.jobs.get(f).cancelled), "replyCut").deliverEnd(f).cancelJob(first).cancelJob(f).forget(f)
        else {
          val z = { ...y, pending: y.pending + reserved(f) }.cancelJob(first).stamp(f)     // append.rs:81-84
          { ...z, waiting: z.waiting.append(f) }
        }
      }
    }
  }
  // append.rs:86-118: the holds that end with no answer.
  pure def lifts(x: State): Set[int] = x.active.keys().filter(i => {
    val e = x.active.get(i)
    not(x.jobs.get(e.job).cancelled) and e.heldAt >= 0 and (not(x.jobs.get(e.job).cap) or x.now - e.heldAt >= OUTPUT_TIMEOUT)
  })
  pure def liftAll(x: State): State = x.lifts().fold(x, (y, i) => {
    val e = y.active.get(i)
    { ...y, active: y.active.set(i, { ...e, heldAt: -1, pauseAt: 0 }), eng: y.eng.setBy(i, l => { ...l, held: false, pauseAt: 0 }) }
      .upd(e.job, o => { ...o, held: false, lifted: true })
  })

  // ---- Batch::cancelled (admit.rs:680-724) ----
  pure def closeCancelled(x: State): State = ordered(x.active.keys(), x.nextId).foldl(x, (y, i) => {
    val e = y.active.get(i)
    if (not(y.jobs.get(e.job).cancelled)) y
    else {
      val z = { ...y, eng: y.eng.drop(i) }
      val f = z.jobs.get(e.job).link
      if (f != "" and not(z.jobs.get(f).cancelled) and not(z.running(f)))
        { ...z, active: z.active.drop(i), kept: z.kept.append({ first: e.job, class: e.class, since: z.now }) }.forget(e.job)
      else z.release(i)
    }
  })

  // ---- Batch::fork_siblings (fork.rs:142-172) ----
  // A paused job that did not send a token yet.
  pure def pausedFresh(x: State, j: JobId): bool = x.paused.indices().exists(i => x.paused.nth(i).job == j and x.paused.nth(i).gen == 0)
  // fork.rs:93-111 leader and 77-83 forks. The lease of a fresh leader, 0 for Passed, -1 for Coming.
  pure def leaderOf(x: State, j: JobId): int = {
    val l = attr(j).leader
    if (x.jobs.get(l).cancelled) 0
    else if (x.running(l)) {
      val id = x.idOf(l)
      val e = x.active.get(id)
      if (not(e.ready)) -1
      else if (e.count == 1 and e.already == 0 and not(e.stepped) and e.heldAt < 0) id else 0
    }
    else if (x.waiting.has(l) or (FIX_PAUSED_LEADER > 0 and x.pausedFresh(l))) -1 else 0
  }
  // fork.rs:114-125
  pure def forkSlot(x: State, j: JobId): int =
    if (x.blocked) 0
    else {
      val slot = x.slotFor(need(j))
      if (slot == 0 or x.pausedBlocks(slot)) 0
      else {
        val earlier = x.waiting.select(o => x.jobs.get(o).arrived < x.jobs.get(j).arrived and not(x.jobs.get(o).cancelled)
          and x.slotFor(need(o)) == slot)
        if (earlier.length() < x.free.get(slot)) slot else 0
      }
    }
  pure def forkSiblings(x0: State, want: str): Ret =
    x0.siblings.foldl({ x: { ...x0, siblings: [] }, ok: false }, (r, j) => {
      val x = r.x
      if (x.jobs.get(j).cancelled) { x: x.forget(j), ok: true }
      else {
        val at = x.leaderOf(j)
        if (at == -1) { ...r, x: { ...x, siblings: x.siblings.append(j) } }
        // N2: the leader waits for pages, and its prompt end is still to come.
        else if (at == 0) { x: x.flag(not(x.jobs.get(attr(j).leader).cancelled) and x.pausedFresh(attr(j).leader), "leaderMissed").waitInOrder(j), ok: true }
        else {
          val slot = x.forkSlot(j)
          if (slot == 0) { x: x.waitInOrder(j), ok: true }
          else { x: x.openWith(j, slot, false, at, want, false).x, ok: true }
        }
      }
    })

  // ---- Batch::admit (admit.rs:219-271) ----
  // One result of a phase: stop is false when the code goes on with the next phase.
  type Step = { x: State, stop: bool, ok: bool }
  // admit.rs:743-814 admit_successor
  pure def dropKept(x: State, k: Kept): State = {
    val y = { ...x, kept: x.kept.select(o => o.first != k.first) }.addFree(k.class, 1)
    { ...y, blocked: false, epoch: y.epoch + 1 }.ghostEnded()
  }
  pure def admitSuccessor(x0: State, want: str): Step = {
    val order = CFG.slots.foldl([], (acc, c) =>
      if (acc.indices().exists(i => acc.nth(i).class == c)) acc else acc.concat(x0.kept.select(k => k.class == c)))
    order.foldl({ x: x0, stop: false, ok: false }, (r, k) =>
      if (r.stop) r
      else {
        val x = r.x
        val f = x.jobs.get(k.first).link
        val gone = f == "" or x.jobs.get(f).cancelled
        val queued = f != "" and x.waiting.has(f)
        val noBank = CFG.banks > 0 and f != "" and attr(f).banks > attr(k.first).banks + x.freeBanks()
        // A continuation whose grammar compiles has the limit of the compile (compilePending), not KEEP_SECONDS.
        val compiles = FIX_KEPT_SLOT > 1 and queued and x.jobs.get(f).first >= 0
        if (gone or (x.now - k.since > KEEP and (not(compiles) or noBank))) {
          val y = x.dropKept(k)
          { x: if (gone and queued) y.leave(f) else y, stop: true, ok: true }
        }
        else if (not(queued) or (FIX_KEPT_SLOT > 1 and x.backsOff(f))) r
        else if (noBank) r
        else {
          val chosen = minOf(CLASSES.filter(c => c >= need(f)
            and (x.free.get(c) > 0 or x.kept.indices().exists(i => x.kept.nth(i).class == c))), 0)
          val direct = chosen == k.class or x.free.get(chosen) > 0
          // The engine picks a kept slot of another class. That kept entry gets this class, so its continuation must fit there.
          val at = minOf(x.kept.indices().filter(i => x.kept.nth(i).class == chosen and {
            val g = x.jobs.get(x.kept.nth(i).first).link
            g == "" or need(g) <= k.class
          }), -1)
          if (chosen == 0) { x: x.dropKept(k), stop: true, ok: true }
          else if (not(direct) and at < 0) r
          else {
            val y = if (direct) x.addFree(k.class, 1)
                    else { ...x, kept: x.kept.replaceAt(at, { ...x.kept.nth(at), class: k.class }) }.addFree(chosen, 1)
            val z = { ...y, kept: y.kept.select(o => o.first != k.first), waiting: y.waiting.without(f) }
            val o = z.openWaiting(f, chosen, false, want, true)
            { x: o.x, stop: true, ok: o.ok }
          }
        }
      })
  }
  // admit.rs:274-299 sweep_cancelled
  pure def sweepCancelled(x: State): Step = {
    val gonePaused = x.paused.select(p => x.jobs.get(p.job).cancelled)
    val goneWaiting = x.waiting.select(j => x.jobs.get(j).cancelled)
    val some = gonePaused.length() > 0 or goneWaiting.length() > 0
    val y = gonePaused.foldl({ ...x, paused: x.paused.select(p => not(x.jobs.get(p.job).cancelled)) }, (z, p) => z.forget(p.job))
    val w = goneWaiting.foldl(y, (z, j) => z.leave(j))
    { x: if (some) { ...w, blocked: false } else w, stop: some, ok: some }
  }
  // admit.rs:336-423 admit_paused: the paused job that resumes now. idx -1 is none.
  type Pick = { idx: int, class: int, blockedNeed: int }
  pure def pickPaused(x: State): Pick =
    range(0, x.paused.length()).foldl({ idx: -1, class: 0, blockedNeed: 0 }, (a, i) => {
      val p = x.paused.nth(i)
      // The place of a paused job stays with it while its implicit grammar compiles.
      if (a.idx == -1 and not(x.waitsAtCap(p)) and x.backsOff(p.job) and x.implicit(p.job))
        { ...a, blockedNeed: if (a.blockedNeed == 0 or need(p.job) < a.blockedNeed) need(p.job) else a.blockedNeed }
      else if (a.idx != -1 or x.waitsAtCap(p) or x.backsOff(p.job)) a
      else {
        val slot = x.slotFor(need(p.job))
        if (slot == 0) a
        else if (x.active.keys() != Set() and x.epoch <= p.epoch)
          { ...a, blockedNeed: if (a.blockedNeed == 0 or need(p.job) < a.blockedNeed) need(p.job) else a.blockedNeed }
        else if (a.blockedNeed != 0 and slot >= a.blockedNeed) a
        else { ...a, idx: i, class: slot }
      }
    })
  // admit.rs:435-478 open_resumed
  pure def admitPaused(x0: State, want: str): Step = {
    val pick = x0.pickPaused()
    if (pick.idx == -1) { x: x0, stop: false, ok: false }
    else {
      val p = x0.paused.nth(pick.idx)
      val j = p.job
      val x1 = { ...x0, paused: x0.paused.dropAt(pick.idx) }
        .flag(x0.active.keys() != Set() and not(p.ended), "resumeTooSoon").flag(x0.backsOff(j), "openInBackoff")
        .flag(range(0, pick.idx).select(k => {
          val q = x0.paused.nth(k)
          x0.implicit(q.job) and x0.backsOff(q.job) and not(x0.waitsAtCap(q)) and need(q.job) <= pick.class
        }).length() > 0, "passedImplicit")
        // The resume decodes past the cap only when the answer did not come in time (admit.rs:301-309).
        .upd(j, o => { ...o, lifted: o.lifted or (o.cap and p.gen == attr(j).cap and x0.now - p.at >= OUTPUT_TIMEOUT) })
      val n = x1.nextEngineId(0)
      val id = n.id
      val left = attr(j).max - p.gen
      val stopAt = if (CFG.hold and attr(j).cap - p.gen > 0) attr(j).cap - p.gen else 0     // payload.rs:164-232
      val e: Entry = { job: j, class: pick.class, ready: false, count: 0, already: p.gen, stepped: false, heldAt: -1, pauseAt: stopAt,
                       max: left, orig: p.orig, cut: false, rows: 0 }
      val x2 = { ...n.x, active: n.x.active.put(id, e) }.addFree(pick.class, -1)
      val raw = x2.openAnswer(j, if (want == "miss") "ok" else want)
      val x = x2.count(raw)
      val got = x.readAs(raw, true, j)
      if (got == "pending" or got == "drop") {
        val y = { ...x, active: x.active.drop(id) }.compilePending(j, pick.class, [p], false, got)
        { x: y, stop: true, ok: not(y.blocked) }                                       // admit.rs:477
      } else if (got == "busy") {
        val y = { ...x, active: x.active.drop(id) }.addFree(pick.class, 1).grammarDone(j)
          .insertPaused({ ...p, epoch: x.epoch, ended: false })                         // command.rs:425-427
        { x: { ...y, blocked: true }, stop: true, ok: false }
      } else if (got == "rejected")
        { x: x.flag(true, "wrongRefusal").deliverEnd(j).release(id), stop: true, ok: true }
      else if (got == "full")
        { x: x.flag(x.started(j), "replyCut").flag(attr(j).soft, "grammarEndsTurn").deliverEnd(j).release(id), stop: true, ok: true }
      else {
        val ec = x.engineSlot(need(j))
        // open_resumed sends fork_children for a leader that paused in its prompt.
        val lease: Lease = { job: j, class: ec, count: 0, held: false, pauseAt: stopAt, max: left, stepped: false,
                             kids: FIX_PAUSED_LEADER > 1 and p.gen == 0 and x.forkChildren(j), gram: x.hasGrammar(j) }
        val y = { ...x, eng: x.eng.put(id, lease), blocked: false }.flag(ec != pick.class, "slotMismatch").grammarDone(j).compiled(j)
        { x: y, stop: true, ok: true }
      }
    }
  }
  // admit.rs:64-71 try_select_slot. loops: the head looped turn found no bank.
  pure def noBanks(x: State, j: JobId, loops: bool): bool = attr(j).banks > 0 and (loops or attr(j).banks > x.freeBanks())
  pure def selectSlot(x: State, j: JobId, loops: bool): int =
    if (x.noBanks(j, loops)) 0 else { val c = x.slotFor(need(j)) if (c != 0 and x.pausedBlocks(c)) 0 else c }

  // stage.rs:84-171 poll_stage. open is its result: the job may open. A tick is longer than each poll interval.
  type Poll = { x: State, open: bool }
  pure def pollStage(x: State, j: JobId, opening: bool, reads: bool): Poll = {
    val old = x.jobs.get(j).stage
    val due = old.st == "none" or (old.st == "reading" and x.now > old.polled) or (old.st == "ready" and x.now - old.polled >= STAGE_REFRESH)
    val st = if (due) { if (reads) "reading" else "ready" } else old.st
    // The engine dropped the ready read and reads it again: a new wait.
    val again = due and reads and (old.st == "ready" or (old.st == "reading" and x.now - old.polled >= STAGE_REFRESH))
    val had = if (again) -1 else old.slotFrom
    // stage.rs:160-163: the wait of a job with a slot starts at its first opening poll.
    val from = if (opening and st == "reading" and had < 0) x.now else had
    val y = x.upd(j, o => { ...o, stage: { st: st, polled: if (due) x.now else old.polled, slotFrom: from } })
    { x: { ...y, nReads: x.nReads + (if (due and reads) 1 else 0) }, open: st != "reading" or x.now - from > STAGE_BOUND }
  }
  // stage.rs:16-21 stageable
  pure def stageable(x: State, j: JobId): bool =
    CFG.disk and attr(j).prompt >= STAGE_MIN and x.jobs.get(j).retry.kind == "none" and not(x.jobs.get(j).cancelled)
  // stage.rs:25-49 stage_ahead: one long job at most in these bounds, so it is first in line.
  pure def stageAhead(x: State, reads: bool): State =
    x.waiting.foldl(x, (y, j) => if (y.stageable(j)) y.pollStage(j, false, reads).x else y)

  type Scan = { x: State, stop: bool, ok: bool, loops: bool, held: int }      // held: held_slots
  // admit.rs forget_slot_wait: a job without a free slot does not wait on its disk read.
  pure def forgetSlotWait(x: State, j: JobId): State = x.upd(j, o => { ...o, stage: { ...o.stage, slotFrom: -1 } })
  // admit.rs:80-116 try_admit_pd_retry
  pure def tryRetry(a: Scan, j: JobId, want: str, reads: bool): Scan = {
    val x = a.x
    val o = x.jobs.get(j)
    if (x.backsOff(j)) a
    else {
      val b = { ...a, loops: a.loops or x.noBanks(j, a.loops) }
      val slot = x.selectSlot(j, a.loops)
      if (slot == 0) { ...b, x: x.forgetSlotWait(j) }
      else if (o.retry.kind == "preparing" and not(o.retry.done)) b
      else {
        // admit.rs:108-114
        val p = if (CFG.disk and attr(j).prompt >= STAGE_MIN) x.pollStage(j, true, reads) else { x: x, open: true }
        val y = p.x
        if (not(p.open))
          { ...b, x: y.upd(j, q => { ...q, retry: { kind: "staging", done: false, ticket: o.retry.ticket } }), stop: true, ok: false }
        else {
          // admit.rs:255-267: the open takes the retry and the disk record.
          val z = y.upd(j, q => { ...q, stage: NO_STAGE, retry: NO_RETRY })
          val r = { ...z, waiting: z.waiting.without(j) }.openWaiting(j, slot, o.retry.ticket, want, false)
          { ...b, x: r.x, stop: true, ok: r.ok }
        }
      }
    }
  }
  // A continuation whose grammar compiles and that has the kept slot: only admit_successor opens it.
  pure def keepsSlot(x: State, j: JobId): bool = x.jobs.get(j).first >= 0 and attr(j).after != ""
    and x.kept.indices().exists(i => x.kept.nth(i).first == attr(j).after) and x.jobs.get(attr(j).after).link == j
  // admit.rs:152-214 evaluate_waiting_candidate, in the loop of admit.rs:247-269
  pure def tryWaiting(a: Scan, j: JobId, want: str, reads: bool): Scan = {
    val x = a.x
    val o = x.jobs.get(j)
    if (attr(j).after != "" and x.running(attr(j).after)) { ...a, stop: true, ok: false }      // admit.rs:161-165
    else if (o.retry.kind != "none") tryRetry(a, j, want, reads)
    else if (x.keepsSlot(j) or (x.backsOff(j) and not(x.implicit(j)))) a                     // admit.rs:172-183
    else if (x.backsOff(j)) {
      // A free slot waits for each implicit grammar. Later requests can take only the other ones.
      val b = { ...a, loops: a.loops or x.noBanks(j, a.loops), held: a.held + 1 }
      val free = CLASSES.filter(c => c >= need(j)).fold(0, (n, c) => n + x.free.get(c))
      if (x.selectSlot(j, a.loops) == 0) { ...b, held: a.held } else { ...b, stop: free <= b.held, ok: false }
    }
    else {
      val b = { ...a, loops: a.loops or x.noBanks(j, a.loops) }
      val slot = x.selectSlot(j, a.loops)
      val peer = if (o.first >= 0) 0 else x.prefixWait(j)                                      // admit.rs:205
      if (slot == 0) { ...b, x: x.forgetSlotWait(j) }
      else if (peer != 0)
        { ...b, x: x.upd(j, q => { ...q, pfx: peer }).flag(not(sameMode(x.active.get(peer).job, j)), "crossTenant") }
      else {
        // admit.rs:208-212. A job in its grammar wait opens with no disk read (admit.rs:184-193).
        val p = if (o.first < 0 and x.stageable(j)) x.pollStage(j, true, reads) else { x: x, open: true }
        if (not(p.open)) { ...b, x: p.x, stop: true, ok: false }
        else {
          val r = { ...p.x, waiting: x.waiting.without(j) }.upd(j, q => { ...q, stage: NO_STAGE }).openWaiting(j, slot, false, want, false)
          { ...b, x: r.x, stop: true, ok: r.ok }
        }
      }
    }
  }
  pure def admitWaiting(x0: State, want: str, reads: bool): Step = {
    val x = x0.stageAhead(reads)                                                           // admit.rs:239-241
    if (x.blocked and x.active.keys() != Set()) { x: x, stop: true, ok: false }              // admit.rs:243-245
    else {
      val a = x.waiting.foldl({ x: { ...x, blocked: false }, stop: false, ok: false, loops: false, held: 0 },
        (acc, j) => if (acc.stop) acc else tryWaiting(acc, j, want, reads))
      { x: a.x, stop: true, ok: a.ok }
    }
  }
  // want is the answer to the first open of the phase. An open after a refusal in the same phase succeeds.
  pure def admit(x0: State, want: str, reads: bool): Ret = {
    val x = x0.queue.foldl({ ...x0, queue: [] }, (y, j) => y.accept(j))                    // admit.rs:220-225
    val a = if (x.kept.length() > 0) x.admitSuccessor(want) else { x: x, stop: false, ok: false }
    val b = if (a.stop and a.ok) a else a.x.sweepCancelled()
    val c = if (b.stop) b else b.x.admitPaused(if (a.stop) "ok" else want)
    val d = if (c.stop) c else c.x.admitWaiting(if (a.stop) "ok" else want, reads)
    { x: d.x, ok: d.ok }
  }

  // ---- Batch::schedule (dispatch.rs:451-519) ----
  pure def readyIds(x: State): Set[int] = x.active.keys().filter(i => {
    val e = x.active.get(i)
    e.ready and e.heldAt < 0 and not(x.jobs.get(e.job).cancelled)                         // dispatch.rs:92-110
  })
  pure def prefills(x: State): Set[int] = {
    val p = x.active.keys().filter(i => not(x.active.get(i).ready) and not(x.jobs.get(x.active.get(i).job).cancelled))
    // scheduler.rs next_prefill: a continuation goes first. The order inside each group depends on times and row counts,
    // so the checker tries each one.
    val c = p.filter(i => attr(x.active.get(i).job).after != "" or x.active.get(i).already > 0)
    if (c != Set()) c else p
  }
  // events.rs:490-509 publish_token, 643-652 the hold, 560-611 done and 683 release. ends: the engine stops here.
  pure def oneToken(x: State, i: int, stops: bool): State = {
    val e = x.active.get(i)
    val l = x.eng.get(i)
    val n = l.count + 1
    val hold = l.pauseAt == n and not(stops)
    val done = (n == l.max or stops)
    val y = { ...x,
      eng: x.eng.set(i, { ...l, count: n, held: hold and not(done) }),
      active: x.active.set(i, { ...e, ready: true, count: e.count + 1, heldAt: if (hold and not(done)) x.now else e.heldAt }) }
      .upd(e.job, o => { ...o, sent: o.sent + 1, held: if (hold and not(done)) true else o.held })
    if (done) { ...y, eng: y.eng.drop(i) }.flag(not(stops) and y.jobs.get(e.job).sent != attr(e.job).max, "shortReply")
      .deliverEnd(e.job).release(i)
    else y
  }
  // events.rs:511-546 publish_paused
  pure def pauseLease(x: State, v: int): State = {
    val e = x.active.get(v)
    val p: Paused = { job: e.job, gen: e.already + e.count, orig: x.shownId(v), epoch: x.epoch, at: x.now, ended: false }
    { ...x, active: x.active.drop(v), eng: x.eng.drop(v), blocked: true, nPauses: x.nPauses + 1 }
      .addFree(e.class, 1).upd(e.job, o => { ...o, held: false }).insertPaused(p)
  }
  // batch_session_publish.h:199 EndDeadEnd: an error takes the place of the token, and the engine frees the slot and its pages.
  // events.rs:657-675 publish: the first dead end of an implicit grammar takes only the grammar away. The job pauses with the
  // tokens that it has. Its own end is the reason to resume, also when other leases run. Each other dead end ends the turn.
  pure def deadEnd(x: State, i: int): State = {
    val e = x.active.get(i)
    val y = { ...x, eng: x.eng.drop(i), nDead: x.nDead + 1 }
    // drop_implicit_constraint reads the mark of this job only: a sibling can hold the grammar that its leader lost.
    if (FIX_DEAD_END > 0 and attr(e.job).soft and not(x.jobs.get(e.job).bare)) {
      val p: Paused = { job: e.job, gen: e.already + e.count, orig: x.shownId(i), epoch: x.epoch, at: x.now, ended: false }
      val z = { ...y, active: y.active.drop(i) }.addFree(e.class, 1).upd(e.job, o => { ...o, held: false, bare: true }).insertPaused(p)
      { ...z, blocked: false, epoch: z.epoch + 1 }.ghostEnded()                                // events.rs:695-698 lease_ended
    }
    else y.flag(attr(e.job).soft, "grammarEndsTurn").deliverEnd(e.job).release(i)
  }
  pure def runPass(x: State, ids: Set[int], victim: int, stopper: int, dead: Set[int]): State = {
    // A growing lease pauses the victim (qwen4_kv_pool.h:626-682); the pause has no token. The server releases the leases
    // that ended after all events of the pass (events.rs:622-676), and publish_paused counts these ends in paused_epoch.
    val y = if (victim != 0) x.pauseLease(victim) else x
    val z = ordered(ids.exclude(Set(victim)), x.nextId).foldl(y, (acc, i) =>
      if (dead.contains(i)) acc.deadEnd(i) else acc.oneToken(i, i == stopper))
    // The engine ends the finished leases before it pauses one (batch_session_publish.h:20-55), so their pages
    // were free before the pause: they are no reason to resume, and the pool stays blocked.
    if (victim == 0) z
    else { ...z, blocked: FIX_PAUSE_EPOCH > 0 or z.blocked, paused: z.paused.foldl([], (acc, p) => acc.append(
      if (p.job != x.active.get(victim).job) p else { ...p, ended: false, epoch: if (FIX_PAUSE_EPOCH > 0) z.epoch else p.epoch })) }
  }

  // ---- Actions of the worker ----
  // dispatch.rs expire_output_timeouts: a client kept its output queue full for OUTPUT_TIMEOUT. The error is the end of its
  // reply (Shared::try_deliver takes the job out of owned). A paused job leaves at once, a lease closes in the same pass.
  pure def expireJob(x: State, j: JobId): State = {
    val y = x.deliverEnd(j).upd(j, o => { ...o, cancelled: true, owned: false })
    if (x.running(j)) y else { ...y, paused: y.paused.select(p => p.job != j), blocked: false }.forget(j)
  }
  // batch.rs work_once calls it before serve_held and again before schedule, there with the close.
  action expire(j: JobId): bool = all {
    s.before(Set("held", "schedule")), s.nSlow < MAX_SLOW, not(s.jobs.get(j).cancelled),
    s.running(j) or s.paused.indices().exists(i => s.paused.nth(i).job == j),
    val x = { ...s.expireJob(j), nSlow: s.nSlow + 1 }
    s' = if (s.pc == "schedule") x.closeCancelled() else x,
  }
  // batch.rs:899 serve_held: one continuation, or the lifts after the last one.
  action serveHeld(want: str): bool = all {
    s.pc == "held",
    if (s.appends.length() > 0) s' = s.serveOne(want)
    else s' = { ...s.liftAll(), pc: "cancelled" },
  }
  // batch.rs:900
  action closeLeases = all { s.pc == "cancelled", s' = { ...s.closeCancelled(), pc: "fork" } }
  // batch.rs:912
  action forkPhase(want: str): bool = all {
    s.pc == "fork",
    val r = s.forkSiblings(want)
    s' = { ...r.x, pc: "admit", forked: r.ok },
  }
  // batch.rs:913-915
  action admitPhase(want: str, reads: bool): bool = all {
    s.pc == "admit",
    val r = s.admit(want, reads)
    val again = r.ok or s.forked
    s' = { ...r.x.flag(not(again) and r.x.missedResume(), "missedResume").flag(not(again) and r.x.stalled(), "continuationStalls"), pc: if (again) "fork" else "schedule", forked: false },
  }
  // batch.rs:930
  action prefillOne(i: int, victim: int, stopper: int, dead: Set[int]): bool = all {
    s.pc == "schedule", s.prefills().contains(i), dead.intersect(Set(victim, stopper)) == Set(),
    s' = { ...s.runPass(Set(i), victim, stopper, dead), pc: "late" },
  }
  // A chunk that ends before the prompt does (--interleave-rows, CRUCIBLE_PREFILL_ADAPT): the rows move, and no token comes.
  action prefillPart(i: int, victim: int): bool = all {
    s.pc == "schedule", s.nParts < MAX_PARTS, s.prefills().contains(i),
    val e = s.active.get(i)
    all {
      e.rows + PART < attr(e.job).prompt + e.already,
      val x = { ...s, nParts: s.nParts + 1, active: s.active.set(i, { ...e, rows: e.rows + PART }) }
      s' = { ...(if (victim != 0) x.pauseLease(victim) else x), pc: "late" },
    },
  }
  action stepAll(victim: int, stopper: int, dead: Set[int]): bool = all {
    s.pc == "schedule", s.readyIds() != Set(), dead.intersect(Set(victim, stopper)) == Set(),
    // dispatch.rs:493-512 and the decode row of the engine
    val marked = s.readyIds().fold(s, (x, i) => { ...x, active: x.active.setBy(i, e => { ...e, stepped: true }),
      eng: x.eng.setBy(i, l => { ...l, stepped: true }) })
    s' = { ...marked.runPass(s.readyIds(), victim, stopper, dead), pc: "late" },
  }
  action noCommand = all { s.pc == "schedule", s.readyIds() == Set(), s.prefills() == Set(), s' = { ...s, pc: "late" } }
  // The end of work_once: a client that left during the command gives its slot back before the next pass.
  action lateClose = all { s.pc == "late", s' = { ...s.closeCancelled(), pc: "held" } }

  // ---- Actions of the handlers, the clock and the PD helper ----
  // A handler step runs just before a phase that reads what the step writes. At another time it gives the same result,
  // because the phases between do not read or write its data. This keeps the number of orders small. secondAppend is not
  // exact: it runs only between two steps of serve_held.
  pure def before(x: State, phases: Set[str]): bool = phases.contains(x.pc)
  // batch_backend.rs:916-939 batch_submit_checked, 943 batch_submit_choices: one queue entry for a group.
  // The queue is read by admit, the reservation also by serve_held.
  action submit(j: JobId): bool = all {
    s.before(Set("held", "admit")),
    not(s.jobs.get(j).sub), attr(j).after == "", attr(j).leader == "", s.pending + reserved(j) <= CFG.limit,
    val x = s.reserveId(j)
    s' = { ...x, queue: x.queue.append(j), pending: x.pending + reserved(j), jobs: x.jobs.keys().mapBy(k =>
      if (k == j or attr(k).leader == j) { ...x.jobs.get(k), sub: true, owned: true, tracked: MAX_API == 0 } else x.jobs.get(k)) },
  }
  // A request that has its ID and waits, for example for its images. Another request can overtake it.
  action reserve(j: JobId): bool = all {
    s.before(Set("held", "fork", "admit")), s.nReserves < MAX_RESERVES,
    s.jobs.get(j).own == 0, attr(j).after == "", attr(j).leader == "",
    s' = { ...s, nReserves: s.nReserves + 1 }.reserveId(j),
  }

  // ---- POST /v1/requests/{id}/cancel (active_requests.rs) ----
  // Entry::add, after the submit of the job. The push and the read of the flag are under the lock of the job list.
  action track(j: JobId): bool = all {
    s.jobs.get(j).sub, not(s.jobs.get(j).tracked),
    val x = s.upd(j, o => { ...o, tracked: true })
    s' = if (s.reqs.get(rootOf(j)).flag) x.leaveJob(j) else x,
  }
  // ActiveRequests::cancel removes the entry and sets the flag under one lock. The caller gets 200 only from this call.
  action apiCancel(r: JobId): bool = all {
    s.reqs.get(r).listed, s.nApi < MAX_API,
    val x = { ...s, nApi: s.nApi + 1, reqs: s.reqs.setBy(r, q => { ...q, listed: false, flag: true, read: not(API_STEPS) }) }
    s' = if (API_STEPS) x else group(r).filter(j => x.jobs.get(j).tracked).fold(x, (y, j) => y.leaveJob(j)),
  }
  // Entry::live_jobs reads the list under its lock, then cancel_jobs stops one job after the other.
  action apiRead(r: JobId): bool = all {
    s.reqs.get(r).flag, not(s.reqs.get(r).read),
    s' = { ...s, reqs: s.reqs.setBy(r, q => { ...q, read: true, todo: group(r).filter(j => s.jobs.get(j).tracked) }) },
  }
  action apiStop(r: JobId, j: JobId): bool = all {
    s.reqs.get(r).todo.contains(j),
    s' = { ...s, reqs: s.reqs.setBy(r, q => { ...q, todo: q.todo.exclude(Set(j)) }) }.leaveJob(j),
  }
  // The handler has the end of each choice. Registration::settle removes the entry and then reads the flag.
  pure def answered(x: State, j: JobId): bool = x.jobs.get(j).ends == 1 or JOBS.exists(f => attr(f).after == j and x.jobs.get(f).ends == 1)
  action settle(r: JobId): bool = all {
    MAX_API > 0, s.reqs.get(r).end == "none", s.jobs.get(r).sub,
    group(r).forall(j => attr(j).after != "" or s.answered(j)),
    s' = { ...s, reqs: s.reqs.setBy(r, q => { ...q, listed: false, end: if (q.flag) "499" else "reply" }) },
  }
  // The client leaves (SchedJob::cancel_job).
  action cancel(j: JobId): bool = all {
    s.jobs.get(j).sub, s.jobs.get(j).owned, not(s.jobs.get(j).cancelled), s.nCancels < MAX_CANCELS,
    s' = { ...s, nCancels: s.nCancels + 1 }.leaveJob(j),
  }
  // batch_backend.rs:871-883: the handler of L got the token at the cap. It reads is_held and builds the continuation,
  // which sets the weak link (backend/submit.rs build_job).
  // is_held changes in schedule and in serve_held only, and the close phases read the link.
  action contStart = all {
    s.before(Set("held", "cancelled", "late")),
    JOBS.contains("F"), s.cont == "idle", s.jobs.get("L").cap, s.jobs.get("L").sent >= attr("L").cap, not(s.jobs.get("L").cancelled),
    s' = { ...s, cont: if (s.jobs.get("L").held) "append" else "submit" }.upd("L", o => { ...o, link: "F" }),
  }
  // append.rs:38-52 enqueue_append. false: 503.
  pure def takesAppend(x: State, f: JobId): bool =
    x.appends.length() < CFG.maxAppends and not(x.appends.indices().exists(i => attr(x.appends.nth(i)).after == attr(f).after))
  // An error of the continuation ends the answer: the client guard cancels the first job.
  action contAppend = all {
    s.cont == "append", s.before(Set("held")),
    if (s.takesAppend("F")) s' = { ...s, cont: "done", appends: s.appends.append("F") }.upd("F", o => { ...o, sub: true, owned: true, tracked: MAX_API == 0 })
      .upd("L", o => { ...o, left: true })
    else s' = { ...s, cont: "done" }.flag(true, "replyCut").upd("L", o => { ...o, link: "" }).leaveJob("L"),
  }
  // batch_backend.rs:884
  action contSubmit = all {
    s.cont == "submit", s.before(Set("held", "admit")),
    if (s.pending + reserved("F") <= CFG.limit or FIX_ANSWER_LIMIT > 0)
      s' = { ...s, cont: "cancel", queue: s.queue.append("F"), pending: s.pending + reserved("F") }.upd("F", o => { ...o, sub: true, owned: true, tracked: MAX_API == 0 })
    else s' = { ...s, cont: "done" }.flag(true, "replyCut").upd("L", o => { ...o, link: "" }).leaveJob("L"),
  }
  // batch_backend.rs:885
  action contCancel = all { s.cont == "cancel", s' = { ...s, cont: "done" }.leaveJob("L") }
  // A second continuation of the same held job: the guard of append.rs:41-46 must refuse it while the first one waits.
  action secondAppend = all {
    s.before(Set("held")),
    JOBS.contains("G"), not(s.jobs.get("G").sub), s.appends.length() > 0, s.jobs.get("L").held, not(s.jobs.get("L").cancelled),
    // The build of G moves the weak link of L. A refused G is dropped, and the link then leads to nobody (job.rs:193-195, 231-233).
    if (s.takesAppend("G")) s' = { ...s, appends: s.appends.append("G") }.upd("G", o => { ...o, sub: true, owned: true, tracked: MAX_API == 0 }).upd("L", o => { ...o, link: "G" })
    else s' = s.upd("G", o => { ...o, sub: true, tracked: true, cancelled: true, left: true }).upd("L", o => { ...o, link: "" }),
  }
  // The thought closed at or below the cap, so the handler clears the cap (job.rs think_cap_value None).
  action clearCap = all {
    MAX_CLEARS > 0, s.before(Set("held", "fork", "admit")),
    JOBS.contains("L"), s.cont == "idle", s.jobs.get("L").cap, s.jobs.get("L").sent >= 1, s.jobs.get("L").owned,
    s' = s.upd("L", o => { ...o, cap: false }),
  }
  action tick(d: int): bool = all { s.nTicks < MAX_TICKS, s' = { ...s, now: s.now + d, nTicks: s.nTicks + 1 } }
  // admit.rs:591-597: the helper thread sends its result, then sets work_ready.
  action pdResult(j: JobId, ticket: bool): bool = all {
    s.before(Set("admit")), s.jobs.get(j).retry.kind == "preparing", not(s.jobs.get(j).retry.done), ticket implies not(s.jobs.get(j).cancelled),
    s' = s.upd(j, o => { ...o, retry: { kind: "preparing", done: true, ticket: ticket }, ticket: if (ticket) "issued" else o.ticket }),
  }

  action init = s' = {
    pc: "held", forked: false, now: 0,
    jobs: JOBS.mapBy(j => { sub: false, cancelled: false, owned: false, held: false, cap: attr(j).cap > 0, link: "", arrived: 0,
      first: -1, next: -1, pfx: 0, retry: NO_RETRY, stage: NO_STAGE, hint: attr(j).hint, own: 0, bare: false, fresh: false, shown: 0, tracked: false, left: false, sent: 0, ends: 0, ticket: "none",
      pend: -1, lifted: false, noPages: false }),
    queue: [], appends: [], siblings: [], waiting: [], active: Map(), paused: [], kept: [],
    free: CLASSES.mapBy(c => CFG.slots.indices().filter(i => CFG.slots.nth(i) == c).size()),
    blocked: false, slow: false, epoch: 0, nextId: 1, arrivals: 0, pending: 0, counter: 1,
    reqs: JOBS.filter(j => rootOf(j) == j).mapBy(_ => { listed: false, flag: false, read: false, todo: Set(), end: "none" }), eng: Map(), cont: "idle", bad: Set(),
    nBusy: 0, nPend: 0, nFull: 0, nPauses: 0, nCancels: 0, nTicks: 0, nStops: 0, nReads: 0,
    nReserves: 0, nApi: 0, nSlow: 0, nParts: 0, nDead: 0,
  }

  pure def wants(x: State): Set[str] = Set("ok", "miss", "busy", "pending", "full").filter(w =>
    (w == "miss" implies JOBS.exists(j => x.jobs.get(j).hint)) and (w == "busy" implies CFG.pool and x.nBusy < MAX_BUSY)
      and (w == "pending" implies x.nPend < MAX_PEND and JOBS.exists(j => attr(j).constr))
      and (w == "full" implies x.nFull < MAX_FULL and JOBS.exists(j => attr(j).constr)))
  // A lease that the engine can pause. The real rule takes the newest lease and never the only one
  // (qwen4_kv_pool.h:626-682); any lease with a peer covers that rule and the other backends.
  pure def victims(x: State): Set[int] =
    if (CFG.pool and x.nPauses < MAX_PAUSES and x.eng.keys().size() > 1) x.eng.keys().union(Set(0)) else Set(0)
  pure def stoppers(x: State): Set[int] = if (x.nStops < MAX_STOPS) x.eng.keys().union(Set(0)) else Set(0)
  // The leases of the pass that find no legal token. Each lease with a grammar can, also at its first token.
  pure def deads(x: State, ids: Set[int]): Set[Set[int]] =
    ids.filter(i => x.eng.get(i).gram).powerset().filter(d => d.size() <= MAX_DEAD - x.nDead)

  action step = any {
    nondet want = s.wants().oneOf()
    serveHeld(want),
    closeLeases,
    nondet want = s.wants().oneOf()
    forkPhase(want),
    nondet want = s.wants().oneOf()
    nondet reads = (if (CFG.disk and s.nReads < MAX_READS) Set(true, false) else Set(false)).oneOf()
    admitPhase(want, reads),
    nondet lease = s.prefills().oneOf()
    nondet victim = s.victims().oneOf()
    nondet stopper = s.stoppers().oneOf()
    nondet dead = s.deads(Set(lease)).oneOf()
    prefillOne(lease, victim, stopper, dead),
    nondet victim = s.victims().oneOf()
    nondet stopper = s.stoppers().oneOf()
    nondet dead = s.deads(s.readyIds()).oneOf()
    stepAll(victim, stopper, dead),
    nondet lease = s.prefills().oneOf()
    nondet victim = s.victims().oneOf()
    prefillPart(lease, victim),
    noCommand,
    lateClose,
    nondet j = JOBS.oneOf()
    expire(j),
    nondet j = JOBS.oneOf()
    submit(j),
    nondet j = JOBS.oneOf()
    reserve(j),
    nondet j = JOBS.oneOf()
    track(j),
    nondet r = s.reqs.keys().oneOf()
    apiCancel(r),
    nondet r = s.reqs.keys().oneOf()
    apiRead(r),
    nondet r = s.reqs.keys().oneOf()
    nondet j = JOBS.oneOf()
    apiStop(r, j),
    nondet r = s.reqs.keys().oneOf()
    settle(r),
    nondet j = JOBS.oneOf()
    cancel(j),
    contStart, contAppend, contSubmit, contCancel, secondAppend, clearCap,
    nondet d = CFG.ticks.oneOf()
    tick(d),
    nondet j = JOBS.oneOf()
    nondet ticket = Set(true, false).oneOf()
    pdResult(j, ticket),
  }

  // ---- Properties ----
  pure def places(x: State, j: JobId): int =
    x.queue.select(k => k == j).length() + x.appends.select(k => k == j).length() + x.siblings.select(k => k == j).length()
      + x.waiting.select(k => k == j).length() + x.active.keys().filter(i => x.active.get(i).job == j).size()
      + x.paused.select(p => p.job == j).length()
      // A sibling of a queued leader is part of that queue entry.
      + (if (attr(j).leader != "" and x.queue.has(attr(j).leader)) 1 else 0)

  // Each slot has one owner: free, one lease, or kept for one continuation. The engine and the server agree on each lease.
  val slotOwnership =
    CLASSES.forall(c => s.free.get(c) >= 0 and
      s.free.get(c) + s.active.keys().filter(i => s.active.get(i).class == c).size() + s.kept.select(k => k.class == c).length()
        == CFG.slots.indices().filter(i => CFG.slots.nth(i) == c).size())
    and s.active.keys() == s.eng.keys()
    and s.active.keys().forall(i => {
      val e = s.active.get(i)
      val l = s.eng.get(i)
      e.job == l.job and e.class == l.class and e.count == l.count and (e.heldAt >= 0) == l.held and (l.held implies s.jobs.get(e.job).held)
    })
  // A request that a client can wait for is in exactly one place. A request that ended is in none.
  // The end of a slow client comes before the close of its lease, in the same pass.
  val noLostJob = JOBS.forall(j => {
    val o = s.jobs.get(j)
    val closing = o.cancelled and o.ends == 1 and s.running(j) and (s.pc == "held" or s.pc == "cancelled")
    s.places(j) == (if (o.owned or closing) 1 else 0)
  })
  // A client that stayed gets exactly one end. No client gets two.
  val oneEnd = JOBS.forall(j => {
    val o = s.jobs.get(j)
    o.ends <= 1 and (o.sub and not(o.owned) and not(o.left) implies o.ends == 1) and (o.owned implies o.ends == 0)
  })
  // The client gets each token once, also over a pause: the lease or the paused record goes on after the last sent token,
  // and a reply that no stop token ends has max_tokens tokens.
  val noLostToken = not(s.bad.contains("shortReply")) and
    s.active.keys().forall(i => s.jobs.get(s.active.get(i).job).sent == s.active.get(i).already + s.active.get(i).count)
    and s.paused.indices().forall(i => s.jobs.get(s.paused.nth(i).job).sent == s.paused.nth(i).gen)
  // The tokens that wait for a slot are the reservation of the queue (admission.rs).
  val reservationExact = s.pending == JOBS.fold(0, (n, j) => n + (if (s.queue.has(j) or s.waiting.has(j)) reserved(j) else 0))
  // Rows of one request never serve another tenant or mode.
  val isolation = not(s.bad.contains("crossTenant"))
  // A fork copies only a lease that is at the end of the same prompt.
  val forkAtPromptEnd = not(s.bad.contains("staleFork"))
  // enqueue_append: one continuation for each held job, in a bounded queue.
  val appendQueue = s.appends.length() <= CFG.maxAppends
    and s.appends.indices().forall(a => s.appends.indices().forall(b => a != b implies attr(s.appends.nth(a)).after != attr(s.appends.nth(b)).after))
  // The stepped mark of an entry says if its lease ran a decode row.
  val steppedMark = s.active.keys().forall(i => s.active.get(i).stepped == s.eng.get(i).stepped)
  // On an engine with holds, a job stops at its think cap until the answer comes, the thought closed, or the timeout passed.
  val stopsAtCap = CFG.hold implies JOBS.forall(j => {
    val o = s.jobs.get(j)
    attr(j).cap > 0 and o.cap and not(o.lifted) implies o.sent <= attr(j).cap
  })
  // The engine never refuses an open for good, and it picks the slot class that the server took.
  val openFits = not(s.bad.contains("wrongRefusal")) and not(s.bad.contains("slotMismatch"))
  // A remote payload stays with its job until an open takes it.
  val ticketKept = not(s.bad.contains("ticketLost")) and JOBS.forall(j => {
    val o = s.jobs.get(j)
    o.ticket == "issued" and o.owned implies o.retry.ticket
  })
  // No open while the grammar backoff runs.
  val backoffKept = not(s.bad.contains("openInBackoff"))
  // COMPILE_TIMEOUT comes only after a grammar wait of COMPILE_WAIT_SECONDS.
  val compileBudget = not(s.bad.contains("earlyCompileTimeout"))
  // A full queue (grammar compile queue, admission limit) does not end a reply that already gave output.
  val replyGoesOn = not(s.bad.contains("replyCut"))
  // The client did not ask for an implicit grammar, so no refusal of an open, no slow compile and no dead end ends the turn.
  val implicitGoesOn = not(s.bad.contains("grammarEndsTurn"))
  // A job that lost its implicit grammar has no lease with a grammar any more, so it has one dead end at most.
  val grammarStaysOff = s.eng.keys().forall(i => s.eng.get(i).gram implies not(s.jobs.get(s.eng.get(i).job).bare))
  // A later request does not take the slot of a job that waits for its implicit grammar.
  val implicitKeepsPlace = not(s.bad.contains("passedImplicit"))
  // No job waits for an implicit grammar that did not compile in IMPLICIT_WAIT.
  val implicitWaitIsShort = JOBS.forall(j => s.jobs.get(j).first >= 0 and s.implicit(j) implies s.jobs.get(j).next - s.jobs.get(j).first <= IMPLICIT_WAIT)
  // The siblings wait for a leader that pauses before its first token.
  val siblingsWait = not(s.bad.contains("leaderMissed"))
  // A continuation does not wait behind the pool block of other jobs while a slot for it is free.
  pure def stalled(x: State): bool = x.blocked and x.active.keys() != Set() and x.waiting.indices().exists(i => {
    val j = x.waiting.nth(i)
    attr(j).after != "" and not(x.jobs.get(j).cancelled) and not(x.running(attr(j).after)) and not(x.backsOff(j))
      and not(x.jobs.get(j).noPages) and x.slotFor(need(j)) != 0
  })
  val continuationGoesOn = not(s.bad.contains("continuationStalls"))
  // A new request does not take a slot that a paused job can use.
  val pausedFirst = not(s.bad.contains("passedPaused"))
  // A paused job resumes only after a lease ended or when no lease runs.
  val noThrash = not(s.bad.contains("resumeTooSoon"))
  // A paused job that can resume does resume in the same pass. A blocked pool with no lease, or with a job that waits for its
  // grammar, can mean that the engine refused this resume in this pass. The job then tries again in the next pass.
  pure def missedResume(x: State): bool = x.paused.indices().exists(i => {
    val p = x.paused.nth(i)
    not(x.jobs.get(p.job).cancelled) and not(x.waitsAtCap(p)) and not(x.backsOff(p.job)) and x.slotFor(need(p.job)) != 0
      and (if (x.blocked) p.ended and x.jobs.get(p.job).first < 0 else p.ended or x.active.keys() == Set())
      and range(0, i).select(k => need(x.paused.nth(k).job) <= x.slotFor(need(p.job))).length() == 0
  })
  val resumesInTime = not(s.bad.contains("missedResume"))
  // One ID names one request: no open takes an ID that another request has.
  val idIsUnique = not(s.bad.contains("idReused"))
  // The log lines and the list show one ID for the whole life of a request.
  val shownIdStays = not(s.bad.contains("idChanged")) and JOBS.forall(j => {
    val o = s.jobs.get(j)
    o.own != 0 implies o.shown == o.own
  }) and s.active.keys().forall(i => s.shownId(i) == s.jobs.get(s.active.get(i).job).shown)
    and s.paused.indices().forall(i => s.paused.nth(i).orig == s.jobs.get(s.paused.nth(i).job).shown)
  // A cancel that gave 200 and a complete reply exclude each other.
  val oneWinner = s.reqs.keys().forall(r => not(s.reqs.get(r).flag and s.reqs.get(r).end == "reply"))
  // After the 200, each job that the handler told the list about is stopped: the choices, the answer and a late one.
  val cancelReachesAll = s.reqs.keys().forall(r => {
    val q = s.reqs.get(r)
    q.flag and q.read and q.todo == Set() implies group(r).forall(j => s.jobs.get(j).tracked implies s.jobs.get(j).cancelled)
  })

  // No job waits for ever: when the engine takes each open and each timer ran out, the next pass of the worker does
  // something as long as a job or a kept slot is there.
  val noStuckJob = {
    val t = { ...s, now: s.now + 1000, jobs: s.jobs.keys().mapBy(j => {
      val o = s.jobs.get(j)
      if (o.retry.kind == "preparing") { ...o, retry: { ...o.retry, done: true } } else o }) }
    val there = JOBS.exists(j => t.jobs.get(j).owned) or t.kept.length() > 0 or t.eng.keys() != Set()
    s.pc == "held" and there implies
      t.appends.length() > 0 or t.lifts() != Set() or t.active.keys().exists(i => t.jobs.get(t.active.get(i).job).cancelled)
        or t.readyIds() != Set() or t.prefills() != Set() or t.forkSiblings("ok").ok or t.forkSiblings("ok").x.admit("ok", false).ok
  }

  // ---- Witnesses for the traces. Each one must break: the run that breaks it reaches the rare state. ----
  pure def activeJob(x: State, j: JobId): bool = JOBS.contains(j) and x.running(j)
  // A sibling opened as a fork of a leader at its prompt end.
  val noFork = not(s.pc == "admit" and s.activeJob("S") and s.activeJob("L") and s.active.get(s.idOf("L")).count == 1)
  // The answer took the slot of the held thought (append).
  val noAppend = not(s.activeJob("F") and not(s.active.get(s.idOf("F")).ready) and s.active.get(s.idOf("F")).stepped)
  // A second continuation of one held job was refused.
  val noSecondAppend = not(JOBS.contains("G") and s.jobs.get("G").sub and s.appends.length() > 0)
  // A hold ended with no answer, and the job decoded past its cap.
  val noLift = not(JOBS.contains("L") and s.jobs.get("L").lifted and s.jobs.get("L").sent > attr("L").cap)
  // The pool paused a job, refused its first resume, and took the second one.
  val noBusyResume = not(s.nBusy > 0 and s.active.keys().exists(i => s.active.get(i).already > 0))
  // F1: a reply that has output waits for its grammar, more than COMPILE_WAIT_SECONDS after a first wait.
  val noLateWait = not(s.nPend > 1 and JOBS.exists(j => s.jobs.get(j).sent > 0 and s.jobs.get(j).first > COMPILE_WAIT))
  // F2: a paused job, a continuation or a sibling waits for a full compile queue.
  val noFullResume = not(s.nFull > 0 and s.nPend == 0 and s.paused.indices().exists(i => s.paused.nth(i).gen > 0 and s.jobs.get(s.paused.nth(i).job).first >= 0))
  val noFullAnswer = not(s.nFull > 1 and s.nPend == 0 and JOBS.contains("F") and s.jobs.get("F").first >= 0)
  val noFullSibling = not(s.nFull > 0 and s.nPend == 0 and s.waiting.has("S") and s.jobs.get("S").first >= 0 and s.jobs.get("L").sent > 0)
  // F3: a continuation has its kept slot while its grammar compiles and the pool is blocked.
  val noKeptWait = not(s.blocked and s.active.keys() != Set() and s.kept.indices().exists(i => {
    val f = s.jobs.get(s.kept.nth(i).first).link
    f != "" and s.jobs.get(f).first >= 0
  }))
  // F4: a sibling forked a leader that paused in its prompt and resumed.
  val noLateFork = not(s.pc == "admit" and s.activeJob("S") and s.activeJob("L") and s.active.get(s.idOf("L")).orig != 0 and s.active.get(s.idOf("L")).count == 1)
  // F5: a lease ended in the pass of a pause, and another one still runs.
  val noPauseWithEnd = not(s.pc == "admit" and s.active.keys() != Set() and s.paused.indices().exists(i => s.paused.nth(i).epoch == s.epoch and s.epoch > 0))
  // F6: an answer passed the admission limit and waits in the queue.
  val noOverLimitAnswer = not(s.pending > CFG.limit and JOBS.exists(j => attr(j).after != "" and (s.waiting.has(j) or s.queue.has(j))))
  // A request opens with its reserved ID after a younger one, and a full pool or a pause gives it a second engine ID.
  val noOldId = not(s.active.keys().exists(i => s.jobs.get(s.active.get(i).job).own == i and s.nextId > i + 1))
  val noSecondId = not(s.active.keys().exists(i => s.jobs.get(s.active.get(i).job).own != 0 and s.jobs.get(s.active.get(i).job).own != i
    and s.active.get(i).orig == 0 and attr(s.active.get(i).job).after == ""))
  // An API cancel stops a queued request, a complete group, and a job that enters the list after it. A reply wins once.
  val noQueuedCancel = not(s.nApi > 0 and s.reqs.keys().exists(r => s.reqs.get(r).flag and s.waiting.has(r)))
  val noGroupCancel = not(s.nApi > 0 and s.activeJob("S") and s.activeJob("L") and s.jobs.get("S").cancelled and s.jobs.get("L").cancelled)
  val noLateTrack = not(s.nApi > 0 and JOBS.exists(j => s.jobs.get(j).owned and not(s.jobs.get(j).tracked) and s.reqs.get(rootOf(j)).flag))
  val noSettled = not(s.reqs.keys().exists(r => s.reqs.get(r).end == "reply"))
  // The cancel comes between the last end of a job and the settle.
  val noLostSettle = not(s.reqs.keys().exists(r => s.reqs.get(r).end == "499"))
  // The output timeout ends a paused job.
  val noSlowPaused = not(s.nSlow > 0 and s.nPauses > 0 and s.active.keys() != Set() and JOBS.exists(j => s.jobs.get(j).ends == 1
    and s.jobs.get(j).cancelled and not(s.jobs.get(j).left) and s.jobs.get(j).sent > 0 and s.jobs.get(j).sent < attr(j).max and not(s.running(j))))
  // A leader is in the middle of its prompt while a sibling waits.
  val noPartLeader = not(s.pc == "fork" and s.siblings.length() > 0 and s.active.keys().exists(i => s.active.get(i).rows > 0 and not(s.active.get(i).ready)
    and attr(s.siblings.nth(0)).leader == s.active.get(i).job))
  // A free slot waits for an implicit grammar while a later request is in the queue. A paused job keeps its place in the same way.
  val noImplicitHold = not(s.pc == "schedule" and s.waiting.has("X") and s.implicit("X") and s.backsOff("X") and s.waiting.has("Z"))
  val noPausedCompile = not(s.pc == "schedule" and s.waiting.length() > 0 and s.free.get(8) > 0 and s.paused.indices().exists(i => s.implicit(s.paused.nth(i).job) and s.backsOff(s.paused.nth(i).job)))
  val noPausedOrder = not(s.pc == "schedule" and not(s.blocked) and s.paused.length() > 1 and s.free.get(8) > 0
    and s.implicit(s.paused.nth(0).job) and s.backsOff(s.paused.nth(0).job) and not(s.backsOff(s.paused.nth(1).job)))
  // A slow compile, a refusal at a resume, and a grammar that opens after a slow one.
  val noSlowMark = not(s.slow and s.active.keys().exists(i => s.dropped(s.active.get(i).job)))
  val noBareResume = not(s.active.keys().exists(i => s.active.get(i).already > 0 and s.dropped(s.active.get(i).job)))
  val noFastAgain = not(not(s.slow) and s.nPend > 0 and JOBS.exists(j => s.jobs.get(j).bare) and s.nFull == 0)
  // The answer took the slot of its thought, or a sibling opened, with no grammar, because their first job lost it.
  val noBareAppend = not(s.activeJob("F") and s.active.get(s.idOf("F")).stepped and not(s.active.get(s.idOf("F")).ready) and s.jobs.get("L").bare)
  val noBareSibling = not(s.activeJob("S") and s.jobs.get("L").bare and s.nBusy + s.nPauses == 0)
  // F9: a job goes on after a dead end while another lease runs.
  val noDeadResume = not(s.nDead > 0 and s.nPauses == 0 and s.active.keys().size() > 1 and s.active.keys().exists(i => s.active.get(i).already > 0 and s.active.get(i).count > 0))
  // A leader reached a dead end before its first token, and a sibling forked its second lease.
  val noDeadLeader = not(s.pc == "admit" and s.nDead > 0 and s.nPauses == 0 and s.activeJob("S") and s.activeJob("L")
    and s.active.get(s.idOf("L")).orig != 0 and s.active.get(s.idOf("L")).already == 0 and s.active.get(s.idOf("L")).count == 1)
  // A sibling reached a dead end with the grammar that its leader lost before.
  val noDeadSibling = not(s.paused.indices().exists(i => s.paused.nth(i).job == "S" and s.jobs.get("S").bare and s.paused.indices().exists(k =>
    s.paused.nth(k).job == "L" and s.jobs.get("L").bare and s.paused.nth(k).epoch < s.paused.nth(i).epoch)))
  // An answer reached a dead end in the slot of its thought and goes on.
  val noDeadAnswer = not(s.nDead > 0 and s.activeJob("F") and s.jobs.get("F").bare and s.active.get(s.idOf("F")).already > 0)
  // Two dead ends and a pause of the pool in one pass: the first job has the epoch before the two ends, and the victim the one after them.
  val noDeadPair = not(s.pc == "late" and s.nDead > 1 and s.nPauses > 0 and s.paused.length() > 2
    and s.paused.indices().exists(i => s.paused.nth(i).epoch == s.epoch) and s.paused.indices().exists(i => s.paused.nth(i).epoch == s.epoch - 2))
  // The dead end of a grammar that the client asked for ends the reply in the middle.
  val noDeadTurn = not(s.nDead > 0 and s.active.keys() != Set() and JOBS.exists(j => not(attr(j).soft) and s.jobs.get(j).ends == 1 and s.jobs.get(j).sent > 0 and s.jobs.get(j).sent < attr(j).max))
  // A kept slot waits for its continuation.
  val noKept = s.kept.length() == 0
  // A leader paused before its first token.
  val noFreshPause = not(s.siblings.length() > 0 and s.paused.length() > 0)
  // A free slot stays free, because a paused job has the first right to it.
  val noPausedBlock = not(s.pc == "schedule" and not(s.blocked) and s.waiting.length() > 0
    and CLASSES.exists(c => s.free.get(c) > 0 and s.pausedBlocks(c)))
  // Two jobs are paused at the same time.
  val noTwoPaused = s.paused.length() < 2
  // A remote payload waits for a disk read, and an open takes it later.
  val noStagedTicket = not(JOBS.exists(j => s.jobs.get(j).retry.kind == "staging" and s.jobs.get(j).retry.ticket))
  val noClaim = not(JOBS.exists(j => s.jobs.get(j).ticket == "claimed"))
  // A request waits for the shared prefix of another one.
  val noPrefixWait = not(JOBS.exists(j => s.jobs.get(j).pfx != 0))
}
