// The life of an in-process engine plugin: load, the owner thread, interleaved prefill passes over the paged KV pool,
// the watchdog, and the shutdown of the server. The code is at commit e4dc421. README.md has the scope and the results.
//
// Paths in the comments: "link" is rust/crucible-server/src/cli/plugin_link.rs, "plugin" is rust/crucible-ffi/src/plugin.rs,
// "backend" is rust/crucible-server/src/sched/batch_backend.rs, "capi" is engine/ffi/crucible_c_api.cc,
// "pool" is engine/runtime/qwen4_kv_pool.h, "prefill" is engine/serve/batch_session_prefill.h,
// "publish" is engine/serve/batch_session_publish.h, "trunk" is engine/runtime/prefill_engine.inc and
// "nemo" is engine/ffi/nemochonk_backend.h.
module pluginShutdownPass {
  // The bounds. fv.json replaces them for each scope.
  pure val REQS = Set(1, 2, 3)
  pure val PAGES = Set(1, 2, 3, 4)
  pure val LAYERS = 4
  pure val CLOSERS = Set(1)
  pure val WATCH = false         // the watchdog runs
  pure val SLOW = false          // the event queue can be full
  pure val REGROW = true        // false: a request needs a new page only at its first decode row (the replay)
  pure val FAMILIES = Set("batch", "nemo")

  // The watchdog: ticks without a line before the engine is reported, and the disk bound (engine_wait.rs:15-17).
  pure val SILENT_TICKS = 2
  pure val DISK_TICKS = 4

  // The owner thread leaves the plugin in this order.
  pure val TEARDOWN = List(
    "finish",   // capi:768-783, serve/batched_serve.h:113-116
    "session",  // serve/batched_serve.h:123-134, ffi/plugin_batch_serve.h: the session goes first
    "engine",   // serve/batched_serve.h:123-134
    "handle",   // capi:787-791, ffi/engine_ffi.hip:298: the claim, then the handle
    "arc",      // plugin:244-249, 346-357: the library reference is the last field
    "guard",    // link:275-288: exit code, fatal, then thread_done
    "tls",      // the thread_local destructors of the plugin (capi: last_error)
    "ended"
  )

  type Eng = { order: List[int], st: int -> str, pages: int -> Set[int], full: int -> bool, dead: bool, lifo: bool,
               skip: bool }
  type Pass = { on: bool, sub: str, id: int, decs: Set[int], layer: int, abort: bool, view: Set[int], pin: int }
  type Own = { pc: str, cmd: bool, stop: bool, poisoned: bool, done: bool, blocked: bool }
  type Lib = { mapped: bool, resident: bool, arc: bool, handle: str, session: bool, engine: bool,
               tls: bool }
  type Host = { exit: str, started: str, closed: bool, tx: bool, join: bool, lock: int, c: int -> str,
                unjoined: int, joins: int, pixels: bool, cancel: int }
  type Watch = { silent: int, since: int, total: int, fatal: bool }
  type Bad = { uaf: bool, order: bool, unmapped: bool, flush: bool, pixel: bool }

  var family: str
  var eng: Eng
  var pass: Pass
  var own: Own
  var lib: Lib
  var host: Host
  var watch: Watch
  var bad: Bad   // ghost: what a freed or missing resource would have done

  pure val NO_PASS = { on: false, sub: "none", id: 0, decs: Set(), layer: 0, abort: false, view: Set(), pin: 0 }

  // ---------------------------------------------------------------- the page pool and the slots

  pure def isActive(e: Eng, r: int): bool = or { e.st.get(r) == "prompt", e.st.get(r) == "decode" }
  pure def freePages(e: Eng): Set[int] = PAGES.filter(p => not(REQS.exists(r => e.pages.get(r).contains(p))))
  pure def lowest(s: Set[int]): int = s.fold(99, (a, b) => if (b < a) b else a)
  // pool:643-653 and nemo:1948: the highest admission order that is not the pinned prompt.
  pure def newest(e: Eng, pin: int): int = e.order.foldl(0, (acc, r) => if (r == pin) acc else r)
  // The rule itself, for the check of newest: no other request that may pause is newer than v.
  pure def isNewest(e: Eng, v: int, pin: int): bool =
    e.order.indices().forall(i => or {
      e.order[i] == v,
      e.order[i] == pin,
      e.order.indices().exists(j => and { j > i, e.order[j] == v })
    })

  // pool:728-740 and 959-969, nemo:1874-1929: the pages, the slot entry and the binding go together.
  pure def release(e: Eng, r: int, how: str): Eng = {
    ...e,
    order: e.order.select(x => x != r),
    pages: e.pages.set(r, Set()),
    st: e.st.set(r, how)
  }
  pure def addPage(e: Eng, r: int): Eng =
    { ...e, pages: e.pages.setBy(r, s => s.union(Set(lowest(freePages(e))))), full: e.full.set(r, REGROW) }

  // pool:612-716, nemo:1931-2005: the rows of one decode pass for one request. The pages of the model are
  // private, so a pause frees at least one page. A pass needs at most one, so the loop of the code turns at most once.
  pure def commitRow(e: Eng, r: int, grows: bool, pin: int): Eng =
    if (not(isActive(e, r))) { ...e, dead: true }
    else if (not(grows)) e
    else if (freePages(e) != Set()) addPage(e, r)
    else if (e.order.length() == 1) release(e, r, "done")                       // pool:657-661: the pool limit
    else {
      val v = newest(e, pin)
      val e1 = { ...e, lifo: or { e.lifo, not(isNewest(e, v, pin)) } }
      if (v == r) release(e1, r, "paused")                                       // pool:662-667, nemo:1950-1962
      else addPage(release(e1, v, "paused"), r)
    }

  // publish:9-33: requests that end go first, then the others add their rows, the oldest first.
  pure def commitPass(e: Eng, ids: Set[int], ends: Set[int], grows: Set[int], pin: int): Eng = {
    val afterEnds = ends.fold({ ...e, skip: false }, (acc, r) => release(acc, r, "done"))
    afterEnds.order.foldl(afterEnds, (acc, r) =>
      if (not(ids.contains(r))) acc
      else if (not(isActive(acc, r))) { ...acc, skip: true }  // publish:28: a peer's commit paused it
      else commitRow(acc, r, grows.contains(r), pin))
  }

  val decoders = REQS.filter(r => and { eng.st.get(r) == "decode", r != host.cancel })
  def mayGrow(ids: Set[int]): Set[Set[int]] = {
    val must = ids.filter(r => eng.full.get(r))
    if (REGROW) ids.powerset() else Set(must)
  }

  // ---------------------------------------------------------------- the state of the process

  val up = host.exit == "none"
  val running = and { up, host.started == "yes" }
  // The owner thread can run code of the plugin. After dlclose only a thread_local destructor is left (lib.tls).
  val inside = or {
    Set("starting", "idle", "busy", "finish", "session", "engine", "handle").contains(own.pc),
    and { own.pc == "tls", lib.tls }
  }
  val ready = and { up, own.pc == "idle", own.cmd, not(own.blocked) }

  action init = {
    nondet f = FAMILIES.oneOf()
    all {
      family' = f,
      eng' = { order: List(), st: REQS.mapBy(_ => "free"), pages: REQS.mapBy(_ => Set()),
               full: REQS.mapBy(_ => true), dead: false, lifo: false, skip: false },
      pass' = NO_PASS,
      own' = { pc: "none", cmd: false, stop: false, poisoned: false, done: false, blocked: false },
      lib' = { mapped: false, resident: false, arc: false, handle: "none", session: false, engine: false, tls: false },
      host' = { exit: "none", started: "no", closed: false, tx: false, join: false, lock: 0,
                c: CLOSERS.mapBy(_ => "none"), unjoined: 0, joins: 0, pixels: true, cancel: 0 },
      watch' = { silent: 0, since: 0, total: 0, fatal: false },
      bad' = { uaf: false, order: false, unmapped: false, flush: false, pixel: false },
    }
  }

  // link:351, engine_wait.rs:61-84: a line of the engine ends the wait, and the next wait starts both counters again.
  // After a report the watchdog has no more work.
  pure def lineCame(w: Watch): Watch = if (w.fatal) w else { ...w, silent: 0, since: 0, total: 0 }

  // ---------------------------------------------------------------- load and start

  // link:305-342, plugin:73-81: load (dlclose at the end) or load_resident (RTLD_NODELETE), then the owner thread.
  action loadPlugin(resident: bool): bool = all {
    up,
    host.started == "no",
    lib' = { ...lib, mapped: true, resident: resident, arc: true },
    own' = { ...own, pc: "starting" },
    host' = { ...host, started: "starting", unjoined: host.unjoined + 1 },  // link:25
    family' = family, eng' = eng, pass' = pass, watch' = watch, bad' = bad,
  }

  // link:367-371, capi:677-733: the backend runs, and the link gets the sender and the thread.
  action startOk = all {
    up,
    own.pc == "starting",
    lib' = { ...lib, handle: "live", session: true, engine: true },
    own' = { ...own, pc: "idle" },
    host' = { ...host, started: "yes", tx: true, join: true },
    family' = family, eng' = eng, pass' = pass, watch' = watch, bad' = bad,
  }

  // link:372-382: no handle. A refusal with events reports a start (link:374-377), any other error does not.
  action startFails(refused: bool): bool = all {
    up,
    own.pc == "starting",
    own' = { ...own, pc: "arc" },
    lib' = { ...lib, tls: true },  // capi: the error text makes last_error of this thread
    host' = if (refused) { ...host, started: "yes", tx: true, join: true } else { ...host, started: "failing" },
    family' = family, eng' = eng, pass' = pass, watch' = watch, bad' = bad,
  }

  // link:415-425: the starter joins the thread before it returns the error.
  action startJoins = all {
    up,
    host.started == "failing",
    own.pc == "ended",
    host' = { ...host, started: "failed", unjoined: host.unjoined - 1, joins: host.joins + 1 },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // ---------------------------------------------------------------- commands

  // link:442-448: the scheduler worker sends one command and waits for its batch_end. The worker reads the closed flag at
  // the top of its loop (backend:961), so a command can still follow a close.
  action sendCommand = all {
    running,
    host.tx,
    own.pc == "idle",
    not(own.cmd),
    not(own.blocked),
    own' = { ...own, cmd: true },
    watch' = lineCame(watch),
    family' = family, eng' = eng, pass' = pass, lib' = lib, host' = host, bad' = bad,
  }

  // pool:295-404: the prompt takes one page; without a page the open is refused and nothing changes.
  action openRequest(r: int): bool = all {
    ready,
    eng.st.get(r) == "free",
    REQS.forall(q => q < r implies eng.st.get(q) != "free"),  // the numbers are names only: open them in order
    eng' = if (freePages(eng) == Set()) eng
           else addPage({ ...eng, order: eng.order.append(r), st: eng.st.set(r, "prompt") }, r).with("full", eng.full),
    own' = { ...own, cmd: false },
    family' = family, pass' = pass, lib' = lib, host' = host, watch' = watch, bad' = bad,
  }

  // prefill:7-52, nemo:602-648. "fallback" is the nemo path that decodes once before the prompt rows.
  action startPrefill(r: int, decs: Set[int], fallback: bool): bool = all {
    ready,
    eng.st.get(r) == "prompt",
    r != host.cancel,
    fallback implies and { family == "nemo", decs != Set() },
    own' = { ...own, cmd: false, pc: "busy" },
    pass' = { on: true, sub: if (fallback) "first" else "layer", id: r, decs: decs, layer: 0, abort: false,
              view: eng.pages.get(r),
              pin: if (and { family == "nemo", decs != Set(), not(fallback) }) r else 0 },  // nemo:630-631
    family' = family, eng' = eng, lib' = lib, host' = host, watch' = watch, bad' = bad,
  }

  val passGone = or { pass.abort, eng.st.get(pass.id) != "prompt" }  // prefill:122, nemo:641

  // trunk:905-926: one layer reads the pages that the launch bound. The first one also stands for the read of the pixel
  // files, which the session does just before the launch (prefill:54-76).
  action runLayer = all {
    up,
    own.pc == "busy",
    not(own.blocked),
    pass.sub == "layer",
    not(pass.abort),  // trunk:908
    bad' = { ...bad,
             uaf: or { bad.uaf, pass.view.exists(p => not(eng.pages.get(pass.id).contains(p))) },
             pixel: or { bad.pixel, and { pass.layer == 0, not(host.pixels) } } },
    pass' = { ...pass, layer: pass.layer + 1,
              sub: if (pass.layer + 1 == LAYERS) "return"
                   else if (pass.decs == Set() or pass.layer < 1) "layer" else "between" },  // prefill_interleave.h:28-30
    family' = family, eng' = eng, own' = own, lib' = lib, host' = host, watch' = watch,
  }

  // prefill:23-37, nemo:1034-1062: a decode pass between two layers. Its lines go to the sink
  // (batch_serve_loop.h:211-216, capi:328-337).
  action runBetween(ends: Set[int], grows: Set[int], slow: bool): bool = {
    val live = pass.decs.intersect(decoders)                                   // prefill:24-27
    val after1 = commitPass(eng, live, ends, grows.exclude(ends), pass.pin)
    val gone = after1.st.get(pass.id) != "prompt"
    all {
      up,
      own.pc == "busy",
      not(own.blocked),
      or { pass.sub == "between", pass.sub == "first" },
      ends.subseteq(live),
      grows.subseteq(live),
      slow implies and { SLOW, live != Set(), not(host.closed) },
      eng' = after1,
      pass' = { ...pass,
                abort: and { gone, family == "batch" },                        // prefill:31-34
                sub: if (pass.sub == "first") (if (gone) "return" else "layer")  // nemo:639-641
                     else if (gone and family == "batch") "return" else "layer",
                decs: if (pass.sub == "first") Set() else pass.decs },
      own' = { ...own, blocked: slow },
      host' = { ...host, cancel: if (host.cancel != 0 and not(isActive(after1, host.cancel))) 0 else host.cancel },
      watch' = if (live == Set()) watch else lineCame(watch),  // link:351
      family' = family, lib' = lib, bad' = bad,
    }
  }

  // prefill:122-140: the session looks at the abort before it touches the request again.
  action returnPass(final: bool, slow: bool): bool = all {
    up,
    own.pc == "busy",
    not(own.blocked),
    pass.sub == "return",
    slow implies and { SLOW, not(host.closed) },
    eng' = if (passGone) eng
           else if (eng.st.get(pass.id) != "prompt") { ...eng, dead: true }
           else if (final) { ...eng, st: eng.st.set(pass.id, "decode") }
           else eng,
    passGone implies not(final),
    or { REGROW, passGone, final },  // the replay runs prompts of one chunk
    pass' = NO_PASS,                                                            // nemo:623-631: the pin goes too
    own' = { ...own, pc: "idle", blocked: slow },
    watch' = lineCame(watch),
    family' = family, lib' = lib, host' = host, bad' = bad,
  }

  // A decode command: one verify pass and no prompt.
  action stepRequests(ids: Set[int], ends: Set[int], grows: Set[int]): bool = {
    val after1 = commitPass(eng, ids, ends, grows.exclude(ends), 0)
    all {
      ready,
      ids != Set(),
      eng' = after1,
      own' = { ...own, cmd: false },
      host' = { ...host, cancel: if (host.cancel != 0 and not(isActive(after1, host.cancel))) 0 else host.cancel },
      watch' = lineCame(watch),
      family' = family, pass' = pass, lib' = lib, bad' = bad,
    }
  }

  // A client leaves while its prompt runs. The worker sends the close after the batch_end of the pass.
  action clientLeaves = all {
    running,
    own.pc == "busy",
    pass.on,
    isActive(eng, pass.id),
    host.cancel == 0,
    host' = { ...host, cancel: pass.id },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // publish:262-280: a close at a command boundary.
  action closeRequest(r: int): bool = all {
    ready,
    isActive(eng, r),
    eng' = release(eng, r, "done"),
    own' = { ...own, cmd: false },
    host' = { ...host, cancel: if (host.cancel == r) 0 else host.cancel },
    family' = family, pass' = pass, lib' = lib, watch' = watch, bad' = bad,
  }

  // A pass, an open, a decode step or the settle step after a batch_end (batch_serve_loop.h:296-304) throws: the session
  // is poisoned, the command reports exit (capi:363-394) and the owner thread leaves its loop (link:388-392). A command
  // can be left in the queue.
  action passThrows = all {
    up,
    Set("idle", "busy").contains(own.pc),
    not(own.blocked),
    own' = { ...own, poisoned: true, pc: TEARDOWN[0] },
    lib' = { ...lib, tls: true },
    pass' = NO_PASS,
    watch' = lineCame(watch),
    family' = family, eng' = eng, host' = host, bad' = bad,
  }

  // link:354-359: the sink waits for room while the scheduler is open, in turns of 0.1 s.
  val readerDrains = not(host.closed)
  val loopSeesClose = host.closed
  val sinkReturns = or { readerDrains, loopSeesClose }
  action sinkGoesOn = all {
    up,
    own.blocked,
    sinkReturns,
    own' = { ...own, blocked: false },
    family' = family, eng' = eng, pass' = pass, lib' = lib, host' = host, watch' = watch, bad' = bad,
  }

  // ---------------------------------------------------------------- the owner thread leaves the plugin

  // link:393-401: Stop comes after the commands that were sent before it.
  action takeStop = all {
    up,
    own.pc == "idle",
    not(own.cmd),
    not(own.blocked),
    own.stop,
    own' = { ...own, stop: false, pc: TEARDOWN[0] },
    family' = family, eng' = eng, pass' = pass, lib' = lib, host' = host, watch' = watch, bad' = bad,
  }

  pure def after(pc: str): str =
    TEARDOWN.indices().fold("ended", (acc, i) =>
      if (and { TEARDOWN[i] == pc, i + 1 < TEARDOWN.length() }) TEARDOWN[i + 1] else acc)

  val skipFinish = own.poisoned  // capi:768-783: an ended loop is not finished again
  // glibc: dlclose keeps a library that has a thread_local destructor to run on a live thread.
  pure val TLS_PINS = true

  action leavePlugin = all {
    up,
    Set("finish", "session", "engine", "handle", "arc", "guard", "tls").contains(own.pc),
    own' = { ...own, pc: after(own.pc), done: or { own.done, own.pc == "guard" } },
    bad' = { ...bad,
             flush: or { bad.flush, and { own.pc == "finish", own.poisoned, not(skipFinish) } },
             order: or { bad.order,
                         and { own.pc == "session", not(lib.engine) },
                         and { own.pc == "engine", or { lib.session, freePages(eng) != PAGES } },
                         and { own.pc == "handle", lib.engine },
                         and { own.pc == "arc", lib.handle == "live" } },
             unmapped: or { bad.unmapped, and { inside, not(lib.mapped) } } },
    lib' = { ...lib,
             session: and { lib.session, own.pc != "session" },
             engine: and { lib.engine, own.pc != "engine" },
             handle: if (own.pc == "handle") "freed" else lib.handle,
             arc: and { lib.arc, own.pc != "arc" },
             mapped: if (own.pc == "arc") or { lib.resident, and { lib.tls, TLS_PINS } }  // plugin:225-236
                     else if (own.pc == "tls") or { lib.resident, lib.arc }
                     else lib.mapped },
    eng' = if (own.pc == "session") REQS.fold(eng, (acc, r) => if (isActive(acc, r)) release(acc, r, "gone") else acc)
           else eng,
    family' = family, pass' = pass, host' = host, watch' = watch,
  }

  // ---------------------------------------------------------------- the server closes

  def closerAt(c: int, at: str): bool = and { up, host.c.get(c) == at }
  val joined = { ...host, join: false, unjoined: if (host.join) host.unjoined - 1 else host.unjoined,
                 joins: if (host.join) host.joins + 1 else host.joins }
  val threadLeft = host.join implies own.pc == "ended"  // link:34-37: join returns after the thread has ended

  // backend:506-509, shared.rs:452-471: no new work and no more deliveries.
  action closeJobs(c: int): bool = all {
    running,
    host.c.get(c) == "none",
    host' = { ...host, closed: true, c: host.c.set(c, "lock") },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // link:476-485: the close lock, the sender (once) and Stop.
  action shutdownSends(c: int): bool = all {
    closerAt(c, "lock"),
    host.lock == 0,
    host' = { ...host, lock: c, tx: false, c: host.c.set(c, "wait") },
    own' = { ...own, stop: if (host.tx) true else own.stop },
    family' = family, eng' = eng, pass' = pass, lib' = lib, watch' = watch, bad' = bad,
  }

  // link:487-491: the thread is done, so the join is short.
  action shutdownJoins(c: int): bool = all {
    closerAt(c, "wait"),
    own.done,
    threadLeft,
    host' = { ...joined, lock: 0, c: host.c.set(c, "pixels") },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // link:486-492: the deadline passes and the pass still runs.
  action shutdownTimesOut(c: int): bool = all {
    closerAt(c, "wait"),
    not(own.done),
    host' = { ...host, lock: 0, c: host.c.set(c, "pixels") },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // engine_wait.rs:42, batch.rs:943-961, pixel_files.rs:107-114: the close ends the wait of the scheduler worker. It drops
  // its jobs, and a job removes its pixel files when it goes.
  val pixelsMayGo = true
  action workerDropsJobs = all {
    running,
    host.closed,
    host.pixels,
    pixelsMayGo,
    host' = { ...host, pixels: false },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // backend:510-511, pixel_files.rs:373-384: the folder goes.
  action closePixels(c: int): bool = all {
    closerAt(c, "pixels"),
    host' = { ...host, pixels: if (pixelsMayGo) false else host.pixels, c: host.c.set(c, "reader") },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // backend:522, link:495-504.
  action readerJoins(c: int): bool = all {
    closerAt(c, "reader"),
    own.done,
    host.lock == 0,
    threadLeft,
    host' = { ...joined, c: host.c.set(c, "closed") },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }
  action readerTimesOut(c: int): bool = all {
    closerAt(c, "reader"),
    not(own.done),
    host' = { ...host, c: host.c.set(c, "closed") },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // link:46-56: the finalizers run only when each owner thread was joined; else _exit.
  val passMayRun = host.unjoined != 0
  action exitProcess = all {
    up,
    or {
      host.started == "failed",
      and { host.closed, CLOSERS.forall(c => or { host.c.get(c) == "none", host.c.get(c) == "closed" }) }
    },
    host' = { ...host, exit: if (passMayRun) "fast" else "finalized" },
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, watch' = watch, bad' = bad,
  }

  // ---------------------------------------------------------------- the watchdog

  val waiting = and { WATCH, running, not(host.closed), not(watch.fatal), or { own.cmd, own.pc == "busy" } }
  // engine_wait.rs:61-84, sd_notify.rs:386-475: time passes and no line comes. Disk progress restarts the silence, not
  // the total.
  action clockTicks(disk: bool): bool = {
    val silent = if (disk) 0 else watch.silent + 1
    val total = watch.total + 1
    all {
      waiting,
      watch' = { silent: silent, since: if (disk) 0 else watch.since + 1, total: total,
                 fatal: or { silent >= SILENT_TICKS, total >= DISK_TICKS } },
      family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, host' = host, bad' = bad,
    }
  }

  action afterExit = all {
    not(up),
    family' = family, eng' = eng, pass' = pass, own' = own, lib' = lib, host' = host, watch' = watch, bad' = bad,
  }

  action step = any {
    { nondet resident = Bool.oneOf() loadPlugin(resident) },
    startOk,
    { nondet refused = Bool.oneOf() startFails(refused) },
    startJoins,
    sendCommand,
    { nondet r = REQS.oneOf() openRequest(r) },
    { nondet r = REQS.oneOf() nondet decs = decoders.powerset().oneOf() nondet fallback = Bool.oneOf()
      startPrefill(r, decs, fallback) },
    runLayer,
    { nondet ends = decoders.powerset().oneOf() nondet grows = mayGrow(pass.decs.intersect(decoders)).oneOf()
      nondet slow = Bool.oneOf() runBetween(ends, grows, slow) },
    { nondet final = Bool.oneOf() nondet slow = Bool.oneOf() returnPass(final, slow) },
    { nondet ids = decoders.powerset().oneOf() nondet ends = ids.powerset().oneOf()
      nondet grows = mayGrow(ids).oneOf() stepRequests(ids, ends, grows) },
    clientLeaves,
    { nondet r = REQS.oneOf() closeRequest(r) },
    passThrows,
    sinkGoesOn,
    takeStop,
    leavePlugin,
    { nondet c = CLOSERS.oneOf() closeJobs(c) },
    { nondet c = CLOSERS.oneOf() shutdownSends(c) },
    { nondet c = CLOSERS.oneOf() shutdownJoins(c) },
    { nondet c = CLOSERS.oneOf() shutdownTimesOut(c) },
    workerDropsJobs,
    { nondet c = CLOSERS.oneOf() closePixels(c) },
    { nondet c = CLOSERS.oneOf() readerJoins(c) },
    { nondet c = CLOSERS.oneOf() readerTimesOut(c) },
    exitProcess,
    { nondet disk = Bool.oneOf() clockTicks(disk) },
    afterExit,
  }

  // ---------------------------------------------------------------- the promise

  // P1. No layer reads a page that its request does not own any more.
  val noUseAfterFree = not(bad.uaf)
  // P2. No code touches a request after its pause, its end or its close.
  val noDeadRequest = not(eng.dead)
  // P3. Each page has one owner, and only an active request owns pages. (The model has no shared pages.)
  val pagesConserved = REQS.forall(r => and {
    isActive(eng, r) or eng.pages.get(r) == Set(),
    isActive(eng, r) == eng.order.indices().exists(i => eng.order[i] == r),
    REQS.forall(q => q == r or eng.pages.get(r).intersect(eng.pages.get(q)) == Set())
  })
  // P4. A pause takes the newest request that is not pinned, and never the pinned prompt.
  val pauseIsLifo = and { not(eng.lifo), pass.pin != 0 implies eng.st.get(pass.pin) == "prompt" }
  // P5. Between commands no pass, no abort flag and no pin is left.
  val passEndsClean = own.pc != "busy" implies pass == NO_PASS
  // P6. The session goes before the engine, the engine before the handle, the handle before the library.
  val teardownOrdered = not(bad.order)
  // P7. The code of the plugin is mapped while the owner thread can run it.
  val codeStaysMapped = and { not(bad.unmapped), (up and inside) implies lib.mapped }
  // P8. The finalizers run only when no owner thread can be inside the plugin.
  val finalizersAreSafe = host.exit == "finalized" implies Set("none", "ended").contains(own.pc)
  // P9. The count is one exactly while a started thread is not joined, and a thread is joined at most once.
  val joinCounted = and {
    host.joins <= 1,
    host.unjoined == (if (or { host.started == "no", host.joins == 1 }) 0 else 1)
  }
  // P10. A thread that ended left no handle, session, engine, page or library reference.
  val nothingLeaks = own.pc == "ended" implies and {
    lib.handle != "live", not(lib.session), not(lib.engine), not(lib.arc), freePages(eng) == PAGES, own.done
  }
  // P11. The stop does not flush a poisoned session.
  val noFlushAfterPoison = not(bad.flush)
  // P12. A full event queue cannot hold the owner thread: the worker drains it, and after the close the sink returns.
  val sinkNeverSticks = own.blocked implies sinkReturns
  // P13. The watchdog reports only an engine that was silent for the whole time, or that passed the disk bound.
  val watchdogIsFair = watch.fatal implies or { watch.since >= SILENT_TICKS, watch.total >= DISK_TICKS }
  // P14. The engine reads no pixel file after the server removed it. (Finding F1: false at fd379af.)
  val pixelsOutliveReads = not(bad.pixel)

  val safe = and {
    noUseAfterFree, noDeadRequest, pagesConserved, pauseIsLifo, passEndsClean, teardownOrdered, codeStaysMapped,
    finalizersAreSafe, joinCounted, nothingLeaks, noFlushAfterPoison, sinkNeverSticks, watchdogIsFair
  }

  // Behavior that the traces must reach: each value turns false in a state that has it.
  val noAbortSeen = not(pass.abort)
  val noSkippedPeerSeen = not(eng.skip)
  val noEndInPassSeen = not(and { pass.on, pass.decs.exists(r => eng.st.get(r) == "done") })
  val noPoisonSeen = not(own.poisoned)
  val noCancelSeen = host.cancel == 0
  val noFastExitSeen = host.exit != "fast"
  val noFinalizersSeen = not(and { host.exit == "finalized", host.joins == 1, lib.handle == "freed" })
  val noStopInPassSeen = not(and { own.pc == "busy", own.stop, pass.layer > 1 })
  val noPixelMissSeen = not(bad.pixel)
  val noStartFailureSeen = host.started != "failed"
}
