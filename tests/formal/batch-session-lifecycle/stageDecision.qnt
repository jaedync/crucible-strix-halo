// Paths refer to engine/serve at SYNC unless qualified. One waiting turn polls the disk tier until its open.
// BatchSession::Stage (batch_session_slots.h:7-45) gives the floor: what the slots and the host cache hold for the prompt.
module stageDecision {
  pure val SIZES = Set(32, 48) // the lengths of the disk states that fit the prompt (DiskStateFits, batch_state_disk.h:42-49)
  pure val FLOORS = Set(0, 32, 48)
  pure val ROOMS = Set("go", "tight", "wait", "refuse", "gone") // what the admit step finds (batch_prefix_disk.h:62-104)

  type Status = { state: str, tokens: int, reason: str }
  // files: on disk. jobs: queued for the writer ("new", or "old" after kPendingSeconds). reads: staged host copies.
  type Disk = { files: Set[int], jobs: int -> str, reads: int -> str }
  type Cmd = { op: str, n: int, arg: str }
  type Out = { d: Disk, s: Status, admits: int }

  pure def cmd(op: str, n: int, arg: str): Cmd = { op: op, n: n, arg: arg }
  pure def longest(ns: Set[int]): int = ns.fold(0, (a, b) => if (a > b) a else b)
  pure def reply(d: Disk, state: str, n: int, reason: str, admits: int): Out =
    { d: d, s: { state: state, tokens: n, reason: reason }, admits: admits }
  pure def held(d: Disk): int = longest(SIZES.filter(n => d.reads.get(n) != ""))

  // batch_state_disk.h:275-294 with PollStaged and Stage of ../runtime/state_disk.h:283-342.
  pure def poll(kind: str, d: Disk, floor: int, room: str): Out = {
    val h = held(d)
    val file = longest(d.files)
    val job = longest(SIZES.filter(n => d.jobs.get(n) == "new"))
    if (kind == "off" or kind == "rope") reply(d, "none", 0, kind, 0)
    else if (h > 0 and d.reads.get(h) == "failed") reply({ ...d, reads: d.reads.set(h, "") }, "failed", h, "io", 0)
    else if (h > 0 and h <= floor) reply(d, "none", h, "floor", 0)
    else if (h > 0) reply(d, d.reads.get(h), h, "", 0)
    else if (job > floor and job > file) reply(d, "reading", job, "writing", 0)
    else if (file == 0) reply(d, "none", 0, if (floor > 0) "floor" else "nostate", 0)
    else if (file <= floor) reply(d, "none", file, "floor", 0)
    else if (room == "refuse") reply(d, "none", file, "protected", 1)
    else if (room == "wait") reply(d, "reading", file, "freeing", 1)
    else if (room == "tight") reply(d, "none", file, "room", 1)
    else if (room == "gone") reply({ ...d, files: d.files.exclude(Set(file)) }, "failed", file, "missing", 1) // the admit's spill trimmed it
    else reply({ ...d, reads: d.reads.set(file, "reading") }, "reading", file, "start", 1)
  }
  // batch_state_disk.h:301-306: the open takes the longest ready read that beats the host cache, then consumes it.
  pure def take(kind: str, d: Disk, beat: int): Out = {
    val n = if (kind == "off" or kind == "rope") 0 else longest(SIZES.filter(i => d.reads.get(i) == "ready"))
    if (n <= beat) reply(d, "none", 0, "", 0) else reply({ ...d, reads: d.reads.set(n, "") }, "taken", n, "", 0)
  }
  pure def apply(kind: str, d: Disk, c: Cmd): Out =
    if (c.op == "poll") poll(kind, d, c.n, c.arg)
    else if (c.op == "take") take(kind, d, c.n)
    else {
      val after = if (c.op == "queue") { ...d, jobs: d.jobs.set(c.n, "new") }
        else if (c.op == "stick") { ...d, jobs: d.jobs.set(c.n, "old") }
        else if (c.op == "write") { ...d, jobs: d.jobs.set(c.n, ""), files: d.files.union(Set(c.n)) }
        else if (c.op == "drop") { ...d, files: d.files.exclude(Set(c.n)) }
        else { ...d, reads: d.reads.set(c.n, if (c.op == "read") "ready" else "failed") }
      reply(after, "", 0, "", 0)
    }
  // The writer, the reader and the trim of the disk run between two polls. A read pins its files.
  pure def commands(d: Disk): Set[Cmd] = Set(
    FLOORS.map(f => ROOMS.map(r => cmd("poll", f, r))).flatten(),
    FLOORS.map(f => cmd("take", f, "")),
    SIZES.filter(n => d.jobs.get(n) == "" and not(d.files.contains(n))).map(n => cmd("queue", n, "")),
    SIZES.filter(n => d.jobs.get(n) == "new").map(n => cmd("stick", n, "")),
    SIZES.filter(n => d.jobs.get(n) != "").map(n => cmd("write", n, "")),
    SIZES.filter(n => d.files.contains(n) and d.reads.get(n) == "").map(n => cmd("drop", n, "")),
    SIZES.filter(n => d.reads.get(n) == "reading").map(n => Set(cmd("read", n, ""), cmd("fail", n, ""))).flatten(),
  ).flatten()

  var kind: str // on, off (no --state-dir) or rope (a YaRN tenant)
  var disk: Disk
  var last: { c: Cmd, s: Status, admits: int }
  var broken: Set[str] // rules that the last command broke, judged on the disk before and after it

  pure def audit(k: str, d: Disk, c: Cmd, o: Out): Set[str] = {
    val asked = c.op == "poll"
    val waits = asked and o.s.state == "reading"
    val began = SIZES.filter(n => d.reads.get(n) == "" and o.d.reads.get(n) != "")
    val fresh = SIZES.filter(n => n > c.n and d.jobs.get(n) == "new")
    val checks = Set(
      { name: "off", ok: k == "on" or not(asked or c.op == "take") or (o.d == d and o.s.tokens == 0 and o.admits == 0) },
      { name: "floor", ok: not(asked) or began.forall(n => n > c.n) },
      { name: "second", ok: not(asked) or began == Set() or held(d) == 0 },
      { name: "writer", ok: not(asked) or k != "on" or held(d) > 0 or fresh == Set() or longest(fresh) <= longest(d.files)
          or (o.s.state == "reading" and began == Set() and o.admits == 0) },
      // A reply that says wait names something that ends: a read, a queued write, or memory that the writer frees.
      { name: "wait", ok: not(waits) or o.d.reads.get(o.s.tokens) == "reading" or d.jobs.get(o.s.tokens) == "new" or c.arg == "wait" },
      { name: "admit", ok: o.admits <= 1 and (o.admits == 0 or (held(d) == 0 and longest(d.files) > c.n)) },
      { name: "silent", ok: not(asked) or k != "on" or o.s.state != "none" or o.s.reason != "nostate" or (c.n == 0 and d.files == Set()) },
      { name: "ready", ok: c.op != "take" or o.s.tokens == 0 or (o.s.tokens > c.n and d.reads.get(o.s.tokens) == "ready") },
    )
    checks.filter(x => not(x.ok)).map(x => x.name)
  }

  action init = {
    nondet k = Set("on", "off", "rope").oneOf()
    nondet files = SIZES.powerset().oneOf()
    all {
      kind' = k, disk' = { files: files, jobs: SIZES.mapBy(_ => ""), reads: SIZES.mapBy(_ => "") },
      last' = { c: cmd("start", 0, ""), s: { state: "", tokens: 0, reason: "" }, admits: 0 }, broken' = Set(),
    }
  }
  action step = {
    nondet c = commands(disk).oneOf()
    val o = apply(kind, disk, c)
    all { kind' = kind, disk' = o.d, last' = { c: c, s: o.s, admits: o.admits }, broken' = audit(kind, disk, c, o) }
  }

  val offTouchesNothing = not(broken.contains("off"))
  val readBeatsFloor = not(broken.contains("floor"))
  val oneReadPerTurn = not(broken.contains("second")) and SIZES.filter(n => disk.reads.get(n) != "").size() <= 1
  val longerWriteFirst = not(broken.contains("writer"))
  val waitEnds = not(broken.contains("wait"))
  val admitOnlyForARead = not(broken.contains("admit"))
  val noStateIsTrue = not(broken.contains("silent"))
  val takeIsReady = not(broken.contains("ready"))

  val witnessBeatenRead = not(last.c.op == "take" and last.s.tokens == 0 and disk.reads.get(32) == "ready" and last.c.n > 0)
  val witnessTaken = last.s.state != "taken"
  val witnessFailed = last.s.state != "failed"
}
