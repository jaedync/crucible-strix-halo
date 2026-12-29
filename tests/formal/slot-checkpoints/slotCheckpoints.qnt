// Paths refer to engine/runtime at 2d568a3 unless qualified. A page is 64 rows.
module slotCheckpoints {
  pure val AT_SYNC = true
  pure val COPY_FORK_HIST_BEFORE_MEMCPY = true
  pure val BANKS = Set(0, 1, 2) // slot_checkpoints.h:41-45
  pure val SLOTS = Set(0, 1)
  pure val MAX_PAGES = 4
  pure val PAGE = 64 // kv_page_pool_types.h:30; prefill_checkpoints.h:21
  pure val MODES = Set("policy", "io", "paged", "plans", "alloc")

  // Point and reusable buffer are separate: Keep never erases device storage.
  // f, r, t label entire byte spans, including the unused tile in a short save.
  type Point = { n: int, kind: str, owner: int, speculative: bool }
  type Image = { n: int, valid: bool, f: int, r: int, t: int }
  type Slot = { n: int, origin: int, lazy: bool, f: int, r: int, lo: int, hi: int,
                k: int, v: int, points: int -> Point, images: int -> Image }
  type World = { slots: int -> Slot, live: int, seal: int, cut: int, host: int }
  type Command = { op: str, id: int, arg: int }
  type Result = { w: World, status: str, idx: int, cuts: Set[int] }
  pure val EMPTY: Point = { n: 0, kind: "empty", owner: 0, speculative: false }
  pure val BLANK: Image = { n: 0, valid: false, f: 0, r: 0, t: 0 }
  pure def emptySlot(id: int): Slot = {
    n: 0, origin: id + 1, lazy: false, f: 0, r: 0, lo: 0, hi: 0, k: id + 1, v: id + 1,
    points: BANKS.mapBy(_ => EMPTY), images: BANKS.mapBy(_ => BLANK),
  }
  pure val VACANT: World = { slots: SLOTS.mapBy(i => emptySlot(i)), live: 0, seal: -1, cut: 0, host: 0 }
  pure def cmd(op: str, id: int, arg: int): Command = { op: op, id: id, arg: arg }
  pure def reply(w: World, status: str, idx: int): Result = { w: w, status: status, idx: idx, cuts: Set() }
  pure def withSlot(w: World, id: int, s: Slot): World = { ...w, slots: w.slots.set(id, s) }
  pure def point(s: Slot, i: int): Point = s.points.get(i)
  pure def stamp(origin: int, n: int): int = 10 * origin + n
  // retained_prefix.h:11-25; slot_checkpoint_io.h:3-6. The fixture commits a page.
  // K and V are prefilled immutable rows. Only the first page can change owner.
  pure def forward(s: Slot): Slot = {
    val n = s.n + 1
    val tag = stamp(s.origin, n)
    { ...s, n: n, f: tag, r: tag, lazy: false,
      lo: if (n <= 2) tag else s.lo, hi: if (n > 2) tag else s.hi }
  }
  // ../serve/batch_prefix_cache.h:74-84; paged_slot_state.inc:41-59.
  pure def begin(mode: str): World = {
    val populated = mode == "io" or mode == "paged"
    val slots = SLOTS.mapBy(i => if (populated) forward(emptySlot(i)) else emptySlot(i))
    { ...VACANT, slots: slots, live: if (mode == "paged") 1 else if (mode == "io" or mode == "policy") 6 else 0 }
  }

  // slot_checkpoints.h:110-143,170-181. Each slot has one tenant/key prefix.
  // The only nonzero stable boundary in this window is one page.
  pure def victim(s: Slot, kind: str, owner: int, boundary: int): int = {
    val a = point(s, 0)
    val b = point(s, 1)
    val front = point(s, 2)
    val keep = if (boundary == 0) -1 else if (a.n == 1) 0 else if (b.n == 1) 1 else -1
    val free = if (a.n == 0) 0 else if (b.n == 0) 1 else -1
    if (BANKS.exists(i => point(s, i).n == s.n)) -1
    else if (kind == "frontier") (if (front.owner != owner) 2 else free)
    else if (kind == "grid" and a.kind == kind and a.owner == owner and keep != 0) 0
    else if (kind == "grid" and b.kind == kind and b.owner == owner and keep != 1) 1
    else if (free >= 0) free
    else if (keep == 0) 1 else if (keep == 1) 0 else if (a.n < b.n) 0 else 1
  }
  // slot_checkpoint_io.h:17-28,86-100 and slot_checkpoints.h:182-190.
  // Save precedes Store (../serve/batch_session_slots.h:181-192,245-257).
  pure def capture(w: World, c: Command): Result = {
    val old = w.slots.get(c.id)
    val s = if (c.op == "duplicate" or c.op == "capture") old else forward(old)
    val kind = if (c.op == "capture" or c.op == "duplicate") "pre" else c.op
    val owner = if (c.arg == 2) 2 else 1
    val i = victim(s, kind, owner, if (c.arg == 1) 1 else 0)
    if (i < 0) reply(withSlot(w, c.id, s), "skip", -1)
    else {
      val saved = { n: s.n, kind: kind, owner: owner, speculative: kind == "frontier" }
      val tile = if (s.n % 2 == 0) s.images.get(i).t else if (s.n == 1) s.lo else s.hi
      val image = { n: s.n, valid: true, f: s.f, r: s.r, t: tile }
      val changed = { ...s, points: s.points.set(i, saved), images: s.images.set(i, image) }
      reply(withSlot(w, c.id, changed), "saved", i)
    }
  }
  // slot_checkpoints.h:89-93,191-209. arg: 0 extended, 1 same, 2 no
  // frontier accepted, 3 other tenant, 4 divergent first token.
  pure def best(s: Slot, arg: int): int = {
    val eligible = BANKS.filter(i => {
      val p = point(s, i)
      and { p.n > 0, arg != 3, arg != 4, arg != 2 or p.kind != "frontier",
            arg != 1 or p.n < s.n or p.kind == "end" }
    })
    eligible.fold(-1, (a, b) => if (a < 0) b else if (point(s, a).n > point(s, b).n) a else b)
  }
  // slot_checkpoints.h:226-240; ../serve/batch_session_open.h:255-263,305-306.
  pure def keep(s: Slot, n: int): Slot = {
    val pts = BANKS.mapBy(i => if (point(s, i).n > n) EMPTY else point(s, i))
    { ...s, points: pts }
  }
  pure def restoreFrontier(w: World, id: int): Result = {
    val s = w.slots.get(id)
    val i = best(s, 0)
    val p = point(s, i)
    val img = s.images.get(i)
    val out = { ...s, f: img.f, r: img.r, lazy: true,
                points: s.points.set(i, { ...p, speculative: false }) }
    reply(withSlot(w, id, out), "ok", i)
  }
  // slot_checkpoint_io.h:86-97. A failed overwrite changes the first span,
  // but cannot leave the earlier image eligible for Restore, even at equal length.
  pure def interrupted(w: World, id: int): Result = {
    val s = w.slots.get(id)
    val img = s.images.get(0)
    val broken = { ...img, valid: false, f: s.f }
    reply(withSlot(w, id, { ...s, images: s.images.set(0, broken) }), "device", 0)
  }

  // slot_checkpoint_io.h:214-257,261-275. CopyPointTo writes K, V, raw,
  // pool from the donor, then fixed, raw, open tile from the checkpoint.
  // Restore writes only the last three. Prefix length = completed enqueues.
  pure def writes(src: Slot, dst: Slot, remote: bool, count: int): Slot = {
    val saved = src.images.get(0)
    val applied = if (remote) count - 4 else count
    { ...dst, k: if (remote and count >= 1) src.k else dst.k,
              v: if (remote and count >= 2) src.v else dst.v,
              f: if (applied >= 1) saved.f else dst.f,
              r: if (applied >= 2) saved.r else if (remote and count >= 3) src.r else dst.r,
              lo: if (applied >= 3) saved.t else if (remote and count >= 4) src.lo else dst.lo }
  }
  // slot_checkpoint_io.h:103-111,216-236,253-257,277-290. Faults 0..6
  // fail that transfer. -1 succeeds, -2 fails history staging, -3..-9 are
  // short image, trailing byte, precision, history, KV layout, capacity, alias.
  // Bytes for one PLE span, one compact raw ring and one open FP32 tile
  // (../model/flashnext/fixed_state.h:22-24; ../layers/cache_storage.h:15,53-74).
  pure val FIXED = 655360
  pure val RAW = 8192
  pure val TILE = 16384
  pure def rejected(s: Slot, fault: int): bool = {
    val expected = FIXED + RAW + TILE
    val nbytes = if (fault == -3) expected - 1 else if (fault == -4) expected + 1 else expected
    val available = if (fault == -8) PAGE - 1 else PAGE * MAX_PAGES
    val img = s.images.get(0)
    or { not(img.valid), img.n != 1, s.n < 1, nbytes < expected, nbytes > expected,
         fault == -5, fault == -6, fault == -7, available < PAGE, fault == -9 }
  }
  pure def transfer(w: World, c: Command): Result = {
    val remote = c.op == "copy"
    val target = if (remote) 1 - c.id else c.id
    val src = w.slots.get(c.id)
    val dst = w.slots.get(target)
    val bad = rejected(src, c.arg)
    val oom = c.arg == -2
    val error = c.arg >= 0
    val total = if (remote) 7 else 3
    val count = if (bad or oom) 0 else if (error) c.arg else total
    val written = writes(src, dst, remote, count)
    val staged = if (error and not(AT_SYNC)) dst else written
    val status = if (bad) "reject" else if (oom) "oom" else if (error) "device" else "ok"
    val published = { ...staged, n: 1, origin: src.origin, lazy: true }
    val post = if (status == "ok") keep(published, if (remote) 0 else 1) else staged
    reply(withSlot(w, target, post), status, 0)
  }

  // paged_slot_state.inc:4-32. Pre-copying src.hist before the first
  // hipMemcpyAsync leaves dst untouched when host history allocation fails.
  pure def sibling(w: World, c: Command): Result = {
    val target = 1 - c.id
    val src = w.slots.get(c.id)
    val dst = w.slots.get(target)
    val status = if (c.arg == -3) "reject" else if (c.arg == -2) "oom" else if (c.arg == -1) "ok" else "device"
    val lateOom = c.arg == -2 and not(COPY_FORK_HIST_BEFORE_MEMCPY)
    val fixed = if (c.arg == 1 or lateOom or c.arg == -1) src.f else dst.f
    val ring = if (lateOom or c.arg == -1) src.r else dst.r
    val copied = { ...dst, f: fixed, r: ring }
    val post = if (status == "ok") { ...copied, n: src.n, origin: src.origin, lazy: src.lazy }
               else if (AT_SYNC) copied else dst
    reply(withSlot(w, target, post), status, -1)
  }
  // paged_slot_state.inc:61-80,82-100. Model the launch with a cut at 64
  // and a final position of 128. Each attempt, including refusal, consumes the seal.
  pure def paged(w: World, c: Command): Result = {
    val s = w.slots.get(c.id)
    if (c.op == "launch") {
      val changed = withSlot(w, c.id, forward(s))
      reply({ ...changed, seal: c.id, cut: s.f }, "ok", -1)
    } else if (c.op == "fork") sibling(w, c)
    else {
      val valid = w.seal == c.id and c.arg == 1 and s.n > c.arg
      val changed = { ...w, seal: -1, host: if (valid) w.cut else w.host }
      reply(changed, if (valid) "ok" else "reject", -1)
    }
  }

  // prefill_checkpoints.h:44-75,95-160. Prompt 200. Profiles: shared plus
  // unsorted duplicates; strict tail; image straddling a periodic cut; exact;
  // bypass; inclusive end; exclusive end; future hint; image with shared floor.
  pure def limit(p: int): int = if (p == 1) 191 else 199
  pure def upper(p: int): int = if (p == 2) 100 else if (p >= 5 and p <= 7) 128 else 200
  pure def align(pos: int, p: int): int = {
    val top = if (pos > limit(p)) limit(p) else pos
    val grid = (top / PAGE) * PAGE
    if ((p == 2 or p == 8) and grid > 90 and grid < 145) 64 else grid
  }
  pure def plan(w: World, c: Command): Result = {
    val p = c.arg
    val high = upper(p) - (if (p == 5) 0 else 1)
    val scan = if (p == 2) 145 else high
    val periodic = if (p >= 2 and p <= 6 and scan >= 128) Set(128) else Set()
    val shared = if (p <= 1 or p == 8) 131 else 0
    val floor = if (p == 8) 128 else PAGE
    val hints = if (p <= 1) Set(192, 64) else if (p == 7) Set(192) else Set()
    val merged = hints.union(periodic).map(n => align(n, p))
    val allCuts = if (align(shared, p) >= floor) merged.union(Set(align(shared, p))) else merged
    val active = p != 3 and p != 4
    val cuts = if (active) allCuts.filter(n => n > c.id * PAGE and n <= high) else Set()
    { w: w, status: "ok", idx: -1, cuts: cuts }
  }
  // slot_checkpoint_io.h:61-85, with CRUCIBLE_DEBUG_NONFINITE & 2.
  pure def allocate(w: World, op: str): Result = {
    val acquired = if (op == "make" or op == "memset") 1 else 0
    val freed = if (op == "free" or op == "memset") 1 else 0
    val status = if (op == "tail") "reject" else if (op == "malloc" or op == "memset") "device" else "ok"
    reply({ ...w, live: w.live + acquired - freed }, status, -1)
  }
  // Slot lifecycle. Request close retains a resident prefix; the next cold
  // open resets it. Destruction releases storage, unlike Keep(0).
  // ../serve/batch_session_publish.h:262-280, batch_session_open.h:295-306;
  // sequence_state.h:263-274; slot_checkpoints.h:236-240.
  pure def dispatch(w: World, mode: str, c: Command): Result = {
    val s = w.slots.get(c.id)
    if (c.op == "release") reply(VACANT, "released", -1)
    else if (c.op == "begin") reply(begin(mode), "ready", -1)
    else if (c.op == "advance") reply(withSlot(w, c.id, forward(s)), "advanced", -1)
    else if (c.op == "reset" or c.op == "cold") reply(withSlot(w, c.id, keep({ ...s, n: 0, f: 0, lazy: false }, 0)), "reset", -1)
    else if (c.op == "close") reply(w, "closed", -1)
    else if (c.op == "lookup") reply(w, "found", best(s, c.arg))
    else if (c.op == "confirm") restoreFrontier(w, c.id)
    else if (c.op == "overwrite") interrupted(w, c.id)
    else if (c.op == "restore" or c.op == "copy") transfer(w, c)
    else if (mode == "paged") paged(w, c)
    else if (mode == "plans") plan(w, c)
    else if (mode == "alloc") allocate(w, c.op)
    else capture(w, c)
  }
  var family: str
  var event: Command
  var prior: World // ghost: the complete pre-call image for frame conditions
  var result: Result
  val now = result.w
  val before = prior.slots.get(event.id)
  val after = now.slots.get(event.id)
  val other = 1 - event.id
  val op = event.op
  val arg = event.arg
  val status = result.status
  val index = result.idx
  pure val RELEASE = Set(cmd("release", 0, 0))
  pure def lookups(id: int): Set[Command] = 0.to(4).map(a => cmd("lookup", id, a))
  // slot_checkpoints.h:101-131,165-181. All combinations of these page kinds.
  pure def policy(s: Slot): Set[Command] = {
    val saves = if (s.n == 0) Set(cmd("start", 0, 0), cmd("grid", 0, 0), cmd("pre", 0, 0))
      else if (s.n == 1) Set(cmd("grid", 0, 0), cmd("end", 0, 0), cmd("frontier", 0, 0))
      else if (s.n == 2) Set(cmd("advance", 0, 0), cmd("pre", 0, 0), cmd("end", 0, 1), cmd("grid", 0, 1))
      else if (s.n < MAX_PAGES) Set(cmd("end", 0, 0), cmd("frontier", 0, 0), cmd("frontier", 0, 2))
      else Set()
    val probes = if (s.n == 0) Set() else lookups(0).union(Set(cmd("close", 0, 0), cmd("reset", 0, 0)))
    val held = BANKS.exists(i => point(s, i).n == s.n and s.n > 0)
    val front = BANKS.exists(i => point(s, i).n == s.n and point(s, i).speculative)
    saves.union(probes).union(if (held) Set(cmd("duplicate", 0, 0)) else Set())
      .union(if (front) Set(cmd("confirm", 0, 0)) else Set())
  }
  // slot_checkpoint_io.h:86-111,214-257. Both slots can run first.
  pure def ioOps(s: Slot, id: int): Set[Command] = {
    if (point(s, 0).n == 0) Set(cmd("capture", id, 0))
    else if (s.n == 1) Set(cmd("end", id, 0), cmd("overwrite", id, 0))
    else (-7).to(2).map(a => cmd("restore", id, a))
      .union((-9).to(6).map(a => cmd("copy", id, a))).union(Set(cmd("overwrite", id, 0)))
  }
  // paged_slot_state.inc:4-32,67-100. Try a second launch, wrong owner,
  // wrong position and repeated reads before or after consuming the seal.
  pure def pagedOps(w: World, id: int): Set[Command] = {
    val s = w.slots.get(id)
    val canFork = s.n == 2 and w.slots.get(1 - id).n == 1 and w.seal < 0
    val forks = if (canFork) (-3).to(1).map(a => cmd("fork", id, a)) else Set()
    val launches = if (s.n == 1) Set(cmd("launch", id, 0)) else Set()
    forks.union(launches).union(Set(cmd("read", id, 1), cmd("read", id, 2)))
  }
  // fatal.h:91-104; ../ffi/crucible_c_api.cc:243-267,285-286. A failed
  // device call ends this instance. Only destruction and a new instance follow.
  val choices = {
    if (status == "released") Set(cmd("begin", 0, 0))
    else if (status == "closed") Set(cmd("cold", 0, 0), cmd("release", 0, 0))
    else if (Set("device", "reset", "found", "skip", "oom").contains(status) or op == "fork") RELEASE
    else if (family == "plans") SLOTS.map(i => 0.to(8).map(p => cmd("plan", i, p))).flatten()
    else if (family == "alloc") (if (now.live == 1) Set(cmd("free", 0, 0))
      else Set("make", "malloc", "memset", "tail").map(x => cmd(x, 0, 0)))
    else if (family == "paged") SLOTS.map(i => pagedOps(now, i)).flatten()
    else if (family == "policy") policy(now.slots.get(0))
    else if (op == "restore" or op == "copy") lookups(event.id).union(Set(cmd("reset", 1, 0)))
    else SLOTS.map(i => ioOps(now.slots.get(i), i)).flatten()
  }
  // ../serve/batch_prefix_cache.h:74-84, paged_slot_state.inc:41-59.
  action init = {
    nondet scenario = MODES.oneOf()
    all { family' = scenario, prior' = VACANT, event' = cmd("begin", 0, 0),
          result' = reply(begin(scenario), "ready", -1) }
  }
  // Each call above runs synchronously. The fixture observes completed copies
  // in null-stream issue order (slot_checkpoint_io.h:60,254-257).
  action step = {
    nondet request = choices.oneOf()
    all { family' = family, prior' = now, event' = request, result' = dispatch(now, family, request) }
  }

  // Compare observations to the contract, not to a second call of the transition.
  val heldPrefix = SLOTS.forall(i => BANKS.forall(j => {
    val s = now.slots.get(i)
    val p = point(s, j)
    val img = s.images.get(j)
    (p.n > 0) implies and {
      p.n <= s.n, p.n == img.n, j != 2 or p.kind == "frontier",
      status == "device" or (img.valid and img.f == stamp(s.origin, p.n) and img.r == img.f),
      BANKS.forall(k => k == j or point(s, k).n != p.n),
    }
  }))
  val noDuplicate = op == "duplicate" implies (status == "skip" and prior == now)
  val eviction = {
    val a = point(before, 0)
    val b = point(before, 1)
    val pinned = arg == 1 and a.n == 1
    (status == "saved" and op != "frontier") implies and {
      index < 2, pinned implies (point(after, 0) == a),
      (op == "grid" and a.kind == "grid" and not(pinned)) implies (index == 0),
      (op == "end" and arg == 0 and a.n > 0 and b.n > 0) implies
        (point(before, index).n <= point(before, 1 - index).n),
    }
  }
  val frontierOwnership = and {
    (op == "frontier" and point(before, 2).owner == 1 and arg == 0) implies
      (point(after, 2) == point(before, 2)),
    (op == "confirm") implies not(point(after, index).speculative),
  }
  val longestResume = (op == "lookup") implies {
    val possible = BANKS.filter(i => {
      val p = point(before, i)
      and { p.n > 0, arg < 3, (arg == 2) implies (p.kind != "frontier"),
            (arg == 1 and p.n == before.n) implies (p.kind == "end") }
    })
    if (index == -1) possible == Set()
    else possible.contains(index) and possible.forall(i => point(before, i).n <= point(before, index).n)
  }
  val cleanup = if (status == "released") now.live == 0
    else if (family == "alloc") now.live == (if (op == "make") 1 else 0)
    else now.live == (if (family == "plans") 0 else if (family == "paged") 1 else 6)
  val unpublished = op == "overwrite" implies not(after.images.get(0).valid)
  val io = op == "copy" or op == "restore"
  val preflight = (io and arg < -1) implies (prior == now and status == (if (arg == -2) "oom" else "reject"))
  val sourceIntact = (op == "copy" or op == "fork") implies (before == after)
  val restored = (io and arg == -1) implies {
    val dst = now.slots.get(if (op == "copy") other else event.id)
    val tag = stamp(before.origin, 1)
    and { status == "ok", dst.n == 1, dst.origin == before.origin, dst.lazy,
          dst.k == before.k, dst.v == before.v, dst.f == tag, dst.r == tag, dst.lo == tag,
          point(dst, 1).n == 0, point(dst, 0).n == (if (op == "restore") 1 else 0) }
  }
  val restoreRollback = (op == "restore" and arg >= 0) implies (now == prior)
  val copyRollback = (op == "copy" and arg >= 0) implies (now == prior)
  val forkRollback = (op == "fork" and arg >= 0) implies (now == prior)
  val forkOomRollback = (op == "fork" and arg == -2) implies (now == prior)
  val forkPublished = (op == "fork" and arg == -1) implies {
    val target = now.slots.get(other)
    and { target.n == before.n, target.origin == before.origin, target.f == before.f, target.r == before.r }
  }
  val sealOnce = (op == "read") implies and {
    now.seal == -1, (status == "ok") == (prior.seal == event.id and arg == 1),
    now.host == (if (status == "ok") stamp(event.id + 1, 1) else prior.host),
  }
  val safeCuts = (op == "plan") implies result.cuts.forall(n => and {
    n > event.id * PAGE, n % PAGE == 0, n < 200, n <= upper(arg),
    n == upper(arg) implies arg == 5, arg != 3, arg != 4,
    (arg == 1) implies (200 - n > 8), (arg == 2 or arg == 8) implies (n <= 90 or n >= 145),
  })
  // Independent oracle for the finite input profiles, in token positions.
  val completeCuts = (op == "plan") implies {
    val expected = if (arg == 0) Set(64, 128, 192) else if (arg == 1) Set(64, 128)
                   else if (arg == 2) Set(64) else if (arg == 5) Set(128) else Set()
    result.cuts == expected.filter(n => n > event.id * PAGE)
  }

  val witnessDuplicate = op != "duplicate"
  val witnessBoundary = not(op == "end" and arg == 1 and point(before, 0).n == 1 and point(before, 1).n == 2)
  val witnessShortest = not(op == "end" and arg == 0 and point(before, 0).n > 0 and point(before, 1).n > 0)
  val witnessGrid = not(op == "grid" and point(before, 0).kind == "grid" and arg == 0)
  val witnessFrontiers = not(op == "frontier" and index >= 0 and index < 2)
  val witnessFallback = not(op == "frontier" and status == "skip")
  val witnessConfirm = op != "confirm"
  val witnessExact = not(op == "lookup" and arg == 1 and index >= 0 and point(before, index).n == before.n)
  val witnessCloseReset = not(op == "cold" and before.n > 0 and point(before, 0).n > 0)
  val witnessMemset = op != "memset"
  val witnessOverwrite = not(op == "overwrite" and before.n == 2)
  val witnessRestore = not(op == "restore" and status == "ok")
  val witnessCopy = not(op == "copy" and status == "ok" and point(prior.slots.get(other), 0).n > 0)
  val witnessRestoreOom = not(op == "restore" and status == "oom")
  val witnessCopyOom = not(op == "copy" and status == "oom")
  val witnessRestoreFailure = restoreRollback
  val witnessCopyFailure = not(op == "copy" and arg == 6 and now != prior)
  val witnessForkFailure = forkRollback
  val witnessForkOom = not(op == "fork" and status == "oom")
  val witnessSeal = not(op == "read" and status == "ok")
  val witnessStale = not(op == "read" and prior.host != 0 and prior.seal == -1 and arg == 1)
  val witnessFork = not(op == "fork" and status == "ok")
  val witnessShort = not(op == "restore" and arg == -3)
  val witnessLong = not(op == "copy" and arg == -4)
  val witnessHistory = not(op == "restore" and arg == -6)
  val witnessLayout = not(op == "copy" and arg == -5)
  val witnessCapacity = not(op == "copy" and arg == -8)
  val witnessImage = not(op == "plan" and arg == 2 and result.cuts == Set(64))
}
