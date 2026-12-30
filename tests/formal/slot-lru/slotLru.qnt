// Paths start at rust/crucible-server/src/sched at 8e4a411.
module slotLru {
  // Token sizes for the tracker are multiples of 32,768. Time is in seconds.
  pure val LARGE = 8
  pure val SMALL = 2
  pure val MAX_HEAT = 8
  pure val IDS = Set(0, 1)
  pure val NONE = -1
  pure val LIMIT = 64
  pure val GRID = 64
  pure val FLOOR = 256
  pure val LAST_CHUNK = 8
  pure val BATCH_ROWS = 64
  pure def lo(x: int, y: int): int = if (x < y) x else y
  pure def hi(x: int, y: int): int = if (x > y) x else y
  pure def bit(b: bool): int = if (b) 1 else 0

  type Slot = { cap: int, busy: bool, active: int, last: int, key: int, head: int,
                size: int, heat: int, prev: int, at: int, reason: str }
  type Event = { op: str, id: int, key: int, head: int, size: int, need: int, exact: bool, delay: int }
  type Pool = { slots: List[Slot], now: int, opens: int, hits: int, fills: int, evictions: int,
                hot: int, released: int, picked: int, hit: bool, evicted: bool }
  pure def blank(cap: int): Slot = { cap: cap, busy: false, active: 0, last: 0,
    key: 0, head: 0, size: 0, heat: 0, prev: 0, at: 0, reason: "none" }
  pure def fresh(mixed: bool): Pool = {
    slots: [blank(LARGE), blank(if (mixed) SMALL else LARGE)], now: 0, opens: 0,
    hits: 0, fills: 0, evictions: 0, hot: 0, released: 0, picked: NONE, hit: false, evicted: false,
  }
  pure def event(op: str, id: int): Event =
    { op: op, id: id, key: 0, head: 0, size: 0, need: 0, exact: false, delay: 10 }
  pure def request(id: int, key: int, prefix: int, units: int, cls: int): Event =
    { ...event("open", id), key: key, head: prefix, size: units, need: if (cls == 0) units else cls, exact: cls > 0 }

  // slot_lru.rs:44-80,203-224. Head 1 is [7], 2 and 3 extend it with distinct IDs.
  pure def matches(x: Slot, e: Event): bool = and {
    x.key == e.key, 2 * e.size >= x.size,
    x.head == 1 or e.head == 1 or x.head == e.head,
  }
  pure def hot(x: Slot): bool = x.size >= 4 and x.heat > 0
  pure def score(x: Slot, t: int): int = t - x.at - 60 * lo(x.size, LARGE) - 90 * x.heat
  pure def protectedSlot(x: Slot, t: int): bool = hot(x) and score(x, t) < 0

  // slot_lru.rs:346-372. Compare slot 0 against 1. A full tie goes to slot 0.
  pure def evictFirst(x: Slot, y: Slot, t: int): bool = {
    val px = protectedSlot(x, t)
    val py = protectedSlot(y, t)
    if (px != py) py
    else if (px and x.at != y.at) x.at < y.at
    else if (score(x, t) != score(y, t)) score(x, t) > score(y, t)
    else if (x.cap != y.cap) x.cap < y.cap
    else x.at <= y.at
  }
  // slot_lru.rs:238-269,278-309. An exact class and a minimum size are different predicates.
  pure def eligible(x: Slot, e: Event): bool = not(x.busy) and
    (if (e.exact) x.cap == e.need else x.cap >= e.need)
  pure def choose(x: Slot, y: Slot, e: Event, t: int): int =
    if (not(eligible(x, e))) (if (eligible(y, e)) 1 else NONE)
    else if (not(eligible(y, e))) 0
    else if (matches(x, e) or matches(y, e))
      (if (matches(x, e) and (not(matches(y, e)) or x.size >= y.size)) 0 else 1)
    else if (x.key == 0 or y.key == 0)
      (if (x.key == 0 and (y.key != 0 or x.cap <= y.cap)) 0 else 1)
    else if (evictFirst(x, y, t)) 0 else 1

  // slot_lru.rs:387-441,457-470. A busy direct acquisition returns an error without an update.
  pure def acquire(p: Pool, e: Event): Pool = {
    val i = choose(p.slots.nth(0), p.slots.nth(1), e, p.now)
    val x = p.slots.nth(hi(0, i))
    val same = matches(x, e)
    val cold = x.key == 0
    val evicted = not(cold) and not(same)
    val base = if (same) x else blank(x.cap)
    val updated = { ...base, busy: true, active: e.id, last: e.id, key: e.key, at: p.now,
      head: if (base.head > 1) base.head else e.head, size: hi(base.size, e.size) }
    if (i == NONE or x.busy) { ...p, picked: i } else { ...p, slots: p.slots.replaceAt(i, updated),
      opens: p.opens + 1, hits: p.hits + bit(same), fills: p.fills + bit(cold),
      evictions: p.evictions + bit(evicted), hot: p.hot + bit(evicted and hot(x)),
      picked: i, hit: same, evicted: evicted }
  }
  // slot_lru.rs:473-521,527-571. Request IDs and legacy session keys are disjoint here.
  pure def locate(x: Slot, y: Slot, e: Event): int = {
    val late = e.op == "upgrade" or e.op == "restore"
    val byKey = late and e.id >= 11
    val left = if (late) not(x.busy) and (if (byKey) x.key else x.last) == e.id else x.active == e.id
    val right = if (late) not(y.busy) and (if (byKey) y.key else y.last) == e.id else y.active == e.id
    val i = if (right and (not(left) or (byKey and y.at >= x.at))) 1 else if (left) 0 else NONE
    if (late and (if (i == 0) x else y).reason == "cancel") NONE else i
  }
  pure def finish(x: Slot, e: Event, t: int): Slot = {
    val late = e.op == "upgrade" or e.op == "restore"
    val base = if (late and x.reason == "stop") x.prev else x.heat
    val reason = if (e.op == "upgrade") "tool" else if (e.op == "restore") "length" else e.op
    val heat = if (reason == "tool") lo(MAX_HEAT, base + 1) else if (reason == "length") base else 0
    val prev = if (reason == "stop") x.heat else heat
    { ...x, at: t, busy: false, active: 0, heat: heat, prev: prev, reason: reason }
  }
  pure def update(p: Pool, e: Event): Pool = {
    val i = locate(p.slots.nth(0), p.slots.nth(1), e)
    val x = p.slots.nth(hi(0, i))
    val y = if (e.op == "progress") { ...x, size: hi(x.size, e.size), at: p.now } else finish(x, e, p.now)
    if (i == NONE) p else { ...p, picked: i, slots: p.slots.replaceAt(i, y),
      released: p.released + bit(x.busy and e.op != "progress") }
  }

  // slot_lru.rs:238-309,457-521,527-571. The driver offers these calls, including
  // overlapping opens, either finish order, retries after close and a delayed HTTP result.
  pure def calls(path: str, k: int): Set[Event] = {
    val main = request(1, 11, 2, 6, LARGE)
    val second = request(2, 11, 2, 4, LARGE)
    val other = request(3, 13, 3, 4, 0)
    if (path == "heat") {
      if (k == 0) Set(main)
      else if (k == 1) Set(event("tool", 1))
      else if (k == 2) Set(second)
      else if (k == 3) Set(event("stop", 2), event("cancel", 2), event("length", 2))
      else if (k == 4) Set(event("upgrade", 2), event("restore", 11))
      else if (k == 5) Set(request(3, 11, 2, 6, 0))
      else if (k == 6) Set(event("upgrade", 2))
      else if (k == 7) Set(event("cancel", 3))
      else Set(event("upgrade", 3))
    } else if (k == 0) (if (path == "mixed") Set(request(1, 11, 1, 1, 0), main) else Set(main))
    else if (k == 1) Set(event("tool", 1), event("stop", 1), { ...event("progress", 1), size: 2 })
    else if (k == 2) Set(second, request(2, 11, 3, 4, LARGE), request(2, 12, 2, 4, 0), request(2, 12, 3, 8, LARGE),
                        request(2, 11, 2, 1, 0), request(2, 12, 3, 2, SMALL))
    else if (k == 3) Set(event("tool", 2), event("stop", 2), event("tool", 1),
                         { ...event("progress", 2), size: 2 })
    else if (k == 4) Set(other, { ...other, delay: 900 }, request(3, 11, 2, 4, LARGE),
                         request(3, 11, 1, 4, 0), request(3, 11, 2, 1, LARGE),
                         request(3, 11, 2, 2, SMALL), request(3, 12, 3, 9, 0))
    else if (k == 5) Set(event("cancel", 2), event("length", 2))
    else if (k == 6) Set(event("cancel", 1))
    else if (k == 7) Set(event("cancel", 3))
    else Set(event("upgrade", 3))
  }
  var pc: str
  var k: int
  var pool: Pool
  // Ghost snapshot for independent postconditions on selection, release and counters.
  var before: Pool
  var last: Event

  // slot_lru.rs:153-188. The second slot may have the smaller context.
  action configure(path: str): bool = all {
    pc == "new", pc' = path, k' = 0, pool' = fresh(path == "mixed"), before' = before, last' = last,
  }
  // slot_lru.rs:387-441,457-521,527-571. One synchronous tracker call per transition.
  action track(e: Event): bool = all {
    Set("pair", "mixed", "heat").contains(pc), pc' = if (k == 8) "done" else pc, k' = k + 1,
    before' = pool, last' = e,
    {
      val p = { ...pool, now: pool.now + e.delay, picked: NONE, evicted: false, hit: false }
      pool' = if (e.op == "open") acquire(p, e) else update(p, e)
    },
  }
  // prefix_marks.rs:19-23,90-102,112-127. Head IDs stand for distinct tool setups.
  // The log cache and the tracker have separate keys and lifetimes.
  type Marks = { order: List[int], prior: List[int], kind: str, key: int, rendered: bool,
                 visible: bool, system: int, tools: int, count: int }
  var m: Marks
  pure val noMarks = { order: List(), prior: List(), kind: "", key: 0, rendered: false,
                       visible: false, system: 0, tools: 0, count: 0 }
  pure val HEADS = Set("exact", "full", "changed", "short", "overflow", "other", "post",
                       "absent", "off", "broken", "completion")
  pure def setupId(kind: str): int =
    if (kind == "other") 2 else if (kind == "post" or kind == "absent") 65
    else if (kind == "off") 66 else if (kind == "broken") 67 else 1
  // prefix_marks.rs:157-187,206-265. The full-cache arm starts after 64 successful misses.
  action prime(full: bool): bool = all {
    pc == "new", pc' = if (full) "full" else "heads", k' = 0,
    m' = { ...noMarks, order: if (full) range(1, LIMIT + 1) else List() },
  }
  // prefix_marks.rs:146-201,225-275,293-298. A failed digest drops all fields
  // after the cache access. A differing token suppresses only the tools boundary.
  action mark(kind: str): bool = all {
    pc == "heads" or pc == "full", pc' = if (k == 2) "done" else pc, k' = k + 1,
    {
      val key = setupId(kind)
      val chat = kind != "completion"
      val valid = chat and kind != "broken"
      val rest = m.order.select(i => i != key)
      val cached = rest.length() < m.order.length()
      val touched = rest.append(key)
      val bounded = if (touched.length() > LIMIT) touched.tail() else touched
      val visible = valid and kind != "overflow"
      val system = if (visible and kind != "absent") (if (kind == "changed") 7 else 5) else 0
      val exact = if (kind == "changed" or kind == "short") 0 else if (kind == "full") 3 else 2
      val endPos = if (not(visible) or kind == "off") 0 else if (key == 65) system else exact
      m' = { kind: kind, key: key, order: if (valid) bounded else m.order, prior: m.order,
             visible: visible, rendered: chat and not(cached), system: system, tools: endPos,
             count: if (visible and kind != "off") 1 else 0 }
    },
  }

  // prefix_admission.rs:34-79. One producer and one queued consumer. Common is the
  // first differing token (or the shorter length). The private final token stays local.
  type Pair = { kind: str, family: str, left: int, right: int, common: int, mark: int, bound: int }
  pure def prompts(kind: str): Pair = {
    val family = if (Set("host", "hostShort", "hostOver", "hostNone").contains(kind)) "nemochonk"
      else if (kind == "glm" or kind == "glmPrivate") "glm5_next" else "qwen4_moe"
    val left = if (kind == "tail") 328 else if (kind == "glmPrivate") 320 else 329
    val right = if (kind == "private") 320 else if (kind == "imageShort") 324 else left
    val common = if (kind == "short" or kind == "glm") 255
      else if (kind == "equal") 256 else if (kind == "uneven") 319 else right
    val mark = if (kind == "hostShort") 255 else if (kind == "hostOver") 329
      else if (Set("equal", "host", "marked", "exact").contains(kind)) 256
      else if (kind == "upgrade") 127 else 0
    { kind: kind, family: family, left: left, right: right, common: common, mark: mark,
      bound: if (kind == "bound") 290 else 0 }
  }
  pure val CASES = Set("same", "private", "uneven", "tail", "short", "tenant", "route", "refresh",
    "image", "imageSame", "imageSplit", "imageShort", "exact", "bound", "equal", "marked", "upgrade", "glm", "glmPrivate",
    "host", "hostShort", "hostOver", "hostNone")
  type Admission = { pair: Pair, cut: int, wire: int, rows: int, producer: bool, consumer: bool,
                     queued: bool, waits: int, cancelled: bool, deferred: bool, peerSlot: int, watermark: int }
  var a: Admission
  pure val emptyBatch = { pair: prompts("same"), cut: 0, wire: 0, rows: 0, producer: false,
    consumer: false, queued: false, waits: 0, cancelled: false, deferred: false, peerSlot: NONE, watermark: 0 }
  pure def grid(p: Pair): int = if (p.family == "nemochonk") 1 else GRID
  pure def aligned(n: int, g: int): int = n / g * g
  // prefix_admission.rs:34-78. 'marked' has a different tenant but an explicit system boundary.
  pure def commonRows(p: Pair, limit: int): int = {
    val compatible = not(Set("tenant", "marked", "route", "refresh", "image").contains(p.kind))
    val span = lo(p.left - 1, p.right - 1)
    // After image [128,160), image [288,328) contains the candidate page boundary at 320.
    val safe = if (p.kind == "imageShort") lo(span, p.right - 1 - LAST_CHUNK) else span
    val point = aligned(lo(limit, lo(p.common, safe)), grid(p))
    if (not(compatible)) 0
    else if (p.kind == "imageSplit" and point > 288 and point < 328) aligned(288, grid(p))
    else if (p.kind == "imageShort" and point > 240 and point < 272) aligned(240, grid(p))
    else point
  }
  // family_policy.rs:59-77; prefix_admission.rs:82-133; batch/admit.rs:219-270,613-662;
  // batch/events.rs:448-474. An open pins a tracker entry, not a device index.
  // batch/dispatch.rs:306-374. A positive cut excludes a cold pair from a packed prefill.
  action plan(p: Pair): bool = all {
    pc == "new", pc' = "admit", k' = 0,
    {
      val paged = p.family == "qwen4_moe"
      val floor = if (p.family == "glm5_next") 0 else FLOOR
      val tailLimit = p.left - 1 - (if (paged) LAST_CHUNK else 0)
      val stable = aligned(if (p.bound > 0) lo(p.bound, tailLimit) else tailLimit, grid(p))
      val marked = aligned(lo(stable, p.mark), grid(p))
      val common = commonRows(p, stable)
      val host = p.family == "nemochonk"
      val best = if (host) (if (p.mark < p.left) p.mark else 0) else hi(common, marked)
      val cut = if (best < floor or (paged and p.kind == "exact")) 0 else best
      val upgrade = not(host) and common > marked and cut > 0
      a' = { ...emptyBatch, pair: p, cut: cut, wire: if (upgrade) cut else p.mark, producer: true, queued: true }
    },
  }
  // prefix_admission.rs:135-155; batch/admit.rs:195-213,249-270,619. Repeat a cached
  // wait while the live producer has not completed the cut. Neither job is ready yet.
  // batch.rs:659-666,764-838; batch/events.rs:448-460; slot_lru.rs:208-224,290-303,405-411.
  // Every deferred pair agrees on routing and the first 64 IDs. A hit on the released
  // lease also needs all 256 head IDs. The watermark can exceed the new prompt length.
  action admit = all {
    pc == "admit", k' = k + 1,
    {
      val matched = a.waits > 0 or commonRows(a.pair, a.cut) == a.cut
      val wait = a.producer and a.cut > 0 and a.rows < a.cut and matched
      val hit = a.cancelled and a.pair.common >= 256 and a.pair.right * 2 >= a.pair.left
      val sizeAfter = if (hit) hi(a.pair.left, a.pair.right) else a.pair.right
      all {
        a' = { ...a, queued: wait, consumer: not(wait), waits: a.waits + bit(wait), deferred: wait,
                peerSlot: if (wait) NONE else if (hit) 0 else 1, watermark: if (wait) 0 else sizeAfter },
        pc' = if (wait) "waiting" else "close",
      }
    },
  }
  // batch/dispatch.rs:146-180,192-212; batch/command.rs:487-524. One completed prefill pass.
  action prefill = all {
    pc == "waiting", pc' = "admit", k' = k + 1,
    a' = { ...a, rows: a.rows + BATCH_ROWS, deferred: false },
  }
  // batch/admit.rs:680-724; batch/events.rs:683-698. Cancel the producer before the
  // next admission pass, or close all live jobs after the peer opens.
  action close = all {
    pc == "waiting" or pc == "close", pc' = if (pc == "waiting") "admit" else "done", k' = k + 1,
    a' = { ...a, producer: false, consumer: false, deferred: false, cancelled: a.cancelled or pc == "waiting" },
  }

  // slot_lru.rs:153-188; prefix_marks.rs:90-99; batch_backend.rs:699-718.
  action init = all {
    pc' = "new", k' = 0, pool' = fresh(false), before' = fresh(false), last' = event("none", 0),
    m' = noMarks, a' = emptyBatch,
  }
  // Calls use independent entry points. The driver chooses inputs, not the slot or cut.
  action work = any {
    all { m' = m, a' = a, any {
      nondet path = Set("pair", "mixed", "heat").oneOf()
      configure(path),
      nondet ev = (if (Set("pair", "mixed", "heat").contains(pc)) calls(pc, k) else Set()).oneOf()
      track(ev),
    } },
    all { pool' = pool, before' = before, last' = last, any {
      all { a' = a, any {
        nondet full = Bool.oneOf()
        prime(full),
        nondet kind = (if (pc == "heads") HEADS else if (pc != "full") Set() else if (k == 0) Set("changed", "exact")
          else if (k == 1) Set("post") else Set("other")).oneOf()
        mark(kind),
      } },
      all { m' = m, any {
        nondet input = (if (pc == "new") CASES else Set()).map(c => prompts(c)).oneOf()
        plan(input),
        admit, prefill, close,
      } },
    } },
  }
  // The driver stops after its last call. Stuttering permits fixed-length walks.
  action idle = all { pc == "done", pc' = pc, k' = k, pool' = pool, before' = before,
                      last' = last, m' = m, a' = a }
  action step = any { work, idle }
  // These predicates specify the winning tier over all candidates in the pre-state.
  val opening = last.op == "open"
  val selected = pool.picked != NONE
  val idx = hi(0, pool.picked)
  val old = before.slots.nth(idx)
  val current = pool.slots.nth(idx)
  pure def fits(x: Slot, e: Event): bool = x.cap >= e.need and (not(e.exact) or x.cap <= e.need)
  pure def compatibleHead(x: Slot, e: Event): bool =
    x.key == e.key and x.size <= e.size * 2 and not(x.head + e.head == 5)
  val candidates = IDS.filter(i => not(before.slots.nth(i).busy) and fits(before.slots.nth(i), last))
  val pins = opening implies and {
    selected implies not(old.busy),
    IDS.forall(i => before.slots.nth(i).busy implies pool.slots.nth(i) == before.slots.nth(i)),
  }
  val capacity = and {
    opening implies ((candidates.size() > 0) == selected and (selected implies fits(old, last))),
    IDS.forall(i => pool.slots.nth(i).size <= pool.slots.nth(i).cap),
  }
  val resident = (opening and selected) implies and {
    pool.hit == compatibleHead(old, last), pool.evicted == (old.key != 0 and not(pool.hit)),
    current.key == last.key, current.last == last.id, current.active == last.id,
    current.head == (if (pool.hit and last.head == 1) old.head else last.head),
    current.size == (if (pool.hit and old.size > last.size) old.size else last.size),
    current.heat == (if (pool.hit) old.heat else 0),
  }
  val reuse = (opening and selected) implies candidates.forall(i => {
    val other = before.slots.nth(i)
    and {
      compatibleHead(other, last) implies (pool.hit and (old.size > other.size or
        (old.size == other.size and idx <= i))),
      (not(pool.hit) and other.key == 0) implies (old.key == 0 and
        (old.cap < other.cap or (old.cap == other.cap and idx <= i))),
    }
  })
  // A smaller expiry time means a higher eviction priority. Protected slots
  // use their access time first. This form does not call the selector or score.
  pure def expiry(x: Slot): int = x.at + 30 * (2 * x.size + 3 * x.heat)
  pure def shield(x: Slot, t: int): bool = x.size * 32768 >= 100000 and x.heat != 0 and t < expiry(x)
  val priority = (opening and pool.evicted) implies candidates.forall(i => {
    val y = before.slots.nth(i)
    val both = shield(old, pool.now) and shield(y, pool.now)
    and {
      shield(old, pool.now) implies both,
      both implies old.at <= y.at,
      (shield(old, pool.now) == shield(y, pool.now) and (not(both) or old.at == y.at)) implies
        (expiry(old) < expiry(y) or (expiry(old) == expiry(y) and (old.cap < y.cap or
          (old.cap == y.cap and (old.at < y.at or (old.at == y.at and idx <= i)))))),
    }
  })
  val counts = and {
    pool.opens == pool.hits + pool.evictions + pool.fills,
    pool.hot == before.hot + bit(pool.evicted and old.size >= 4 and old.heat > 0),
    pool.opens == before.opens + bit(opening and selected),
  }
  val noLeak = and {
    pool.opens - pool.released == IDS.filter(i => pool.slots.nth(i).busy).size(),
    IDS.forall(i => {
      val x = pool.slots.nth(i)
      x.busy == (x.active != 0) and (x.busy implies x.active == x.last)
    }),
    pc == "done" implies (pool.opens == pool.released and not(a.producer or a.consumer or a.queued)),
  }
  val heat = (not(opening) and selected) implies and {
    last.op == "tool" implies current.heat == lo(8, old.heat + 1),
    last.op == "length" implies current.heat == old.heat,
    Set("stop", "cancel").contains(last.op) implies current.heat == 0,
    Set("upgrade", "restore").contains(last.op) implies and {
      not(old.busy), old.reason != "cancel",
      current.heat == lo(8, (if (old.reason == "stop") old.prev else old.heat) + bit(last.op == "upgrade")),
    },
    last.op == "progress" implies (current.busy and current.size >= old.size and current.size >= last.size),
  }
  val marksLru = m.kind != "" implies and {
    m.order.length() <= 64,
    Set("completion", "broken").contains(m.kind) implies m.order == m.prior,
    not(Set("completion", "broken").contains(m.kind)) implies and {
      m.order.nth(m.order.length() - 1) == m.key,
      m.order.select(i => i == m.key).length() == 1,
      (not(m.rendered) or m.prior.length() < 64) implies
        m.order.select(i => i != m.key) == m.prior.select(i => i != m.key),
      m.rendered == (m.prior.select(i => i == m.key).length() == 0),
      (m.rendered and m.prior.length() == 64) implies m.order == m.prior.tail().append(m.key),
    },
  }
  val exactMarks = m.kind != "" implies and {
    m.visible == not(Set("completion", "broken", "overflow").contains(m.kind)),
    m.system == (if (not(m.visible) or m.kind == "absent") 0 else if (m.kind == "changed") 7 else 5),
    m.count == bit(m.visible and m.kind != "off"),
    (not(m.visible) or m.kind == "off") implies (m.count == 0 and m.tools == 0),
    Set("changed", "short", "absent").contains(m.kind) implies m.tools == 0,
    Set("exact", "other").contains(m.kind) implies m.tools == 2,
    m.kind == "full" implies m.tools == 3,
    m.kind == "post" implies m.tools == 5,
  }
  val pair = a.pair
  val privateTail = a.cut > 0 implies and {
    a.cut < pair.left, a.cut % grid(pair) == 0,
    pair.family == "qwen4_moe" implies (a.cut + 8 < pair.left and pair.kind != "exact"),
    pair.family != "glm5_next" implies a.cut >= 256,
    pair.bound > 0 implies a.cut <= pair.bound,
    pair.family == "nemochonk" implies a.cut == pair.mark,
  }
  val sharing = (a.producer or a.cancelled or a.consumer or a.waits > 0) implies and {
    a.wire != pair.mark implies (a.wire == a.cut and a.cut <= pair.common and a.cut < pair.right),
    Set("tenant", "route", "image", "imageShort", "refresh", "exact", "short").contains(pair.kind) implies a.cut == 0,
    Set("same", "imageSame", "upgrade").contains(pair.kind) implies (a.wire == 320 and a.cut == 320),
    Set("equal", "imageSplit", "marked", "tail", "bound", "uneven", "private", "glmPrivate", "host").contains(pair.kind)
      implies a.cut == 256,
    pair.kind == "glm" implies a.cut == 192,
  }
  val waiting = and {
    a.deferred implies (a.producer and a.rows < a.cut and a.cut <= pair.common and pair.kind != "marked"),
    (a.consumer and a.producer and pair.kind != "marked") implies a.rows >= a.cut,
    a.queued implies not(a.consumer),
    a.cancelled implies not(a.deferred),
  }
  val continuity = and {
    a.queued implies (a.peerSlot == NONE and a.watermark == 0),
    a.consumer implies and {
      (a.peerSlot == 0) == (a.cancelled and pair.kind != "glm"),
      a.watermark == (if (a.cancelled and pair.kind == "private") 329 else pair.right),
    },
  }
  temporal returns = weakFair(work, (pc, k, pool, before, last, m, a)) implies eventually(pc == "done")

  val witnessBusy = not(opening and not(selected) and old.busy and before.slots.nth(1).busy and last.need == 4)
  val witnessProtected = not(pool.evicted and shield(old, pool.now) and candidates.size() == 2)
  val witnessExpired = not(pool.evicted and last.delay == 900 and pool.hot > 0)
  val witnessCold = not(opening and pool.evicted and candidates.size() == 2 and old.size == 8 and old.heat == 0
    and shield(before.slots.nth(0), pool.now))
  val witnessMismatch = not(opening and last.head == 3 and last.key == 11 and old.key == 0 and idx == 1
    and not(before.slots.nth(0).busy) and before.slots.nth(0).head == 2)
  val witnessTiny = not(opening and last.size == 1 and last.exact and pool.evicted and old.key == 11 and old.size >= 4)
  val witnessBigHit = not(opening and pool.hit and candidates.size() == 2 and old.size == 6 and
    compatibleHead(before.slots.nth(1), last) and before.slots.nth(1).size == 4)
  val witnessMixed = not(opening and pc == "mixed" and selected and idx == 1 and last.exact)
  val witnessExtend = not(opening and pool.hit and old.head == 1 and current.head == 2)
  val witnessUpgrade = not(last.op == "upgrade" and selected and current.heat == 2)
  val witnessLength = not(last.op == "restore" and selected and old.reason == "stop" and current.heat == 1)
  val witnessCancelled = not(last.op == "upgrade" and last.id == 2 and not(selected) and old.reason == "cancel")
  val witnessEvictHead = not(m.kind == "other" and m.rendered and m.order.length() == LIMIT)
  val witnessDirty = not(m.kind == "changed" and not(m.rendered) and m.system == 7)
  val witnessFull = not(m.kind == "full" and not(m.rendered))
  val witnessError = not(m.kind == "overflow" and not(m.rendered))
  val witnessPost = not(m.kind == "absent" and not(m.rendered))
  val witnessNone = not(m.kind == "off")
  val witnessBroken = not(m.kind == "broken" and m.order.length() > 0)
  val witnessPeerCancel = not(a.cancelled and a.consumer and a.waits >= 2)
  val witnessWait = not(a.consumer and pair.kind == "same" and a.waits == 5 and a.rows == 320)
  val witnessMark = not(a.consumer and pair.kind == "marked")
  val witnessHost = not(a.consumer and pair.kind == "host" and a.rows == 256)
  val witnessGrid = not(a.consumer and pair.kind == "glm" and a.rows == 192)
  val witnessTail = not(a.consumer and pair.kind == "tail" and a.rows == 256)
  val witnessPrivate = not(a.consumer and pair.kind == "private" and a.rows == 256)
  val witnessBound = not(a.consumer and pair.kind == "bound" and a.rows == 256)
  val witnessExact = not(a.consumer and pair.kind == "exact")
  val witnessTenant = not(a.consumer and pair.kind == "tenant")
  val witnessRoute = not(a.consumer and pair.kind == "route")
  val witnessReuse = not(a.consumer and pair.kind == "private" and a.cancelled)
  val witnessSplitHead = not(a.consumer and pair.kind == "glm" and a.cancelled)
  val witnessShort = not(a.consumer and pair.kind == "short")
  val witnessHostShort = not(a.consumer and pair.kind == "hostShort")
  val witnessHostOver = not(a.consumer and pair.kind == "hostOver")
  val witnessHostNone = not(a.consumer and pair.kind == "hostNone")
  val witnessGlmPrivate = not(a.consumer and pair.kind == "glmPrivate")
  val witnessEqual = not(a.consumer and pair.kind == "equal" and a.rows == 256)
  val witnessPromote = not(a.consumer and pair.kind == "upgrade")
  val witnessImage = not(a.consumer and pair.kind == "image")
  val witnessImageShort = not(a.consumer and pair.kind == "imageShort")
  val witnessImageSame = not(a.consumer and pair.kind == "imageSame" and a.rows == 320)
  val witnessImageSplit = not(a.consumer and pair.kind == "imageSplit" and a.rows == 256)
  val witnessRefresh = not(a.consumer and pair.kind == "refresh")
  val witnessUneven = not(a.consumer and pair.kind == "uneven" and a.rows == 256)
}
