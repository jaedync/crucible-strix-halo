// Paths refer to engine/serve at SYNC unless qualified. A command is one call of BatchSession (batch_serve_loop.h:199-316).
// Step size 32, core rows 16, exact resume on, no launch merge and no cut buffer (batch_session.h:607-614).
module batchSessionLifecycle {
  pure val MODES = Set("twin", "header", "turns", "tenant", "pd", "export")
  pure val OPENS = 2
  pure val PROBES = true // device failures, refused commands and disk-stage reads, after the last opens
  pure val TURNS = Set("any") // the trace walks replace it: a turn of another name takes the work of an open request first
  pure val SLOTS = Set(0, 1)
  pure val BANKS = Set(0, 1, 2) // ../runtime/slot_checkpoints.h:44-45: two general buffers, one Frontier buffer
  pure val GRID = 32 // the prompts' one frontier position

  // Rows are (content, length). clean (ghost): a cold prefill of these rows gives the same bits.
  type Rows = { k: str, n: int, clean: bool }
  // mine: the running request of the slot took the point (SlotCheckpoint::owner). out: whose last row the outputs hold.
  type Point = { n: int, k: str, kind: str, mine: bool, cold: bool, out: str, clean: bool }
  // The Request fields of batch_session.h:309-356. due: queued in prompt_ends_ (:410). ends (ghost): FinishPrompt runs.
  type Req = { on: bool, kind: str, life: str, cursor: int, cached: int, count: int, held: bool, due: bool, ends: int,
               tail: bool, ckpt: bool, fcopy: bool, grid: bool, core: bool, live: bool, bulk: bool, twin: bool,
               tried: bool, cold: bool, endOut: str, endRes: bool }
  // What the current command did on a slot (ghost). over: the open took a longer host tail than the slot's own tail.
  // gave: the Frontier points that the open handed to the host. from: the saved outputs that gave a first token, of: the
  // prompt of that token, twin: a copy brought them. gone: a request left after count tokens and ends prompt ends.
  type Did = { over: bool, gave: int, from: str, of: str, twin: bool, gone: bool, count: int, ends: int }
  type Slot = { rows: Rows, res: Rows, pts: int -> Point, req: Req, did: Did }
  // tails: the longest host tail of prompt A. fronts: the host frontiers at GRID. recent: the slot left last.
  type World = { slots: int -> Slot, tails: int, fronts: Set[str], recent: int, opens: int, poisoned: bool }
  type Cmd = { op: str, slot: int, kind: str, arg: str }
  type Out = { w: World, out: str, n: int }

  pure val NOROWS: Rows = { k: "", n: 0, clean: true }
  pure val EMPTY: Point = { n: 0, k: "", kind: "", mine: false, cold: false, out: "", clean: true }
  pure val IDLE: Req = { on: false, kind: "", life: "", cursor: 0, cached: 0, count: 0, held: false, due: false, ends: 0,
                         tail: false, ckpt: false, fcopy: false, grid: false, core: false, live: false, bulk: false,
                         twin: false, tried: false, cold: false, endOut: "", endRes: false }
  pure val NOTHING: Did = { over: false, gave: 0, from: "", of: "", twin: false, gone: false, count: 0, ends: 0 }
  pure val VACANT: World = {
    slots: SLOTS.mapBy(_ => { rows: NOROWS, res: NOROWS, pts: BANKS.mapBy(_ => EMPTY), req: IDLE, did: NOTHING }),
    tails: 0, fronts: Set(), recent: -1, opens: 0, poisoned: false,
  }
  pure def top(a: int, b: int): int = if (a > b) a else b
  pure def low(a: int, b: int): int = if (a < b) a else b
  pure def cmd(op: str, slot: int, kind: str, arg: str): Cmd = { op: op, slot: slot, kind: kind, arg: arg }

  // Prompts. B leaves A after 46 rows, C after 36. D and E go on from A and its first output token; E leaves D after 56.
  // T has the tokens of A and another tenant. N is A with cache_control bypass. R is A with a PD ticket (refresh).
  // X is the prompt of a PD sender (refresh).
  pure def len(q: str): int = if (q == "D" or q == "E") 78 else 54
  pure def body(q: str): str = if (q == "R" or q == "N" or q == "X") "A" else q
  pure def canon(q: str, n: int): str = {
    val k = body(q)
    if (n == 0) "" else if (k == "T") "T"
    else if (n <= 36 or (k == "B" and n <= 46) or ((k == "D" or k == "E") and n <= 55)) "A"
    else if (k == "E" and n <= 56) "D" else k
  }
  pure def common(r: Rows, q: str): int = {
    val most = low(r.n, len(q))
    Set(36, 46, 55, 56, most).filter(m => m <= most and canon(r.k, m) == canon(q, m)).fold(0, (a, b) => top(a, b))
  }
  pure def auto(q: str): bool = q != "N" and q != "R" and q != "X"
  // A PD ticket without its state leaves the local prompt (batch_session_open.h:86-117, batch_session_slots.h:10-20).
  pure def local(q: str, arg: str): str = if (q == "R" and arg == "miss") "A" else q

  // The hooks of each mode (batch_session_hooks.h). A PD sender keeps no tail and no point (batch_prefix_hooks.h:92-94).
  pure def hasPoints(m: str): bool = m != "export"
  pure def hasTwin(m: str): bool = m != "export" and m != "header"
  pure def headerMin(m: str): int = if (m == "header") 40 else 0
  pure def sharedRows(m: str): int = if (m == "header") 46 else 0
  pure def kinds(m: str): Set[str] = if (m == "twin") Set("A", "B", "C", "D") else if (m == "header") Set("A", "B")
    else if (m == "turns") Set("A", "D", "E") else if (m == "tenant") Set("A", "T", "N", "D")
    else if (m == "pd") Set("A", "R") else Set("X")
  // one: max_tokens 1. pause: pause_at 1 (batch_session.h:343). run: max_tokens 2.
  pure def lives(m: str, q: str): Set[str] = if (m == "turns" and q == "A") Set("run", "pause", "one")
    else if (q == "R") Set("hit", "miss") else Set("run")

  // batch_session.h:607-614, batch_session_slots.h:124-129,153-181. No length here ends in a small-row tail.
  pure def bulkResumes(n: int, q: str): bool = n % 16 == 0 or (n % 4 == 0 and len(q) > n + 8)
  pure def pointFits(q: str, p: Point): bool =
    if (p.kind == "End" or p.kind == "Pre") p.n >= len(q) or (len(q) > p.n + 8 and p.n % 4 == 0)
    else if (p.kind == "Frontier") p.n < len(q) else true
  // ../runtime/slot_checkpoints.h:91-93,195-209; batch_session_slots.h:143-149.
  pure def whole(p: Point): bool = p.kind == "End" and p.out != ""
  pure def best(s: Slot, q: str, accept: (Point) => bool): int = BANKS.fold(-1, (a, i) => {
    val p = s.pts.get(i)
    val fits = and { p.n > 0, p.n <= len(q), p.n < len(q) or whole(p), canon(q, p.n) == p.k, accept(p) }
    if (fits and (a < 0 or s.pts.get(a).n < p.n)) i else a
  })
  pure def rowsOf(s: Slot, i: int): int = if (i < 0) 0 else s.pts.get(i).n
  // batch_session_slots.h:66-72.
  pure def resumable(s: Slot, q: str): bool =
    and { auto(q), s.res.n > 0, s.res.n < len(q), canon(q, s.res.n) == s.res.k }
  // The host cache of the fixture: a tail first, then the frontier (batch_session_hooks.h peek and restore).
  pure def hostTail(w: World, q: str): int =
    if (auto(q) and w.tails > 0 and w.tails < len(q) and canon(q, w.tails) == "A") w.tails else 0
  pure def hostFront(w: World, q: str): int = if (auto(q) and w.fronts.contains(canon(q, GRID))) GRID else 0
  pure def peek(w: World, q: str): int = top(hostTail(w, q), hostFront(w, q))

  // batch_session_slots.h:50-108: the affinity tuple as one number.
  pure def rank(m: str, w: World, id: int, q: str): int = {
    val s = w.slots.get(id)
    val point = if (auto(q)) rowsOf(s, best(s, q, p => pointFits(q, p))) else 0
    val same = if (s.res.n > 0 and q != "N") common(s.res, q) else 0
    val loss = BANKS.fold(0, (a, i) => if (s.pts.get(i).kind == "Frontier") top(a, s.pts.get(i).n) else a)
    val left = (100 - loss) * 10 + (if (w.recent == id) 0 else 1)
    val header = if (headerMin(m) > 0 and point >= headerMin(m)) point else 0
    if (resumable(s, q)) 40000 + 10 * s.res.n
    else if (point > sharedRows(m)) 30000 + 10 * top(point, same)
    else if (s.res.n == 0) (if (loss > 0) left else 20000 + 10 * header)
    else if (same > sharedRows(m)) (if (same >= s.res.n - s.res.n / 16) 30000 else 10000) + 10 * same
    else if (header > 0) 10000 + 10 * header else left
  }
  pure def freeSlot(m: str, w: World, q: str): int =
    if (w.slots.get(0).req.on) 1 else if (w.slots.get(1).req.on) 0
    else if (rank(m, w, 1, q) > rank(m, w, 0, q)) 1 else 0

  // batch_session_slots.h:243-269 with ../runtime/slot_checkpoints.h:110-154. The prompts set no keep boundary.
  pure def save(m: str, s: Slot, kind: str, out: str): Slot = {
    val r = s.req
    val n = r.cursor
    val k = canon(r.kind, n)
    val a = s.pts.get(0)
    val b = s.pts.get(1)
    val i = if (a.n == n) 0 else if (b.n == n) 1
      else if (kind == "Grid" and a.mine and a.kind == "Grid") 0 else if (kind == "Grid" and b.mine and b.kind == "Grid") 1
      else if (a.n == 0) 0 else if (b.n == 0) 1 else if (b.n < a.n) 1 else 0
    val old = s.pts.get(i)
    val peer = s.pts.get(1 - i)
    val skip = or {
      not(hasPoints(m)), r.kind == "N", BANKS.exists(j => s.pts.get(j).n == n and s.pts.get(j).k == k),
      kind == "End" and old.n > 0 and not(old.mine) and peer.mine and peer.kind == "Pre",
    }
    val point = { n: n, k: k, kind: kind, mine: true, cold: r.cold, out: out, clean: s.rows.clean }
    if (skip) s else { ...s, pts: s.pts.set(i, point) }
  }
  // batch_session_slots.h:183-206; ../runtime/slot_checkpoints.h:170-181. False: the host must take the frontier.
  pure def keepFrontier(m: str, s: Slot): { s: Slot, kept: bool } = {
    val r = s.req
    val k = canon(r.kind, r.cursor)
    val held = BANKS.filter(i => s.pts.get(i).n == r.cursor and s.pts.get(i).k == k)
    val last = s.pts.get(2)
    val i = if (last.n == 0 or not(last.mine)) 2 else if (s.pts.get(0).n == 0) 0 else if (s.pts.get(1).n == 0) 1 else -1
    val point = { n: r.cursor, k: k, kind: "Frontier", mine: true, cold: r.cold, out: "", clean: s.rows.clean }
    if (not(hasPoints(m)) or r.kind == "N" or r.cursor != GRID) { s: s, kept: false }
    else if (held != Set()) { s: s, kept: held.exists(j => s.pts.get(j).kind == "Frontier") }
    else if (i < 0) { s: s, kept: false }
    else { s: { ...s, pts: s.pts.set(i, point) }, kept: true }
  }
  // Rows that go on from a state of another prompt are of no prompt ("?").
  pure def grow(r: Rows, q: str, at: int, clean: bool): Rows =
    { k: if (r.n > 0 and r.k != canon(q, r.n)) "?" else canon(q, at), n: at, clean: clean }
  pure def forget(s: Slot): int -> Point = BANKS.mapBy(i => { ...s.pts.get(i), mine: false })

  // batch_session.h:411-416; batch_session_prefill.h:452-493. Every command settles first (batch_session.h:229-236).
  pure def finish(m: str, s: Slot, out: str): Slot =
    save(m, { ...s, req: { ...s.req, due: false, ends: s.req.ends + 1 } }, "End", out)
  pure def settle(m: str, w: World): World = { ...w, slots: SLOTS.mapBy(id => {
    val s = w.slots.get(id)
    if (s.req.on and s.req.due) finish(m, s, canon(s.req.kind, len(s.req.kind))) else s
  }) }
  pure def leave(s: Slot, count: int): Did = { ...s.did, gone: true, count: count, ends: s.req.ends }
  // batch_session_publish.h:131-195,286-303: the token, then the tail and the release, or the hold.
  pure def publish(m: str, s: Slot): Slot = {
    val r = s.req
    val count = r.count + 1
    val n = len(r.kind) + count - 1
    val kept = grow(s.rows, r.kind, n, s.rows.clean and count == 1)
    val resident = if (hasPoints(m) and r.kind != "N") kept else NOROWS
    if (count == (if (r.life == "one") 1 else 2)) { rows: kept, res: resident, pts: forget(s), req: IDLE, did: leave(s, count) }
    else { ...s, req: { ...r, count: count, held: r.life == "pause" } }
  }
  pure def place(w: World, id: int, s: Slot): World =
    { ...w, slots: w.slots.set(id, s), recent: if (w.slots.get(id).req.on and not(s.req.on)) id else w.recent }

  // batch_session_copies.h:10-30.
  pure def donor(m: str, w: World, id: int, q: str): int = {
    val s = w.slots.get(id)
    val from = w.slots.get(1 - id)
    val i = best(from, q, p => p.kind == "Frontier" and pointFits(q, p))
    val most = top(peek(w, q), rowsOf(s, best(s, q, p => pointFits(q, p))))
    if (hasPoints(m) and auto(q) and rowsOf(from, i) > most) i else -1
  }
  // batch_session_open.h:8-146,178-356: FreeSlot, the claim, PlanResume, LeaveSlotState, RestoreFromTiers.
  // arg refuse: the copy hook gives no rows. hit, miss: whether the PD ticket has its state (:86-117).
  pure def open(m: str, w: World, asked: str, arg: str): { w: World, id: int } = {
    val q = local(asked, arg)
    val id = freeSlot(m, w, q)
    val s = w.slots.get(id)
    val pd = asked == "R" and arg == "hit"
    val held = resumable(s, q)
    val over = held and hostTail(w, q) > s.res.n // HostTailFirst (batch_session_hooks.h:42-46), with no pending rows
    val live = held and not(over)
    val from = if (held) -1 else donor(m, w, id, q)
    val mineBest = best(s, q, p => pointFits(q, p))
    val own = if (held or from >= 0 or not(auto(q)) or peek(w, q) >= rowsOf(s, mineBest)) -1 else mineBest
    val p = if (own < 0) EMPTY else s.pts.get(own)
    // GuardFrontiers, then drop or release (batch_session_slots.h:212-220, batch_session_open.h:213-221).
    val keep = if (live) 999 else p.n
    val given = BANKS.filter(i => s.pts.get(i).kind == "Frontier" and s.pts.get(i).n > keep)
    val handed = given.map(i => s.pts.get(i).k)
    val freed = s.res.n > 0 and p.kind != "Frontier" and s.res.k == "A"
    val host = { ...w, fronts: w.fronts.union(handed), tails: if (freed) top(w.tails, s.res.n) else w.tails }
    val copied = from >= 0 and arg != "refuse"
    val gift = if (copied) w.slots.get(1 - id).pts.get(from) else EMPTY
    val deep = if (live or own >= 0 or copied or pd) 0 else hostTail(host, q)
    val n = if (own >= 0) p.n else if (copied) gift.n else if (pd) len(q) else if (live) s.res.n
      else if (deep > 0) deep else hostFront(host, q)
    val k = if (own >= 0) p.k else if (copied) gift.k else if (live) s.rows.k else if (pd or deep > 0) "A" else canon(q, n)
    val clean = if (own >= 0) p.clean else if (copied) gift.clean else if (live) s.rows.clean else deep == 0
    val asTail = live or deep > 0 or (own >= 0 and p.kind != "Frontier")
    val core = (p.kind == "End" or p.kind == "Pre") and bulkResumes(p.n, q)
    val endOut = if (pd) "A" else if (p.n == len(q)) p.out else ""
    val cold = if (own >= 0) p.cold and (p.kind == "Frontier" or core or endOut != "")
      else not(asTail) and (not(copied) or gift.cold)
    val r = { ...IDLE, on: true, kind: q, life: if (asked == "R" or arg == "refuse") "run" else arg, cursor: n, cached: n,
              tail: asTail, ckpt: own >= 0, fcopy: copied, grid: p.kind == "Grid", core: core, live: live, cold: cold,
              endOut: endOut, endRes: endOut != "" }
    val floor = if (live or own >= 0) n else 0 // SlotCheckpoints::Keep, batch_session_open.h:310
    val pts = BANKS.mapBy(i => if (s.pts.get(i).n > floor) EMPTY else { ...s.pts.get(i), mine: false })
    val bound = { rows: { k: k, n: n, clean: clean }, res: NOROWS, pts: pts, req: r,
                  did: { ...NOTHING, over: over, gave: given.size() } }
    val kept = if (copied) keepFrontier(m, bound).s else bound
    val started = if (asTail and endOut == "") save(m, kept, "Start", "") else kept
    { w: { ...host, slots: w.slots.set(id, started), opens: w.opens + 1 }, id: id }
  }

  // batch_session_copies.h:55-134. Each donor is a point of the other slot.
  pure def twinDonor(m: str, w: World, id: int, q: str): int =
    if (not(hasTwin(m)) or not(auto(q))) -1
    else best(w.slots.get(1 - id), q, p => and { p.cold, p.kind == "End" or p.kind == "Pre", pointFits(q, p) })
  pure def headerDonor(m: str, w: World, id: int, q: str): int =
    if (headerMin(m) == 0 or not(auto(q)) or sharedRows(m) < headerMin(m)) -1
    else best(w.slots.get(1 - id), q, p => and { p.kind == "Pre", p.n >= headerMin(m), p.n <= sharedRows(m), pointFits(q, p) })
  // batch_session_prefill.h:155-166; batch_session_copies.h:80-104,140-210. ok: the copy hooks give rows.
  pure def copies(m: str, w: World, id: int, ok: bool): Slot = {
    val s = w.slots.get(id)
    val r = { ...s.req, tried: true }
    val q = r.kind
    val from = w.slots.get(1 - id)
    val twin = twinDonor(m, w, id, q)
    val header = headerDonor(m, w, id, q)
    val front = if (hasTwin(m)) donor(m, w, id, q) else -1
    val shared = front >= 0 and from.pts.get(front).cold and GRID > rowsOf(from, twin) and rowsOf(from, header) < GRID
    val p = if (not(ok)) EMPTY else if (shared) from.pts.get(front)
      else if (twin >= 0) from.pts.get(twin) else if (header >= 0) from.pts.get(header) else EMPTY
    val rows = { k: p.k, n: p.n, clean: p.clean }
    val at = { ...r, cursor: p.n, cached: p.n }
    val point = { ...at, tail: true, ckpt: true, core: bulkResumes(p.n, q) }
    if (s.req.tried or s.req.cursor != 0) s
    else if (p.n == 0) { ...s, req: r }
    else if (p.kind == "Frontier") keepFrontier(m, { ...s, rows: rows, req: { ...at, fcopy: true } }).s
    else if (twin >= 0) { ...s, rows: rows, req: { ...point, twin: true, endOut: if (p.n == len(q)) p.out else "", endRes: p.n == len(q) } }
    else { ...s, rows: rows, req: { ...point, cold: false } }
  }
  // batch_session_launch.h:254-278,322-330: the Pre point of exact resume (0: none).
  pure def prePoint(m: str, r: Req): int = {
    val n = len(r.kind)
    val raw = (n - 9) / 4 * 4
    val chunk = r.cached + (top(raw - r.cached, 0) / GRID) * GRID
    val at = if (raw - chunk <= 8) chunk else raw
    val rest = (n - r.cached) % GRID
    val exact = n % 4 == 0 and r.cached % 4 == 0 and (rest == 0 or rest > 8)
    val off = not(hasPoints(m)) or r.kind == "N" or (r.tail and not(r.core)) or (r.cached % 16 != 0 and not(r.core))
    if (off or exact or raw <= r.cached or at <= r.cached + 8) 0 else at
  }
  // batch_session_prefill.h:98-150,220-301: one launch, its save points, and the prompt end.
  pure def launch(m: str, w: World, id: int): World = {
    val s = w.slots.get(id)
    val r = s.req
    val n = len(r.kind)
    val small = r.tail and not(r.bulk) and r.cursor == r.cached and not(r.grid) and not(r.core)
    val planned = low(if (small) 8 else GRID, n - r.cursor)
    val pre = prePoint(m, r)
    val rows = if (pre > r.cursor and pre < r.cursor + planned) pre - r.cursor else planned
    val at = r.cursor + rows
    val clean = and { s.rows.clean, not(small), r.cursor % 4 == 0, rows > 8 }
    val ran = { ...s, rows: grow(s.rows, r.kind, at, clean), req: { ...r, cursor: at } }
    if (at < n) {
      val graded = if (r.tail and not(r.core)) save(m, ran, "Grid", "") else ran
      val saved = if (at == pre) save(m, graded, "Pre", "") else graded
      val due = at == GRID and not(r.tail) and m != "export" and r.kind != "N"
      val front = keepFrontier(m, saved)
      place({ ...w, fronts: if (due and not(front.kept)) w.fronts.union(Set(canon(r.kind, GRID))) else w.fronts },
          id, if (due) front.s else saved)
    }
    else if (m == "export") place(w, id, ran) // the transfer carries the first token, batch_session_prefill.h:227-236
    else if (r.life == "one") place(w, id, publish(m, finish(m, ran, canon(r.kind, n))))
    else place(w, id, publish(m, { ...ran, req: { ...ran.req, due: true } }))
  }
  // batch_session_prefill.h:509-520: no row runs. Only a twin copy brings outputs that the slot does not hold.
  pure def resumeEnd(m: str, w: World, id: int): World = {
    val s = w.slots.get(id)
    val r = s.req
    val taken = { ...s, req: { ...r, endOut: "" }, did: { ...s.did, from: r.endOut, of: r.kind, twin: r.twin } }
    place(w, id, publish(m, finish(m, taken, if (r.twin) r.endOut else "")))
  }
  pure def prefill(m: str, w: World, id: int, ok: bool): World = {
    val now = if (w.slots.get(id).req.endOut != "") w else place(w, id, copies(m, w, id, ok))
    if (now.slots.get(id).req.endOut != "") resumeEnd(m, now, id) else launch(m, now, id)
  }
  // batch_session_prefill.h:303-366: both copies first, then each prompt to its first token.
  pure def untilToken(m: str, w: World, id: int): World =
    Set(1, 2, 3, 4).fold(w, (a, _) => {
      val r = a.slots.get(id).req
      if (r.on and r.count == 0) prefill(m, settle(m, a), id, true) else a
    })
  pure def batch(m: str, w: World, ok: bool): World = {
    val copied = [0, 1].foldl(w, (a, id) => {
      val now = if (a.slots.get(id).req.endOut != "") a else place(a, id, copies(m, a, id, ok))
      if (now.slots.get(id).req.endOut != "") resumeEnd(m, now, id) else now
    })
    [0, 1].foldl(copied, (a, id) => if (w.slots.get(id).req.on and not(copied.slots.get(id).req.count > 0)) untilToken(m, a, id) else a)
  }
  // batch_session_open.h:586-646: the held rows go on with a longer prompt of a new owner.
  pure def extend(w: World, id: int, q: str): World = {
    val s = w.slots.get(id)
    val at = s.req.cursor + s.req.count - 1
    val r = { ...IDLE, on: true, kind: q, life: "run", cursor: at, cached: at, tail: true, live: true, bulk: true, tried: true }
    place(w, id, { ...s, pts: forget(s), req: r, did: leave(s, s.req.count) })
  }
  // batch_session_slots.h:21-27: what the slots hold for the prompt.
  pure def floorOf(w: World, q: str): int = SLOTS.fold(0, (a, id) => {
    val s = w.slots.get(id)
    top(a, top(if (resumable(s, q)) s.res.n else 0, rowsOf(s, best(s, q, p => pointFits(q, p)))))
  })
  // batch_session_slots.h:7-45: the floor that the stage hook gets, or -1 when it is not called. A PD ticket with its
  // state needs no disk. Without the state, the disk is asked for the local prompt (batch_prefix_hooks.h:88-91).
  pure def stage(w: World, asked: str, arg: str): int =
    if (auto(local(asked, arg))) floorOf(w, local(asked, arg)) else -1
  pure def off(w: World, id: int): World = {
    val s = w.slots.get(id)
    place(w, id, { ...s, pts: forget(s), req: IDLE, did: leave(s, s.req.count) })
  }

  // A refused command settles the prompt ends and changes no other state (batch_session_validate.h:7-25).
  pure def apply(m: str, old: World, c: Cmd): Out = {
    val w = settle(m, old)
    val s = w.slots.get(c.slot)
    if (c.op == "open") { val o = open(m, w, c.kind, c.arg) { w: o.w, out: "ok", n: o.id } }
    else if (c.op == "prefill") (
      if (c.arg == "crash") { w: { ...VACANT, poisoned: true }, out: "poisoned", n: 0 } // batch_session.h:451-462
      // A sent prompt of a PD sender waits for its close only (batch_session_prefill.h:11-17).
      else if (s.req.cursor >= len(s.req.kind) and s.req.endOut == "") { w: w, out: "refused", n: 0 }
      else { w: prefill(m, w, c.slot, c.arg == "ok"), out: "ok", n: 0 })
    else if (c.op == "batch") { w: batch(m, w, c.arg == "ok"), out: "ok", n: 0 }
    else if (c.op == "step") { // batch_session_decode.h:59-93
      val ids = if (c.slot == 0 and c.arg == "both") [0, 1] else [c.slot]
      val ran = ids.foldl(w, (a, id) => place(a, id, publish(m, { ...a.slots.get(id), rows: { ...a.slots.get(id).rows, clean: false } })))
      // The tails are saved after both requests ended, so a slot with a tail is the later one (batch_session_publish.h:283-303).
      val first = c.arg == "both" and ran.slots.get(0).res.n > 0 and not(ran.slots.get(1).req.on) and ran.slots.get(1).res.n == 0
      { w: if (first) { ...ran, recent: 0 } else ran, out: "ok", n: 0 }
    }
    else if (c.op == "append") { w: extend(w, c.slot, c.kind), out: "ok", n: 0 }
    else if (c.op == "release") { w: place(w, c.slot, { ...s, req: { ...s.req, held: false, life: "run" } }), out: "ok", n: 0 }
    else if (c.op == "close") { w: off(w, c.slot), out: "ok", n: 0 }
    else if (c.op == "stage") { w: old, out: "ok", n: stage(old, c.kind, c.arg) }
    else if (c.op == "probe") { w: old, out: "poisoned", n: 0 }
    else if (c.op == "restart") { w: VACANT, out: "ok", n: 0 } // the host starts the worker again
    else { w: w, out: "refused", n: 0 }
  }

  // The commands that a client can send now.
  pure def commands(m: str, w: World): Set[Cmd] = {
    val free = SLOTS.exists(id => not(w.slots.get(id).req.on))
    val wait = SLOTS.filter(id => { val r = w.slots.get(id).req  r.on and r.count == 0 })
    val going = SLOTS.filter(id => { val r = w.slots.get(id).req  r.count > 0 and not(r.held) })
    val held = SLOTS.filter(id => w.slots.get(id).req.held)
    val ready = settle(m, w)
    val opens = if (not(free) or w.opens >= OPENS) Set()
      else kinds(m).map(q => lives(m, q).map(a => cmd("open", 0, q, a))).flatten()
    val refuses = if (not(free) or w.opens >= OPENS) Set()
      else kinds(m).filter(q => q != "R" and not(resumable(ready.slots.get(freeSlot(m, ready, q)), q))
                                and donor(m, ready, freeSlot(m, ready, q), q) >= 0)
                   .map(q => cmd("open", 0, q, "refuse"))
    val prefills = wait.map(id => cmd("prefill", id, "", "ok"))
    val dry = wait.filter(id => copies(m, ready, id, true).req.cached > ready.slots.get(id).req.cached)
                  .map(id => cmd("prefill", id, "", "refuse"))
    val late = PROBES and w.opens == OPENS
    val runs = wait.filter(id => { val r = copies(m, ready, id, true).req  r.endOut == "" and r.cursor < len(r.kind) })
    val crash = if (late) runs.map(id => cmd("prefill", id, "", "crash")) else Set()
    val both = if (wait == SLOTS and m != "export") Set(cmd("batch", 0, "", "ok")) else Set()
    val steps = going.map(id => cmd("step", id, "", "one")).union(if (going == SLOTS) Set(cmd("step", 0, "", "both")) else Set())
    val holds = held.map(id => Set(cmd("release", id, "", ""), cmd("append", id, "D", ""), cmd("append", id, "E", ""))).flatten()
    val closes = SLOTS.filter(id => w.slots.get(id).req.on).map(id => cmd("close", id, "", ""))
    val stages = if (m == "export" or not(PROBES) or w.opens < OPENS - 1) Set()
      else kinds(m).map(q => (if (q == "R") lives(m, q) else Set("run")).map(a => cmd("stage", 0, q, a))).flatten()
    val bad = if (not(late)) Set() else
      (if (free) Set() else Set(cmd("open-full", 0, "", "")))
        .union(SLOTS.filter(id => w.slots.get(id).req.count > 0).map(id => cmd("prefill-again", id, "", "")))
        .union(wait.map(id => cmd("step-early", id, "", "")))
        .union(held.map(id => Set(cmd("step-held", id, "", ""), cmd("append-other", id, "", ""))).flatten())
        .union(SLOTS.filter(id => w.slots.get(id).req.on and not(w.slots.get(id).req.held)).map(id => cmd("append-early", id, "", "")))
        .union(SLOTS.filter(id => w.slots.get(id).req.on).map(id => cmd("open-again", id, "", "")))
    val again = if (w.opens == OPENS and not(SLOTS.exists(id => w.slots.get(id).req.on))) Set(cmd("restart", 0, "", "")) else Set()
    if (w.poisoned) Set(cmd("probe", 0, "", ""), cmd("restart", 0, "", ""))
    else Set(again, opens, refuses, prefills, dry, crash, both, steps, holds, closes, stages, bad).flatten()
  }

  pure def choice(m: str, w: World, turn: str): Set[Cmd] = {
    val every = commands(m, w)
    val work = every.filter(c => Set("prefill", "batch", "step", "release", "append").contains(c.op) and c.arg != "crash")
    if (turn == "any" or work == Set()) every else work
  }

  var mode: str
  var world: World
  var last: { c: Cmd, out: str, n: int }
  var broken: Set[str] // contract breaks of the last command, judged on the states before and after it

  // The contracts of one command. They read the two states, not the rules above.
  pure def audit(m: str, old: World, c: Cmd, o: Out): Set[str] = {
    val w = settle(m, old)
    val id = if (c.op == "open") o.n else c.slot
    val s = w.slots.get(id)
    val t = o.w.slots.get(id)
    pure def held(x: World): Set[str] = x.fronts.union(SLOTS.map(i => BANKS.filter(j => x.slots.get(i).pts.get(j).kind == "Frontier")
      .map(j => x.slots.get(i).pts.get(j).k)).flatten())
    val quiet = o.out != "ok" or c.op == "stage"
    val pair = c.op == "batch" or c.arg == "both" or c.op == "restart"
    val checks = Set(
      { name: "frontier", ok: o.out == "poisoned" or c.op == "restart" or held(w).subseteq(held(o.w)) },
      // Another slot can hold the same point, so the host must have each dropped one itself.
      { name: "handover", ok: c.op != "open" or {
          val lost = BANKS.filter(i => { val p = s.pts.get(i)  p.kind == "Frontier" and not(BANKS.exists(j =>
            and { t.pts.get(j).kind == "Frontier", t.pts.get(j).n == p.n, t.pts.get(j).k == p.k })) })
          t.did.gave == lost.size() and lost.forall(i => o.w.fronts.contains(s.pts.get(i).k)) } },
      { name: "frame", ok: o.out == "poisoned" or pair or o.w.slots.get(1 - id) == (if (quiet and c.op == "stage") old else w).slots.get(1 - id) },
      { name: "refusal", ok: o.out != "refused" or o.w == w },
      { name: "reader", ok: c.op != "stage" or o.w == old },
      { name: "lease", ok: c.op != "open" or (not(s.req.on) and t.req.on) },
      { name: "empty-launch", ok: o.out != "ok" or c.op != "prefill" or s.req.endOut != "" or s.req.cursor < len(s.req.kind) },
      { name: "prompt-end", ok: o.out != "ok" or not(Set("step", "append", "release", "close").contains(c.op)) or SLOTS.forall(i =>
          BANKS.forall(j => { val a = w.slots.get(i).pts.get(j)  val b = o.w.slots.get(i).pts.get(j)  a.n == b.n and a.kind == b.kind })) },
      { name: "one-copy", ok: c.op != "prefill" or o.out != "ok" or not(s.req.tried or s.req.cursor > 0) or t.req.cached == s.req.cached or not(t.req.on) },
      { name: "append", ok: c.op != "append" or and { t.req.cached == s.rows.n, t.rows.n == s.rows.n, BANKS.forall(i => not(t.pts.get(i).mine)) } },
      { name: "poison", ok: and {
          o.w.poisoned == (c.arg == "crash" or (old.poisoned and c.op != "restart")), (o.out == "poisoned") == o.w.poisoned,
          c.op != "probe" or o.w == old } },
      { name: "local-stage", ok: c.op != "stage" or (o.n < 0) == (c.arg == "hit" or c.kind == "N") },
      { name: "floor", ok: c.op != "stage" or SLOTS.forall(i => old.slots.get(i).req.on) or {
          val after = open(m, w, c.kind, c.arg)
          val r = after.w.slots.get(after.id).req
          not(r.live or r.ckpt or r.fcopy) or r.cached <= o.n } },
    )
    checks.filter(x => not(x.ok)).map(x => x.name)
  }

  action init = {
    nondet m = MODES.oneOf()
    all { mode' = m, world' = VACANT, last' = { c: cmd("start", 0, "", ""), out: "ok", n: 0 }, broken' = Set() }
  }
  action step = {
    nondet turn = TURNS.oneOf()
    nondet c = choice(mode, world, turn).oneOf()
    val now = { ...world, slots: SLOTS.mapBy(id => { ...world.slots.get(id), did: NOTHING }) }
    val o = apply(mode, now, c)
    all { mode' = mode, world' = o.w, last' = { c: c, out: o.out, n: o.n }, broken' = audit(mode, now, c, o) }
  }

  val slots = SLOTS.map(id => world.slots.get(id))
  val running = slots.filter(s => s.req.on)
  val points = slots.map(s => BANKS.map(i => s.pts.get(i)).filter(p => p.n > 0)).flatten()

  // The engine rows of a request are its prompt up to the cursor.
  val rowsMatch = running.forall(s => s.rows.n == s.req.cursor and s.rows.k == canon(s.req.kind, s.rows.n))
  // A point is a prefix of the rows on its slot, and one length has one point.
  val pointsArePrefixes = slots.forall(s => BANKS.forall(i => {
    val p = s.pts.get(i)
    p.n > 0 implies and {
      p.n <= s.rows.n, canon(s.rows.k, p.n) == p.k, p.out == "" or (p.kind == "End" and p.out == p.k),
      p.kind == "Frontier" or i < 2, BANKS.forall(j => j == i or s.pts.get(j).n != p.n),
    }
  }))
  // A state that a twin copy may take has the bits of a cold prefill.
  val coldIsClean = points.forall(p => p.cold implies p.clean) and running.forall(s => s.req.cold implies s.rows.clean)
  // A held tail is the state of a free slot.
  val tailOfFreeSlot = slots.forall(s => s.res.n > 0 implies (not(s.req.on) and s.res == s.rows))
  // One origin, and only the flags of that origin.
  val oneOrigin = running.forall(s => {
    val r = s.req
    and {
      Set("live", "ckpt", "fcopy").filter(f => (f == "live" and r.live) or (f == "ckpt" and r.ckpt) or (f == "fcopy" and r.fcopy)).size() <= 1,
      r.cached == 0 implies not(r.live or r.ckpt or r.fcopy or r.tail),
      (r.grid or r.core or r.twin) implies (r.ckpt and r.tail), not(r.grid and r.core), r.bulk implies (r.live and r.tried),
      r.fcopy implies not(r.tail), r.cached <= r.cursor,
      (r.tail and r.cold) implies (r.core or r.endRes),
    }
  })
  // Saved outputs stand for the whole prompt, and a request without them has a prompt row to run.
  val outputsCoverPrompt = running.forall(s => and {
    s.req.endOut != "" implies (s.req.cursor == len(s.req.kind) and s.req.cached == s.req.cursor and s.req.count == 0 and s.req.endRes),
    (s.req.count == 0 and mode != "export" and s.req.cursor == len(s.req.kind)) implies s.req.endOut != "",
  })
  // The prompt end runs once, after the first token and before the next device work of the request or its end.
  val promptEndOnce = running.forall(s => and {
    s.req.ends == (if (s.req.count > 0 and not(s.req.due)) 1 else 0), s.req.due implies s.req.count == 1,
  }) and slots.forall(s => s.did.gone implies s.did.ends == (if (s.did.count > 0) 1 else 0))
  val holdAtPause = running.forall(s => s.req.held == (s.req.life == "pause" and s.req.count == 1))
  val contracts = broken == Set()
  val frontierKept = not(broken.contains("frontier")) and not(broken.contains("handover"))
  val peerUntouched = not(broken.contains("frame"))
  val refusalChangesNothing = not(broken.contains("refusal")) and not(broken.contains("reader"))
  val leaseIsFree = not(broken.contains("lease"))
  val launchHasRows = not(broken.contains("empty-launch"))
  // Saved outputs give the first token of their own prompt only, also when the same command copied them.
  val firstTokenIsOwn = slots.forall(s => s.did.from == (if (s.did.of == "") "" else canon(s.did.of, len(s.did.of))))
  val settledBeforeWork = not(broken.contains("prompt-end"))
  val oneCopyAttempt = not(broken.contains("one-copy"))
  val appendKeepsRows = not(broken.contains("append"))
  val floorCoversSlots = not(broken.contains("floor"))
  val stageOnlyForLocal = not(broken.contains("local-stage"))
  val poisonIsFinal = not(broken.contains("poison"))

  val seen = last.c.op
  val seenSlot = world.slots.get(if (seen == "open") last.n else last.c.slot)
  val seenReq = seenSlot.req
  val witnessTail = not(seen == "open" and seenReq.live)
  val witnessHostTail = not(seen == "open" and seenReq.tail and not(seenReq.live) and not(seenReq.ckpt))
  // A prefill passes over a point of the other slot that is longer than what it takes, because its state is not cold.
  val witnessWarmDonor = not(seen == "prefill" and last.c.arg == "ok" and seenReq.tried and not(seenReq.live) and hasTwin(mode)
    and auto(seenReq.kind) and BANKS.exists(i => {
      val p = world.slots.get(1 - last.c.slot).pts.get(i)
      and { p.n > seenReq.cached, p.kind == "End" or p.kind == "Pre", not(p.cold), pointFits(seenReq.kind, p),
            p.n < len(seenReq.kind) or whole(p), canon(seenReq.kind, p.n) == p.k }
    }))
  // A prompt end keeps the resume point of an earlier request beside its own Pre point (batch_session_slots.h:257-262).
  val witnessBaseKept = not(running.exists(s => and {
    s.req.ends == 1, s.req.cursor == len(s.req.kind), not(BANKS.exists(i => s.pts.get(i).n == s.req.cursor)),
    BANKS.exists(i => s.pts.get(i).mine and s.pts.get(i).kind == "Pre"),
    BANKS.exists(i => s.pts.get(i).n > 0 and not(s.pts.get(i).mine) and s.pts.get(i).kind != "Frontier"),
  }))
  val witnessForeignTail = not(seen == "open" and seenReq.kind == "D" and slots.exists(s => s.res.k == "T"))
  val witnessGrid = not(seen == "open" and seenReq.grid)
  val witnessPre = not(seen == "open" and seenReq.core)
  val witnessEnd = not(seen == "open" and seenReq.ckpt and seenReq.endRes)
  val witnessFrontier = not(seen == "open" and seenReq.ckpt and not(seenReq.tail))
  val witnessFrontierCopy = not(seen == "open" and seenReq.fcopy)
  val witnessHostFrontier = not(seen == "open" and seenReq.cached == 32 and not(seenReq.ckpt) and not(seenReq.fcopy))
  val witnessShared = not(seen == "prefill" and seenReq.fcopy and seenReq.tried)
  val witnessTwin = not(seen == "prefill" and seenReq.twin and not(seenReq.endRes))
  val witnessTwinEnd = not(seen == "prefill" and seenReq.twin and seenReq.endRes)
  val witnessHeader = not(seen == "prefill" and seenReq.ckpt and not(seenReq.twin) and not(seenReq.cold) and seenReq.tried)
  val witnessRefusedCopy = not(seen == "prefill" and last.c.arg == "refuse")
  val witnessRefusedOpenCopy = not(seen == "open" and last.c.arg == "refuse")
  val witnessBatchTwin = not(seen == "batch" and slots.exists(s => s.req.twin and not(s.req.endRes)))
  val witnessBatchTwinEnd = not(seen == "batch" and slots.exists(s => s.req.twin and s.req.endRes))
  val witnessTicket = not(seen == "open" and seenReq.endRes and seenReq.kind == "R")
  val witnessTicketMoves = not(seen == "open" and last.c.arg == "miss" and last.n == 1)
  val witnessSent = not(mode == "export" and last.out == "refused" and seen == "prefill")
  val witnessAppend = not(seen == "prefill" and seenReq.bulk and seenReq.count > 0)
  val witnessRelease = not(seen == "step" and mode == "turns" and last.c.arg == "both")
  val witnessHandover = not(seen == "open" and world.fronts != Set() and seenReq.kind == "T")
  val witnessPoison = not(world.poisoned and seen == "probe")
  val witnessHeldStep = seen != "step-held"
  val witnessForeignAppend = seen != "append-other"
  val witnessStage = not(seen == "stage" and last.n == 55)
  val witnessStageTicket = not(seen == "stage" and last.c.arg == "hit")
  val witnessStageLost = not(seen == "stage" and last.c.arg == "miss" and last.n == GRID)
  // The host has 55 rows of the prompt and the slot 54, so the open gives the slot's Frontier point to the host.
  val witnessLongerHostTail = not(seen == "open" and seenSlot.did.over and seenSlot.did.gave == 1)
  val witnessOne = not(seen == "prefill" and seenSlot.res.n == 54)
  val witnessOneTwinEnd = not(seen == "prefill" and seenSlot.res.n == 54 and seenSlot.did.twin)
}
