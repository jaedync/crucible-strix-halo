// One controller thread, one page per segment. Positive values name live sequences.
// Source paths below start at engine/runtime/ (except tests and docs).
module psiContraction {
  pure val MAX_SEGMENTS = 3
  pure val MIN_SEGMENTS = 1
  pure val COOLDOWN = 10
  pure val IDLE = 3
  pure val COLD_LIMIT = 2
  pure val FREE = 0
  pure val COLD = -1
  pure val EXPIRED = -2
  pure val SPILL = -3
  pure val LOST = -4     // Cold. The host no longer stores its checkpoint, and no scan has seen that.
  pure val LAPSED = -5   // Like LOST, but the age limit expired the page first.
  pure val STRANDED = -6 // Expired. A scan found no stored checkpoint and put the page first in the eviction order.
  pure val DISK = false  // A spill store turns the scan for stored checkpoints off.
  pure val RESERVE = 4 // KiB. One segment holds 1 KiB.
  pure val SIGNALS = Set("quiet", "low", "edge", "near", "full", "gpu", "stale", "missing",
                         "noHost", "atReserve", "deficit", "recover")
  pure val DELTAS = Set(1, 3, 9, 10)
  pure val TARGETS = Set(0, 2, 3)

  // Each cold page is a leaf in the eviction order: oldest use first. id names its conversation.
  // An age of -1 means no first scan. An expired page keeps the age limit.
  type Leaf = { pid: int, id: int, age: int }
  // The age counters saturate at their last comparison.
  // pending records the cause even if a mutant loses the controller's arm bit.
  type Pool = { pages: List[int], leaves: List[Leaf], pending: str, arm: bool, psiAge: int, idleAge: int,
                scanned: bool }
  type Signal = { valid: bool, avail: int, cma: int, gpuFree: int, stale: bool, some: int, full: int }
  // Ghost postconditions keep the graph small. No transition reads these results.
  type Audit = { signal: bool, psi: bool, deficit: bool, idle: bool, manual: bool,
                 owners: bool, pins: bool, clock: bool, scan: bool, kept: bool }
  pure val OK = { signal: true, psi: true, deficit: true, idle: true, manual: true,
                  owners: true, pins: true, clock: true, scan: true, kept: true }
  var st: Pool
  var audit: Audit
  var since: int // Ghost age of the last actual pressure free, independent of arm.
  var event: str // Ghost for reachability. Empty except in a state that a witness names.

  pure def smaller(a: int, b: int): int = if (a < b) a else b
  pure def larger(a: int, b: int): int = if (a > b) a else b
  pure def n(p: Pool): int = p.pages.length()
  pure def lastPage(p: Pool): int = p.pages.nth(n(p) - 1)
  pure def at(p: Pool, kind: int): Set[int] = p.pages.indices().filter(i => p.pages.nth(i) == kind)
  pure def live(p: Pool): Set[int] = p.pages.indices().filter(i => p.pages.nth(i) > 0)
  pure def owners(p: Pool): Set[int] = live(p).map(i => p.pages.nth(i))
  // kv_page_pool.h:1040-1046. A stranded page and a page past its age both have the expired bit.
  pure def expired(p: Pool): Set[int] = at(p, EXPIRED).union(at(p, LAPSED)).union(at(p, STRANDED))
  pure def usable(p: Pool): Set[int] = at(p, COLD).union(at(p, LOST))
  pure def first(ids: Set[int]): int = ids.fold(MAX_SEGMENTS, (a, b) => smaller(a, b))
  pure def update(p: Pool, i: int, v: int): Pool = { ...p, pages: p.pages.replaceAt(i, v) }

  // kv_spill_io.h:49-102,265-311; kv_page_pool_types.h:105-125. -1 is an absent reading.
  // The recovery probe still has high PSI. GPU free counts GTT and VRAM together.
  pure def sample(k: str): Signal = {
    val avail = if (Set("deficit", "recover").contains(k)) 4
                else if (k == "atReserve") 5
                else if (Set("near", "low").contains(k)) 8 else 9
    { valid: k != "noHost", avail: avail, cma: 1,
      gpuFree: if (k == "missing") -1 else if (k == "gpu") 7 else 8,
      stale: k == "stale", some: if (k == "low") 9 else if (k == "quiet") -1 else 10,
      full: if (k == "full") 10 else 0 }
  }
  // batch_admission.h:32-47, meminfo.h:41-57. Run time gives no GPUReclaim credit.
  pure def available(r: Signal): int = larger(0, r.avail - r.cma)
  pure def below(r: Signal): bool = r.valid and available(r) < RESERVE
  pure def eligible(r: Signal): bool = {
    val room = if (r.gpuFree < 0) available(r) else smaller(available(r), r.gpuFree)
    r.full >= 10 or (r.some >= 10 and
      (not(r.valid) or r.stale or room < RESERVE + 4))
  }

  // kv_page_pool.h:108-115, kv_page_pool_segments.h:8-15,81-90. Spills outside the tail need space too.
  pure def within(p: Pool): bool = n(p) > MIN_SEGMENTS and
    2 * (live(p).size() + usable(p).size()) <= n(p) - 1
  pure def canShrink(p: Pool): bool = {
    val outside = at(p, SPILL).exclude(Set(n(p) - 1)).size()
    p.pending == "none" and n(p) > MIN_SEGMENTS and live(p).size() + outside <= n(p) - 1
  }
  // The kept page of the tail needs a free page or an expired page below it.
  pure def moves(p: Pool): bool = live(p).union(usable(p)).contains(n(p) - 1)
  pure def idleRoom(p: Pool): bool = within(p) and
    (not(moves(p)) or at(p, FREE).union(expired(p)).size() > 0)

  // kv_page_pool_segments.h:67-79. This scan runs first. A page that it expires keeps its place in the order.
  pure def isAged(p: Pool, leaf: Leaf): bool = COLD_LIMIT > 0 and usable(p).contains(leaf.pid) and leaf.age >= COLD_LIMIT
  pure def expireOld(p: Pool): Pool = p.leaves.foldl({ ...p, leaves: List() }, (q, leaf) =>
    if (isAged(p, leaf)) { ...update(q, leaf.pid, if (p.pages.nth(leaf.pid) == LOST) LAPSED else EXPIRED),
                           leaves: q.leaves.append(leaf) }
    else { ...q, leaves: q.leaves.append(if (COLD_LIMIT > 0) { ...leaf, age: larger(leaf.age, 0) } else leaf) })
  // kv_page_pool_segments.h:42-60, kv_page_pool.h:1112-1126. A stranded page gets the oldest use.
  // The insertion puts it first, unless each other leaf is stranded too.
  pure def strand(p: Pool, i: int): Pool = {
    val rest = p.leaves.select(leaf => leaf.pid != i)
    val leaf = { ...p.leaves.select(leaf => leaf.pid == i).head(), age: COLD_LIMIT }
    val front = rest.length() > 0 and p.pages.nth(rest.nth(rest.length() - 1).pid) != STRANDED
    { ...update(p, i, STRANDED), leaves: if (front) List(leaf).concat(rest) else rest.append(leaf) }
  }
  pure def expireStranded(p: Pool): Pool = range(0, n(p)).foldl(p, (q, i) =>
    if (not(DISK) and Set(LOST, LAPSED).contains(q.pages.nth(i))) strand(q, i) else q)
  // kv_segment_controller.h:312-317; qwen4_kv_pool.h:1357-1361. Each scan runs at most once a second
  // (kv_page_pool_segments.h:24,68).
  pure def inspect(p: Pool): Pool = {
    val q = if (p.scanned) p else { ...expireStranded(expireOld(p)), scanned: true }
    if (within(q)) q else { ...q, idleAge: 0 }
  }

  // kv_page_pool.h:70-75; kv_page_pool_segments.h:166-181. The device synchronizes and frees first.
  // kv_segment_controller.h:254-268,547-554; qwen4_kv_pool.h:1246-1266.
  pure def finalize(p: Pool): Pool =
    if (p.pending == "none" or lastPage(p) != FREE) p
    else { ...p, pages: p.pages.slice(0, n(p) - 1), pending: "none", arm: false, idleAge: 0,
           psiAge: if (p.arm) 0 else p.psiAge }

  // kv_page_pool_segments.h:111-116,307-351; kv_page_pool.h:901-937. A cold page keeps its place when it moves.
  pure def evict(p: Pool, i: int): Pool =
    { ...update(p, i, FREE), leaves: p.leaves.select(leaf => leaf.pid != i) }
  pure def relocate(p: Pool, src: int, dst: int): Pool =
    { ...update(update(p, dst, p.pages.nth(src)), src, FREE),
      leaves: p.leaves.foldl(List(), (l, leaf) => l.append(if (leaf.pid == src) { ...leaf, pid: dst } else leaf)) }
  // kv_page_pool_segments.h:109-152. A tail of one page needs room for at most one page: a free page, else an
  // expired page, else the page of the oldest use in the pool. An idle release never takes a usable page.
  pure def vacate(p: Pool, reason: str): Pool = {
    val src = n(p) - 1
    val a = if (expired(p).contains(src)) evict(p, src) else p
    val b = if (not(moves(a)) or at(a, FREE).size() > 0) a
            else if (expired(a).size() > 0) evict(a, first(expired(a)))
            else if (reason != "idle" and a.leaves.length() > 0) evict(a, a.leaves.head().pid)
            else if (usable(a).contains(src)) evict(a, src) // The fallback for a page without room.
            else a
    if (moves(b) and at(b, FREE).size() > 0) relocate(b, src, first(at(b, FREE))) else b
  }
  // kv_segment_controller.h:270-296; qwen4_kv_pool.h:1312-1348. These callers start no new spill.
  pure def retire(p: Pool, reason: str): Pool = {
    val started = { ...vacate(p, reason), pending: reason, arm: reason == "pressure" }
    if (lastPage(started) == FREE) finalize(started) else started
  }
  // kv_segment_controller.h:305-338; qwen4_kv_pool.h:1350-1385. At most two frees fit above the floor.
  pure def policy(p: Pool, r: Signal): str =
    if (not(canShrink(p))) "none"
    else if (below(r)) "deficit"
    else if (eligible(r) and p.psiAge >= COOLDOWN) "psi"
    else if (IDLE > 0 and p.idleAge >= IDLE and idleRoom(p)) "idle"
    else "none"
  pure def contract(p: Pool, mode: str, again: bool): Pool = {
    val why = if (mode == "idle") "idle" else "pressure"
    val q = if (mode == "none") p else retire(p, why)
    val repeatDeficit = mode == "deficit" and again
    val repeatIdle = mode == "idle" and COLD_LIMIT > 0 and live(q).size() == 0 and idleRoom(q)
    if (n(q) < n(p) and canShrink(q) and (repeatDeficit or repeatIdle)) retire(q, why) else q
  }

  // Independent capacity oracle. A release cannot move a spill. Every active page needs one address.
  pure def limit(p: Pool): int = {
    val pinEnd = at(p, SPILL).fold(0, (end, i) => larger(end, i + 1))
    larger(MIN_SEGMENTS, larger(pinEnd, live(p).size() + at(p, SPILL).size()))
  }
  // The usable conversations after a scan or a contraction, oldest use first.
  pure def ids(leaves: List[Leaf]): List[int] = leaves.foldl(List(), (l, leaf) => l.append(leaf.id))
  pure def idSet(leaves: List[Leaf]): Set[int] = leaves.indices().map(i => leaves.nth(i).id)
  pure def kept(p: Pool): List[int] = ids(p.leaves.select(leaf => usable(p).contains(leaf.pid)))
  // A page that no request can resume from, or that reached the age limit, is expired at the next scan.
  pure def ends(p: Pool, leaf: Leaf): bool = expired(p).contains(leaf.pid) or (not(p.scanned) and
    ((COLD_LIMIT > 0 and leaf.age == COLD_LIMIT) or (not(DISK) and p.pages.nth(leaf.pid) == LOST)))
  // want lists the usable conversations before the contraction. Only the deficit leaves, oldest use first,
  // and no usable page leaves while an expired page stays.
  pure def evictsDeficit(want: List[int], q: Pool): bool = {
    val room = if (q.pending == "none") n(q) else n(q) - 1
    val pins = at(q, SPILL).filter(i => i < room).size()
    val extra = smaller(want.length(), larger(0, live(q).size() + want.length() + pins - room))
    kept(q) == want.slice(extra, want.length()) and (extra == 0 or expired(q).size() == 0)
  }
  pure def preserved(p: Pool, q: Pool): Audit = {
    ...OK, owners: owners(p) == owners(q) and live(q).size() == owners(p).size(),
    pins: at(p, SPILL) == at(q, SPILL), kept: evictsDeficit(kept(p), q) }
  // docs/UNIFIED_KV_POOL.md:237-259. The oracle uses the sample classes, not the numeric guards.
  type Before = { gone: Set[int], first: Set[int], want: List[int], limit: int }
  pure def before(p: Pool): Before = {
    val unreached = p.leaves.select(leaf => p.pages.nth(leaf.pid) == STRANDED or
      (not(p.scanned or DISK) and Set(LOST, LAPSED).contains(p.pages.nth(leaf.pid))))
    { gone: idSet(p.leaves.select(leaf => ends(p, leaf))), first: idSet(unreached),
      want: ids(p.leaves.select(leaf => not(ends(p, leaf)))), limit: limit(p) }
  }
  pure def checkPolicy(p: Pool, w: Before, b: Pool, q: Pool, k: str, mode: str, age: int): Audit = {
    val hard = Set("deficit", "recover").contains(k)
    val hot = Set("full", "near", "atReserve", "gpu", "noHost", "stale").contains(k)
    val room = n(p) > MIN_SEGMENTS and (n(p) > w.limit or lastPage(p) == SPILL)
    val psiDue = room and hot and age == COOLDOWN
    val occupied = live(p).size() + w.want.length()
    val pinned = at(p, SPILL).exclude(Set(n(p) - 1)).size()
    // The pages that stay must all fit below the tail.
    val idleDue = room and not(hard or psiDue) and IDLE > 0 and p.idleAge == IDLE and
      occupied * 2 < n(p) and occupied + pinned < n(p)
    val idleAll = COLD_LIMIT > 0 and occupied == 0
    val once = larger(w.limit, n(p) - 1)
    val r = sample(k)
    { ...preserved(p, q), kept: evictsDeficit(w.want, q),
      signal: below(r) == hard and eligible(r) == (hot or hard),
      psi: (mode == "psi") == psiDue and (not(psiDue) or n(q) == once),
      deficit: (mode == "deficit") == (hard and room) and
        (not(hard) or n(q) == (if (k == "recover") once else w.limit)),
      idle: (mode == "idle") == idleDue and
        (not(idleDue) or (n(q) == (if (idleAll) w.limit else once) and kept(q) == w.want)),
      scan: idSet(b.leaves.select(leaf => expired(b).contains(leaf.pid))) == w.gone and
        idSet(b.leaves.select(leaf => b.pages.nth(leaf.pid) == STRANDED)) == w.first,
      clock: (n(q) == n(p) or q.idleAge == 0) and
        (n(p) > MIN_SEGMENTS and occupied * 2 < n(p) or b.idleAge == 0) }
  }

  // kv_segment_controller.h:124-137,198-228; qwen4_kv_pool.h:165-224,300-412,1268-1310.
  // At time zero both controllers have grown to the ceiling and opened three distinct full pages.
  action init = all {
    st' = { pages: [1, 2, 3], leaves: [], pending: "none", arm: false, psiAge: COOLDOWN,
            idleAge: 0, scanned: false },
    audit' = OK, since' = COOLDOWN, event' = ""
  }
  // kv_segment_controller.h:531-533; qwen4_kv_pool.h:949-951. Only steady time changes these ages.
  action advance(dt: int): bool = all {
    st' = { ...st, scanned: false, psiAge: smaller(COOLDOWN, st.psiAge + dt),
            idleAge: smaller(IDLE, st.idleAge + dt),
            leaves: st.leaves.foldl(List(), (l, leaf) => l.append(
              if (leaf.age < 0) leaf else { ...leaf, age: smaller(COLD_LIMIT, leaf.age + dt) })) },
    since' = smaller(COOLDOWN, since + dt), audit' = OK, event' = ""
  }
  // TickMaintenance drains before the probe (kv_segment_controller.h:427-434, qwen4_kv_pool.h:271-276).
  // A pending spill stays pending until complete. Release also calls MaybeContractSegments.
  // The settled pool b and the expectation w do not depend on the sample.
  pure def settle(p: Pool): Pool = if (p.pending == "none") inspect(p) else finalize(p)
  action maintenance(p: Pool, b: Pool, w: Before, k: str): bool = {
    val mode = policy(b, sample(k))
    val q = contract(b, mode, k == "deficit")
    val pressure = mode == "psi" or mode == "deficit"
    all {
      st' = q,
      since' = if (pressure and n(q) < n(p)) 0 else since,
      audit' = if (p.pending == "none") checkPolicy(p, w, b, q, k, mode, since) else preserved(p, q),
      event' = if (event == "delayed" and k == "full" and canShrink(p) and mode == "none") "blocked"
               else if (mode == "idle" and since < COOLDOWN) "idleDuringCooldown"
               else if (n(q) + 2 == n(p)) "double"
               else if (mode == "idle" and usable(b).contains(n(b) - 1)) "idleMove"
               else if (mode != "idle" and kept(q).length() == 1 and kept(b).length() == 2) "deficitOne" else ""
    }
  }
  // kv_segment_controller.h:305-338; qwen4_kv_pool.h:1350-1385.
  action tick(b: Pool, w: Before, k: str): bool = maintenance(st, b, w, k)
  // kv_page_pool.h:827-838,1372-1380; paged_kv_coordinator.h:282-288; qwen4_kv_pool.h:742-754.
  // A cached page has a stored checkpoint and the newest use.
  action closePage(i: int, keep: bool): bool = all {
    live(st).contains(i), not(keep) or st.leaves.length() < 2,
    {
      val p = { ...update(st, i, if (keep) COLD else FREE),
                leaves: if (keep) st.leaves.append({ pid: i, id: st.pages.nth(i), age: -1 }) else st.leaves }
      maintenance(p, settle(p), before(p), "quiet")
    }
  }
  // host_checkpoint_store.h:118-128; qwen4_kv_pool.h:992-996,1030-1039. The page keeps the ID of the lost checkpoint.
  action loseCheckpoint(i: int): bool = all {
    Set(COLD, EXPIRED).contains(st.pages.nth(i)),
    st' = update(st, i, if (st.pages.nth(i) == COLD) LOST else LAPSED), since' = since, audit' = OK, event' = ""
  }
  // kv_page_pool_eviction.h:AllocationVictim. Up to two single-page chains with equal charges.
  // An expired head goes first. Otherwise only a missing payload can beat a live checkpoint.
  pure def spillPage(p: Pool): int = {
    val oldest = p.leaves.head().pid
    if (p.leaves.length() == 1 or p.pages.nth(oldest) != COLD) oldest
    else {
      val other = p.leaves.nth(1).pid
      if (Set(LOST, LAPSED, STRANDED).contains(p.pages.nth(other))) other else oldest
    }
  }
  action spill = all {
    st.leaves.length() > 0, at(st, SPILL).size() < 2,
    {
      val victim = spillPage(st)
      val q = update(evict(st, victim), victim, SPILL)
      val stored = Set(COLD, EXPIRED)
      all {
        st' = q,
        audit' = { ...OK, kept: expired(st).contains(st.leaves.head().pid) or
          not(stored.contains(st.pages.nth(victim))) or
          q.leaves.indices().forall(i => stored.contains(q.pages.nth(q.leaves.nth(i).pid))) }
      }
    },
    since' = since, event' = ""
  }
  // kv_page_pool.h:1004-1025; kv_segment_controller.h:343-352; qwen4_kv_pool.h:1405-1411.
  // Success and failure both return the page. The controller then tries to finish the retirement.
  action complete(i: int, ok: bool): bool = all {
    st.pages.nth(i) == SPILL,
    {
      val q = finalize(update(st, i, FREE))
      val freed = n(q) < n(st)
      all {
        st' = q, since' = if (freed and st.pending == "pressure") 0 else since,
        audit' = { ...preserved(update(st, i, FREE), q),
                   clock: freed == (st.pending != "none" and i == n(st) - 1) and (not(freed) or q.idleAge == 0) },
        event' = if (freed and st.pending == "pressure") "delayed" else ""
      }
    }
  }
  // kv_pool_release.h:21-37; kv_segment_controller.h:270-303; qwen4_kv_pool.h:793-796,1312-1348.
  action release(target: int): bool = {
    val goal = larger(target, MIN_SEGMENTS)
    val b = if (n(st) > goal and canShrink(st)) retire(st, "manual") else st
    val q = if (n(b) > goal and canShrink(b)) retire(b, "manual") else b
    all {
      st' = q, since' = since,
      audit' = { ...preserved(st, q), manual: n(q) == smaller(n(st), larger(target, limit(st))) },
      event' = if (owners(st).exists(id => at(st, id) != at(q, id))) "moved" else ""
    }
  }
  // kv_page_pool.h:94-102; kv_segment_controller.h:198-228; qwen4_kv_pool.h:1268-1310.
  action expand = all {
    st.pending == "none", n(st) < MAX_SEGMENTS,
    st' = { ...st, pages: st.pages.append(FREE), idleAge: 0 },
    since' = since, audit' = OK, event' = ""
  }
  // Select one controller call or clock change (kv_segment_controller.h:3, kv_spill_policy.h:1).
  action step = any {
    nondet delta = DELTAS.oneOf()
    advance(delta),
    {
      val settled = settle(st)
      val expected = before(st)
      nondet signal = SIGNALS.oneOf()
      tick(settled, expected, signal)
    },
    nondet pid = st.pages.indices().oneOf()
    nondet cache = Set(true, false).oneOf()
    closePage(pid, cache),
    spill,
    nondet ticket = st.pages.indices().oneOf()
    nondet success = Set(true, false).oneOf()
    complete(ticket, success),
    nondet page = st.pages.indices().oneOf()
    loseCheckpoint(page),
    nondet requested = TARGETS.oneOf()
    release(requested),
    expand
  }

  val floorKept = n(st) >= MIN_SEGMENTS and n(st) <= MAX_SEGMENTS
  val activeKept = audit.owners and (st.pending == "none" or lastPage(st) <= 0)
  val spillPinned = audit.pins and (st.pending == "none" or lastPage(st) == SPILL)
  val pressureOrigin = st.arm == (st.pending == "pressure")
  val freeStartsClock = audit.clock and st.psiAge == since
  val signalDecision = audit.signal
  val psiPolicy = audit.psi
  val deficitPolicy = audit.deficit
  val idlePolicy = audit.idle
  val coldExpiry = audit.scan
  val releaseTarget = audit.manual
  val evictionPolicy = audit.kept
  val evictionOrder = {
    val kinds = st.leaves.indices()
    and {
      idSet(st.leaves).size() == st.leaves.length(), idSet(st.leaves).intersect(owners(st)) == Set(),
      kinds.map(i => st.leaves.nth(i).pid) == usable(st).union(expired(st)),
      kinds.forall(i => i == 0 or st.pages.nth(st.leaves.nth(i).pid) != STRANDED or
        st.pages.nth(st.leaves.nth(i - 1).pid) == STRANDED)
    }
  }

  val witnessPending = st.pending != "pressure"
  val witnessDelayed = event != "delayed"
  val witnessBlocked = event != "blocked"
  val witnessIdle = event != "idleDuringCooldown"
  val witnessMove = event != "moved"
  val witnessTwo = event != "double"
  val witnessExpired = at(st, EXPIRED).size() == 0
  val witnessStranded = at(st, STRANDED).size() == 0
  val witnessIdleMove = event != "idleMove"
  val witnessDeficit = event != "deficitOne"
}
