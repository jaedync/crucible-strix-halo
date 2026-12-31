// The counts of cold and expired pages in each segment of the KV page pool, and the scan that trusts them.
// Code: engine/runtime/kv_page_pool_segments.h (SG): ColdPageScan, ExpireColdPages, ExpireStrandedPages, BeginShrinkTailSegment
// and RelocateColdPage, and engine/runtime/kv_page_pool.h (PP): ClearColdAge, PinTreeNodeActive, ReleaseActivePage.
// Promise (SG:17-18): the scan leaves a segment after the last page that its counts name, and still gives each cold page.
module cold_pages {
  pure val PAGES = 2        // pages in one segment
  pure val MAX_SEGS = 3
  pure val KEYS = Set(1, 2)   // conversations of one full page
  pure val MAX_SPILLING = 1 // pages in a disk write at one time
  pure val IDLE_TICKS = 1   // cold_max_idle_seconds
  pure val LAST_TICK = 2

  pure val PIDS = 0.to(PAGES * MAX_SEGS - 1)
  // state: none (no such segment), free, active, cold, spilling. age: cold_since_s, -1 for none.
  type Page = { state: str, key: int, age: int, expired: bool }
  // cold and expired: pages_cold and pages_expired. free: free_list, the last one leaves first.
  type Seg = { cold: int, expired: int, free: List[int], retiring: bool }
  type Pool = { pages: int -> Page, segs: List[Seg], expired: int }  // expired: expired_cold_pages_

  var pool: Pool
  var now: int
  var lastAge: int      // last_expire_scan_s_
  var lastReach: int    // last_stranded_scan_s_
  var skipped: bool     // ghost: a scan left out a page that it had to give

  pure val FREE: Page = { state: "free", key: 0, age: -1, expired: false }
  pure val NONE: Page = { ...FREE, state: "none" }
  pure def asSet(l: List[int]): Set[int] = l.foldl(Set(), (found, x) => found.union(Set(x)))
  pure def segOf(pid: int): int = pid / PAGES
  // AppendSegmentInternal gives the lowest page last, so it leaves first (SG:230-247).
  pure def freshSeg(id: int): Seg = { cold: 0, expired: 0, free: range(0, PAGES).foldl(List(), (l, i) => l.append(id * PAGES + PAGES - 1 - i)), retiring: false }

  action init = all {
    pool' = { pages: PIDS.mapBy(p => if (segOf(p) < 2) FREE else NONE), segs: [freshSeg(0), freshSeg(1)], expired: 0 },
    now' = 0, lastAge' = -1, lastReach' = -1, skipped' = false,
  }
  action keepScans = all { now' = now, lastAge' = lastAge, lastReach' = lastReach, skipped' = skipped }

  pure def withSeg(x: Pool, id: int, f: Seg => Seg): Pool = { ...x, segs: x.segs.replaceAt(id, f(x.segs[id])) }
  pure def withPage(x: Pool, pid: int, p: Page): Pool = { ...x, pages: x.pages.set(pid, p) }

  // ClearColdAge (PP:1293-1300).
  pure def clearAge(x: Pool, pid: int): Pool = {
    val p = x.pages.get(pid)
    val y = withPage(x, pid, { ...p, age: -1, expired: false })
    if (not(p.expired)) y else withSeg({ ...y, expired: y.expired - 1 }, segOf(pid), s => { ...s, expired: s.expired - 1 })
  }
  // PopLowestFreePage (SG:312-322). -1: no page.
  pure def lowestFree(x: Pool): int =
    range(0, x.segs.length()).foldl(-1, (found, i) =>
      if (found != -1 or x.segs[i].retiring or x.segs[i].free.length() == 0) found
      else x.segs[i].free[x.segs[i].free.length() - 1])
  pure def popFree(x: Pool, pid: int): Pool = withSeg(x, segOf(pid), s => { ...s, free: s.free.slice(0, s.free.length() - 1) })
  pure def pushFree(x: Pool, pid: int): Pool = withSeg(withPage(x, pid, FREE), segOf(pid), s => { ...s, free: s.free.append(pid) })
  pure def allocatable(x: Pool): int = x.segs.foldl(0, (n, s) => if (s.retiring) n else n + s.free.length())
  // A cold page leaves: TransitionColdToFree (PP:1312-1325), or a spill (SG:290-303).
  pure def dropCold(x: Pool, pid: int, spill: bool): Pool = {
    val y = withSeg(clearAge(x, pid), segOf(pid), s => { ...s, cold: s.cold - 1 })
    if (spill) withPage(y, pid, { ...FREE, state: "spilling" }) else pushFree(y, pid)
  }
  pure def order(x: Pool): List[int] = range(0, x.segs.length() * PAGES)

  // ColdPageScan (SG:19-43): the pages that the scan gives, in order. `left` comes from the counts of the segment.
  pure def scan(x: Pool, withExpired: bool): List[int] =
    range(0, x.segs.length()).foldl(List(), (found, i) => {
      val seg = x.segs[i]
      val left = seg.cold - (if (withExpired) 0 else seg.expired)
      val part = range(i * PAGES, (i + 1) * PAGES).foldl({ left: left, out: List() }, (a, pid) => {
        val p = x.pages.get(pid)
        if (a.left > 0 and p.state == "cold" and (withExpired or not(p.expired))) { left: a.left - 1, out: a.out.append(pid) } else a
      })
      found.concat(part.out)
    })
  // A scan of all pages, as before the counts.
  pure def fullScan(x: Pool, withExpired: bool): Set[int] =
    asSet(order(x)).filter(pid => x.pages.get(pid).state == "cold" and (withExpired or not(x.pages.get(pid).expired)))
  pure def expire(x: Pool, pid: int): Pool =
    withSeg({ ...withPage(x, pid, { ...x.pages.get(pid), expired: true }), expired: x.expired + 1 }, segOf(pid),
            s => { ...s, expired: s.expired + 1 })

  def pageOf(k: int, state: str): Set[int] = PIDS.filter(p => pool.pages.get(p).key == k and pool.pages.get(p).state == state)

  // A reload puts a full page in the cache: AllocateUrgentPages with a free page, then ReleaseActivePage (PP:781-827).
  action load(k: int): bool = {
    val pid = lowestFree(pool)
    all {
      PIDS.forall(p => pool.pages.get(p).key != k), pid != -1,
      pool' = withSeg(withPage(popFree(pool, pid), pid, { state: "cold", key: k, age: -1, expired: false }), segOf(pid),
                      s => { ...s, cold: s.cold + 1 }),
      keepScans,
    }
  }
  // PinTreeNodeActive (PP:1158-1173).
  action open(k: int): bool = all {
    pageOf(k, "cold") != Set(),
    nondet pid = pageOf(k, "cold").oneOf()
    val y = clearAge(pool, pid)
    pool' = withSeg(withPage(y, pid, { ...y.pages.get(pid), state: "active" }), segOf(pid), s => { ...s, cold: s.cold - 1 }),
    keepScans,
  }
  // ReleaseActivePage (PP:1340-1378).
  action release(k: int): bool = all {
    pageOf(k, "active") != Set(),
    nondet pid = pageOf(k, "active").oneOf()
    pool' = withSeg(withPage(pool, pid, { ...pool.pages.get(pid), state: "cold" }), segOf(pid), s => { ...s, cold: s.cold + 1 }),
    keepScans,
  }
  // EvictColdLeafOfSegment (SG:277-310).
  action evict(k: int, spill: bool): bool = all {
    pageOf(k, "cold") != Set(), not(spill) or PIDS.filter(p => pool.pages.get(p).state == "spilling").size() < MAX_SPILLING,
    nondet pid = pageOf(k, "cold").oneOf()
    pool' = dropCold(pool, pid, spill),
    keepScans,
  }
  // CompleteSpill (PP:971-992).
  action spillEnds(pid: int): bool = all { pool.pages.get(pid).state == "spilling", pool' = pushFree(pool, pid), keepScans }

  // ExpireColdPages (SG:96-108).
  action ageScan = {
    val given = scan(pool, false)
    all {
      now > lastAge, lastAge' = now, now' = now, lastReach' = lastReach,
      skipped' = (skipped or asSet(given) != fullScan(pool, false)),
      pool' = given.foldl(pool, (x, pid) => {
        val p = x.pages.get(pid)
        val since = if (p.age < 0) now else p.age
        val y = withPage(x, pid, { ...p, age: since })
        if (now - since < IDLE_TICKS) y else expire(y, pid)
      }),
    }
  }
  // ExpireStrandedPages (SG:51-91). kept: the conversations with a stored checkpoint.
  action reachScan(kept: Set[int]): bool = {
    val given = scan(pool, true)
    all {
      now > lastReach, lastReach' = now, now' = now, lastAge' = lastAge,
      skipped' = (skipped or asSet(given) != fullScan(pool, true)),
      pool' = given.foldl(pool, (x, pid) => {
        val p = x.pages.get(pid)
        if (kept.contains(p.key) or p.expired) x
        else expire(withPage(x, pid, { ...p, age: if (p.age < 0) now else p.age }), pid)
      }),
    }
  }
  action tick = all { now < LAST_TICK, now' = now + 1, pool' = pool, lastAge' = lastAge, lastReach' = lastReach, skipped' = skipped }

  val retires = pool.segs.length() > 0 and pool.segs[pool.segs.length() - 1].retiring
  // ExpandSegment (PP:99-103).
  action expand = {
    val id = pool.segs.length()
    all {
      not(retires), id < MAX_SEGS,
      pool' = { ...pool, segs: pool.segs.append(freshSeg(id)), pages: PIDS.mapBy(p => if (segOf(p) == id) FREE else pool.pages.get(p)) },
      keepScans,
    }
  }
  // RelocateActivePage and RelocateColdPage (SG:336-382). The page keeps its age and its mark.
  pure def move(x: Pool, src: int): Pool = {
    val dst = lowestFree(x)
    val p = x.pages.get(src)
    val y = pushFree(withPage(popFree(x, dst), dst, p), src)
    if (p.state != "cold") y
    else {
      val from = withSeg(y, segOf(src), s => { ...s, cold: s.cold - 1, expired: if (p.expired) s.expired - 1 else s.expired })
      withSeg(from, segOf(dst), s => { ...s, cold: s.cold + 1, expired: if (p.expired) s.expired + 1 else s.expired })
    }
  }
  // BeginShrinkTailSegment (SG:125-192): expired pages of the tail leave, expired pages of other segments make room, and the rest
  // of the tail moves. Bound: this action needs that much room. The hy41-paged-kv suite has the eviction of usable pages.
  action shrink = {
    val last = pool.segs.length() - 1
    val frozen = withSeg(pool, last, s => { ...s, retiring: true })
    val inTail = range(last * PAGES, (last + 1) * PAGES)
    val swept = inTail.foldl(frozen, (x, pid) => if (x.pages.get(pid).expired) dropCold(x, pid, false) else x)
    val stay = inTail.select(pid => Set("active", "cold").contains(swept.pages.get(pid).state))
    val roomy = range(0, last * PAGES).foldl(swept, (x, pid) =>
      if (allocatable(x) < stay.length() and x.pages.get(pid).expired) dropCold(x, pid, false) else x)
    all {
      not(retires), last >= 1, allocatable(roomy) >= stay.length(),
      pool' = stay.select(p => roomy.pages.get(p).state == "active").concat(stay.select(p => roomy.pages.get(p).state == "cold"))
                .foldl(roomy, (x, pid) => move(x, pid)),
      keepScans,
    }
  }
  // FinalizeShrinkTailSegment (SG:195-210).
  action finalize = {
    val last = pool.segs.length() - 1
    all {
      retires, pool.segs[last].free.length() == PAGES,
      pool' = { ...pool, segs: pool.segs.slice(0, last), pages: PIDS.mapBy(p => if (segOf(p) == last) NONE else pool.pages.get(p)) },
      keepScans,
    }
  }
  // An any with one action gives the traces the name of that action.
  action pageStep = {
    nondet k = KEYS.oneOf()
    any { load(k), open(k), release(k) }
  }
  action evictStep = {
    nondet k = KEYS.oneOf()
    nondet spill = Set(true, false).oneOf()
    any { evict(k, spill) }
  }
  action spillStep = {
    nondet pid = PIDS.oneOf()
    any { spillEnds(pid) }
  }
  action reachStep = {
    nondet kept = Set(Set(), Set(1), Set(2)).oneOf()
    any { reachScan(kept) }
  }
  action step = any { pageStep, evictStep, spillStep, ageScan, reachStep, tick, expand, shrink, finalize }

  pure def countIn(x: Pool, i: int, f: Page => bool): int = range(i * PAGES, (i + 1) * PAGES).select(p => f(x.pages.get(p))).length()
  // The counts of a segment are the pages in it.
  val segmentCountsAreExact = asSet(range(0, pool.segs.length())).forall(i => and {
    pool.segs[i].cold == countIn(pool, i, p => p.state == "cold"),
    pool.segs[i].expired == countIn(pool, i, p => p.expired),
  })
  val totalIsExact = pool.expired == PIDS.filter(p => pool.pages.get(p).expired).size()
  val onlyColdExpires = PIDS.forall(p => pool.pages.get(p).expired implies pool.pages.get(p).state == "cold" and pool.pages.get(p).age >= 0)
  // Each scan gives the pages that a read of the whole pool gives.
  val scanGivesEachPage = not(skipped)
  // A page that is not cold has no age, so its next cold period starts at 0.
  val ageStartsAtZero = PIDS.forall(p => pool.pages.get(p).state != "cold" implies pool.pages.get(p).age == -1)

  val witnessExpiredMoves = not(retires and pool.expired > 0)
  val witnessMixedSegment = pool.segs.foldl(true, (ok, s) => ok and not(s.expired == 1 and s.cold == 2))
  val witnessLaterSegment = not(pool.segs[0].cold == 0 and pool.segs[pool.segs.length() - 1].expired == 2)
  val witnessSpillHoldsTail = not(retires and PIDS.exists(p => segOf(p) == pool.segs.length() - 1 and pool.pages.get(p).state == "spilling"))
  val witnessShrunk = pool.segs.length() > 1
  val witnessScanInRetiring = not(retires and pool.expired == 1 and pool.segs[0].cold == 2)
}
