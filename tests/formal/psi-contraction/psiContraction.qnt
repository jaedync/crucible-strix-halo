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
  pure val RESERVE = 4 // KiB. One segment holds 1 KiB.
  pure val SIGNALS = Set("quiet", "low", "edge", "near", "full", "gpu", "stale", "missing",
                         "noHost", "atReserve", "deficit", "recover")
  pure val DELTAS = Set(1, 3, 9, 10)
  pure val TARGETS = Set(0, 2, 3)

  // The age counters saturate at their last comparison. -1 means no first cold scan.
  // pending records the cause even if a mutant loses the controller's arm bit.
  type Pool = { pages: List[int], pending: str, arm: bool, psiAge: int, idleAge: int,
                scanned: bool, coldAge: int }
  type Signal = { valid: bool, avail: int, cma: int, gpuFree: int, stale: bool, some: int, full: int }
  // Ghost postconditions keep the graph small. No transition reads these results.
  type Audit = { signal: bool, psi: bool, deficit: bool, idle: bool, manual: bool,
                 owners: bool, pins: bool, clock: bool, scan: bool }
  pure val OK = { signal: true, psi: true, deficit: true, idle: true, manual: true,
                  owners: true, pins: true, clock: true, scan: true }
  var st: Pool
  var audit: Audit
  var since: int // Ghost age of the last actual pressure free, independent of arm.
  var event: str // Ghost for reachability.

  pure def smaller(a: int, b: int): int = if (a < b) a else b
  pure def larger(a: int, b: int): int = if (a > b) a else b
  pure def n(p: Pool): int = p.pages.length()
  pure def lastPage(p: Pool): int = p.pages.nth(n(p) - 1)
  pure def at(p: Pool, kind: int): Set[int] = p.pages.indices().filter(i => p.pages.nth(i) == kind)
  pure def live(p: Pool): Set[int] = p.pages.indices().filter(i => p.pages.nth(i) > 0)
  pure def owners(p: Pool): Set[int] = live(p).map(i => p.pages.nth(i))
  pure def cold(p: Pool): Set[int] = at(p, COLD).union(at(p, EXPIRED))
  pure def first(ids: Set[int]): int = ids.fold(MAX_SEGMENTS, (a, b) => smaller(a, b))
  pure def update(p: Pool, i: int, v: int): Pool = { ...p, pages: p.pages.replaceAt(i, v) }

  // kv_spill_io.h:46-99,233-281; kv_page_pool_types.h:105-125. -1 is an absent reading.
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
  // batch_admission.h:32-45, meminfo.h:41-56. Run time gives no GPUReclaim credit.
  pure def available(r: Signal): int = larger(0, r.avail - r.cma)
  pure def below(r: Signal): bool = r.valid and available(r) < RESERVE
  pure def eligible(r: Signal): bool = {
    val room = if (r.gpuFree < 0) available(r) else smaller(available(r), r.gpuFree)
    r.full >= 10 or (r.some >= 10 and
      (not(r.valid) or r.stale or room < RESERVE + 4))
  }

  // kv_page_pool.h:108-116, kv_page_pool_segments.h:8-42. Spills outside the tail need space too.
  pure def within(p: Pool): bool = n(p) > MIN_SEGMENTS and
    2 * (live(p).size() + at(p, COLD).size()) <= n(p) - 1
  pure def canShrink(p: Pool): bool = {
    val outside = at(p, SPILL).exclude(Set(n(p) - 1)).size()
    p.pending == "none" and n(p) > MIN_SEGMENTS and live(p).size() + outside <= n(p) - 1
  }
  pure def idleRoom(p: Pool): bool = within(p) and lastPage(p) != COLD and
    (lastPage(p) <= 0 or at(p, FREE).size() > 0)

  // kv_page_pool_segments.h:19-32; kv_segment_controller.h:312-314; qwen4_kv_pool.h:1313-1315.
  pure def inspect(p: Pool): Pool = {
    val scan = COLD_LIMIT > 0 and not(p.scanned)
    val fresh = at(p, COLD)
    val q = if (not(scan)) p else if (fresh.size() == 0) { ...p, scanned: true }
            else if (p.coldAge >= COLD_LIMIT)
              { ...update(p, first(fresh), EXPIRED), scanned: true }
            else { ...p, scanned: true, coldAge: larger(p.coldAge, 0) }
    if (within(q)) q else { ...q, idleAge: 0 }
  }

  // kv_page_pool.h:70-75; kv_page_pool_segments.h:95-110. The device synchronizes and frees first.
  // kv_segment_controller.h:254-267,540-546; qwen4_kv_pool.h:1202-1221.
  pure def finalize(p: Pool): Pool =
    if (p.pending == "none" or lastPage(p) != FREE) p
    else { ...p, pages: p.pages.slice(0, n(p) - 1), pending: "none", arm: false, idleAge: 0,
           psiAge: if (p.arm) 0 else p.psiAge }

  // kv_page_pool_segments.h:48-91,207-258. Evict the sole lower cold leaf only without a free destination.
  pure def relocate(p: Pool): Pool = {
    val src = n(p) - 1
    val dst = if (at(p, FREE).size() > 0) first(at(p, FREE)) else first(cold(p))
    if (lastPage(p) <= 0 or dst >= src) p
    else update(update(p, dst, lastPage(p)), src, FREE)
  }
  // kv_segment_controller.h:270-295; qwen4_kv_pool.h:1268-1304. These callers start no new spill.
  pure def retire(p: Pool, reason: str): Pool = {
    val moved = if (cold(p).contains(n(p) - 1)) update(p, n(p) - 1, FREE) else relocate(p)
    val started = { ...moved, pending: reason, arm: reason == "pressure",
                    coldAge: if (cold(moved).size() == 0) -1 else p.coldAge }
    if (lastPage(started) == FREE) finalize(started) else started
  }
  // kv_segment_controller.h:305-333; qwen4_kv_pool.h:1306-1337. At most two frees fit above the floor.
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
  pure def preserved(p: Pool, q: Pool): Audit = {
    ...OK, owners: owners(p) == owners(q) and live(q).size() == owners(p).size(),
    pins: at(p, SPILL) == at(q, SPILL) }
  // docs/UNIFIED_KV_POOL.md:230-248. The oracle uses the sample classes, not the numeric guards.
  pure def checkPolicy(p: Pool, b: Pool, q: Pool, k: str, mode: str, age: int): Audit = {
    val hard = Set("deficit", "recover").contains(k)
    val hot = Set("full", "near", "atReserve", "gpu", "noHost", "stale").contains(k)
    val room = n(p) > MIN_SEGMENTS and (n(p) > limit(p) or lastPage(p) == SPILL)
    val psiDue = room and hot and age == COOLDOWN
    val expired = COLD_LIMIT > 0 and p.coldAge == COLD_LIMIT
    val occupied = live(p).size() + (if (expired) 0 else cold(p).size())
    val idleDue = room and not(hard or psiDue) and IDLE > 0 and p.idleAge == IDLE and
      occupied * 2 < n(p) and (lastPage(p) != COLD or expired) and
      (lastPage(p) <= 0 or at(p, FREE).size() != 0)
    val idleAll = COLD_LIMIT > 0 and occupied == 0
    val once = larger(limit(p), n(p) - 1)
    val r = sample(k)
    { ...preserved(p, q),
      signal: below(r) == hard and eligible(r) == (hot or hard),
      psi: (mode == "psi") == psiDue and (not(psiDue) or n(q) == once),
      deficit: (mode == "deficit") == (hard and room) and
        (not(hard) or n(q) == (if (k == "recover") once else limit(p))),
      idle: (mode == "idle") == idleDue and
        (not(idleDue) or n(q) == (if (idleAll) limit(p) else once)),
      scan: at(b, EXPIRED).size() == (if (expired) cold(p).size() else 0),
      clock: (n(q) == n(p) or q.idleAge == 0) and
        (n(p) > MIN_SEGMENTS and occupied * 2 < n(p) or b.idleAge == 0) }
  }

  // kv_segment_controller.h:124-137,198-227; qwen4_kv_pool.h:161-202,296-403,1224-1266.
  // At time zero both controllers have grown to the ceiling and opened three distinct full pages.
  action init = all {
    st' = { pages: [1, 2, 3], pending: "none", arm: false, psiAge: COOLDOWN,
            idleAge: 0, scanned: false, coldAge: -1 },
    audit' = OK, since' = COOLDOWN, event' = "init"
  }
  // kv_segment_controller.h:524-525; qwen4_kv_pool.h:935-936. Only steady time changes these ages.
  action advance(dt: int): bool = all {
    st' = { ...st, scanned: false, psiAge: smaller(COOLDOWN, st.psiAge + dt),
            idleAge: smaller(IDLE, st.idleAge + dt),
            coldAge: if (st.coldAge < 0) -1 else smaller(COLD_LIMIT, st.coldAge + dt) },
    since' = smaller(COOLDOWN, since + dt), audit' = OK, event' = "time"
  }
  // TickMaintenance drains before the probe (kv_segment_controller.h:420-426, qwen4_kv_pool.h:267-272).
  // A pending spill stays pending until complete. Release also calls MaybeContractSegments.
  action maintenance(p: Pool, k: str): bool = {
    val b = if (p.pending == "none") inspect(p) else finalize(p)
    val mode = policy(b, sample(k))
    val q = contract(b, mode, k == "deficit")
    val pressure = mode == "psi" or mode == "deficit"
    all {
      st' = q,
      since' = if (pressure and n(q) < n(p)) 0 else since,
      audit' = if (p.pending == "none") checkPolicy(p, b, q, k, mode, since) else preserved(p, q),
      event' = if (event == "delayed" and k == "full" and canShrink(p) and mode == "none") "blocked"
               else if (mode == "idle" and since < COOLDOWN) "idleDuringCooldown"
               else if (n(q) + 2 == n(p)) "double" else mode
    }
  }
  // kv_segment_controller.h:305-333; qwen4_kv_pool.h:1306-1337.
  action tick(k: str): bool = maintenance(st, k)
  // kv_page_pool.h:820-831; paged_kv_coordinator.h:282-287; qwen4_kv_pool.h:728-739.
  action closePage(i: int, keep: bool): bool = all {
    live(st).contains(i), not(keep) or cold(st).size() == 0,
    maintenance(update(st, i, if (keep) COLD else FREE), "quiet")
  }
  // kv_page_pool.h:890-955; kv_spill_policy.h:111-124. One outstanding eviction ticket.
  action spill = all {
    cold(st).size() == 1, at(st, SPILL).size() == 0,
    st' = { ...update(st, first(cold(st)), SPILL), coldAge: -1 },
    since' = since, audit' = OK, event' = "spill"
  }
  // kv_page_pool.h:1001-1022; kv_segment_controller.h:339-345; qwen4_kv_pool.h:1358-1364.
  // Success and failure both return the page. The controller then tries to finish the retirement.
  action complete(ok: bool): bool = all {
    at(st, SPILL).size() == 1,
    {
      val q = finalize(update(st, first(at(st, SPILL)), FREE))
      all {
        st' = q, since' = if (st.pending == "pressure") 0 else since,
        audit' = { ...OK, clock: st.pending == "none" or (n(q) == n(st) - 1 and q.idleAge == 0) },
        event' = if (st.pending == "pressure") "delayed" else if (ok) "success" else "failed"
      }
    }
  }
  // kv_pool_release.h:21-36; kv_segment_controller.h:270-302; qwen4_kv_pool.h:779-781,1268-1282.
  action release(target: int): bool = {
    val goal = larger(target, MIN_SEGMENTS)
    val b = if (n(st) > goal and canShrink(st)) retire(st, "manual") else st
    val q = if (n(b) > goal and canShrink(b)) retire(b, "manual") else b
    all {
      st' = q, since' = since,
      audit' = { ...preserved(st, q), manual: n(q) == smaller(n(st), larger(target, limit(st))) },
      event' = if (owners(st).exists(id => at(st, id) != at(q, id))) "moved" else "manual"
    }
  }
  // kv_page_pool.h:94-102; kv_segment_controller.h:198-227; qwen4_kv_pool.h:1224-1266.
  action expand = all {
    st.pending == "none", n(st) < MAX_SEGMENTS,
    st' = { ...st, pages: st.pages.append(FREE), idleAge: 0 },
    since' = since, audit' = OK, event' = "expand"
  }
  // Select one controller call or clock change (kv_segment_controller.h:3, kv_spill_policy.h:1).
  action step = any {
    nondet delta = DELTAS.oneOf()
    advance(delta),
    nondet signal = SIGNALS.oneOf()
    tick(signal),
    nondet pid = st.pages.indices().oneOf()
    nondet cache = Set(true, false).oneOf()
    closePage(pid, cache),
    spill,
    nondet success = Set(true, false).oneOf()
    complete(success),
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

  val witnessPending = st.pending != "pressure"
  val witnessDelayed = event != "delayed"
  val witnessBlocked = event != "blocked"
  val witnessIdle = event != "idleDuringCooldown"
  val witnessMove = event != "moved"
  val witnessTwo = event != "double"
  val witnessExpired = at(st, EXPIRED).size() == 0
}
