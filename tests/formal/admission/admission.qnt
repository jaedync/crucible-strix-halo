// Source paths refer to rust/crucible-server/src/sched/.
module admission {
  pure val LIMIT = 3
  pure val COST = 2
  pure val RETRIES = 2
  pure val EARLY = false
  pure val KEEP_RELEASED = false
  type State = { phase: str, pending: int, peer: int, probe: int, follow: bool,
                 build: str, retries: int, free: int, retained: bool }
  var s: State

  // batch_backend.rs:916-938, backend/shared.rs:575-581. One short slot and one long slot.
  action init = s' = { phase: "queued", pending: COST, peer: 0, probe: 0, follow: false,
                       build: "idle", retries: 0, free: 2, retained: false }

  // admission.rs:39-49. A second handler can still be formatting a one-token prompt at open.
  action reserve = all {
    s.phase == "queued", s.build == "idle", s.peer == 0,
    s' = { ...s, build: "building" },
  }

  // admission.rs:52-73, backend/shared.rs:575-581. Publish or drop the reservation under the lock.
  action finishBuild(publish: bool): bool = all {
    s.build == "building", s.phase != "opening",
    s' = { ...s, build: if (publish) "published" else "dropped",
           pending: if (publish) s.pending + 1 else s.pending },
  }

  // batch/admit.rs:38-45,249-267,539-546,613-662; batch/command.rs:531-606; link.rs:60-64.
  action beginOpen = all {
    s.phase == "queued",
    s' = { ...s, phase: "opening", free: s.free - 1, probe: 0,
           pending: if (EARLY) s.pending - COST else s.pending },
  }

  val reserved = if (s.build == "building") 1 else 0
  // batch_backend.rs:924-937, admission.rs:32-49,59-65. A third handler can submit in the gap.
  // No other handler moves between its reservation and publication in this bounded race.
  action submit(n: int, continuation: bool): bool = all {
    s.phase == "opening", s.probe == 0, s.peer == 0,
    val admit = continuation or n <= LIMIT - s.pending - reserved
    val charge = if (admit) n else 0
    s' = { ...s, probe: n, follow: continuation, peer: charge, pending: s.pending + charge },
  }

  // batch/command.rs:409-418, batch/admit.rs:485-518,539-546; fork.rs:135-139. Keep the charge.
  action retry = all {
    s.phase == "opening", s.retries < RETRIES,
    s' = { ...s, phase: "queued", retries: s.retries + 1, free: s.free + 1,
           pending: if (EARLY) s.pending + COST else s.pending },
  }

  // batch/command.rs:435-445,524; batch/admit.rs:539-546; batch/events.rs:448-487,683-698.
  action reply(ok: bool): bool = all {
    s.phase == "opening",
    s' = { ...s, phase: if (ok) "active" else "refused",
           pending: if (EARLY) s.pending else s.pending - COST,
           free: if (ok) s.free else s.free + 1, retained: not(ok) and KEEP_RELEASED },
  }

  // batch/admit.rs:680-723,522-535; batch/events.rs:683-698; backend/shared.rs:402-413. No successor.
  action cancelActive = all {
    s.phase == "active",
    s' = { ...s, phase: "closed", free: s.free + 1, retained: KEEP_RELEASED },
  }

  // batch.rs:893-929; batch_backend.rs:982-1003. Stop at the first client's end after the build settles.
  action step = any {
    reserve,
    nondet publish = Set(true, false).oneOf()
    finishBuild(publish),
    beginOpen,
    nondet cost = Set(1, 2).oneOf()
    nondet after = Set(true, false).oneOf()
    submit(cost, after),
    retry,
    nondet ok = Set(true, false).oneOf()
    reply(ok),
    cancelActive,
    all { Set("closed", "refused").contains(s.phase), s.build != "building", s' = s },
  }

  val published = if (s.build == "published") 1 else 0
  // Only a continuation may exceed the limit. It still counts in pending.
  val withinBudget = s.pending + reserved <= LIMIT + (if (s.follow) s.peer else 0)
  val exactCharge = s.pending == s.peer + published + (if (Set("queued", "opening").contains(s.phase)) COST else 0)
  val continuationFits = not(s.follow) or s.peer > 0
  val allSlots = s.free + (if (Set("opening", "active").contains(s.phase)) 1 else 0) == 2
  val reclaimed = not(s.retained)
  val witnessRetry = not(s.retries == RETRIES and s.probe == 2 and s.phase == "closed" and s.peer == 0)
  val witnessRefusal = not(s.peer == 1 and s.phase == "refused")
  val witnessBuild = not(s.phase == "active" and s.build == "building" and s.probe == 1 and s.peer == 0)
  val witnessFollow = not(s.phase == "queued" and s.follow and s.pending > LIMIT and s.build == "published")
}
