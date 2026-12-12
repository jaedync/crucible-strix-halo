// Source paths below refer to rust/crucible-server/src/sched/.
module admission {
  pure val LIMIT = 3
  pure val COST = 2
  pure val RETRIES = 2
  pure val EARLY = false
  pure val KEEP_RELEASED = false
  type State = { phase: str, pending: int, peer: int, probe: int,
                 retries: int, free: int, retained: bool }
  var s: State

  // batch_backend.rs:601-609. One client queued. One short slot and one long slot.
  action init = s' = { phase: "queued", pending: COST, peer: 0, probe: 0,
                       retries: 0, free: 2, retained: false }

  // batch.rs:938-1007,1288-1323. The worker picks the smallest fit and sends open.
  action beginOpen = all {
    s.phase == "queued",
    s' = { ...s, phase: "opening", free: s.free - 1, probe: 0,
           pending: if (EARLY) s.pending - COST else s.pending },
  }

  // batch_backend.rs:601-609. One HTTP submission can race each open, until one succeeds.
  action submit(n: int): bool = all {
    s.phase == "opening", s.probe == 0, s.peer == 0,
    val charge = if (n <= LIMIT - s.pending) n else 0
    s' = { ...s, probe: n, peer: charge, pending: s.pending + charge },
  }

  // batch.rs:823-826,1029-1042. The slot goes back. The job retries after the poll interval.
  action retry = all {
    s.phase == "opening", s.retries < RETRIES,
    s' = { ...s, phase: "queued", retries: s.retries + 1, free: s.free + 1,
           pending: if (EARLY) s.pending + COST else s.pending },
  }

  // batch.rs:828-842,895-900. A refusal returns the slot. A successful open keeps it.
  action reply(ok: bool): bool = all {
    s.phase == "opening",
    s' = { ...s, phase: if (ok) "active" else "refused",
           pending: if (EARLY) s.pending else s.pending - COST,
           free: if (ok) s.free else s.free + 1, retained: not(ok) and KEEP_RELEASED },
  }

  // batch.rs:1328-1362. One close, no successor. No later prefill is required for reclamation.
  action cancelActive = all {
    s.phase == "active",
    s' = { ...s, phase: "closed", free: s.free + 1, retained: KEEP_RELEASED },
  }

  action step = any {
    beginOpen,
    nondet cost = Set(1, 2).oneOf()
    submit(cost),
    retry,
    nondet ok = Set(true, false).oneOf()
    reply(ok),
    cancelActive,
    all { Set("closed", "refused").contains(s.phase), s' = s },
  }

  val withinBudget = s.pending <= LIMIT
  val exactCharge = s.pending == s.peer + (if (Set("queued", "opening").contains(s.phase)) COST else 0)
  val allSlots = s.free + (if (Set("opening", "active").contains(s.phase)) 1 else 0) == 2
  val reclaimed = not(s.retained)
  val witnessRetry = not(s.retries == RETRIES and s.probe == 2 and s.phase == "closed")
  val witnessRefusal = not(s.peer == 1 and s.phase == "refused")
}
