// The choice between a decode round and a prefill chunk (Batch::schedule in batch/dispatch.rs, choose_with in scheduler.rs).
// One prompt waits, two requests decode, and their clients read at any speed. Each step of the model is one engine command.
// The ages stop at a limit, so TLC visits every run of any length.
//
// One unit of time is 1/8 s. Code names are functions in rust/crucible-server/src/sched/.
module schedFairness {
  pure val BOUND = 2       // decode_max: 0.25 s
  pure val LONGEST = 4     // a command takes 1 to LONGEST units
  pure val GRID = 4        // prefill_rows, in units of the smallest chunk
  pure val FLOOR = 1       // the smallest chunk of CRUCIBLE_PREFILL_ADAPT
  pure val PROMPT = 9      // the longest prompt

  // ---- Fix switches. Each value is the code at syncCommit. 0 is the code before the fix. ----
  // A1: 1: the wait of a decoder starts at the end of its round. 0: at the start of the round (before #394).
  pure val FIX_CLOCK = 1
  // A2: 1: after a round with a waiting prompt, the end of that round counts for all decoders.
  pure val FIX_TURNS = 1

  pure val D = Set(2, 3)
  pure val LATEST = BOUND - 1 + LONGEST    // the longest wait that decoderGetsItsTurn allows

  type State = {
    age: int -> int,      // now - LiveRequest::last_step, up to BOUND
    round: int,           // now - Batch::last_step, up to BOUND
    owed: bool,           // Batch::prompt_waited
    left: int,            // prompt rows that the engine did not run yet; 0 is no prompt
    known: int,           // the same number in the server (LiveRequest::prefilled)
    did: str,             // "none" | "step" | "chunk"
    // Ghosts
    rounds: int,          // decode rounds in a row while the prompt waits
    wait: int -> int,     // the time since a decoder has room and got no token
    empty: bool,          // a chunk ran no row
  }
  var s: State

  pure def least(a: int, b: int): int = if (a < b) a else b
  pure def oldest(ages: Set[int]): int = ages.fold(0, (m, a) => if (a > m) a else m)
  pure def grow(m: int -> int, dur: int, top: int): int -> int = m.keys().mapBy(d => least(top, m.get(d) + dur))

  // finish_decode_round: the round ends now. ids is empty when no decoder had a pass.
  pure def finishRound(x: State, ids: Set[int], dur: int): State = {
    val end = if (FIX_CLOCK > 0) 0 else least(BOUND, dur)
    { ...x, age: x.age.keys().mapBy(d => if (ids.contains(d)) end else x.age.get(d)), round: if (ids != Set()) end else x.round }
  }
  pure def pass(x: State, room: int -> int, dur: int): State =
    { ...x, age: x.age.grow(dur, BOUND), round: least(BOUND, x.round + dur),
      // A client without room does not wait for the scheduler.
      wait: D.mapBy(d => if (room.get(d) == 0) 0 else least(LATEST + 1, x.wait.get(d) + dur)) }

  // room: 0 is no output room, 1 is room for one round, 2 is room for all passes of a chunk (interleave_decoders).
  pure def schedule(x: State, room: int -> int, dur: int, cap: int): State = {
    val ready = D.filter(d => room.get(d) > 0)
    // step_clock: the ready decoder that waited longest.
    val waited = if (FIX_TURNS > 0 and x.owed) x.round else oldest(ready.map(d => x.age.get(d)))
    val y = x.pass(room, dur)
    if (ready != Set() and (x.left == 0 or waited >= BOUND))
      { ...y.finishRound(ready, dur), did: "step", owed: x.left > 0, rounds: if (x.left > 0) x.rounds + 1 else 0,
        wait: D.mapBy(d => if (ready.contains(d)) 0 else y.wait.get(d)) }
    else {
      val inside = D.filter(d => room.get(d) == 2)
      // adapted_chunk: only a chunk with decode passes can be smaller than the grid. Batch::prefill sends its rows.
      val sent = if (inside != Set()) least(GRID, cap) else GRID
      val ran = least(sent, x.left)
      val counted = if (inside != Set()) least(least(GRID, x.known), cap) else least(GRID, x.known)
      { ...y.finishRound(inside, 0), did: "chunk", owed: false, rounds: 0, left: x.left - ran, known: x.known - counted,
        empty: x.empty or ran == 0, wait: D.mapBy(d => if (inside.contains(d)) 0 else y.wait.get(d)) }
    }
  }

  action init = s' = { age: D.mapBy(_ => 0), round: 0, owed: false, left: 0, known: 0, did: "none", rounds: 0, wait: D.mapBy(_ => 0), empty: false }
  action newPrompt(rows: int): bool = all { s.left == 0, s' = { ...s, left: rows, known: rows, did: "none", rounds: 0 } }
  action turn(roomA: int, roomB: int, dur: int, cap: int): bool = all {
    s.left > 0 or roomA > 0 or roomB > 0,
    s' = s.schedule(Map(2 -> roomA, 3 -> roomB), dur, cap),
  }
  action step = any {
    nondet rows = 1.to(PROMPT).oneOf()
    newPrompt(rows),
    nondet roomA = 0.to(2).oneOf()
    nondet roomB = 0.to(2).oneOf()
    nondet dur = 1.to(LONGEST).oneOf()
    nondet cap = FLOOR.to(GRID).oneOf()
    turn(roomA, roomB, dur, cap),
  }

  // ---- Properties ----
  // The prompt does not starve: after one decode round it gets a chunk.
  val promptGetsItsTurn = s.rounds <= 1
  // The decoders do not starve: a decoder with output room waits for decode_max and one command at most.
  val decoderGetsItsTurn = D.forall(d => s.wait.get(d) <= LATEST)
  // The server counts the rows that the engine ran, also when the chunk is smaller than the grid.
  val rowsAreExact = s.known == s.left and s.left >= 0
  // Each chunk moves the prompt, so a prompt of n rows ends after n chunks at most.
  val chunkMoves = not(s.empty)

  // ---- Witnesses for the traces ----
  // One decoder was left out of the round and is now older than decode_max, while the prompt has the turn.
  val noOldDecoder = not(s.owed and D.exists(d => s.age.get(d) >= BOUND))
  // A chunk was smaller than the grid.
  val noSmallChunk = not(s.did == "chunk" and s.left > 0 and s.left % GRID == 2)
}
