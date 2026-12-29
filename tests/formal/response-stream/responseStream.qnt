// At b1abe01. Server paths start at rust/crucible-server/src. Chat paths start at rust/crucible-chat/src.
module responseStream {
  pure val PROFILES = Set("kmp", "tag", "pair", "ignore", "budget", "room", "tight", "cycle", "collision", "full", "narrow", "drift", "dual")
  pure val PAIRS = Set("pair", "ignore", "budget", "dual")
  pure val LOOPS = Set("cycle", "collision", "full", "narrow", "drift", "dual")
  pure val WINDOW = 512
  pure val NARROW = 2048
  pure val SUSTAIN = 512
  pure val CUE = ["newline", "cue"]
  pure val PROMPT = 2
  pure val END = ["pre", "post"] // </th and ink>. A symbol expands to one fixed string in Rust.
  pure val ANSWERS = Set("A", "B", "eos")
  pure val MAX_SHORT = 4
  pure def limit(p: str): int =
    if (p == "cycle") 2 * WINDOW + 4 else if (p == "full") WINDOW
    else if (p == "narrow") NARROW + 2 else if (p == "drift") WINDOW + SUSTAIN + 1
    else if (p == "collision" or p == "dual") WINDOW + 3
    else if (Set("budget", "kmp", "tag").contains(p)) MAX_SHORT else 3
  pure def armed(p: str): bool = LOOPS.contains(p) or Set("budget", "tight", "room").contains(p)
  // service.rs:666-676,753-764; chat/thinking.rs:149-178. Room is auto for room and budget, zero otherwise.
  pure def cap(p: str): int = if (p == "room") limit(p) - 2
    else if (p == "collision") WINDOW else if (p == "dual") WINDOW + 1
    else if (p == "budget" or p == "tight") 2 else 0
  // thinking_loop.rs:30-49,163-190. Rule B has 512 qualifying windows beginning at token 512.
  pure def threshold(p: str): int = if (p == "narrow") NARROW else if (p == "drift") WINDOW + SUSTAIN - 1 else WINDOW
  pure def prefix(p: str): str = if (p == "narrow") "zeros" else if (p == "drift") "copies" else "warm"
  pure def weight(k: str): int = if (k == "warm") WINDOW - 1 else if (k == "zeros") NARROW - 1
    else if (k == "copies") WINDOW + SUSTAIN - 2 else if (k == "run") WINDOW else 1
  pure def chars(k: str): List[str] =
    if (k == "eos") [] else if (k == "AA") ["A", "A"] else if (k == "all") ["A", "B", "C", "water"]
    else if (k == "AB") ["A", "B"] else if (k == "BC") ["B", "C"] else if (k == "AAB") ["A", "A", "B"]
    else if (k == "tail") ["water", "A"] else if (k == "end") END else if (k == "right") ["post", "A"]
    else if (k == "inline") ["A", "B", "pre", "post", "A"] else [k]

  type Filter = { ab: int, aab: int, bc: int, held: List[str], shown: List[str], matched: str }
  type Split = { inside: bool, pending: List[str], reasoning: List[str], answer: List[str] }
  type Row = {
    split: Split, stop: Filter, tokens: int, reasoningTokens: int, by: str, at: int,
    observed: int, fires: int, guard: bool, cause: str, reason: str, index: int,
    // Ghost input journal, independent of either streaming buffer.
    input: List[str],
  }
  type Usage = { billed: int, total: int, reasoning: int, by: str, at: int }
  type State = { pc: str, profile: str, rows: List[Row], usage: Usage, ends: int,
    // Ghost transition checks include the old contents of every untouched choice.
    stable: bool, isolated: bool, silent: bool, stagger: bool }
  var s: State
  pure val empty = { ab: 0, aab: 0, bc: 0, held: [], shown: [], matched: "" }
  pure def fresh(p: str, i: int): Row = {
    split: { inside: armed(p) or p == "tag", pending: [], reasoning: [], answer: [] },
    stop: empty, tokens: 0, reasoningTokens: 0, by: "", at: 0, observed: 0, fires: 0,
    guard: armed(p), cause: "", reason: "", index: i, input: [],
  }
  // handler.rs:946-960. Input before prompt planning.
  action init = s' = { pc: "new", profile: "", rows: [], ends: 0,
    usage: { billed: 0, total: 0, reasoning: 0, by: "", at: 0 }, stable: true, isolated: true, silent: true, stagger: false }
  // handler.rs:1000-1028; handler/choices.rs:141-180; response.rs:251-359; response/choices.rs:25-38.
  action open(p: str): bool = all {
    s.pc == "new",
    s' = { ...s, pc: "live", profile: p, rows: if (PAIRS.contains(p)) [fresh(p, 0), fresh(p, 1)] else [fresh(p, 0)] },
  }

  // stop.rs:43-63,97-142. Specialized KMP for AB, ABC, AAB and BC. AB and ABC share a
  // counter: the first complete AB always ends the scan before ABC can reach C.
  // Only AAB has nonzero fallback: after AA + A, table[1] = 1, then advance to 2.
  pure def advance(f: Filter, c: str): Filter = if (f.matched != "") f else {
    val ab = if (c == "A") 1 else if (f.ab == 1 and c == "B") 2 else 0
    val aab = if (c == "A") (if (f.aab == 2) 2 else f.aab + 1)
      else if (f.aab == 2 and c == "B") 3 else 0
    val bc = if (c == "B") 1 else if (f.bc == 1 and c == "C") 2 else 0
    val hit = if (aab == 3) "AAB" else if (ab == 2) "AB" else if (bc == 2) "BC" else ""
    val keep = if (hit == "AAB") 3 else if (hit != "") 2 else if (aab > bc) aab else bc
    val buf = f.held.append(c)
    val cut = buf.length() - keep
    { ab: ab, aab: aab, bc: bc, matched: hit, shown: f.shown.concat(buf.slice(0, cut)),
      held: if (hit == "") buf.slice(cut, buf.length()) else [] }
  }
  // stop.rs:89-100,144-148. A stopped filter ignores even the rest of the matching token.
  pure def feed(f: Filter, text: List[str]): Filter = text.foldl(f, (a, c) => advance(a, c))
  pure def flush(f: Filter): Filter = { ...empty, shown: f.shown.concat(f.held), matched: f.matched }

  // chat/thinking.rs:45-92,116-127. In ID mode only end emits END here; literal is ordinary prose.
  pure def splitChar(t: Split, c: str): Split =
    if (not(t.inside)) { ...t, answer: t.answer.append(c) }
    else if (t.pending == ["pre"] and c == "post") { ...t, inside: false, pending: [] }
    else {
      val keep = c == "pre"
      val r = t.reasoning.concat(t.pending)
      { ...t, pending: if (keep) [c] else [], reasoning: if (keep) r else r.append(c) }
    }
  // response.rs:603-615,640-666. Count the closing token as reasoning. Stop applies only to the answer.
  pure def decode(q: Row, k: str): Row = {
    val t = chars(k).foldl(q.split, (a, c) => splitChar(a, c))
    val delta = t.answer.slice(q.split.answer.length(), t.answer.length())
    val n = q.tokens + weight(k)
    val closed = q.split.inside and not(t.inside)
    { ...q, tokens: n, split: t, stop: feed(q.stop, delta),
      reasoningTokens: q.reasoningTokens + (if (q.split.inside) weight(k) else 0),
      by: if (closed) "natural" else q.by, at: if (closed) n else q.at, guard: q.guard and t.inside }
  }
  // handler.rs:1121-1166,1385-1462; cli/native_tokenizer.rs:1252-1260; chat/thinking.rs:190-206.
  // The two synthetic cue IDs precede the forced end only when the whole close fits in half the room.
  pure def force(q: Row, why: str, max: int): Row = {
    val room = q.tokens < max
    val short = max - q.tokens < 2 * (CUE.length() + 1)
    val held = if (short) q else decode(decode(q, "newline"), "cue")
    val written = if (room) { ...decode(held, "end"), by: why, at: q.tokens } else q
    { ...written, cause: if (written.tokens >= max) "forced" else "" }
  }
  // handler.rs:1102-1166; thinking_loop.rs:96-107,121-190. Compress observations up to
  // one ID below each threshold. The budget wins a tie. guard denotes permission to observe,
  // not the private disabled bit: the handler gates natural and budget closes at the call site.
  pure def guardStep(q: Row, k: str, p: str): Row = {
    val budget = q.split.inside and cap(p) > 0 and q.tokens >= cap(p)
    val watch = q.guard and q.split.inside
    val count = q.observed + (if (watch and not(budget)) weight(k) else 0)
    // The ordinary ID x breaks the cycle in dual. No answer except run repeats at this scale.
    val periodic = k != "x" and (q.split.inside or k == "run")
    val fire = periodic and watch and count >= threshold(p)
    val r = { ...q, observed: count, fires: q.fires + (if (fire) 1 else 0), guard: q.guard and not(fire) }
    if (q.split.inside and budget) force(r, if (p == "room") "answer_room" else "max_thinking_tokens", limit(p))
    else if (fire) force(r, "loop_guard", limit(p)) else r
  }
  // response.rs:784-787,877-908,933-950,1055-1082,1112-1135; chat/tools/output.rs:812-868; chat/tools/lenient.rs:854-869.
  // A valid call has no visible prose. Its marker in the pre-parser text has no stop prefix.
  pure def finish(q: Row): Row = {
    val t = q.split
    val finalSplit = { ...t, reasoning: t.reasoning.concat(t.pending), pending: [] }
    val why = if (t.answer == ["call"]) "tool_calls"
      else if (q.stop.matched != "" or q.cause == "eos") "stop" else "length"
    { ...q, split: finalSplit, stop: flush(q.stop), reason: why }
  }
  // sched/backend/submit.rs:663-669; sched/job.rs:427-433; sched/batch/events.rs:149-175;
  // handler.rs:1062-1077,1118-1135,1228-1234. A text stop returns without another engine read.
  pure def consume(old: Row, k: str, p: str): Row = {
    val q = decode({ ...old, input: old.input.append(k) }, k)
    val eos = k == "eos" and p != "ignore"
    val r = if (eos) { ...q, cause: "eos" } else guardStep(q, k, p)
    if (r.stop.matched != "") finish({ ...r, cause: "match" })
    else if (r.cause == "forced") finish(r)
    else if (r.cause == "" and r.tokens == limit(p)) { ...r, cause: "limit" } else r
  }
  // handler/choices.rs:141-149,223-244; response/choices.rs:27-38. Each worker owns one index.
  pure def updateRow(x: State, i: int, r: Row): State = {
    val old = x.rows[i]
    val updated = x.rows.replaceAt(i, r)
    val fixed = old.by == "" or (old.by == r.by and old.at == r.at and not(r.split.inside))
    { ...x, rows: updated, stable: x.stable and fixed,
      stagger: x.stagger or (i == 1 and x.rows[0].reason != "" and r.tokens > old.tokens),
      isolated: x.isolated and x.rows.indices().forall(j => j == i or updated[j] == x.rows[j]),
      silent: x.silent and (old.reason == "" or r == old) }
  }
  // handler.rs:1061-1175. The choice can wait for another ID or for a validated done event.
  pure def offers(p: str, q: Row): Set[str] =
    if (p == "kmp") ANSWERS.union(Set("C", "AA", "AB", "BC", "AAB", "all", "tail"))
    else if (p == "tag" and q.split.inside) ANSWERS.union(Set("pre", "right", "inline"))
    else if (LOOPS.contains(p)) (
      if (q.tokens == 0) Set(prefix(p))
      else if (p == "dual" and q.split.inside) (if (q.tokens == WINDOW) Set("x") else Set("x", "fire", "end"))
      else if (q.split.inside) Set("fire", "end", "eos")
      else if (p == "cycle" and q.split.answer == []) Set("call", "run", "eos")
      else if (p == "collision" and q.split.answer == []) Set("A", "eos") else Set("eos"))
    else if (p == "tight" and q.split.inside) Set("literal", "end", "eos")
    else if (q.split.inside) Set("x", "end", "eos") else ANSWERS
  // service.rs:265-284; handler.rs:1076-1174. One engine token, or a deterministic run up to a guard boundary.
  action token(i: int, k: str): bool = s' = updateRow(s, i, consume(s.rows[i], k, s.profile))
  // handler.rs:1062-1074,1176-1189; response.rs:877-908,1055-1082. Decode and flush before ChoiceEnd.
  action eof(j: int): bool = s' = updateRow(s, j, finish(s.rows[j]))
  val active = s.rows.indices().filter(i => s.rows[i].reason == "")
  val reading = active.filter(i => s.rows[i].cause == "")
  val ending = active.exclude(reading)
  // response/choices.rs:53-116; response.rs:963-974,1136-1147. The first available close pair stays.
  pure def merge(u: Usage, r: Row): Usage = {
    val take = u.by == "" and Set("answer_room", "max_thinking_tokens", "loop_guard").contains(r.by)
    { billed: u.billed + r.tokens, total: u.total + r.tokens, reasoning: u.reasoning + r.reasoningTokens,
      by: if (take) r.by else u.by, at: if (take) r.at else u.at }
  }
  // handler/choices.rs:223-244. Abstract from frame latency, preserving each sender's FIFO order.
  action publish = all {
    s.pc == "live", active == Set(),
    s' = { ...s, pc: "sent", ends: s.ends + 1,
      usage: s.rows.foldl({ ...s.usage, total: PROMPT }, (u, r) => merge(u, r)) },
  }
  // handler/choices.rs:127-135,147-149; stop.rs:89-100,144-148. Queued bytes have no reader
  // after return. Probe the filter separately with another feed and two flushes after a match.
  pure def late(q: Row): Row = {
    val check = if (q.stop.matched == "") q.stop else flush(flush(feed(q.stop, ["water", "B", "C"])))
    { ...q, stop: check }
  }
  action probe = all {
    s.pc == "sent",
    s' = { ...s, pc: "done", silent: s.silent and s.rows.indices().forall(i => late(s.rows[i]) == s.rows[i]) },
  }
  // handler.rs:1005-1028,1061-1189; handler/choices.rs:199-244. All enabled interleavings.
  action work = any {
    all { s.pc == "new", nondet profile = PROFILES.oneOf() open(profile) },
    all { s.pc == "live", reading != Set(), nondet row = reading.oneOf() {
      nondet piece = offers(s.profile, s.rows[row]).oneOf()
      token(row, piece)
    } },
    all { s.pc == "live", ending != Set(), nondet last = ending.oneOf() eof(last) },
    publish, probe,
  }
  // handler.rs:845-853. A completed reply stays complete.
  action idle = all { s.pc == "done", s' = s }
  action step = any { work, idle }
  temporal returns = weakFair(work, s) implies eventually(s.pc == "done")
  // Whole-input oracles do not use the streaming transition functions or the KMP counts.
  pure def suffix(xs: List[str], end: int, pat: List[str]): bool =
    end >= pat.length() and xs.slice(end - pat.length(), end) == pat
  pure def firstPair(xs: List[str], tag: bool): int = xs.indices().fold(xs.length() + 1, (best, i) => {
    val hit = if (tag) suffix(xs, i+1, END) else suffix(xs, i+1, ["A", "B"]) or suffix(xs, i+1, ["B", "C"])
    if (hit and i+1 < best) i+1 else best
  })
  pure def exact(q: Row): bool = {
    val a = q.split.answer
    val end = firstPair(a, false)
    if (end > a.length()) {
      val n = a.length()
      val keep = if (q.reason != "") 0 else if (suffix(a, n, ["A", "A"])) 2
        else if (suffix(a, n, ["A"]) or suffix(a, n, ["B"])) 1 else 0
      q.stop.matched == "" and q.stop.held == a.slice(n - keep, n)
    } else {
      val long = suffix(a, end, ["A", "A", "B"])
      val matchText = if (long) "AAB" else if (a[end-1] == "C") "BC" else "AB"
      q.stop.matched == matchText and q.stop.held == [] and q.stop.shown == a.slice(0, end - (if (long) 3 else 2))
    }
  }
  pure def forced(q: Row): bool = q.by != "" and q.by != "natural"
  pure def splitExact(q: Row, p: str): bool = {
    val raw = q.input.foldl([], (xs, k) => xs.concat(chars(k)))
    val t = q.split
    val end = firstPair(raw, true)
    val n = raw.length()
    if (not(armed(p)) and p != "tag") t.answer == raw and t.reasoning == [] and t.pending == []
    else if (forced(q)) {
      val cut = if (p == "dual" and q.by == "max_thinking_tokens") 3 else if (LOOPS.contains(p)) 2 else q.at
      val cue = if (p == "cycle") CUE else []
      t.pending == [] and t.reasoning == raw.slice(0, cut).concat(cue) and t.answer == raw.slice(cut, n)
    }
    else if (end <= n) t.pending == [] and t.reasoning == raw.slice(0, end-2) and t.answer == raw.slice(end, n)
    else t.reasoning.concat(t.pending) == raw and t.answer == [] and
      t.pending == (if (q.reason == "" and suffix(raw, n, ["pre"])) ["pre"] else [])
  }
  pure def lastIs(q: Row, k: str): bool = suffix(q.input, q.input.length(), [k])
  // Of the six cycle profiles, only cycle has space for the full cue and the end ID.
  pure def extra(q: Row, p: str): int = if (not(forced(q))) 0 else if (p == "cycle") 3 else 1
  pure def bill(q: Row, p: str): int = q.input.foldl(0, (n, k) => n + weight(k)) + extra(q, p)
  pure def closedCorrectly(q: Row, p: str): bool = and {
    q.split.inside == ((armed(p) or p == "tag") and q.by == ""),
    (q.by == "") == (q.at == 0), q.at <= q.tokens,
    q.by == "natural" implies q.reasoningTokens == q.at,
    forced(q) implies q.reasoningTokens == q.at + extra(q, p),
    q.by == "loop_guard" implies (Set("cycle", "drift", "narrow", "dual").contains(p) and q.at == threshold(p)),
    q.by == "answer_room" implies (p == "room" and q.at == 1),
    q.by == "max_thinking_tokens" implies (q.at == (if (p == "collision") WINDOW else if (p == "dual") WINDOW + 1 else 2) and p != "room"),
    (q.split.inside and cap(p) > 0 and not(lastIs(q, "eos"))) implies q.tokens < cap(p),
    (p == "collision" and q.input == ["warm", "fire"]) implies q.by == "max_thinking_tokens",
  }
  pure def guarded(q: Row, p: str): bool = {
    val expected = if (not(armed(p))) 0 else if (q.by == "loop_guard") threshold(p)
      else if (q.by != "") q.at - 1 else q.tokens - (if (lastIs(q, "eos")) 1 else 0)
    val looped = LOOPS.contains(p) and p != "collision" and q.input.length() >= 2 and q.input[1] == "fire"
    q.observed == expected and q.fires == (if (looped) 1 else 0) and
      q.guard == (armed(p) and q.split.inside and not(looped))
  }
  val ids = s.rows.indices()
  val sent = s.pc == "sent" or s.pc == "done"
  val noStopSequenceLeak = ids.forall(i => firstPair(s.rows[i].stop.shown, false) > s.rows[i].stop.shown.length())
  val stopBufferLosslessOnEof = ids.forall(i => {
    val q = s.rows[i]
    q.stop.matched != "" or (q.stop.shown.concat(q.stop.held) == q.split.answer and (q.reason == "" or q.stop.held == []))
  })
  val stopMatchExact = ids.forall(i => exact(s.rows[i]))
  val stoppedChoiceSilent = s.silent and ids.forall(i => s.rows[i].stop.matched == "" or s.rows[i].reason == "stop")
  val splitterLossless = ids.forall(i => splitExact(s.rows[i], s.profile))
  val thinkingClosesAtMostOnce = s.stable and ids.forall(i => closedCorrectly(s.rows[i], s.profile))
  val loopGuardThinkingOnly = ids.forall(i => guarded(s.rows[i], s.profile))
  val maxTokensExactBound = ids.forall(i => {
    val q = s.rows[i]
    q.tokens <= limit(s.profile) and (q.reason == "length" implies q.tokens == limit(s.profile)) and
      (q.tokens == limit(s.profile) implies q.cause != "")
  })
  val ignoreEosRespected = s.profile != "ignore" or ids.forall(i => {
    val q = s.rows[i]
    q.cause != "eos" and ((lastIs(q, "eos") and q.tokens < limit(s.profile)) implies q.reason == "" and q.cause == "")
  })
  val multiChoiceIsolated = s.isolated and ids.forall(i => s.rows[i].index == i)
  val finishReasonConsistent = ids.forall(i => {
    val q = s.rows[i]
    val stop = q.stop.matched != "" or (lastIs(q, "eos") and s.profile != "ignore")
    val reason = if (q.input.indices().exists(j => q.input[j] == "call")) "tool_calls" else if (stop) "stop" else "length"
    q.reason == "" or (q.reason == reason and (stop or q.tokens == limit(s.profile)))
  })
  val allChoicesBeforeDone = and {
    s.ends == (if (sent) 1 else 0),
    sent implies (active == Set() and ids.size() == (if (PAIRS.contains(s.profile)) 2 else 1)),
  }
  val tokenAccounting = ids.forall(i => {
    val q = s.rows[i]
    val reasoning = if (q.split.inside) bill(q, s.profile) else q.at + extra(q, s.profile)
    q.tokens == bill(q, s.profile) and q.reasoningTokens == reasoning
  }) and (sent implies and {
    s.usage.billed == s.rows.foldl(0, (n, r) => n + bill(r, s.profile)), s.usage.total == PROMPT + s.usage.billed,
    s.usage.reasoning == s.rows.foldl(0, (n, r) => n + r.reasoningTokens),
  })
  val closeDetailsExact = not(sent) or {
    val q = if (forced(s.rows[0]) or ids.size() == 1) s.rows[0] else s.rows[1]
    s.usage.by == (if (forced(q)) q.by else "") and s.usage.at == (if (forced(q)) q.at else 0)
  }
  // Each witness goes through publication so the replay can join all choice threads.
  val wp = s.profile
  val wa = if (s.rows.length() > 0) s.rows[0] else fresh("", 0)
  val wb = if (s.rows.length() > 1) s.rows[1] else fresh("", 1)
  val witnessSplitStop = not(s.pc == "done" and wp == "kmp" and wa.input == ["A", "B"])
  val witnessThreeTokens = not(s.pc == "done" and wp == "kmp" and wa.input == ["A", "A", "B"])
  val witnessJoint = not(s.pc == "done" and wa.input == ["A", "AB"])
  val witnessLongest = not(s.pc == "done" and wa.input == ["AAB"])
  val witnessFallback = not(s.pc == "done" and wa.input == ["AA", "A", "B"])
  val witnessOverlap = not(s.pc == "done" and wa.input == ["all"])
  val witnessSecondPattern = not(s.pc == "done" and wa.stop.matched == "BC")
  val witnessNonmatch = not(s.pc == "done" and wp == "kmp" and wa.input == ["tail", "C", "eos"])
  val witnessStopTail = not(s.pc == "done" and wa.input == ["AA", "eos"])
  val witnessTagSplit = not(s.pc == "done" and wa.input == ["pre", "right", "B"])
  val witnessTagMismatch = not(s.pc == "done" and wp == "tag" and wa.input == ["pre", "A", "eos"])
  val witnessTagTail = not(s.pc == "done" and wp == "tag" and wa.input == ["pre", "eos"])
  val witnessBoundary = not(s.pc == "done" and wa.input == ["inline", "B"])
  val witnessBudget = not(s.pc == "done" and wp == "budget" and wa.by == "max_thinking_tokens")
  val witnessSiblingBudget = not(s.pc == "done" and wp == "budget" and wa.by == "natural" and wb.by == "max_thinking_tokens")
  val witnessAutoRoom = not(s.pc == "done" and wa.by == "answer_room")
  val witnessLastClose = not(s.pc == "done" and wp == "tight" and wa.by == "max_thinking_tokens")
  val witnessLoopClose = not(s.pc == "done" and wa.by == "loop_guard" and wa.split.answer == ["run"])
  val witnessMixed = not(s.pc == "done" and wp == "dual" and wa.by == "loop_guard" and wb.by == "max_thinking_tokens")
  val witnessMixedReverse = not(s.pc == "done" and wp == "dual" and wa.by == "max_thinking_tokens" and wb.by == "loop_guard")
  val witnessNarrow = not(s.pc == "done" and wp == "narrow" and wa.by == "loop_guard")
  val witnessDrift = not(s.pc == "done" and wp == "drift" and wa.by == "loop_guard")
  val witnessNoRoom = not(s.pc == "done" and wp == "full" and wa.fires == 1)
  val witnessCapWins = not(s.pc == "done" and wp == "collision" and wa.by == "max_thinking_tokens")
  val witnessNaturalRun = not(s.pc == "done" and wp == "cycle" and wa.by == "natural" and wa.split.answer == ["run"])
  val witnessTool = not(s.pc == "done" and wa.by == "loop_guard" and wa.reason == "tool_calls")
  val witnessIgnored = not(s.pc == "done" and wp == "ignore" and wa.input == ["A", "eos", "A"] and wa.reason == "length")
  val witnessIgnoredStop = not(s.pc == "done" and wp == "ignore" and wa.input == ["A", "eos", "B"])
  val witnessLiteral = not(s.pc == "done" and wa.input == ["literal", "end", "eos"])
  val witnessStagger = not(s.pc == "done" and s.stagger and wp == "pair" and wa.tokens == 1 and wb.reason == "length" and wb.tokens == 3)
  val witnessReverse = not(s.pc == "done" and wp == "pair" and wb.tokens == 1 and wa.stop.matched != "")
}
