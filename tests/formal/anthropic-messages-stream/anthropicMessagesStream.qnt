// Crucible 972c4cf. Paths below start at rust/crucible-server/src unless they name crucible-chat.
module anthropicMessagesStream {
  pure val FIXED = false
  pure val PROMPT = 5
  pure val LIMIT = 10
  pure val SHORT = 2
  pure val PROFILES = Set("visible", "omit")
  pure val INTERRUPTS = Set("drop", "cancel", "error")
  pure val THOUGHTS = Set([], ["think"], ["think", "think"], ["space"], ["space", "think"], ["think", "space"])
  pure val ANSWERS = Set(["eos"], ["text", "eos"], ["text", "text", "eos"], ["text", "stop"], ["stop"],
    ["call", "eos"], ["text", "call", "eos"], ["call", "call2", "eos"], ["call", "text", "call2", "eos"], ["call", "stop"])
  type Plan = { profile: str, inputs: List[str] }
  pure def plan(p: str, xs: List[str]): Plan = { profile: p, inputs: xs }
  // Inputs are token classes, not wire events. A stop ends in the token step, without a second engine read.
  pure val PLANS = PROFILES.map(p => THOUGHTS.map(t => ANSWERS.map(a => plan(p, t.append("end").concat(a)))).flatten()).flatten()
    .union(Set(plan("eager", ["think", "end", "head", "arg", "tail", "eos"]),
      plan("buffer", ["think", "end", "head", "arg", "tail", "eos"]), plan("forced", ["think"]), plan("last", ["think"]), plan("cut", ["end", "call"]),
      plan("cut", ["end", "text"]), plan("cut", ["think", "think"]), plan("cut", ["end", "eos"]),
      plan("cut", ["end", "stop"]), plan("native", ["text", "begin", "think", "close", "text", "eos"]),
      plan("native", ["begin", "think", "close", "text", "begin", "think", "close", "text", "eos"])))
  pure val CALLS = Set("call", "call2")
  pure val THOUGHT = Set("think", "space")
  pure def cached(p: str): int = if (p == "omit") 5 else if (p == "buffer") 0 else 2
  pure def limit(p: str): int = if (Set("last", "cut").contains(p)) SHORT else LIMIT

  type Frame = { event: str, index: int, data: str }
  type Block = { kind: str, pieces: List[str] }
  type Usage = { uncached: int, read: int, output: int }
  type Result = { reason: str, sequence: str, usage: Usage }
  type State = { pc: str, p: Plan, pos: int, tokens: List[str], submitted: bool, headers: bool, faults: bool, started: bool,
    frames: List[Frame], current: str, count: int, startUsage: Usage, sse: Result, json: Result,
    blocks: List[Block], status: int, fault: str, cause: str, beforeFault: int }
  var s: State
  pure val zero = { uncached: 0, read: 0, output: 0 }
  pure val empty = { reason: "", sequence: "", usage: zero }
  pure def frame(event: str, i: int, data: str): Frame = { event: event, index: i, data: data }
  pure def plain(event: str): Frame = frame(event, -1, "")
  pure def sendFrame(q: State, f: Frame): State = { ...q, frames: q.frames.append(f) }
  // messages_api.rs:215-231; handler.rs:813-824. Both projections begin before submission.
  action init = s' = { pc: "new", p: plan("", []), pos: 0, tokens: [], submitted: false, headers: false, faults: false, started: false,
    frames: [], current: "", count: 0, startUsage: zero, sse: empty, json: empty, blocks: [], status: 0, fault: "", cause: "", beforeFault: 0 }
  // messages_api.rs:102-135,453-466; anthropic.rs:433-459,797-810,839-859. The valid request fixes both modes.
  action request(input: Plan, allow: bool): bool = s' = { ...s, p: input, faults: allow, pc: "submit" }
  // handler.rs:1010-1030; response.rs:438-455. Only SSE sends headers before the first engine read.
  action admit = all { s.pc == "submit", s' = { ...s, submitted: true, headers: not(Set("eager", "buffer").contains(s.p.profile)), pc: "live" } }

  // messages_api.rs:152-169,258-274; wire.rs:88-101. Start reads the first job, not the final usage chunk.
  pure def counts(c: int, n: int): Usage = { uncached: PROMPT - c, read: c, output: n }
  pure def start(q: State): State = if (q.started) q else {
    val h = { ...q, started: true, headers: true, startUsage: counts(cached(q.p.profile), 0) }
    sendFrame(sendFrame(h, plain("message_start")), plain("ping"))
  }
  // messages_api.rs:286-303. A signature precedes the stop of each thinking block.
  pure def closeBlock(q: State): State = if (q.current == "") q else {
    val i = q.count - 1
    val signed = if (q.current == "thinking") sendFrame(q, frame("signature_delta", i, "")) else q
    sendFrame({ ...signed, current: "" }, frame("content_block_stop", i, ""))
  }
  // messages_api.rs:276-284,305-310,335-390. Calls always start a block, including consecutive calls.
  pure def emit(q: State, k: str, x: str): State = {
    val fresh = q.current != k or k == "tool_use"
    val before = if (fresh) closeBlock(q) else q
    val opened = if (fresh) sendFrame({ ...before, count: q.count + 1, current: k }, frame("content_block_start", q.count, k)) else q
    val omit = k == "thinking" and q.p.profile == "omit"
    val d = if (k == "thinking") "thinking_delta" else if (k == "text") "text_delta" else "input_json_delta"
    if (omit and not(fresh)) opened else sendFrame(opened, frame(d, opened.count - 1, if (omit) "" else x))
  }
  // response.rs:565-610,628-683; crucible-chat/src/nemochonk/output.rs:294-319.
  // crucible-chat/src/tools/lenient.rs:370-401 and stream.rs:125-141,344-351,446-450,528-535.
  // The strict parser releases either four fragments or one complete input. Ordinary calls arrive whole.
  pure def fragment(q: State, x: str): State = sendFrame(q, frame("input_json_delta", q.count - 1, x))
  pure def publish(q: State, x: str): State = {
    val eager = q.p.profile == "eager"
    if (THOUGHT.contains(x)) emit(q, "thinking", x)
    else if (x == "text" or x == "final") emit(q, "text", "text")
    else if (x == "call2" and q.current == "text") emit(emit(q, "text", "newline"), "tool_use", x)
    else if (CALLS.contains(x)) emit(q, "tool_use", x)
    else if (x == "head" and eager) emit(q, "tool_use", "head")
    else if (x == "arg" and eager) fragment(q, "arg")
    else if (x == "tail" and eager) fragment(fragment(q, "quote"), "brace")
    else if (x == "tail") emit(q, "tool_use", "call")
    else q
  }

  // JSON takes the whole message, not the SSE frames. Group contiguous spans at the original byte sites.
  // response.rs:408-421,743-748,957-965,1112-1118; messages_api.rs:233-256,408-431; wire.rs:141-157.
  // In this alphabet a space can only occur on the outside of Qwen4 reasoning. F1 preserves it in Messages.
  pure def add(bs: List[Block], k: str, x: str): List[Block] = {
    val n = bs.length()
    val same = if (n == 0) false else bs[n-1].kind == k and k != "tool_use"
    if (same) bs.replaceAt(n-1, { kind: k, pieces: bs[n-1].pieces.append(x) })
    else bs.append({ kind: k, pieces: [x] })
  }
  pure def reply(p: str, xs: List[str]): List[Block] = xs.foldl([], (bs, x) => {
    val shown = if (p == "omit") "" else x
    if (x == "space" and not(FIXED)) bs
    else if (THOUGHT.contains(x)) {
      if (p == "omit" and bs.length() > 0) bs else add(bs, "thinking", shown)
    } else if (x == "text" or x == "final") add(bs, "text", "text")
    else if (x == "call" or x == "tail") add(bs, "tool_use", "call")
    else if (x == "call2") {
      val prefix = if (bs[bs.length()-1].kind == "text") add(bs, "text", "newline") else bs
      add(prefix, "tool_use", "call2")
    } else bs
  })
  // response.rs:923-954; crucible-chat/src/tools/lenient.rs:854-869 and output.rs:829-852.
  // messages_api.rs:58-65,171-177. A complete call wins even at the limit or with a client match.
  pure def hasCall(xs: List[str]): bool = xs.indices().exists(i => Set("call", "tail").contains(xs[i]))
  pure def stopFields(reason: str, matched: bool, u: Usage): Result = {
    val seq = matched and reason == "stop"
    val label = if (seq) "stop_sequence" else if (reason == "length") "max_tokens"
      else if (reason == "tool_calls") "tool_use" else "end_turn"
    { reason: label, sequence: if (seq) "STOP" else "", usage: u }
  }
  // response.rs:972-982,1017-1025,1072-1108,1129-1163; messages_api.rs:319-332,392-431.
  // Finish, empty choices with usage and [DONE] execute without an intervening engine read.
  pure def complete(q: State, why: str): State = {
    val chat = if (hasCall(q.tokens)) "tool_calls" else if (why == "limit") "length" else "stop"
    val u = counts(cached(q.p.profile), q.tokens.length())
    val stream = stopFields(chat, why == "match", u)
    val whole = stopFields(chat, why == "match", u)
    val shut = closeBlock(q)
    val last = sendFrame(sendFrame(shut, plain("message_delta")), plain("message_stop"))
    { ...last, pc: "done", status: 200, cause: why, sse: stream, json: whole, blocks: reply(q.p.profile, q.tokens) }
  }
  // handler.rs:1056-1107,1121-1142,1236-1241,1392-1434; response.rs:465-475; stop.rs:89-142.
  // A forced close is synchronous. The long fixture offers one more token after STOP.
  pure def closeIds(p: str): List[str] = if (p == "last") ["final"] else ["end", "text", "stop", "text"]
  pure def stopped(xs: List[str]): bool = xs.indices().exists(i => Set("final", "stop").contains(xs[i]))
  pure def feed(q: State, x: str): State = publish({ ...q, tokens: q.tokens.append(x) }, x)
  action token = all {
    s.pc == "live",
    val x = s.p.inputs[s.pos]
    val first = feed(start({ ...s, pos: s.pos + 1 }), x)
    val forced = Set("last", "forced").contains(s.p.profile)
    val q = if (forced) closeIds(s.p.profile).foldl(first, (r, y) => if (stopped(r.tokens)) r else feed(r, y)) else first
    s' = if (stopped(q.tokens)) complete(q, "match")
      else if (x == "eos" or q.tokens.length() == limit(q.p.profile)) { ...q, pc: "eof" }
      else q,
  }
  // handler.rs:1064-1076,1190-1196; service.rs:265-293; sched/batch/events.rs:149-175.
  action finish = all {
    s.pc == "eof",
    s' = complete(s, if (s.tokens[s.tokens.length()-1] == "eos") "eos" else "limit"),
  }
  // handler.rs:177-221,417-452,622-627,825-849; handler/requests.rs:186-209; active_requests.rs:158-170.
  // messages_api.rs:67-78,137-150. A closed peer gets no frame. An API cancellation instead reports 499.
  action interrupt(how: str): bool = {
    // Ghost: count the writes before the failing read, including a partially open block.
    val before = s.frames.length()
    val code = if (how == "drop") 0 else if (how == "cancel") 499 else 503
    val kind = if (code == 503) "overloaded_error" else if (code == 499) "invalid_request_error" else ""
    val end = if (s.headers and how != "drop") sendFrame(s, frame("error", -1, kind)) else s
    s' = { ...end, pc: "done", cause: how, status: code, fault: kind, beforeFault: before }
  }
  // handler.rs:342-353,813-855. After dispatch, the caller can observe only the same bytes.
  action idle = all { s.pc == "done", s' = s }
  // handler.rs:1010-1031,1056-1077,1175-1196. Offer a fault at each submit or read, including the last read.
  // The extra fault-free copy of each plan makes long successful traces frequent in the simulator.
  action work = any {
    all { s.pc == "new", nondet input = PLANS.oneOf() { nondet allow = Set(true, false).oneOf() request(input, allow) } },
    admit, token, finish,
    all { s.faults, Set("submit", "live", "eof").contains(s.pc), nondet how = INTERRUPTS.oneOf() interrupt(how) },
  }
  // handler.rs:342-353,846-854. A fair engine supplies the next event or interrupt.
  action step = any { work, idle }
  temporal returns = weakFair(work, s) implies eventually(s.pc == "done")

  // An independent client folds the frames. It never reads the producer's current or count fields.
  type Seen = { k: str, n: int, signed: bool, ordered: bool, balanced: bool, deltas: bool, signatures: bool,
    closed: bool, privateOk: bool, groups: List[Block], other: List[str], args: List[str] }
  pure val initial: Seen = { k: "", n: 0, signed: false, ordered: true, balanced: true, deltas: true,
    signatures: true, closed: true, privateOk: true, groups: [], other: [], args: [] }
  pure def observe(a: Seen, f: Frame): Seen = {
    val fits = f.index == a.n - 1 and a.k != ""
    val e = f.event
    if (e == "content_block_start") {
      { ...a, k: f.data, n: a.n + 1, ordered: a.ordered and f.index == a.n,
        balanced: a.balanced and a.k == "", groups: a.groups.append({ kind: f.data, pieces: [] }) }
    } else if (e == "content_block_stop") {
      { ...a, k: "", signed: false, balanced: a.balanced and fits,
        signatures: a.signatures and (a.signed == (a.k == "thinking")) }
    } else if (e == "signature_delta") {
      { ...a, signed: true, signatures: a.signatures and fits and not(a.signed) and a.k == "thinking" and f.data == "" }
    } else if (Set("text_delta", "thinking_delta", "input_json_delta").contains(e)) {
      val need = if (e == "text_delta") "text" else if (e == "thinking_delta") "thinking" else "tool_use"
      val groups = if (a.n == 0) a.groups else {
        val b = a.groups[a.n-1]
        a.groups.replaceAt(a.n-1, { ...b, pieces: b.pieces.append(f.data) })
      }
      { ...a, groups: groups, deltas: a.deltas and fits and a.k == need and not(a.signed),
        privateOk: a.privateOk and (e != "thinking_delta" or f.data == ""),
        args: if (e == "input_json_delta") a.args.append(f.data) else a.args }
    } else { ...a, other: a.other.append(e), closed: a.closed and (e != "message_delta" or a.k == "") }
  }
  val seen = s.frames.foldl(initial, (a, f) => observe(a, f))
  val client = seen.groups.foldl([], (bs, b) => bs.append(
    if (b.kind == "tool_use" and b.pieces == ["head", "arg", "quote", "brace"]) { ...b, pieces: ["call"] } else b))
  val success = s.pc == "done" and s.status == 200
  val initialEvents = if (s.pos > 0) ["message_start", "ping"] else []
  val p = s.p.profile
  val ids = s.tokens
  pure def has(xs: List[str], x: str): bool = xs.indices().exists(i => xs[i] == x)
  val matchSeen = has(ids, "stop") or has(ids, "final")
  val called = has(ids, "call") or has(ids, "tail")
  val failed = Set("cancel", "error").contains(s.cause)
  val startOnce = and {
    s.started == (s.pos > 0),
    seen.other.indices().forall(i => (seen.other[i] != "message_start" or i == 0) and (seen.other[i] != "ping" or i == 1)),
    if (seen.other.length() < initialEvents.length()) false else seen.other.slice(0, initialEvents.length()) == initialEvents,
    if (s.started and s.frames.length() < 2) false else if (s.started) s.frames[0] == plain("message_start") and s.frames[1] == plain("ping") else s.count == 0,
  }
  val headerBoundary = s.headers == (s.pos > 0 or (s.submitted and p != "eager" and p != "buffer"))
  val contiguousIndices = seen.ordered and s.count == seen.n
  val exclusiveBlocks = seen.balanced and seen.k == s.current
  val matchingDeltas = seen.deltas
  val signedThoughts = seen.signatures
  val closedAtDelta = seen.closed and (not(success) or seen.k == "")
  val thinkingOmitted = p != "omit" or (seen.privateOk and s.blocks.indices().forall(i =>
    s.blocks[i].kind != "thinking" or s.blocks[i].pieces == [""]))
  // docs/OPENAI_CLIENTS.md:232 and docs/SERVER.md:471. Check presence separately from payload.
  pure def ofKind(bs: List[Block], k: str): List[Block] =
    bs.foldl([], (xs, b) => if (b.kind == k) xs.append(b) else xs)
  val omittedShape = p != "omit" or not(ids.indices().exists(i => THOUGHT.contains(ids[i]))) or {
    val blank = { kind: "thinking", pieces: [""] }
    val kept = ofKind(seen.groups, "thinking")
    val whole = ofKind(s.blocks, "thinking")
    kept == [blank] and (not(success) or whole == [blank])
  }
  val toolTiming = not(Set("eager", "buffer").contains(p)) or {
    val due = if (p == "eager") has(ids, "head") else has(ids, "tail")
    ofKind(seen.groups, "tool_use").length() == (if (due) 1 else 0)
  }
  val toolFragments = if (p == "buffer") seen.args == (if (has(ids, "tail")) ["call"] else [])
    else if (p == "eager") seen.args == (if (has(ids, "tail")) ["head", "arg", "quote", "brace"]
      else if (has(ids, "arg")) ["head", "arg"] else if (has(ids, "head")) ["head"] else [])
    else seen.args == ids.foldl([], (a, x) => if (CALLS.contains(x)) a.append(x) else a)
  val terminalOrder = if (success) {
    val n = s.frames.length()
    if (n < 2) false else seen.other == initialEvents.concat(["message_delta", "message_stop"]) and
      s.frames.slice(n-2, n) == [plain("message_delta"), plain("message_stop")]
  }
    else if (failed and s.headers) seen.other == initialEvents.append("error") else seen.other == initialEvents
  val errorTerminal = not(failed) or and {
    s.sse == empty, s.json == empty, s.blocks == [],
    s.frames.length() == s.beforeFault + (if (s.headers) 1 else 0),
    if (s.cause == "cancel") s.status == 499 and s.fault == "invalid_request_error"
      else s.status == 503 and s.fault == "overloaded_error",
    if (s.headers and s.frames == []) false else if (s.headers) s.frames[s.frames.length()-1] == frame("error", -1, s.fault) else s.frames == [],
  }
  val dropSilent = s.cause != "drop" or (s.status == 0 and s.frames.length() == s.beforeFault and seen.other == initialEvents and s.fault == "")
  val startAccounting = not(s.started) or (s.startUsage.output == 0 and s.startUsage.read == cached(p)
    and s.startUsage.uncached + s.startUsage.read == PROMPT)
  val finalAccounting = not(success) or (s.sse.usage.output == ids.length() and s.sse.usage.read == cached(p)
    and s.sse.usage.uncached == PROMPT - cached(p))
  val toolPriority = not(success) or (called == (s.sse.reason == "tool_use"))
  val matchPriority = not(success) or and {
    (matchSeen and not(called)) == (s.sse.reason == "stop_sequence"),
    s.sse.sequence == (if (matchSeen and not(called)) "STOP" else ""),
  }
  val limitOrEos = not(success) or called or matchSeen or
    (if (has(ids, "eos")) s.sse.reason == "end_turn" else s.sse.reason == "max_tokens" and ids.length() == limit(p))
  val forcedCloseStops = and {
    ids.length() <= limit(p),
    if (p == "forced" and s.pos > 0) ids == ["think", "end", "text", "stop"] and success else true,
    if (p == "last" and s.pos > 0) ids == ["think", "final"] and success else true,
  }
  val resultParity = not(success) or s.sse == s.json
  val blockParity = not(success) or client == s.blocks

  val witnessShortest = not(success and p == "visible" and ids == ["space", "end", "stop"])
  val witnessShortestOmit = not(success and p == "omit" and ids == ["space", "end", "stop"])
  val witnessEagerInterrupt = not(INTERRUPTS.contains(s.cause) and p == "eager" and has(ids, "arg") and not(has(ids, "tail")))
  val witnessBufferInterrupt = not(INTERRUPTS.contains(s.cause) and p == "buffer" and has(ids, "arg") and not(has(ids, "tail")))
  val witnessStrictCancel = not(s.submitted and not(s.headers) and s.cause == "cancel")
  val witnessStrictDrop = not(s.submitted and not(s.headers) and s.cause == "drop")
  val witnessSpace = not(success and p == "visible" and ids == ["space", "end", "eos"])
  val witnessTrimLeft = not(success and p == "visible" and ids == ["space", "think", "end", "eos"])
  val witnessTrimRight = not(success and p == "visible" and ids == ["think", "space", "end", "eos"])
  val witnessEmpty = not(success and ids == ["end", "eos"])
  val witnessOmitted = not(success and p == "omit" and ids == ["think", "think", "end", "text", "eos"])
  val witnessHiddenSpace = not(success and p == "omit" and ids == ["space", "end", "eos"])
  val witnessMergeText = not(success and ids == ["end", "text", "text", "eos"])
  val witnessMixed = not(success and p == "visible" and ids == ["think", "end", "text", "call", "eos"])
  val witnessConsecutiveCalls = not(success and ids == ["end", "call", "call2", "eos"])
  val witnessBetweenCalls = not(success and ids == ["end", "call", "text", "call2", "eos"])
  val witnessCallMatch = not(success and called and matchSeen)
  val witnessPlainMatch = not(success and ids == ["end", "text", "stop"])
  val witnessCallLimit = not(success and p == "cut" and called)
  val witnessEosLimit = not(success and p == "cut" and has(ids, "eos"))
  val witnessTextLimit = not(success and p == "cut" and has(ids, "text"))
  val witnessThoughtLimit = not(success and p == "cut" and ids == ["think", "think"])
  val witnessMatchLimit = not(success and p == "cut" and matchSeen)
  val witnessForce = not(success and p == "forced")
  val witnessLast = not(success and p == "last")
  val witnessReopen = not(success and p == "native" and s.count == 4)
  val witnessAfterText = not(success and p == "native" and s.count == 3)
  val witnessEarlyArgs = not(success and p == "eager")
  val witnessDelayedArgs = not(success and p == "buffer")
  val witnessStrictError = not(s.submitted and not(s.headers) and s.cause == "error")
  val witnessCancelBefore = not(s.cause == "cancel" and not(s.submitted))
  val witnessCancelHeaders = not(s.cause == "cancel" and s.headers and not(s.started))
  val witnessCancelThinking = not(s.cause == "cancel" and s.current == "thinking")
  val witnessCancelText = not(s.cause == "cancel" and s.current == "text")
  val witnessCancelTool = not(s.cause == "cancel" and s.current == "tool_use")
  val witnessCancelBeforeFinish = not(s.cause == "cancel" and has(ids, "eos"))
  val witnessDropBefore = not(s.cause == "drop" and not(s.submitted))
  val witnessDropHeaders = not(s.cause == "drop" and s.headers and not(s.started))
  val witnessDropThinking = not(s.cause == "drop" and s.current == "thinking")
  val witnessDropText = not(s.cause == "drop" and s.current == "text")
  val witnessDropTool = not(s.cause == "drop" and s.current == "tool_use")
  val witnessDropBeforeFinish = not(s.cause == "drop" and has(ids, "eos"))
  val witnessFailBefore = not(s.cause == "error" and not(s.submitted))
  val witnessFailHeaders = not(s.cause == "error" and s.headers and not(s.started))
  val witnessFailThinking = not(s.cause == "error" and s.current == "thinking")
  val witnessFailText = not(s.cause == "error" and s.current == "text")
  val witnessFailTool = not(s.cause == "error" and s.current == "tool_use")
  val witnessFailBeforeFinish = not(s.cause == "error" and has(ids, "eos"))
}
