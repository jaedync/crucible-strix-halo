// Paths start at rust/crucible-chat/src. One transition is one public API call.
module chatToolStream {
  pure val FIXED = true
  pure val BOUND_NAME = FIXED
  pure val CONSUME_SPACES = FIXED
  pure val DRAIN_PREFIX = FIXED
  pure val CLOSE_XML = FIXED
  pure val XML = Set("Q", "H")
  pure val NATIVE = Set("G", "M")
  pure val FAMILIES = XML.union(NATIVE)
  pure val LONGEST = 23 // tools/hy4_stream.rs:21-23; </arg_value:opensource>
  pure val GAP = 25
  pure val SPACE_RUN = 12
  pure val MAX_ATOMS = 19
  type Input = { f: str, kind: str, ignore: bool, parts: List[str] }
  pure def sample(f: str, k: str, xs: List[str]): Input = { f: f, kind: k, ignore: false, parts: xs }

  // Each atom expands to fixed UTF-8 bytes in chat_tool_stream_model.rs. The
  // suffix atoms complete only the corresponding held prefix. A token ID
  // cannot be joined to a neighboring decoded token (glm5next.rs:1242-1257).
  pure def xmlCases(f: str): Set[Input] = {
    val end = if (f == "H") ["blockEnd"] else []
    val first = if (f == "H") ["p", "op", "next", "empty"] else ["p", "op", "empty"]
    val opening = ["p", "op", "fn"]
    val two = ["c1", "c2", "between1", "between2", "empty"].concat(end)
    Set(
      sample(f, "mix", ["R", "r1", "r2", "A"].concat(opening).concat(["x", "V", "v1", "v2"]).concat(two)),
      sample(f, "json", opening.concat(["j", "inner", "jsonEnd", "v1", "v2", "c1", "c2"]).concat(end)),
      sample(f, "duplicate", opening.concat(["x", "V", "v1", "v2", "again", "c1", "c2"]).concat(end)),
      sample(f, "nested", ["p", "op", "nested"].concat(end)),
      sample(f, "cut", opening.concat(["x", "V", "v1", "v2", "c1", "c2", "next"])),
      sample(f, "tail", opening.concat(if (f == "H") ["x", "V", "v1", "v2", "c1"] else ["c1"])),
      sample(f, "spaces", first.concat(["blank", "blank", "between1", "between2", "empty"]).concat(end)),
      sample(f, "prefix", ["A", "p"]),
      sample(f, "thought", ["R", "r1"]))
  }
  pure def eosCases(f: str, ignore: bool): Set[Input] = {
    val after = if (f == "M") ["start1", "start2", "self", "R", "eom", "open", "invoke", "endI", "wrap", "eom"]
      else ["think1", "think2", "R", "r1", "r2", "p", "op", "empty"]
    val inside = if (f == "M") ["self"] else ["think1", "think2"]
    val inline = if (f == "M") ["open", "invoke", "paramHead", "turn", "paramEnd", "endI", "wrap", "eom", "Z"]
      else ["p", "op", "gHead", "turn", "v1", "v2", "c1", "c2", "Z"]
    Set(sample(f, "inline", inline), sample(f, "eos", ["A", "eos"].concat(after)),
        sample(f, "turn", inside.concat(["R", "turn", "Z"])),
        sample(f, "id", ["id"].concat(after)),
        sample(f, "missing", ["missing", "Z"])).map(p => { ...p, ignore: ignore })
  }
  pure def atem(k: str, xs: List[str]): Input =
    sample("M", k, ["a1", "a2"].concat(xs).concat(["endI", "wrap", "eom"]))
  pure val CASES = FAMILIES.map(f => sample(f, "plain", ["A", "lt", "Z", "A", "lt"]))
    .union(xmlCases("Q")).union(xmlCases("H"))
    .union(eosCases("G", false)).union(eosCases("G", true))
    .union(eosCases("M", false)).union(eosCases("M", true))
    .union(Set(
      sample("Q", "chars", ["<", "t", "o", "o", "l", "_", "c", "a", "l", "l", ">", "empty"]),
      sample("H", "deferred", ["p", "op", "next"]),
      sample("H", "gap", ["p", "op", "padded", "key", "x", "V", "v1", "v2", "c1", "c2", "blockEnd"]),
      sample("H", "gapCut", ["p", "op", "padded", "key", "x", "V"]),
      sample("G", "mix", ["A", "think1", "think2", "R", "r1", "r2", "p", "op", "empty", "Z", "p", "op", "empty"]),
      sample("G", "json", ["p", "op", "gval", "inner", "jsonEnd", "v1", "v2", "c1", "c2"]),
      sample("G", "reverse", ["p", "op", "gval", "reverse", "jsonEnd", "v1", "v2", "c1", "c2"]),
      sample("G", "defer", ["p", "op", "gRaw"]),
      sample("G", "duplicate", ["p", "op", "gdup", "c1", "c2", "Z"]),
      sample("G", "cut", ["p", "op", "empty", "p", "op"]),
      sample("G", "observation", ["p", "op", "obs1", "obs2", "Z"]),
      sample("G", "user", ["A", "user", "Z"]),
      sample("M", "mix", ["start1", "start2", "h1", "h2", "R", "eom", "recipient", "A", "start1", "start2",
        "tool", "open", "invoke", "param", "endI", "wrap", "eom", "Z"]),
      sample("M", "cut", ["open", "invoke", "endI", "wrap", "eom", "open", "invoke"]),
      sample("M", "eof", ["open", "invoke", "param", "endI", "wrap"]),
      sample("M", "length", ["open", "invoke", "param", "endI", "wrap"]),
      atem("preamble", ["junk", "invoke", "param", "endI", "invoke"]),
      atem("garbage", ["invoke", "endI", "junk", "invoke"]),
      atem("duplicate", ["invoke", "param", "param"]),
      atem("attr", ["badName"]), atem("paramAttr", ["invoke", "badAttr"]),
      atem("literal", ["invoke", "quote", "literal", "quoteEnd"]),
      atem("sibling", ["invoke", "quote", "literal", "sibling", "quoteEnd"]),
      atem("cross", ["invoke", "quote", "literal", "endI", "invoke", "sibling", "quoteEnd"]),
      atem("outer", ["invoke", "quote", "literal", "wrap", "quoteEnd"]),
      atem("buried", ["invoke", "quote", "literal", "more", "literal", "sibling", "quoteEnd"]),
      atem("nested", ["invoke", "invoke", "endI"])))

  // Event codes denote exact strings, not counts. The replay checks the name,
  // index, unique ID and compact argument bytes of every call. Partial holds
  // the deltas of an XML call which has a name but no closing brace yet.
  type Parser = { phase: str, hold: List[str], gap: int, text: List[str], thought: List[str],
    calls: List[str], indices: List[int], partial: List[str], value: str,
    body: List[str], bad: List[str], stopped: bool, eos: bool, why: str }
  pure def fresh(p: Input): Parser = {
    phase: if (XML.contains(p.f) and Set("mix", "thought").contains(p.kind)) "reason"
      else if (p.f == "M") "between" else "text",
    hold: [], gap: 0, text: [], thought: [], calls: [], indices: [], partial: [], value: "",
    body: [], bad: [], stopped: false, eos: false, why: "" }
  pure def emit(a: Parser, x: str): Parser =
    if (a.phase == "reason") { ...a, thought: a.thought.append(x) }
    else { ...a, phase: "text", text: a.text.append(x) }
  // tools/stream.rs:505-538,654-667; tools/hy4_stream.rs:283-299;
  // glm5next.rs:1433-1458; muse_glimmer.rs:1070-1090.
  pure def publish(a: Parser, arg: str): Parser = { ...a, calls: a.calls.append(arg),
    indices: a.indices.append(a.calls.length()), partial: [], value: "" }
  pure def reject(a: Parser, err: str): Parser = { ...a, bad: a.bad.append(err) }

  // Iteration inside a single Muse segment, not a second stream of deltas.
  // A missing outer close, or any inner error, discards the whole batch.
  // muse_glimmer.rs:300-359,419-456,458-494,496-557.
  type Batch = { inside: bool, sealed: bool, json: bool, err: str, arg: str, calls: List[str] }
  pure val batch0: Batch = { inside: false, sealed: false, json: false, err: "", arg: "empty", calls: [] }
  pure def parseAtom(b: Batch, x: str): Batch = {
    val duplicateName = x == "badName" or x == "badAttr"
    if (b.err != "") b
    else if (duplicateName) { ...b, err: "attr" }
    else if (x == "invoke" and not(b.inside)) { ...b, inside: true, arg: "empty" }
    else if (x == "endI" and b.inside) { ...b, inside: false, calls: b.calls.append(b.arg) }
    else if (x == "param" and b.inside)
      if (b.arg != "empty") { ...b, err: "duplicate" } else { ...b, arg: "number" }
    else if (x == "junk" and not(b.inside) and b.calls == []) b
    else if (x == "wrap" and not(b.inside)) { ...b, sealed: true }
    else if (x == "paramHead") { ...b, arg: "raw" }
    else if (x == "turn" and b.arg == "raw") { ...b, arg: "rawTurn" }
    else if (x == "paramEnd" and b.arg == "rawTurn") b
    else if (x == "quote" and b.inside) { ...b, arg: "left" }
    else if (x == "sibling" and b.inside) { ...b, arg: if (b.arg == "left") "pair" else "right" }
    else if (x == "quoteEnd" and b.arg != "left") b
    else { ...b, err: if (b.inside) "inside" else "garbage" }
  }
  // muse_glimmer.rs:361-417. quote..quoteEnd is a candidate finite JSON
  // string. Check ALL literal closes before extending beyond the first.
  pure def atemBatch(xs: List[str]): Batch = {
    val siblings = Set("sibling", "endI", "wrap")
    val spans = xs.indices().exists(i => i+1 < xs.length() and xs[i] == "literal" and siblings.contains(xs[i+1]))
    val extend = not(spans)
    range(0, xs.length()).foldl(batch0, (b, i) => {
      val x = xs[i]
      if (b.err != "") b
      else if (b.json) { ...b, json: x != "quoteEnd" }
      else if (x == "literal" and extend) { ...b, arg: "literal", json: true }
      else if (x == "literal") b
      else parseAtom(b, x)
    })
  }
  // muse_glimmer.rs:796-817,1011-1040. An EOM commits the entire group.
  pure def closeBatch(a: Parser, truncated: bool): Parser = {
    val b = atemBatch(a.body)
    val out = { ...a, phase: "between", body: [] }
    if (truncated) reject(out, "cut")
    else if (b.err != "") reject(out, b.err)
    else if (not(b.sealed)) reject(out, "cut")
    else b.calls.foldl(out, (z, arg) => publish(z, arg))
  }

  // tools/stream.rs:209-263,293-346,366-453,475-538; tools/hy4_stream.rs:
  // 46-76,89-192,197-252,256-299. Split names and values stay provisional.
  // The structural reader still runs when the delta stream stops (tools/
  // frame.rs:329-368,397-405; tools/hy4_frame.rs:58-123; tools/output.rs:833-852).
  pure def piece(a: Parser, x: str): Parser =
    if (a.stopped) a else { ...a, partial: a.partial.append(x) }
  pure def xmlStep(a: Parser, x: str): Parser = {
    if (a.phase == "malformed") a
    else if (x == "blockEnd") { ...a, phase: "closed" }
    // tools/stream.rs:209-223; tools/hy4_stream.rs:56-76. gap counts unconsumed
    // spaces. The final parser still reads every byte of calls_text.
    else if (x == "blank") { ...a, gap: if (CONSUME_SPACES) 0 else a.gap + SPACE_RUN }
    else if (x == "next" or x == "between2") { ...a, phase: "function", gap: 0 }
    else if (x == "padded") { ...a, phase: "padded" }
    else if (x == "fn" or x == "key") piece({ ...a, phase: "params" }, "name")
    else if (x == "nested") { ...a, phase: "malformed", stopped: true, value: "function_tag" }
    else if (x == "again" and a.value != "")
      { ...a, phase: "malformed", stopped: true, value: "duplicate_parameter" }
    else if (x == "x") piece({ ...a, phase: "string" }, "head")
    else if (x == "V") piece({ ...a, value: "string" }, x)
    else if (x == "j") { ...a, phase: "json" }
    else if (x == "v2" and a.phase == "string") piece({ ...a, phase: "params" }, "quote")
    else if (x == "v2") piece({ ...a, phase: "params" }, "object")
    else if (x == "empty" or x == "c2") {
      val arg = if (x == "empty") "empty" else a.value
      val between = { ...a, phase: "between", value: arg }
      if (a.stopped) between else publish(between, arg)
    } else a
  }

  // glm5next.rs:1046-1184,1391-1458. An inner terminator in a JSON
  // string does not close the call. A duplicate key invalidates this call only.
  pure def glmStep(a: Parser, x: str): Parser = {
    if (x == "gval") { ...a, phase: "json" }
    else if (x == "gHead") { ...a, value: "raw" }
    else if (x == "gRaw") { ...a, phase: "activeJson" }
    else if (x == "gdup") { ...a, value: "duplicate" }
    else if (x == "empty" or x == "c2") {
      val out = { ...a, phase: "text", value: "" }
      if (a.value == "duplicate") reject(out, "duplicate")
      else publish(out, if (x == "empty") "empty" else a.value)
    } else a
  }
  // glm5next.rs:1242-1257,1315-1389,1426-1430; muse_glimmer.rs:738-757,
  // 970-998,1050-1055. A decoded stop ID may carry a prefix or no marker.
  pure def stop(a: Parser, x: str, p: Input): Parser = {
    val token = Set("id", "missing").contains(x)
    val before = if (token) emit(a, "A") else a
    if (p.ignore) {
      if (token) before
      else if (a.phase == "atem") { ...a, body: a.body.append(x) }
      else if (a.phase == "call") { ...a, value: "rawTurn" }
      else emit(before, x)
    } else {
      val b = if (a.phase == "call") reject(before, "interrupted")
        else if (a.phase == "atem") closeBatch(before, false) else before
      { ...b, phase: "halt", eos: true, hold: [] }
    }
  }
  // tools/frame.rs:158-262,342-369; tools/hy4_frame.rs:18-48,58-94;
  // glm5next.rs:1101-1184. The inner atom includes a literal outer tag,
  // a value close and an escaped quote in a nested JSON string.
  pure def scan(a: Parser, x: str, p: Input): Parser = {
    if (Set("eos", "turn", "obs2", "user", "id", "missing").contains(x)) stop(a, x, p)
    else if (x == "eom" or x == "start2")
      if (a.phase == "atem") closeBatch(a, false) else { ...a, phase: "between" }
    else if (a.phase == "atem" and x != "open") { ...a, body: a.body.append(x) }
    else if (x == "a2" or x == "open" or x == "tool") { ...a, phase: "atem" }
    else if (x == "h2" or x == "self" or x == "think2") { ...a, phase: "reason" }
    else if (x == "r2" or x == "recipient") { ...a, phase: "text" }
    else if (x == "op") { ...a, phase: if (p.f == "G") "call" else if (p.f == "H") "between" else "function" }
    else if (a.phase == "text" or a.phase == "reason" or (p.f == "M" and a.phase == "between")) emit(a, x)
    else if (x == "reverse" and a.phase == "json") { ...a, phase: "quoted" }
    else if (x == "inner" and a.phase == "json") { ...a, phase: "quoted" }
    else if (x == "jsonEnd" and a.phase == "quoted") { ...a, phase: "json", value: "object" }
    else if (p.f == "G") glmStep(a, x)
    else xmlStep(a, x)
  }

  // tools/mod.rs:99-113, tools/output.rs:539-555,689-726, tools/hy4.rs:204-207,
  // thinking.rs:45-78,116-127; glm5next.rs:1337-1379; muse_glimmer.rs:886-967,999-1010.
  pure val TAG = ["<", "t", "o", "o", "l", "_", "c", "a", "l", "l", ">"]
  pure val HEADS = Set("lt", "p", "v1", "c1", "r1", "a1", "think1", "obs1", "start1", "h1", "between1")
  pure val TAILS = Set("op", "r2", "c2", "v2", "a2", "think2", "start2", "h2", "obs2", "between2")
  pure def recognized(h: str, x: str): bool = or {
    h == "between1" and x == "between2", h == "p" and x == "op", h == "r1" and x == "r2", h == "c1" and x == "c2",
    h == "v1" and x == "v2", h == "a1" and x == "a2", h == "think1" and x == "think2",
    h == "start1" and x == "start2", h == "h1" and x == "h2", h == "obs1" and x == "obs2",
  }
  pure def atom(a: Parser, x: str, p: Input): Parser = {
    val combined = a.hold.append(x)
    val clear = { ...a, hold: [] }
    if (a.eos) a
    else if (p.kind == "chars" and a.phase == "text") {
      if (combined == TAG) scan(clear, "op", p)
      else if (combined == TAG.slice(0, combined.length())) { ...a, hold: combined }
      else { ...clear, text: a.text.concat(combined) }
    } else if (a.hold != [] and recognized(a.hold[0], x)) scan(clear, x, p)
    else {
      val released = if (a.hold == []) clear else emit(clear, a.hold[0])
      if (HEADS.contains(x)) { ...released, hold: [x] }
      else if (TAILS.contains(x)) emit(released, x) else scan(released, x, p)
    }
  }
  // tools/hy4_stream.rs:89-115; tools/hy4.rs:115-121. The live parser and the
  // final parser trim the same name. A partial tag is separate from the name.
  pure def pump(a: Parser, xs: List[str], p: Input): Parser = {
    val b = xs.foldl(a, (z, x) => atom(z, x, p))
    val width = if (BOUND_NAME) 1 else 1 + GAP
    val limit = if (BOUND_NAME) 1 else 1 + LONGEST
    if (b.phase == "padded" and width > limit) { ...b, stopped: true }
    else b
  }

  // tools/output.rs:814-852,874-910,1019-1059, tools/hy4.rs:161-190,220-226.
  // On malformed input the message is the original text, not another text
  // delta. The test compares both the fallback message and streamed prefix.
  pure def xmlFinish(a: Parser, p: Input): Parser = {
    val cut = a.phase == "function" or a.phase == "string" or (p.f == "H" and a.phase == "between")
    val prefix = p.f == "Q" and a.hold == ["p"]
    val err = if (prefix or cut) "incomplete_call" else if (a.phase == "malformed") a.value else ""
    val started = a.calls != [] or a.partial != []
    val held = if (prefix and not(DRAIN_PREFIX)) a.hold else []
    if (err != "") { ...reject(a, err), why: if (started) "length" else "stop", hold: held }
    else {
      val b = if (a.hold == []) a else emit({ ...a, hold: [] }, a.hold[0])
      val final = if (b.stopped and b.value != "") publish(b, b.value) else b
      { ...final, why: if (final.calls == []) "stop" else "tool_calls" }
    }
  }
  // thinking.rs:85-92; glm5next.rs:1261-1300; muse_glimmer.rs:776-842.
  pure def finish(a: Parser, p: Input): Parser = {
    val truncated = p.kind == "length"
    if (XML.contains(p.f)) xmlFinish(a, p)
    else {
      // glm5next.rs:1142-1157,1261-1265. EOF resolves an open JSON candidate as raw text.
      val b = if (a.phase == "activeJson") publish(a, "left")
        else if (a.phase == "call") reject(a, "cut")
        else if (a.phase == "atem") closeBatch(a, truncated)
        else if (a.hold != []) emit(a, a.hold[0]) else a
      { ...b, phase: "halt", hold: [], why: if (truncated) "length" else if (b.calls != []) "tool_calls" else "stop" }
    }
  }

  // Ghost: pc, pos and stable describe the driver and prefix relation.
  // extra and late are deltas, never the cached final assistant message.
  type State = { pc: str, p: Input, pos: int, a: Parser, stable: bool, splitGap: bool, wholeGap: bool, splitJson: bool,
    extra: int, late: List[str], lateReason: bool, lateArg: bool }
  var s: State
  pure def initial(p: Input): State = { pc: "feed", p: p, pos: 0, a: fresh(p), stable: true,
    splitGap: false, wholeGap: false, splitJson: false,
    extra: 0, late: [], lateReason: false, lateArg: false }
  // tools/output.rs:502-528; glm5next.rs:1213-1232; muse_glimmer.rs:687-717.
  action init = s' = { ...initial(sample("", "", [])), pc: "new" }
  action open(profile: Input): bool = s' = initial(profile)
  // tools/output.rs:689-726; thinking.rs:45-78;
  // glm5next.rs:1242-1258; muse_glimmer.rs:738-758. Every nonempty slice.
  pure def update(t: State, b: Parser): State = {
    val n = t.a.calls.length()
    { ...t, a: b, splitJson: t.splitJson or b.phase == "quoted",
      stable: t.stable and b.calls.length() >= n and b.calls.slice(0, n) == t.a.calls }
  }
  action feed(limit: int): bool = {
    val b = pump(s.a, s.p.parts.slice(s.pos, limit), s.p)
    // Witnesses select feed boundaries independently of the outcome under test.
    val spaces = limit >= 2 and s.p.parts[limit-1] == "blank" and s.p.parts[limit-2] == "blank"
    s' = { ...update(s, b), pos: limit, splitGap: s.splitGap or b.phase == "padded" or spaces,
      wholeGap: s.p.kind == "gap" and s.pos == 0 and limit == s.p.parts.length() }
  }
  // tools/output.rs:791-800,874-910; crucible-server/src/response.rs:934-936.
  // The decoder tail completes the syntax but cannot emit more live deltas.
  pure def needsTail(kind: str): bool = Set("tail", "deferred").contains(kind)
  pure def withTail(b: Parser, p: Input): Parser =
    { ...b, phase: if (p.f == "H") "closed" else "between", hold: [], stopped: true,
      value: if (p.f == "H" and p.kind == "tail") "string" else "empty" }
  action feedTail = all {
    s.pc == "feed", needsTail(s.p.kind), s.pos == s.p.parts.length(),
    s' = { ...s, pc: "tail", a: withTail(s.a, s.p) },
  }
  // tools/output.rs:814-852; glm5next.rs:1261-1300; muse_glimmer.rs:776-842.
  action eof = all {
    s.pc == (if (needsTail(s.p.kind)) "tail" else "feed"), s.pos == s.p.parts.length(),
    s' = { ...update(s, finish(s.a, s.p)), pc: "probe" },
  }
  // tools/output.rs:814-827. The first result includes the final IDs. Repeat
  // calls return that result with empty deltas, as in the native parsers
  // (glm5next.rs:1262-1265, muse_glimmer.rs:778-784).
  action again = all {
    s.pc == "probe",
    val deferred = if (s.a.stopped or s.p.kind == "eof") s.a.calls.length() else 0
    val cached = CLOSE_XML or NATIVE.contains(s.p.f)
    s' = { ...s, pc: "late", extra: if (cached) 0 else deferred },
  }
  // tools/output.rs:689-692,791-800,814-827; glm5next.rs:1244-1246;
  // muse_glimmer.rs:740-742; thinking.rs:45-78,85-92; tools/stream.rs:145-168.
  // Probe both layers, including an open thought and a streamed argument.
  // This is a direct API probe, not a second generation.
  action after = all {
    s.pc == "late",
    val live = XML.contains(s.p.f) and not(CLOSE_XML)
    val prose = Set("plain", "prefix").contains(s.p.kind)
    val nativeClosed = s.a.phase == "halt"
    val delta = if (live and prose) s.a.hold.append("Z")
      else if (NATIVE.contains(s.p.f) and not(nativeClosed)) ["Z"] else []
    s' = { ...s, pc: "done", late: delta, lateReason: live and s.a.phase == "reason",
      lateArg: live and s.a.phase == "string" and not(s.a.stopped) },
  }
  // Dispatch only at public method boundaries (tools/stream.rs:145-206,
  // glm5next.rs:1238-1265, muse_glimmer.rs:729-784). No concurrent writer.
  action work = any {
    all { s.pc == "new", nondet profile = CASES.oneOf() open(profile) },
    all { s.pc == "feed", s.pos < s.p.parts.length(),
      val token = Set("id", "missing").contains(s.p.parts[s.pos])
      nondet limit = (s.pos+1).to(if (token) s.pos+1 else s.p.parts.length()).oneOf()
      feed(limit) },
    feedTail, eof, again, after,
  }
  // Terminal stutter after the last probe (glm5next.rs:1244, muse_glimmer.rs:740).
  action idle = all { s.pc == "done", s' = s }
  action step = any { work, idle }
  temporal returns = weakFair(work, s) implies eventually(s.pc == "done")

  val done = Set("probe", "late", "done").contains(s.pc)
  val f = s.p.f
  val k = s.p.kind
  val a = s.a
  // One fresh pump on the entire prefix. No intermediate chunk boundaries.
  // Separate specifications below pin the results even for shared mistakes.
  val chunkInvariance = {
    val whole = pump(fresh(s.p), s.p.parts.slice(0, s.pos), s.p)
    val last = if (needsTail(k) and s.pc != "feed") withTail(whole, s.p) else whole
    a == (if (done) finish(last, s.p) else last)
  }
  val noTagLeakage = a.text.concat(a.thought).indices().forall(i => {
    val x = a.text.concat(a.thought)[i]
    Set("A", "R", "Z", "lt").contains(x) or (done and Set("r1", "p").contains(x))
      or (s.p.ignore and Set("eos", "turn").contains(x))
  })
  val losslessPlainTextFlush = and {
    k == "plain" implies a.text.concat(a.hold) == s.p.parts.slice(0, s.pos),
    done and k == "plain" implies a.text == ["A", "lt", "Z", "A", "lt"],
    done and k == "thought" implies a.thought == ["R", "r1"],
    done and k == "prefix" and f == "H" implies a.text == ["A", "p"],
  }
  pure def bytes(x: str): int =
    if (x == "A") 24 else if (x == "p" or x == "between1") 7 else if (x == "r1" or x == "v1") 4 else if (x == "a1") 6
    else if (x == "start1" or x == "obs1") 5 else if (x == "h1") 8
    else if (x == "think1") 4 else if (x == "c1") 8 else 1
  val boundedHoldback = {
    val cap = if (f == "H" and a.phase == "between") 24 else if (f == "H") 23 else if (f == "M") 21 else if (f == "G") 15 else 11
    a.gap + a.hold.foldl(0, (n, x) => n + bytes(x)) < cap and s.p.parts.length() <= MAX_ATOMS
  }
  val callMonotonicity = and {
    s.stable, a.indices == range(0, a.calls.length()), a.calls.length() <= 2,
    done and k == "spaces" implies a.calls == ["empty", "empty"],
    done and k == "mix" implies a.calls == (if (f == "G") ["empty", "empty"]
      else if (f == "M") ["number"] else ["string", "empty"]),
  }
  val atemRejectsDuplicateParamAndAttr = done and f == "M" and Set("duplicate", "attr", "paramAttr").contains(k)
    implies (a.calls == [] and a.bad == [if (k == "duplicate") "duplicate" else "attr"])
  val atemPreservesLiteralCloseInJson = done implies and {
    k == "literal" implies a.calls == ["literal"], k == "sibling" implies a.calls == ["pair"],
    k == "cross" implies a.calls == ["left", "right"], Set("buried", "outer").contains(k) implies (a.calls == [] and a.bad == ["inside"]),
  }
  val atemInterInvokeGarbageRejected = done implies and {
    k == "preamble" implies a.calls == ["number", "empty"],
    k == "garbage" implies (a.calls == [] and a.bad == ["garbage"]),
  }
  val ignoreEosParity = done and Set("turn", "user", "observation", "eos", "id", "missing", "inline").contains(k) implies and {
    a.eos == not(s.p.ignore),
    k == "inline" implies and {
      a.calls == (if (s.p.ignore) ["rawTurn"] else []), a.text == (if (s.p.ignore) ["Z"] else []),
      a.bad == (if (s.p.ignore) [] else if (f == "G") ["interrupted"] else ["cut"]),
    },
    k == "turn" implies a.thought == (if (s.p.ignore) ["R", "turn", "Z"] else ["R"]),
    k == "observation" implies a.bad == ["interrupted"],
    k == "missing" implies a.text == (if (s.p.ignore) ["A", "Z"] else ["A"]),
    Set("id", "eos", "user").contains(k) implies and {
      a.text == (if (s.p.ignore and k == "eos") ["A", "eos"] else ["A"]),
      a.thought == (if (s.p.ignore) ["R"] else []), a.calls == (if (s.p.ignore) ["empty"] else []),
    },
  }
  val segmentRouting = done and k == "mix" implies and {
    a.thought == ["R"], a.text == (if (XML.contains(f)) ["A"] else ["A", "Z"]),
  }
  val valueFraming = and {
    k == "deferred" implies a.calls == (if (done) ["empty"] else []),
    k == "tail" implies a.calls == (if (not(done)) [] else if (f == "H") ["string"] else ["empty"]),
    k == "defer" implies (a.calls == (if (done) ["left"] else []) and a.bad == []),
    Set("json", "reverse").contains(k) and s.pos == s.p.parts.length() implies (a.calls == ["object"] and a.bad == []),
    done implies and {
      k == "chars" implies a.calls == ["empty"],
      k == "eof" implies (a.calls == ["number"] and a.why == "tool_calls"),
      k == "length" implies (a.calls == [] and a.bad == ["cut"] and a.why == "length"),
    },
  }
  val incompletePolicy = done implies and {
    k == "cut" and XML.contains(f) implies (a.bad == ["incomplete_call"] and a.calls == ["string"] and a.why == "length"),
    k == "cut" and NATIVE.contains(f) implies (a.bad == ["cut"] and a.calls == ["empty"] and a.why == "tool_calls"),
    k == "gapCut" implies (a.bad == ["incomplete_call"] and a.why == "length"),
  }
  val rejectMalformed = done implies and {
    k == "nested" implies (a.calls == [] and a.bad == [if (f == "M") "inside" else "function_tag"]),
    k == "duplicate" and XML.contains(f) implies (a.stopped and a.calls == [] and a.bad == ["duplicate_parameter"]),
    k == "duplicate" and f == "G" implies (a.calls == [] and a.bad == ["duplicate"] and a.text == ["Z"]),
  }
  val prefixDrained = done implies (a.hold == [] and a.body == [])
  val finishIdempotence = s.extra == 0
  val finishDrainsAndSilences = done implies (s.late == [] and not(s.lateReason) and not(s.lateArg) and a.why != "" and a.body == [])

  // Witnesses end after the late feed, so the replay tests silence too.
  val witnessQSpaces = not(f == "Q" and k == "spaces" and s.pc == "done" and s.splitGap)
  val witnessHSpaces = not(f == "H" and k == "spaces" and s.pc == "done" and s.splitGap)
  val witnessQMix = not(s.pc == "done" and f == "Q" and k == "mix")
  val witnessHMix = not(s.pc == "done" and f == "H" and k == "mix")
  val witnessGMix = not(s.pc == "done" and f == "G" and k == "mix")
  val witnessMMix = not(s.pc == "done" and f == "M" and k == "mix")
  val witnessQChars = not(s.pc == "done" and f == "Q" and k == "chars")
  val witnessHGap = not(s.pc == "done" and f == "H" and k == "gap" and s.splitGap)
  val witnessHGapCut = not(s.pc == "done" and f == "H" and k == "gapCut" and s.splitGap)
  val witnessHGapWhole = not(s.pc == "done" and f == "H" and k == "gap" and s.wholeGap)
  val witnessHDeferred = not(s.pc == "done" and f == "H" and k == "deferred")
  val witnessQTail = not(s.pc == "done" and f == "Q" and k == "tail")
  val witnessHTail = not(s.pc == "done" and f == "H" and k == "tail")
  val witnessQPrefix = not(s.pc == "done" and f == "Q" and k == "prefix")
  val witnessQPlain = not(s.pc == "done" and f == "Q" and k == "plain")
  val witnessHPlain = not(s.pc == "done" and f == "H" and k == "plain")
  val witnessGPlain = not(s.pc == "done" and f == "G" and k == "plain")
  val witnessMPlain = not(s.pc == "done" and f == "M" and k == "plain")
  val witnessQJson = not(s.pc == "done" and f == "Q" and k == "json")
  val witnessHJson = not(s.pc == "done" and f == "H" and k == "json")
  val witnessGDeferred = not(s.pc == "done" and k == "defer")
  val witnessGReverse = not(s.pc == "done" and k == "reverse" and s.splitJson)
  val witnessGJson = not(s.pc == "done" and f == "G" and k == "json")
  val witnessQDuplicate = not(s.pc == "done" and f == "Q" and k == "duplicate")
  val witnessHDuplicate = not(s.pc == "done" and f == "H" and k == "duplicate")
  val witnessGDuplicate = not(s.pc == "done" and f == "G" and k == "duplicate")
  val witnessMDuplicate = not(s.pc == "done" and f == "M" and k == "duplicate")
  val witnessQCut = not(s.pc == "done" and f == "Q" and k == "cut")
  val witnessHCut = not(s.pc == "done" and f == "H" and k == "cut")
  val witnessGCut = not(s.pc == "done" and f == "G" and k == "cut")
  val witnessMCut = not(s.pc == "done" and f == "M" and k == "cut")
  val witnessMLiteral = not(s.pc == "done" and f == "M" and k == "literal")
  val witnessMSibling = not(s.pc == "done" and f == "M" and k == "sibling")
  val witnessMCross = not(s.pc == "done" and f == "M" and k == "cross")
  val witnessMOuter = not(s.pc == "done" and k == "outer")
  val witnessLateThought = not(s.pc == "done" and k == "thought" and a.phase == "reason")
  val witnessLateArgument = not(s.pc == "done" and k == "gapCut" and a.phase == "string" and not(s.splitGap))
  val witnessMBuried = not(s.pc == "done" and f == "M" and k == "buried")
  val witnessMGarbage = not(s.pc == "done" and f == "M" and k == "garbage")
  val witnessMAttr = not(s.pc == "done" and f == "M" and k == "attr")
  val witnessMParamAttr = not(s.pc == "done" and f == "M" and k == "paramAttr")
  val witnessMPreamble = not(s.pc == "done" and f == "M" and k == "preamble")
  val witnessMEof = not(s.pc == "done" and f == "M" and k == "eof")
  val witnessMLength = not(s.pc == "done" and f == "M" and k == "length")
  val witnessGObservation = not(s.pc == "done" and f == "G" and k == "observation")
  val witnessMId = not(s.pc == "done" and f == "M" and k == "id" and s.p.ignore)
  val witnessMEos = not(s.pc == "done" and f == "M" and k == "eos" and not(s.p.ignore))
  val witnessMEosIgnore = not(s.pc == "done" and f == "M" and k == "eos" and s.p.ignore)
  val witnessMTurn = not(s.pc == "done" and f == "M" and k == "turn" and s.p.ignore)
  val witnessGId = not(s.pc == "done" and f == "G" and k == "id" and s.p.ignore)
  val witnessGEos = not(s.pc == "done" and f == "G" and k == "eos" and not(s.p.ignore))
  val witnessGEosIgnore = not(s.pc == "done" and f == "G" and k == "eos" and s.p.ignore)
  val witnessGTurn = not(s.pc == "done" and f == "G" and k == "turn" and s.p.ignore)
  val witnessMInline = not(s.pc == "done" and f == "M" and k == "inline" and s.p.ignore == false)
  val witnessMInlineIgnore = not(s.pc == "done" and f == "M" and k == "inline" and s.p.ignore == true)
  val witnessGInline = not(s.pc == "done" and f == "G" and k == "inline" and s.p.ignore == false)
  val witnessGInlineIgnore = not(s.pc == "done" and f == "G" and k == "inline" and s.p.ignore == true)
}
