// Crucible 65933a2. Paths below start at rust/crucible-server/src unless they name crucible-chat.
module responsesApiStream {
  pure val PROMPT = 5
  pure val ROOM = 10
  pure val INTERRUPTS = Set("drop", "cancel", "error")
  // responses_api.rs:124-147. Crucible keeps no conversation state and does not truncate the input.
  pure val REFUSED = Set("previous_response_id", "conversation", "prompt", "store", "background", "truncation")
  type Plan = { profile: str, inputs: List[str] }
  pure def plan(p: str, xs: List[str]): Plan = { profile: p, inputs: xs }
  pure val THOUGHTS = Set([], ["think"], ["think", "think"], ["space"], ["space", "think"], ["think", "space"])
  // Inputs are token classes, not wire events. A plan without eos ends at the token limit.
  pure val ANSWERS = Set(["eos"], ["text", "eos"], ["text", "text", "eos"], ["call", "eos"], ["text", "call", "eos"],
    ["call", "call2", "eos"], ["call", "text", "call2", "eos"], ["text", "call", "text", "eos"],
    [], ["text"], ["call"], ["text", "call"], ["call", "text"], ["call", "call2"], ["call", "text", "call2"])
  pure val STRICT = Set(["head", "arg", "tail", "eos"], ["head", "arg", "tail"], ["head", "eos"], ["head", "arg", "eos"],
    ["head"], ["head", "arg"])
  pure val REOPENED = Set(["text", "begin", "think", "close", "text", "eos"], ["text", "begin", "think"],
    ["begin", "think", "close", "text", "begin", "think", "close", "text", "eos"],
    ["begin", "think", "close", "text", "begin", "think"], ["begin", "think", "close", "text", "text"])
  pure def plans(p: str, xs: Set[List[str]]): Set[Plan] = xs.map(x => plan(p, x))
  pure val PLANS = plans("plain", tuples(THOUGHTS, ANSWERS).map(t => t._1.append("end").concat(t._2)))
    .union(plans("plain", Set(["eos"], ["think"], ["think", "eos"], ["think", "space"])))
    .union(plans("strict", tuples(Set(["end"], ["think", "end"], ["end", "text"]), STRICT).map(t => t._1.concat(t._2))))
    .union(plans("native", REOPENED.union(Set(["begin", "blank"], ["begin", "think", "close", "text", "begin", "blank"],
      ["begin", "think", "close", "text", "begin", "blank", "close", "text", "eos"], ["text", "begin", "blank", "think"],
      ["text", "mark", "name", "args", "body"], ["begin", "think", "close", "text", "mark", "name", "args", "body", "eos"]))))
    .union(plans("inkling", REOPENED.union(TAGGED))).union(plans("muse", REOPENED.union(TAGGED)))
  pure val TAGGED = Set(["text", "call", "eos"], ["begin", "think", "close", "text", "call"])
  pure val THOUGHT = Set("think", "space")
  pure def has(xs: List[str], x: str): bool = xs.indices().exists(i => xs[i] == x)
  pure def limit(q: Plan): int = if (has(q.inputs, "eos")) ROOM else q.inputs.length()
  pure def cached(p: str): int = if (Set("strict", "muse").contains(p)) 0 else if (p == "native") PROMPT else 2

  type Item = { kind: str, pieces: List[str], status: str }
  type Slot = { kind: str, pieces: List[str], status: str, stage: str }
  type Frame = { event: str, seq: int, index: int, item: Item }
  type Usage = { input: int, cached: int, output: int, reasoning: int, fallback: bool }
  type Result = { status: str, reason: str, items: List[Item], usage: Usage }
  type Whole = { text: List[str], thought: List[str], sites: List[{ text: int, thought: int }], calls: List[{ at: int, name: str }] }
  type State = { pc: str, p: Plan, pos: int, tokens: List[str], thoughts: int, faults: bool, listed: bool, submitted: bool,
    headers: bool, started: bool, seq: int, frames: List[Frame], slots: List[Slot], reasoning: int, message: int, whole: Whole,
    sse: Result, json: Result, status: int, fault: str, cause: str, beforeFault: int }
  var s: State
  pure val none: Item = { kind: "", pieces: [], status: "" }
  pure val empty: Result = { status: "", reason: "", items: [],
    usage: { input: 0, cached: 0, output: 0, reasoning: 0, fallback: false } }
  // responses_api.rs:1009-1036; response.rs:278-389. Both projections begin before submission.
  action init = s' = { pc: "new", p: plan("", []), pos: 0, tokens: [], thoughts: 0, faults: false, listed: false, submitted: false,
    headers: false, started: false, seq: 0, frames: [], slots: [], reasoning: -1, message: -1,
    whole: { text: [], thought: [], sites: [], calls: [] }, sse: empty, json: empty, status: 0, fault: "", cause: "", beforeFault: 0 }
  // responses_api.rs:106-168,1471-1473; handler.rs:836-840. A refused field ends the request before it is in the list.
  action refuse(input: Plan): bool = s' = { ...s, cause: "refused", fault: input.inputs[0], pc: "done", status: 400 }
  // responses_api.rs:716-778; handler/requests.rs:158-178. The valid request fixes both modes.
  action request(input: Plan, allow: bool): bool = s' = { ...s, p: input, faults: allow, listed: true, pc: "submit" }
  // handler.rs:935-950. Only plain SSE sends headers before the first engine read.
  action admit = all { s.pc == "submit", s' = { ...s, submitted: true, headers: s.p.profile != "strict", pc: "live" } }

  // responses_api.rs:968-973,1127-1133. Each event takes the next number.
  pure def emit(q: State, event: str, i: int, x: Item): State =
    { ...q, frames: q.frames.append({ event: event, seq: q.seq, index: i, item: x }), seq: q.seq + 1 }
  // responses_api.rs:1136-1148; response.rs:485-495. The role chunk comes with the first token.
  pure def start(q: State): State = if (q.started) q else {
    val created = emit({ ...q, headers: true, started: true }, "created", -1, none)
    emit(created, "in_progress", -1, none)
  }
  // responses_api.rs:1151-1176. A call has no content part.
  pure def openItem(q: State, k: str): State = {
    val i = q.slots.length()
    val slot = { kind: k, pieces: [], status: "in_progress", stage: "open" }
    val held = { ...q, slots: q.slots.append(slot), reasoning: if (k == "reasoning") i else q.reasoning,
      message: if (k == "message") i else q.message }
    val added = emit(held, "item.added", i, { kind: k, pieces: [], status: "in_progress" })
    if (k == "call") added else emit(added, "part.added", i, { kind: k, pieces: [], status: "" })
  }
  // responses_api.rs:1214-1279. The done events repeat the joined deltas.
  pure def emitClosed(q: State, i: int): State = {
    val x = q.slots[i]
    val shown: Item = { kind: x.kind, pieces: x.pieces, status: "" }
    val shut = { ...q, slots: q.slots.replaceAt(i, { ...x, stage: "closed" }), reasoning: if (q.reasoning == i) -1 else q.reasoning,
      message: if (q.message == i) -1 else q.message }
    val data = emit(shut, "data.done", i, shown)
    val part = if (x.kind == "call") data else emit(data, "part.done", i, shown)
    emit(part, "item.done", i, { ...shown, status: x.status })
  }
  // responses_api.rs:1191-1211. A close waits for each lower item, so an open call holds back the items after it.
  pure def flush(q: State): State = range(0, q.slots.length()).foldl({ q: q, go: true }, (r, i) => {
    val stage = r.q.slots[i].stage
    if (stage == "pending" and r.go) { q: emitClosed(r.q, i), go: true } else { q: r.q, go: r.go and stage == "closed" }
  }).q
  pure def close(q: State, i: int, status: str): State = {
    val x = q.slots[i]
    if (x.stage != "open") q else flush({ ...q, slots: q.slots.replaceAt(i, { ...x, status: status, stage: "pending" }) })
  }
  // responses_api.rs:1179-1188,1282-1293. A new item first closes the open thought or message.
  pure def closeText(q: State): State = range(0, q.slots.length()).foldl(q, (r, i) =>
    if (i == q.reasoning or i == q.message) close({ ...r, reasoning: -1, message: -1 }, i, "completed") else r)
  // responses_api.rs:1296-1308.
  pure def delta(q: State, i: int, x: str): State = {
    val slot = q.slots[i]
    val grown = { ...q, slots: q.slots.replaceAt(i, { ...slot, pieces: slot.pieces.append(x) }) }
    emit(grown, "delta", i, { kind: slot.kind, pieces: [x], status: "" })
  }
  pure def write(q: State, k: str, x: str): State = {
    val active = if (k == "reasoning") q.reasoning else q.message
    val reuse = active >= 0
    val ready = if (reuse) q else openItem(closeText(q), k)
    delta(ready, if (reuse) active else ready.slots.length() - 1, x)
  }
  // responses_api.rs:1339-1374. Each call has its own index in these streams.
  pure def fragment(q: State, x: str): State = delta(q, q.slots.length() - 1, x)
  pure def call(q: State, x: str): State = fragment(openItem(closeText(q), "call"), x)
  // response.rs:648-709; response/inkling.rs:22-51; response/muse_glimmer.rs:19-46; crucible-chat/src/tools/stream.rs:227-262,340-348.
  // The strict parser releases four fragments. An ordinary Qwen4 call arrives whole. Native calls wait for the end.
  pure def publish(q: State, x: str): State =
    if (THOUGHT.contains(x)) write(q, "reasoning", x)
    else if (x == "text") write(q, "message", "text")
    else if (x == "call2") call(if (q.message >= 0) write(q, "message", "newline") else q, "call2")
    else if (x == "call" and q.p.profile == "plain") call(q, "call")
    else if (x == "head") call(q, "head")
    else if (x == "arg") fragment(q, "arg")
    else if (x == "tail") fragment(fragment(q, "quote"), "brace")
    else q

  // JSON takes the whole message, not the SSE frames. A site keeps the place of a thought after text.
  // response.rs:653-662,767-778; response/inkling.rs:48; response/muse_glimmer.rs:43.
  pure def collect(w: Whole, p: str, x: str): Whole = {
    val at = w.text.length()
    val known = if (w.sites.length() == 0) at == 0 else w.sites[w.sites.length()-1].text == at
    val open = if (w.calls.length() == 0) at > 0 else at > w.calls[w.calls.length()-1].at
    val marked = if (known) w else { ...w, sites: w.sites.append({ text: at, thought: w.thought.length() }) }
    if (THOUGHT.contains(x)) { ...marked, thought: w.thought.append(x) }
    else if (x == "text") { ...w, text: w.text.append("text") }
    else if (x == "tail" or (x == "call" and p == "plain")) { ...w, calls: w.calls.append({ at: at, name: "call" }) }
    else if (x == "call2") {
      val before = if (open) w.text.append("newline") else w.text
      { ...w, text: before, calls: w.calls.append({ at: before.length(), name: "call2" }) }
    } else w
  }
  // responses_api.rs:1057-1073. Restore the item boundaries of the stream.
  pure def entry(k: str, xs: List[str]): Item = { kind: k, pieces: xs, status: "completed" }
  pure def leading(w: Whole): { items: List[Item], from: int } = {
    val seen = w.sites.foldl({ items: [], text: 0, thought: 0 }, (r, x) => {
      val thought = if (r.thought < x.thought) r.items.append(entry("reasoning", w.thought.slice(r.thought, x.thought))) else r.items
      { items: thought.append(entry("message", w.text.slice(r.text, x.text))), text: x.text, thought: x.thought }
    })
    if (w.thought == []) { items: [], from: 0 }
    else { items: seen.items.append(entry("reasoning", w.thought.slice(seen.thought, w.thought.length()))), from: seen.text }
  }
  // responses_api.rs:1404-1421; wire.rs:143-160.
  pure def output(w: Whole): List[Item] = {
    val first = leading(w)
    val split = w.calls.foldl(first, (r, c) => {
      val before = if (c.at > r.from) r.items.append(entry("message", w.text.slice(r.from, c.at))) else r.items
      { items: before.append(entry("call", [c.name])), from: c.at }
    })
    val rest = w.text.slice(split.from, w.text.length())
    if (rest == []) split.items else split.items.append(entry("message", rest))
  }
  // response.rs:845-1000. At the end, a native parser releases its calls. A call that the end cut becomes text again.
  pure def called(xs: List[str], p: str): bool = if (p == "plain") has(xs, "call") else if (p == "strict") has(xs, "tail")
    else has(xs, "eos") and (has(xs, "call") or has(xs, "body"))
  pure def cutCall(xs: List[str], p: str): bool = (p == "strict" or p == "native") and (has(xs, "head") or has(xs, "body")) and not(called(xs, p))
  pure def release(q: State): State = if (q.p.profile == "native" and has(q.tokens, "body"))
      (if (called(q.tokens, "native")) call(q, "call") else write(q, "message", "source"))
    else if (q.p.profile != "plain" and called(q.tokens, q.p.profile) and has(q.tokens, "call")) call(q, "call") else q
  pure def source(q: State): Whole = {
    val w = q.whole
    val cut = cutCall(q.tokens, q.p.profile)
    if (cut and q.p.profile == "native") { ...w, text: w.text.append("source") }
    else if (cut) { ...w, text: w.text.concat(q.tokens.select(x => x == "head" or x == "arg")) }
    else if (w.calls == [] and called(q.tokens, q.p.profile)) { ...w, calls: [{ at: w.text.length(), name: "call" }] } else w
  }
  // responses_api.rs:937-965. The end cuts only the last item, and it does not cut a call that the parser accepted.
  pure def done(k: str, xs: List[str], last: bool, reason: str, wholeCalls: bool): str = {
    val malformed = k == "call" and xs != [] and not(Set("call", "call2", "brace").contains(xs[xs.length()-1]))
    val cut = last and reason != "" and not(k == "call" and wholeCalls)
    if (malformed or cut) "incomplete" else "completed"
  }
  pure def result(items: List[Item], reason: str, u: Usage): Result =
    { status: if (reason == "") "completed" else "incomplete", reason: reason, items: items, usage: u }
  // responses_api.rs:809-826,1382-1439; response.rs:1002-1148; handler.rs:1102-1116.
  // The request leaves the list before its end goes out. The finish has no further engine read.
  pure def complete(q: State, atLimit: bool): State = {
    val p = q.p.profile
    val calls = called(q.tokens, p)
    val limitReason = if (atLimit) "max_output_tokens" else ""
    val reason = if (not(atLimit) and p == "strict" and cutCall(q.tokens, p)) "content_filter" else limitReason
    val released = release(q)
    val n = released.slots.length()
    val shut = range(0, n).foldl(released, (r, i) =>
      close(r, i, done(r.slots[i].kind, r.slots[i].pieces, i == n - 1, reason, calls)))
    val sent = shut.slots.foldl([], (xs, x) => xs.append({ kind: x.kind, pieces: x.pieces, status: x.status }))
    val whole = output(source(q))
    val items = range(0, whole.length()).foldl([], (xs, i) =>
      xs.append({ ...whole[i], status: done(whole[i].kind, whole[i].pieces, i == whole.length() - 1, limitReason, calls) }))
    val u = { input: PROMPT, cached: cached(p), output: q.tokens.length(), reasoning: q.thoughts, fallback: cutCall(q.tokens, p) }
    val sse = result(sent, reason, u)
    val last = emit(shut, sse.status, -1, none)
    { ...last, pc: "done", listed: false, status: 200, cause: if (atLimit) "limit" else "eos", sse: sse, json: result(items, limitReason, u) }
  }
  // response.rs:648-709; crucible-chat/src/nemochonk/output.rs:294-319. Qwen4 also counts the ID that ends the thought.
  pure def counted(q: State, x: str): int = if (Set("plain", "strict").contains(q.p.profile)) (if (has(q.tokens, "end")) 0 else 1)
    else if (Set("think", "blank").contains(x)) 1 else 0
  // handler.rs:975-1026,1100; response.rs:485-495.
  action token = all {
    s.pc == "live",
    val x = s.p.inputs[s.pos]
    val q = start(s)
    val fed = publish({ ...q, whole: collect(q.whole, q.p.profile, x), tokens: q.tokens.append(x), thoughts: q.thoughts + counted(q, x), pos: q.pos + 1 }, x)
    s' = { ...fed, pc: if (x == "eos" or fed.pos == limit(s.p)) "eof" else "live" },
  }
  // handler.rs:984-988,1102-1110; service.rs:295-323.
  action finish = all { s.pc == "eof", s' = complete(s, not(has(s.tokens, "eos"))) }
  // handler.rs:738-763; handler/requests.rs:186-209; active_requests.rs:158-170; responses_api.rs:781-792,1443-1456.
  // A closed peer gets no frame. An API cancellation gives 499, and an engine fault gives 503.
  action interrupt(how: str): bool = {
    val fault = if (how == "cancel") "request_cancelled" else if (how == "error") "server_error" else ""
    val end = if (s.headers and how != "drop") emit(s, "error", -1, none) else s
    s' = { ...end, pc: "done", listed: false, cause: how, status: if (how == "cancel") 499 else if (how == "error") 503 else 0,
      fault: fault, beforeFault: s.frames.length() }
  }
  // After dispatch, the caller can observe only the same bytes.
  action idle = all { s.pc == "done", s' = s }
  // handler.rs:935-950,1100. Offer a fault at each submit or read, including the last read.
  // The extra copy of each plan without faults makes long successful traces frequent in the simulator.
  action work = any {
    all { s.pc == "new", nondet input = PLANS.union(plans("refused", REFUSED.map(x => [x]))).oneOf()
      { nondet allow = Set(true, false).oneOf() if (input.profile == "refused") refuse(input) else request(input, allow) } },
    admit, token, finish,
    all { s.faults, Set("submit", "live", "eof").contains(s.pc), nondet how = INTERRUPTS.oneOf() interrupt(how) },
  }
  action step = any { work, idle }
  temporal returns = weakFair(work, s) implies eventually(s.pc == "done")

  // An independent client folds the frames. It never reads the slots of the producer.
  type Seen = { items: List[Slot], n: int, finished: int, ends: int, other: List[str], gapless: bool, added: bool, parts: bool,
    deltas: bool, texts: bool, order: bool, tail: bool }
  pure val unseen: Seen = { items: [], n: 0, finished: 0, ends: 0, other: [], gapless: true, added: true, parts: true,
    deltas: true, texts: true, order: true, tail: true }
  pure def observe(b: Seen, f: Frame): Seen = {
    val a = { ...b, n: b.n + 1, gapless: b.gapless and f.seq == b.n, tail: b.tail and b.ends == 0 }
    val e = f.event
    val count = a.items.length()
    if (e == "item.added") {
      val slot = { kind: f.item.kind, pieces: [], status: "", stage: if (f.item.kind == "call") "ready" else "added" }
      { ...a, items: a.items.append(slot), added: a.added and f.index == count and f.item.status == "in_progress" and f.item.pieces == [] }
    } else if (Set("part.added", "delta", "data.done", "part.done", "item.done").contains(e)) {
      if (f.index < 0 or f.index >= count) { ...a, added: false } else {
        val x = a.items[f.index]
        val same = f.item.kind == x.kind
        val text = x.kind != "call"
        val stage = if (e == "part.added") "ready" else if (e == "delta") x.stage else e
        val y = { ...x, stage: stage, status: f.item.status, pieces: if (e == "delta") x.pieces.concat(f.item.pieces) else x.pieces }
        { ...a, items: a.items.replaceAt(f.index, y), finished: if (e == "item.done") a.finished + 1 else a.finished,
          parts: a.parts and (e != "part.added" or (same and text and x.stage == "added" and f.index == count - 1))
            and (e != "part.done" or (same and text and x.stage == "data.done"))
            and (e != "item.done" or x.stage == (if (text) "part.done" else "data.done")),
          deltas: a.deltas and (e != "delta" or (same and x.stage == "ready" and f.index == count - 1)),
          texts: a.texts and (e == "delta" or e == "part.added" or f.item.pieces == x.pieces)
            and (e != "data.done" or (same and x.stage == "ready")),
          order: a.order and (e != "item.done" or f.index == a.finished) }
      }
    } else { ...a, other: a.other.append(e), ends: if (Set("created", "in_progress").contains(e)) a.ends else a.ends + 1 }
  }
  val seen = s.frames.foldl(unseen, (a, f) => observe(a, f))
  val ids = s.tokens
  val p = s.p.profile
  val success = s.pc == "done" and s.status == 200
  val failed = Set("cancel", "error").contains(s.cause)
  val firstEvents = if (s.pos > 0) ["created", "in_progress"] else []
  val interrupted = cutCall(ids, p) and success
  // The items that the output IDs describe. A run of one channel is one item, and a call is always its own item.
  pure def group(xs: List[Item], k: str, x: str): List[Item] = {
    val n = xs.length()
    val same = if (n == 0) false else xs[n-1].kind == k and k != "call"
    if (same) xs.replaceAt(n-1, entry(k, xs[n-1].pieces.append(x))) else xs.append(entry(k, [x]))
  }
  pure def truth(xs: List[str], end: bool): List[Item] = {
    val eos = has(xs, "eos")
    xs.foldl([], (r, x) =>
      if (THOUGHT.contains(x)) group(r, "reasoning", x)
      else if (x == "text") group(r, "message", x)
      else if (x == "call" and (has(xs, "end") or (end and eos))) group(r, "call", x)
      else if (x == "body" and end) (if (eos) group(r, "call", "call") else group(r, "message", "source"))
      else if (x == "call2") group(if (r[r.length()-1].kind == "message") group(r, "message", "newline") else r, "call", x)
      else if (x == "head") group(r, "call", x)
      else if (x == "arg" or x == "tail") r.replaceAt(r.length()-1, entry("call", r[r.length()-1].pieces.concat(
        if (x == "arg") ["arg"] else ["quote", "brace"])))
      else r)
  }
  pure def shape(xs: List[Item]): List[Item] = xs.foldl([], (r, x) => r.append({ kind: x.kind, status: "",
    pieces: if (x.pieces == ["head", "arg", "quote", "brace"]) ["call"] else x.pieces }))
  val client: List[Item] = seen.items.foldl([], (r, x) => r.append({ kind: x.kind, pieces: x.pieces, status: x.status }))

  val sequence = seen.gapless and s.seq == s.frames.length()
  val startOnce = s.started == (s.pos > 0) and seen.other.select(e => Set("created", "in_progress").contains(e)) == firstEvents
    and (if (s.pos == 0) seen.items == [] else s.frames[0].event == "created" and s.frames[1].event == "in_progress")
  val headerBoundary = s.headers == (s.submitted and (p != "strict" or s.pos > 0))
  val itemIndices = seen.added and seen.items.length() == s.slots.length()
  val partBoundary = seen.parts
  val liveDeltas = seen.deltas
  val doneText = seen.texts
  val doneOrder = seen.order
  val terminalOrder = seen.tail and (if (success) seen.finished == seen.items.length() and seen.ends == 1 and
      seen.other == firstEvents.append(if (s.sse.reason == "") "completed" else "incomplete")
    else seen.ends == (if (failed and s.headers) 1 else 0))
  val terminalItems = not(success) or s.sse.items == client
  val streamItems = shape(client) == shape(truth(ids, success))
  val jsonItems = not(success) or interrupted and p == "strict" or shape(s.json.items) == shape(truth(ids, true))
  // The one accepted difference: SSE already sent a part of a strict call, and JSON gives its source as text.
  val cutCallText = not(interrupted and p == "strict") or {
    val n = s.json.items.length()
    val part = s.sse.items[s.sse.items.length()-1]
    and { part.kind == "call", part.status == "incomplete", s.json.items[n-1].kind == "message",
      s.json.items.indices().forall(i => s.json.items[i].kind != "call"),
      s.json.items[n-1].status == (if (s.cause == "limit") "incomplete" else "completed") }
  }
  val resultParity = not(success) or and {
    s.sse.usage == s.json.usage,
    (interrupted and p == "strict") or { s.sse.reason == s.json.reason and s.sse.status == s.json.status and
      shape(s.sse.items) == shape(s.json.items) and s.sse.items.indices().forall(i => s.sse.items[i].status == s.json.items[i].status) },
  }
  val terminalReason = not(success) or and {
    (s.cause == "limit") == (s.sse.reason == "max_output_tokens"),
    (s.cause == "limit") == (s.json.reason == "max_output_tokens"),
    (s.cause != "limit" and interrupted) == (s.sse.reason == "content_filter"),
    s.json.reason != "content_filter",
    Set(s.sse, s.json).forall(r => (r.status == "completed") == (r.reason == "")),
  }
  // An item is incomplete only when the end cut it. A client can run each completed call.
  pure def honest(r: Result): bool = r.items.indices().forall(i => {
    val x = r.items[i]
    val whole = shape([x])[0].pieces == ["call"] or x.pieces == ["call2"]
    x.status == (if (x.kind == "call") (if (whole) "completed" else "incomplete")
      else if (r.reason != "" and i == r.items.length() - 1) "incomplete" else "completed")
  })
  val itemStatus = not(success) or (honest(s.sse) and honest(s.json))
  val callTiming = p != "strict" or seen.items.select(x => x.kind == "call") == [] and not(has(ids, "head")) or {
    val calls = seen.items.select(x => x.kind == "call")
    if (calls.length() != 1) false else calls[0].pieces ==
      (if (has(ids, "tail")) ["head", "arg", "quote", "brace"] else if (has(ids, "arg")) ["head", "arg"] else ["head"])
  }
  pure def thoughtIds(xs: List[str], q: str): int = if (q != "plain" and q != "strict") xs.select(x => x == "think" or x == "blank").length()
    else if (not(has(xs, "end"))) xs.length() else 1 + xs.select(x => THOUGHT.contains(x)).length()
  val usage = not(success) or s.sse.usage == { input: PROMPT, cached: cached(p), output: ids.length(), reasoning: thoughtIds(ids, p), fallback: interrupted }
  val errorTerminal = not(failed) or and {
    s.sse == empty, s.json == empty,
    s.frames.length() == s.beforeFault + (if (s.headers) 1 else 0),
    if (s.cause == "cancel") s.status == 499 and s.fault == "request_cancelled" else s.status == 503 and s.fault == "server_error",
    if (s.headers) s.frames[s.frames.length()-1].event == "error" else s.frames == [],
  }
  val dropSilent = s.cause != "drop" or (s.status == 0 and s.frames.length() == s.beforeFault and seen.ends == 0 and s.fault == "")
  val stateless = not(REFUSED.contains(s.fault)) or (s.pc == "done" and s.status == 400 and not(s.submitted) and s.frames == [] and ids == [])
  val cleanup = s.listed == Set("submit", "live", "eof").contains(s.pc)

  val witnessLateThoughtInkling = not(success and p == "inkling" and ids == ["text", "begin", "think"])
  val witnessLateThoughtMuse = not(success and p == "muse" and ids == ["text", "begin", "think"])
  val witnessLateThoughtNative = not(success and p == "native" and ids == ["text", "begin", "think"])
  val witnessReopenInkling = not(success and p == "inkling" and ids == ["begin", "think", "close", "text", "begin", "think", "close", "text", "eos"])
  val witnessReopenMuse = not(success and p == "muse" and ids == ["begin", "think", "close", "text", "begin", "think", "close", "text", "eos"])
  val witnessReopenNative = not(success and p == "native" and ids == ["begin", "think", "close", "text", "begin", "think", "close", "text", "eos"])
  val witnessSpace = not(success and p == "plain" and ids == ["space", "end", "eos"])
  val witnessSpaceBefore = not(success and p == "plain" and ids == ["space", "think", "end", "text", "eos"])
  val witnessSpaceAfter = not(success and p == "plain" and ids == ["think", "space", "end", "text", "eos"])
  val witnessSpaceLimit = not(success and p == "plain" and ids == ["think", "space"])
  val witnessCallLimit = not(success and p == "plain" and ids == ["end", "call"])
  val witnessCallsLimit = not(success and p == "plain" and ids == ["think", "end", "call", "call2"])
  val witnessCallTextLimit = not(success and p == "plain" and ids == ["end", "call", "text"])
  val witnessStrictCallLimit = not(success and p == "strict" and ids == ["end", "head", "arg", "tail"])
  val witnessBlankLast = not(success and p == "native" and ids == ["begin", "think", "close", "text", "begin", "blank"])
  val witnessBlankMiddle = not(success and p == "native" and ids == ["begin", "think", "close", "text", "begin", "blank", "close", "text", "eos"])
  val witnessBlankOnly = not(success and p == "native" and ids == ["begin", "blank"])
  val witnessBlankFirst = not(success and p == "native" and ids == ["text", "begin", "blank", "think"])
  val witnessPending = not(success and p == "plain" and ids == ["end", "call", "text", "call2", "eos"])
  val witnessPendingText = not(success and p == "plain" and ids == ["think", "end", "text", "call", "text", "eos"])
  val witnessStrictCall = not(success and p == "strict" and ids == ["think", "end", "head", "arg", "tail", "eos"])
  val witnessStrictCutLimit = not(success and p == "strict" and ids == ["end", "text", "head", "arg"])
  val witnessStrictCutEos = not(success and p == "strict" and ids == ["end", "text", "head", "arg", "eos"])
  val witnessStrictCutHead = not(success and p == "strict" and ids == ["end", "head", "eos"])
  val witnessNativeSource = not(success and p == "native" and ids == ["text", "mark", "name", "args", "body"])
  val witnessNativeCall = not(success and p == "native" and ids == ["begin", "think", "close", "text", "mark", "name", "args", "body", "eos"])
  val witnessInklingCall = not(success and p == "inkling" and ids == ["text", "call", "eos"])
  val witnessMuseCall = not(success and p == "muse" and ids == ["text", "call", "eos"])
  val witnessInklingHeld = not(success and p == "inkling" and ids == ["begin", "think", "close", "text", "call"])
  val witnessMuseHeld = not(success and p == "muse" and ids == ["begin", "think", "close", "text", "call"])
  val witnessEmpty = not(success and p == "plain" and ids == ["eos"])
  val witnessEmptyLimit = not(success and p == "plain" and ids == ["end"])
  val witnessThoughtLimit = not(success and p == "plain" and ids == ["think"])
  val witnessRefusedPreviousResponseId = not(s.fault == "previous_response_id")
  val witnessRefusedConversation = not(s.fault == "conversation")
  val witnessRefusedPrompt = not(s.fault == "prompt")
  val witnessRefusedStore = not(s.fault == "store")
  val witnessRefusedBackground = not(s.fault == "background")
  val witnessRefusedTruncation = not(s.fault == "truncation")
  val witnessCancelSubmit = not(s.cause == "cancel" and not(s.submitted))
  val witnessCancelHeaders = not(s.cause == "cancel" and s.headers and not(s.started))
  val witnessCancelStrict = not(s.cause == "cancel" and s.submitted and not(s.headers))
  val witnessCancelThought = not(s.cause == "cancel" and s.reasoning >= 0)
  val witnessCancelText = not(s.cause == "cancel" and s.message >= 0)
  val witnessCancelCall = not(s.cause == "cancel" and p == "strict" and has(ids, "arg") and not(has(ids, "tail")))
  val witnessCancelPending = not(s.cause == "cancel" and has(ids, "call") and s.message >= 0)
  val witnessCancelFinish = not(s.cause == "cancel" and has(ids, "eos"))
  val witnessDropSubmit = not(s.cause == "drop" and not(s.submitted))
  val witnessDropHeaders = not(s.cause == "drop" and s.headers and not(s.started))
  val witnessDropStrict = not(s.cause == "drop" and s.submitted and not(s.headers))
  val witnessDropThought = not(s.cause == "drop" and s.reasoning >= 0)
  val witnessDropText = not(s.cause == "drop" and s.message >= 0)
  val witnessDropCall = not(s.cause == "drop" and p == "strict" and has(ids, "arg") and not(has(ids, "tail")))
  val witnessDropPending = not(s.cause == "drop" and has(ids, "call") and s.message >= 0)
  val witnessDropFinish = not(s.cause == "drop" and has(ids, "eos"))
  val witnessErrorSubmit = not(s.cause == "error" and not(s.submitted))
  val witnessErrorHeaders = not(s.cause == "error" and s.headers and not(s.started))
  val witnessErrorStrict = not(s.cause == "error" and s.submitted and not(s.headers))
  val witnessErrorThought = not(s.cause == "error" and s.reasoning >= 0)
  val witnessErrorText = not(s.cause == "error" and s.message >= 0)
  val witnessErrorCall = not(s.cause == "error" and p == "strict" and has(ids, "arg") and not(has(ids, "tail")))
  val witnessErrorPending = not(s.cause == "error" and has(ids, "call") and s.message >= 0)
  val witnessErrorFinish = not(s.cause == "error" and has(ids, "eos"))
}
