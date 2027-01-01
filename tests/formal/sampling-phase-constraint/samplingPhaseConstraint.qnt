// Sampling phases, penalty history and constraint state of one request over speculative passes.
// S = engine/runtime/sampling.h, P = engine/runtime/sampling_penalty.h, C = engine/runtime/constraint.h,
// F = engine/runtime/constraint_forced.h, D = engine/runtime/draft_stop.h. Callers of these headers, all in engine/serve:
// BA = batch_spec_accept.h, BP = batch_spec_propose.h, BD = batch_spec_decoder.h, BO = batch_session_open.h.
// One transition is one header call, or one verify row of AcceptRows (C:599-649) and MatchAcceptPhased (P:768-800).
// Promise: a request emits the same tokens with drafts and without drafts, and a grammar never emits a refused token.
module samplingPhaseConstraint {
  // Bounds
  pure val DRAFTS = 2       // the most drafts in one pass (kConstraintRollback, C:29, is 32)

  // Tokens. The replay maps them to real IDs in the same order, so a tie goes to the same token.
  pure val EOS = 1          // the grammar stop
  pure val TS = 2           // think start
  pure val TE = 3           // think end
  pure val CS = 4           // call start, also the tool delimiter of a one-token configuration
  pure val CE = 5           // call end
  pure val X = 6            // call argument
  pure val A = 7            // text
  pure val B = 8            // text
  pure val TOKS = [EOS, TS, TE, CS, CE, X, A, B]
  pure val TOK = Set(EOS, TS, TE, CS, CE, X, A, B)

  // The fix of finding F1: Accept opens a thought call only when the mask holds the call start. false is commit 2c66375.
  pure val FIX_CALL_START = true
  // The fix of finding F2: a call start that the call grammar refuses is text of the thought. false is commit a960ec7.
  pure val FIX_CALL_TEXT = true

  // Penalties in quarter logits. dry is the penalty of a match of one token, and it doubles for each longer match.
  type Opt = { presence: int, frequency: int, halve: bool, dry: int }
  pure val NEUTRAL: Opt = { presence: 0, frequency: 0, halve: false, dry: 0 }
  pure val DRY: Opt = { presence: 0, frequency: 0, halve: false, dry: 40 }
  pure val BASE: Opt = { presence: 8, frequency: 4, halve: true, dry: 0 }
  pure val DRY_CAP = 48

  // One request. grammar "": no constraint. optional: the thought starts only with TS (think_start_, C:88). calls: OnlyCalls
  // (C:99). text: the mask of a mandatory answer (text_mask_, C:90), empty without one. first: think_min_token_ (C:89).
  // routed: the thought has its own router (S:186). open and close: the tool delimiters. say: the tokens that the model
  // can want or draft. limit: max_tokens.
  type Config = {
    grammar: str, think: bool, optional: bool, calls: bool, text: Set[int], first: int, routed: bool,
    open: List[int], close: List[int], openEnds: bool, thinkEnds: bool, tool: bool,
    thinking: Opt, output: Opt, call: Opt, say: Set[int], limit: int,
  }
  pure val PLAIN: Config = {
    grammar: "", think: true, optional: false, calls: false, text: Set(), first: 0, routed: true,
    open: [CS], close: [CE], openEnds: true, thinkEnds: true, tool: true,
    thinking: DRY, output: BASE, call: NEUTRAL, say: Set(TE, CS, CE, A, B), limit: 4,
  }
  pure val FAMILIES = Set("plain", "long", "armed", "reason", "optional", "calls", "first", "answer", "both", "object")
  pure def config(family: str): Config =
    if (family == "plain") PLAIN
    // Delimiters of several tokens, with a repeated first token.
    else if (family == "long") { ...PLAIN, open: [A, A, B], close: [B, A], thinking: NEUTRAL, say: Set(TE, A, B), limit: 6 }
    else if (family == "armed") { ...PLAIN, grammar: "answer", think: false, routed: false, say: Set(X, A, B), limit: 5 }
    else if (family == "reason")
      { ...PLAIN, grammar: "answer", first: X, tool: false, openEnds: false, thinking: NEUTRAL, say: Set(TE, X, A, B), limit: 5 }
    else if (family == "optional") { ...PLAIN, grammar: "answer", optional: true, tool: false, openEnds: false, say: Set(TS, TE, A, X), limit: 5 }
    else if (family == "calls") { ...PLAIN, grammar: "calls", calls: true, say: Set(EOS, TS, TE, CS, X, A), limit: 5 }
    else if (family == "first") { ...PLAIN, grammar: "calls", calls: true, optional: true, routed: false, say: Set(TS, TE, CS, X), limit: 5 }
    else if (family == "answer")
      { ...PLAIN, grammar: "suffix", text: Set(X, A, B), tool: false, openEnds: false, output: NEUTRAL, say: Set(EOS, TE, CS, A, B), limit: 5 }
    else if (family == "both") { ...PLAIN, grammar: "calls", calls: true, text: Set(X, A, B), say: Set(TE, CS, A), limit: 4 }
    // An implicit constraint whose grammar has no calls. Only a raw engine request can have it.
    else { ...PLAIN, grammar: "answer", calls: true, tool: false, openEnds: false, say: Set(TS, TE, CS, A), limit: 4 }

  // The toy grammars. The replay has the same table behind the GrammarState interface (C:50-61). A state is a number.
  pure val NO = -1
  pure val DONE = 9
  pure def follow(grammar: str, s: int, t: int): int =
    if (grammar == "answer") {
      // A, then one of three branches. The branch of X has no legal token. The others end in a forced run.
      if (s == 0) { if (t == A) 1 else NO }
      else if (s == 1) { if (t == A) 2 else if (t == B) 3 else if (t == X) 4 else NO }
      else if (s == 2) { if (t == B) 3 else NO }
      else if (s == 3) { if (t == EOS) DONE else NO }
      else NO
    } else if (grammar == "suffix") {
      // Text until the marker B, then the stop. The grammar takes CS as text, and only the text mask refuses it.
      if (s == 0) { if (t == B) 1 else if (Set(CS, X, A).contains(t)) 0 else NO }
      else if (s == 1) { if (t == EOS) DONE else if (t == A) 0 else NO }
      else NO
    } else {
      // Text with calls: CS, a counted repeat X{1,2}, then CE.
      if (s == 0) { if (t == CS) 1 else if (Set(X, A, B).contains(t)) 0 else if (t == EOS) DONE else NO }
      else if (s == 1) { if (t == X) 2 else NO }
      else if (s == 2) { if (t == X) 3 else if (t == CE) 0 else NO }
      else if (s == 3) { if (t == CE) 0 else NO }
      else NO
    }
  pure def grammarMask(grammar: str, s: int): Set[int] = TOK.filter(t => follow(grammar, s, t) != NO)

  // ---- The reference: what each token sequence means, from its start and without a rollback. ----
  type Meaning = { ok: bool, at: str, g: int, call: int, called: bool, tokens: int }
  pure def startOf(k: Config, answering: bool): Meaning = {
    ok: true, at: if (not(k.think) or answering) "answer" else if (k.optional) "pending" else "thought",
    g: 0, call: 0, called: false, tokens: 0,
  }
  pure def visible(k: Config, legal: Set[int]): Set[int] =
    if (k.text == Set()) legal else legal.filter(t => t == EOS or k.text.contains(t))
  pure def meaningLegal(k: Config, m: Meaning): Set[int] =
    if (m.at == "thought")
      Set(TE).union(if (k.text != Set()) k.text else if (k.calls) TOK else TOK.filter(t => t >= k.first))
    else if (m.at == "call") { if (m.call == DONE) Set() else Set(TE).union(grammarMask(k.grammar, m.call)) }
    else if (m.g == DONE) Set()
    else visible(k, grammarMask(k.grammar, m.g)).union(
      if (m.at == "pending" or (k.calls and not(m.called))) Set(TS) else Set())
  pure def meaningStep(k: Config, m: Meaning, t: int): Meaning =
    if (not(meaningLegal(k, m).contains(t))) { ...m, ok: false }
    else if (m.at == "thought") {
      if (t == TE) { ...m, at: "answer" }
      else if (k.calls and t == CS and follow(k.grammar, 0, t) != NO) { ...m, at: "call", call: follow(k.grammar, 0, t), tokens: m.tokens + 1 }
      else m
    }
    else if (m.at == "call") { if (t == TE) { ...m, at: "answer" } else { ...m, call: follow(k.grammar, m.call, t), tokens: m.tokens + 1 } }
    else if (t == TS) { ...m, at: "thought" }
    else { ...m, at: "answer", g: follow(k.grammar, m.g, t), called: m.called or (k.calls and t == CS), tokens: m.tokens + 1 }
  pure def meaning(k: Config, answering: bool, toks: List[int]): Meaning =
    toks.foldl(startOf(k, answering), (m, t) => meaningStep(k, m, t))

  // The phase of a sequence: the tokens since the last change of phase, compared with the whole delimiter.
  type Span = { p: str, since: List[int], n: int }
  pure def endsWith(toks: List[int], part: List[int]): bool =
    toks.length() >= part.length() and
    part.indices().forall(i => toks[toks.length() - part.length() + i] == part[i])
  pure def delimiter(k: Config, p: str): List[int] =
    if (p == "call") k.close else if (if (p == "thinking") k.openEnds else k.tool) k.open else []
  pure def spanStep(k: Config, s: Span, t: int): Span = {
    // The backend of an optional thought: a first token that is not TS has no thought (nemochonk_backend.h:1315-1324).
    val p = if (k.optional and s.n == 0 and s.p == "thinking" and t != TS) "output" else s.p
    val since = s.since.append(t)
    val d = delimiter(k, p)
    if (t == TE and (p == "thinking" or (p == "call" and k.thinkEnds))) { p: "output", since: [], n: s.n + 1 }
    else if (d.length() > 0 and endsWith(since, d))
      { p: if (p != "call" and k.tool) "call" else "output", since: [], n: s.n + 1 }
    else { p: p, since: since, n: s.n + 1 }
  }
  pure def spanOf(k: Config, answering: bool, toks: List[int]): Span =
    toks.foldl({ p: if (k.think and not(answering)) "thinking" else "output", since: [], n: 0 }, (s, t) => spanStep(k, s, t))
  pure def heldPart(k: Config, s: Span): int = {
    val d = delimiter(k, s.p)
    1.to(2).filter(n => n < d.length() and endsWith(s.since, d.slice(0, n))).fold(0, (a, b) => if (a > b) a else b)
  }

  // ---- Penalties ----
  type History = { prompt: Set[int], seq: List[int] }
  pure def count(seq: List[int], t: int): int = seq.foldl(0, (n, u) => if (u == t) n + 1 else n)
  // The longest context that t followed before (ComputeDryMatches, P:210-263, with dry_allowed_length 1).
  pure def repeats(seq: List[int], t: int): int = {
    val n = seq.length()
    range(0, n - 1).foldl(0, (best, j) =>
      if (seq[j + 1] != t) best
      else {
        val k = range(0, j + 1).foldl({ n: 0, go: true }, (r, i) =>
          if (r.go and seq[j - i] == seq[n - 1 - i]) { ...r, n: r.n + 1 } else { ...r, go: false })
        if (k.n > best) k.n else best
      })
  }
  pure def dryPenalty(o: Opt, seq: List[int], t: int): int = {
    val k = if (o.dry == 0) 0 else repeats(seq, t)
    val raw = o.dry * 2^(if (k > 0) k - 1 else 0)
    if (k == 0) 0 else if (raw > DRY_CAP) DRY_CAP else raw
  }
  // The row of the model: the wanted token first, then the higher tokens first.
  pure def raw(want: int, t: int): int = if (t == want) 54 else 2 + 2 * t
  pure def score(o: Opt, h: History, want: int, t: int): int = {
    val n = count(h.seq, t)
    val r = if (o.halve and (n > 0 or h.prompt.contains(t))) raw(want, t) / 2 else raw(want, t)
    (if (n > 0) r - o.frequency * n - o.presence else r) - dryPenalty(o, h.seq, t)
  }
  // The highest score, and the lower token of two equal scores. 0: no token.
  pure def best(o: Opt, h: History, want: int, legal: Set[int]): int =
    TOKS.foldl({ t: 0, v: 0 }, (b, t) =>
      if (not(legal.contains(t))) b
      else {
        val v = score(o, h, want, t)
        if (b.t == 0 or v > b.v) { t: t, v: v } else b
      }).t
  pure def options(k: Config, p: str): Opt = if (p == "thinking") k.thinking else if (p == "call") k.call else k.output

  // ---- The code: phases ----
  type Cursor = { p: str, m: int }
  // NextDelimiter (S:111-115).
  pure def nextDelimiter(k: Config, p: str): List[int] =
    if (p == "call") k.close
    else if (if (p == "thinking") k.openEnds else k.tool) k.open else []
  // The longest shorter match that is also a suffix of the matched part (S:127-137).
  pure def shorter(d: List[int], m: int): int =
    1.to(2).filter(c => c < m and range(0, c).foldl(true, (ok, i) => ok and d[i] == d[m - c + i]))
      .fold(0, (a, b) => if (a > b) a else b)
  // AdvanceMatch (S:124-140).
  pure def advance(d: List[int], m: int, t: int): int = {
    val held = range(0, 3).foldl(m, (n, _) =>
      if (n > 0 and (n >= d.length() or d[n] != t))
        shorter(d, n)
      else n)
    if (held < d.length() and d[held] == t) held + 1 else held
  }
  // Step (S:141-152).
  pure def phaseStep(k: Config, s: Cursor, t: int): Cursor = {
    val d = nextDelimiter(k, s.p)
    if (t == TE and (s.p == "thinking" or (s.p == "call" and k.thinkEnds)))
      { p: "output", m: 0 }
    else if (d.length() == 0) { p: s.p, m: 0 }
    else {
      val m = advance(d, s.m, t)
      if (m < d.length()) { p: s.p, m: m }
      else { p: if (s.p != "call" and k.tool) "call" else "output", m: 0 }
    }
  }
  // Active (S:153-157): the thinking and the tool options, and the base options for the output.
  pure def active(k: Config, p: str): Opt =
    if (p == "thinking") k.thinking
    else if (p == "call") k.call
    else k.output
  // CompletesDelimiter (S:178-181): the drafts can hold the last part of a delimiter that the output started.
  pure def completes(d: List[int], drafts: List[int], i: int): bool = {
    val seen = if (i + 1 < d.length()) i + 1 else d.length()
    seen > 0 and range(0, seen).foldl(true, (ok, j) => ok and d[d.length() - seen + j] == drafts[i + 1 - seen + j])
  }
  // LimitDrafts (S:184-193).
  pure def limitDrafts(k: Config, drafts: List[int], p: str): List[int] =
    if (not(k.routed) or p != "thinking") drafts
    else {
      val d = nextDelimiter(k, p)
      val keep = drafts.indices().fold(drafts.length(), (n, i) =>
        if (i < n and (drafts[i] == TE or completes(d, drafts, i))) i else n)
      drafts.slice(0, keep)
    }

  // ---- The code: constraint ----
  // ph: Phase (C:286). hist: the kinds of history_ (C:287-288). g: grammar_. calls: thought_calls_, the last one is open.
  // opened: call_tokens_. tokens: counts.tokens.
  type Constraint = { ph: str, hist: List[str], g: List[int], calls: List[List[int]], opened: int, tokens: int, dead: bool }
  type Taken = { ok: bool, c: Constraint }
  pure def newConstraint(k: Config, answering: bool): Constraint = {
    ph: if (not(k.think) or answering) "armed" else if (k.optional) "pending" else "think",
    hist: [], g: [0], calls: [], opened: 0, tokens: 0, dead: false,
  }
  pure def last(s: List[int]): int = s[s.length() - 1]
  pure def lastCall(c: Constraint): List[int] = c.calls[c.calls.length() - 1]
  pure def withLastCall(c: Constraint, s: List[int]): List[List[int]] = c.calls.replaceAt(c.calls.length() - 1, s)
  pure def terminated(c: Constraint): bool =  // C:124-127
    if (c.ph == "armed") last(c.g) == DONE else c.ph == "call" and last(lastCall(c)) == DONE
  pure def allowsReasoning(k: Config, t: int): bool =  // C:267-270
    t == TE or (if (k.text != Set()) k.text.contains(t) else k.calls or t >= k.first)
  pure def reopens(k: Config, c: Constraint, t: int): bool =  // C:271-274
    k.calls and c.ph == "armed" and c.opened == 0 and t == TS and last(c.g) != DONE
  // AcceptGrammar (C:259-266) and the history entry of its caller.
  pure def acceptGrammar(k: Config, c: Constraint, t: int, kind: str): Taken = {
    val hidden = k.text != Set() and t != EOS and not(k.text.contains(t))
    val taken = if (last(c.g) == DONE) NO else follow(k.grammar, last(c.g), t)
    if (hidden) { ok: false, c: c }
    else if (taken == NO) { ok: false, c: c }
    else {
      ok: true,
      c: {
        ...c, ph: "armed", g: c.g.append(taken), hist: c.hist.append(kind), tokens: c.tokens + 1,
        opened: if (k.calls and (c.opened > 0 or t == CS)) c.opened + 1 else c.opened,
      },
    }
  }
  // Accept (C:132-167).
  pure def accept(k: Config, c: Constraint, t: int): Taken =
    if (c.ph == "pending") {
      if (t == TS) { ok: true, c: { ...c, ph: "think", hist: c.hist.append("enterThink") } }
      else acceptGrammar(k, c, t, "enterGrammar")
    }
    else if (c.ph == "think") {
      if (t == TE) { ok: true, c: { ...c, ph: "armed", hist: c.hist.append("arm") } }
      // OpenThoughtCall (C:275-285).
      else if (k.calls and t == CS and (not(FIX_CALL_START) or allowsReasoning(k, t)) and follow(k.grammar, 0, t) == NO and not(FIX_CALL_TEXT))
        { ok: false, c: c }
      else if (k.calls and t == CS and (not(FIX_CALL_START) or allowsReasoning(k, t)) and follow(k.grammar, 0, t) != NO)
        { ok: true, c: { ...c, ph: "call", calls: c.calls.append([0, follow(k.grammar, 0, t)]), hist: c.hist.append("openCall"), tokens: c.tokens + 1 } }
      else if (not(allowsReasoning(k, t))) { ok: false, c: c }
      else { ok: true, c: { ...c, hist: c.hist.append("free") } }
    }
    else if (c.ph == "call") {
      val s = lastCall(c)
      if (last(s) == DONE) { ok: false, c: c }
      else if (t == TE) { ok: true, c: { ...c, ph: "armed", hist: c.hist.append("dropCall") } }
      else if (follow(k.grammar, last(s), t) == NO) { ok: false, c: c }
      else { ok: true, c: { ...c, calls: withLastCall(c, s.append(follow(k.grammar, last(s), t))), hist: c.hist.append("callToken"), tokens: c.tokens + 1 } }
    }
    else if (reopens(k, c, t)) { ok: true, c: { ...c, ph: "think", hist: c.hist.append("reopen") } }
    else acceptGrammar(k, c, t, "grammar")
  // Rollback (C:175-208): one pass over the history, then one rollback of each grammar state.
  type Undo = { c: Constraint, grammar: int, call: int }
  pure def undoOne(u: Undo): Undo = {
    val c = u.c
    val kind = c.hist[c.hist.length() - 1]
    val h = { ...c, hist: c.hist.slice(0, c.hist.length() - 1) }
    if (kind == "grammar" or kind == "enterGrammar") {
      ...u, grammar: u.grammar + 1,
      c: {
        ...h, tokens: c.tokens - 1,
        opened: if (c.opened > 0) c.opened - 1 else 0,
        ph: if (kind == "enterGrammar") "pending" else c.ph,
      },
    }
    else if (kind == "arm") { ...u, c: { ...h, ph: "think" } }
    else if (kind == "enterThink") { ...u, c: { ...h, ph: "pending" } }
    else if (kind == "reopen") { ...u, c: { ...h, ph: "armed" } }
    else if (kind == "dropCall") { ...u, c: { ...h, ph: "call" } }
    else if (kind == "callToken") { ...u, call: u.call + 1, c: { ...h, tokens: c.tokens - 1 } }
    else if (kind == "openCall") {
      ...u,
      call: 0,
      c: { ...h, ph: "think", tokens: c.tokens - 1, calls: c.calls.slice(0, c.calls.length() - 1) },
    }
    else { ...u, c: h }
  }
  pure def rollback(c: Constraint, n: int): Constraint = {
    val u = range(0, n).foldl({ c: c, grammar: 0, call: 0 }, (s, _) => undoOne(s))
    val g = u.c.g.slice(0, u.c.g.length() - u.grammar)
    val back = { ...u.c, g: g }
    // The second test only keeps the model total for a mutant: the code has an open call here.
    if (u.call == 0 or back.calls.length() == 0) back
    else { ...back, calls: withLastCall(back, lastCall(back).slice(0, lastCall(back).length() - u.call)) }
  }
  pure def allows(k: Config, c: Constraint, t: int): bool =  // Allows (C:168-174)
    if (c.ph == "think") allowsReasoning(k, t) else accept(k, c, t).ok
  // FillMask (C:220-255).
  pure def fillMask(k: Config, c: Constraint): Set[int] =
    if (c.ph == "think" and k.text != Set()) k.text.union(Set(TE))
    else if (c.ph == "think") TOK.filter(t => t >= (if (k.calls) 0 else k.first)).union(Set(TE))
    else if (c.ph == "call") {
      if (last(lastCall(c)) == DONE) Set()
      else grammarMask(k.grammar, last(lastCall(c))).union(Set(TE))
    }
    else {
      val words = if (last(c.g) == DONE) Set() else grammarMask(k.grammar, last(c.g))
      val shown = if (k.text == Set()) words
                  else words.filter(t => k.text.contains(t) or t == EOS)
      shown.union(if (c.ph == "pending" or reopens(k, c, TS)) Set(TS) else Set())
    }
  pure def maskOf(k: Config, c: Constraint): Set[int] = if (k.grammar == "") Set() else fillMask(k, c)
  pure def free(k: Config, c: Constraint): bool =  // Free (C:104)
    c.ph == "think" and (k.calls or k.first <= 0) and k.text == Set()
  // WalkDrafts and CutDrafts (C:210-218, C:580-586).
  type Walk = { c: Constraint, n: int, go: bool }
  pure def cutDrafts(k: Config, c: Constraint, drafts: List[int]): { c: Constraint, drafts: List[int] } = {
    val w = drafts.foldl({ c: c, n: 0, go: true }, (w, t) => {
      val r = accept(k, w.c, t)
      if (w.go and r.ok) { c: r.c, n: w.n + 1, go: true } else { ...w, go: false }
    })
    { c: rollback(w.c, w.n), drafts: drafts.slice(0, w.n) }
  }
  // PlanConstraint (F:47-75).
  type Plan = { c: Constraint, rows: List[Set[int]], prefix: List[int], kept: int, accepted: int, go: bool }
  pure def planOnce(k: Config, s: Plan, drafts: List[int], cap: int): Plan = {
    val row = fillMask(k, s.c)
    val rows = s.rows.append(row)
    val matches = s.kept == s.prefix.length() and s.kept < drafts.length() and row.contains(drafts[s.kept])
    val token = if (matches) drafts[s.kept] else TOKS.foldl(0, (b, t) => if (b == 0 and row.contains(t)) t else b)
    val r = accept(k, s.c, token)
    if (s.accepted == cap or terminated(s.c)) { ...s, rows: rows, go: false }
    else if (not(matches) and row.size() != 1) { ...s, rows: rows, go: false }
    else if (token == EOS) { ...s, rows: rows, go: false }
    else if (not(r.ok)) { ...s, rows: rows, go: false }
    else if (terminated(r.c)) { ...s, c: r.c, rows: rows, accepted: s.accepted + 1, go: false }
    else { c: r.c, rows: rows, prefix: s.prefix.append(token), kept: if (matches) s.kept + 1 else s.kept, accepted: s.accepted + 1, go: true }
  }
  pure def plan(k: Config, c: Constraint, drafts: List[int], cap: int): Plan = {
    val s = range(0, DRAFTS + 1).foldl({ c: c, rows: [], prefix: [], kept: 0, accepted: 0, go: true },
      (s, _) => if (s.go) planOnce(k, s, drafts, cap) else s)
    { ...s, c: rollback(s.c, s.accepted) }
  }

  // ---- State ----
  // mode: idle (before a pass), verify (in the row loop), emit (the loop ended), done (the request ended).
  type Pass = { mode: str, drafts: List[int], masks: List[Set[int]], row: int, phase: Cursor, verified: List[int] }
  pure val NO_PASS: Pass = { mode: "idle", drafts: [], masks: [], row: 0, phase: { p: "output", m: 0 }, verified: [] }
  var family: str
  var out: List[int]          // the emitted tokens of this turn
  var cursor: Cursor          // the committed phase (State::phase, or PhaseState of a plugin)
  var history: History        // PenaltyHistory, with the provisional tokens of a pass
  var c: Constraint
  var pass: Pass
  var legal: Set[int]         // the result of FillMask now, for the replay
  // answering: the loop guard closed the thought, and the request goes on in the output phase. said: the closed thought with
  // its end, when the constraint and the penalties still count it as output. used: the tokens of the closed thought.
  var answering: bool
  var said: List[int]
  var used: int
  // Ghosts. before: the prompt tokens of the penalties. same: the last row gave the token of a run without drafts.
  var before: Set[int]
  var same: bool

  val k = config(family)
  val room = {
    val left = k.limit - used - out.length() - 1
    if (left < 0) 0 else if (left < DRAFTS) left else DRAFTS
  }

  action init = {
    nondet scenario = FAMILIES.oneOf()
    val z = config(scenario)
    all {
      family' = scenario, out' = [], answering' = false, said' = [], used' = 0, before' = Set(B), same' = true,
      cursor' = { p: if (z.think) "thinking" else "output", m: 0 },
      history' = { prompt: Set(B), seq: [] }, c' = newConstraint(z, false), pass' = NO_PASS, legal' = maskOf(z, newConstraint(z, false)),
    }
  }

  // One proposal: TrimDrafts (D:27-33) and LimitDrafts, then CutDrafts for a free thought, else PlanConstraint and LimitDrafts
  // (BD:465-466, BP:8-26). planner false: a backend that has only CutDrafts and draws each row from the state of the grammar
  // (deepseekv41_backend.h:1281-1282, hy4flash_backend.h:647). An optional thought has no drafts before its first token.
  action propose(asked: List[int], planner: bool): bool = {
    val upTo = asked.slice(0, if (asked.length() < room) asked.length() else room)
    val stop = upTo.indices().fold(upTo.length(), (n, i) => if (upTo[i] == EOS and i + 1 < n) i + 1 else n)
    val drafts = limitDrafts(k, upTo.slice(0, stop), cursor.p)
    val cut = cutDrafts(k, c, drafts)
    val planned = plan(k, c, drafts, room)
    val limited = limitDrafts(k, planned.prefix, cursor.p)
    val rows = if (limited.length() < planned.rows.length()) limited.length() + 1 else planned.rows.length()
    all {
      pass.mode == "idle",
      asked.length() == 0 or answering or not(k.optional and out.length() == 0),
      if (k.grammar == "") all { c' = c, pass' = { ...NO_PASS, mode: "verify", drafts: drafts, phase: cursor } }
      else if (free(k, c) or not(planner)) all { c' = cut.c, pass' = { ...NO_PASS, mode: "verify", drafts: cut.drafts, phase: cursor } }
      else all { c' = planned.c, pass' = { ...NO_PASS, mode: "verify", drafts: limited, phase: cursor, masks: planned.rows.slice(0, rows) } },
      family' = family, out' = out, cursor' = cursor, history' = history, answering' = answering, said' = said, used' = used, before' = before, same' = same, legal' = legal,
    }
  }

  // The target of one row. A forced row reads no logits (DrawLegal, F:83). A planned row draws from its mask (BA:91-99). A
  // free row takes the unmasked winner when Accept takes it, and else the masked winner (ChooseGreedy, C:342-354).
  type Target = { t: int, c: Constraint }
  pure def deadEnd(x: Constraint): Target = { t: EOS, c: { ...x, dead: true } }
  def target(want: int): Target = {
    val o = active(k, pass.phase.p)
    if (k.grammar == "") { t: best(o, history, want, TOK), c: c }
    else if (pass.masks.length() > 0) {
      val legal = pass.masks[pass.row]
      val t = best(o, history, want, legal)
      val r = accept(k, c, t)
      if (t == 0 or not(r.ok)) deadEnd(c) else { t: t, c: r.c }
    } else {
      val top = best(o, history, want, TOK)
      val r = accept(k, c, top)
      val t = if (r.ok) top else best(o, history, want, fillMask(k, c))
      val taken = accept(k, c, t)
      if (t == 0 or not(taken.ok)) deadEnd(c) else { t: t, c: taken.c }
    }
  }
  // The meaning of this turn. A counted thought comes first, and it starts as the request did.
  def turn(toks: List[int]): Meaning = meaning(k, answering and said.length() == 0, said.concat(toks))
  // The token of a run without drafts, from the reference.
  def serial(want: int): { t: int, dead: bool } = {
    val toks = out.concat(pass.verified)
    val legal = if (k.grammar == "") TOK else meaningLegal(k, turn(toks))
    val t = best(options(k, spanOf(k, answering, toks).p), { prompt: before, seq: said.concat(toks) }, want, legal)
    if (t == 0) { t: EOS, dead: true } else { t: t, dead: false }
  }
  val forced = pass.masks.length() > 0 and pass.masks[pass.row].size() == 1
  // The batch code moves the phase with Next, which has no partial match (S:122). The sessions refuse delimiters of several
  // tokens, so Step gives the same phase there. The family long shows that a carried match keeps the options right.
  // One row of the verify loop. The last row takes the provisional tokens out again (P:568-571, P:594-597).
  action verify(want: int): bool = {
    val r = target(want)
    val drafted = pass.row < pass.drafts.length()
    val matched = drafted and pass.drafts[pass.row] == r.t
    val stops = k.grammar != "" and (r.t == EOS or terminated(r.c) or r.c.dead)
    val goes = matched and not(stops)
    val s = serial(want)
    all {
      pass.mode == "verify",
      not(forced) or want == A,
      c' = r.c,
      history' = if (goes) { ...history, seq: history.seq.append(r.t) }
                 else { ...history, seq: history.seq.slice(0, history.seq.length() - pass.row) },
      pass' = {
        ...pass, mode: if (goes) "verify" else "emit", row: if (goes) pass.row + 1 else pass.row,
        phase: phaseStep(k, pass.phase, r.t), verified: pass.verified.append(r.t),
      },
      same' = (s.t == r.t and s.dead == r.c.dead),
      family' = family, out' = out, cursor' = cursor, answering' = answering, said' = said, used' = used, before' = before, legal' = maskOf(k, r.c),
    }
  }

  // Emit (BD:364-370): the history and the cursor take the verified tokens.
  action emit = {
    val toks = out.concat(pass.verified)
    val first = if (k.optional and out.length() == 0 and cursor.p == "thinking" and pass.verified[0] != TS) { p: "output", m: 0 } else cursor
    val ends = used + toks.length() >= k.limit or (k.grammar != "" and (terminated(c) or c.dead or last(toks) == EOS))
    all {
      pass.mode == "emit",
      out' = toks, history' = { ...history, seq: history.seq.concat(pass.verified) },
      cursor' = pass.verified.foldl(first, (s, t) => phaseStep(k, s, t)),
      pass' = { ...NO_PASS, mode: if (ends) "done" else "idle" },
      family' = family, c' = c, answering' = answering, said' = said, used' = used, before' = before, same' = same, legal' = legal,
    }
  }

  // The loop guard held the request and closed its thought. The server appends the end of the thought, and the request goes
  // on in the output phase (Append, BO:587-645).
  // counted true: the server names the first output token of the request (penalty_prompt and constraint_from). So the old
  // text is still output: a new history counts it (RequestPenalties, P:311-316), and a new constraint accepts it again
  // (OpenConstraint, batch_session_validate.h:142-146).
  // counted false: an append without these fields. The old text becomes prompt text (ExtendPrompt, P:68-76), and the
  // constraint starts at the answer.
  action closeThought(counted: bool): bool = {
    val old = out.append(TE)
    val fresh = if (counted) old.foldl(newConstraint(k, false), (x, t) => accept(k, x, t).c) else newConstraint(k, true)
    all {
      pass.mode == "idle", not(answering), k.think, cursor.p == "thinking", out.length() > 0,
      answering' = true, used' = out.length(), said' = if (counted) old else [],
      before' = if (counted) before else before.union(old.foldl(Set(), (s, t) => s.union(Set(t)))),
      history' = if (counted) { prompt: history.prompt, seq: old }
                 else { prompt: history.prompt.union(history.seq.foldl(Set(TE), (s, t) => s.union(Set(t)))), seq: [] },
      c' = fresh, cursor' = { p: "output", m: 0 }, legal' = maskOf(k, fresh),
      out' = [], family' = family, pass' = pass, same' = same,
    }
  }

  action step = {
    any {
      all {
        pass.mode == "idle",
        nondet n = 0.to(DRAFTS).oneOf()
        nondet first = k.say.oneOf()
        nondet second = k.say.oneOf()
        nondet planner = Set(true, false).oneOf()
        propose([first, second].slice(0, n), planner),
      },
      all {
        pass.mode == "verify",
        nondet want = k.say.oneOf()
        verify(want),
      },
      emit,
      nondet counted = Set(true, false).oneOf()
      closeThought(counted),
    }
  }

  // ---- Properties ----
  val now = out.concat(pass.verified)
  val m = turn(now)
  val parsed = spanOf(k, answering, now)
  val live = k.grammar != "" and not(c.dead)
  val inPass = pass.mode == "verify" or pass.mode == "emit"

  // The committed cursor and the provisional cursor follow the emitted text.
  val phaseFollowsOutput = {
    val done = spanOf(k, answering, out)
    and {
      cursor == { p: done.p, m: heldPart(k, done) },
      (inPass and not(k.optional and out.length() == 0)) implies pass.phase == { p: parsed.p, m: heldPart(k, parsed) },
    }
  }
  // A rejected draft leaves no count and no DRY context. A closed thought stays output, or all of it becomes prompt.
  val historyFollowsOutput =
    history == { prompt: before, seq: said.concat(if (pass.mode == "verify") now else out) }
  // The constraint is in the state of the emitted text, also after a rollback.
  val constraintFollowsOutput = live implies and {
    m.ok,
    c.ph == (if (m.at == "answer") "armed" else if (m.at == "thought") "think" else m.at),
    last(c.g) == m.g,
    c.ph == "call" implies last(lastCall(c)) == m.call,
    (c.opened > 0) == m.called,
    c.hist.length() == said.length() + now.length(),
  }
  // Allows, WalkDrafts and PlanConstraint take tokens and give them back. The state is then the same again.
  val rollbackRestores = (live and pass.mode == "idle") implies TOK.forall(t => {
    val one = accept(k, c, t)
    one.ok implies rollback(one.c, 1) == c and TOK.forall(u => {
      val two = accept(k, one.c, u)
      two.ok implies rollback(two.c, 2) == c
    })
  })
  val countsFollowOutput = live implies c.tokens == m.tokens
  // FillMask, Allows and Accept refuse the same tokens.
  val oneLegalSet = k.grammar == "" or TOK.forall(t =>
    fillMask(k, c).contains(t) == accept(k, c, t).ok and allows(k, c, t) == accept(k, c, t).ok)
  val maskIsExact = live implies fillMask(k, c) == meaningLegal(k, m)
  // Drafts change no token, and a dead end comes only from a state without a legal token.
  val draftsChangeNoToken = same
  // Row r has the mask after the drafts before r. A stop or a refused token is never an input.
  val planIsCausal = (pass.mode == "verify" and pass.masks.length() > 0) implies and {
    pass.masks.length() == pass.drafts.length() + 1,
    pass.masks.indices().forall(r => {
      val at = turn(out.concat(pass.drafts.slice(0, r)))
      at.ok and pass.masks[r] == meaningLegal(k, at)
    }),
    pass.drafts.indices().forall(i => pass.drafts[i] != EOS),
  }
  // A pass emits at most the tokens that remain.
  val passFitsLimit = inPass implies used + out.length() + pass.drafts.length() + 1 <= k.limit
  // All rows of a pass have the router of the committed phase.
  val passHasOneRouter = (pass.mode == "verify" and k.routed and cursor.p == "thinking") implies
    pass.drafts.indices().forall(i => spanOf(k, answering, out.concat(pass.drafts.slice(0, i + 1))).p == "thinking")
  // Free gates the mask of a row: a free state refuses no token.
  val freeRefusesNothing = (k.grammar != "" and free(k, c)) implies TOK.forall(t => accept(k, c, t).ok)
  // The thinking options never apply to a call or to an answer, and the call options apply in each open call. The other
  // direction is open: a thought that a think start opens again (C:162) keeps the output options, as Step has no think start.
  val optionsFollowConstraint = (live and not(inPass)) implies and {
    cursor.p == "thinking" implies (c.ph == "think" or c.ph == "pending"),
    k.tool implies cursor.p == "call" == (k.calls and ((c.ph == "call" and Set(1, 2, 3).contains(m.call)) or (c.ph == "armed" and Set(1, 2, 3).contains(m.g)))),
  }

  // Witnesses: each one must fail.
  val witnessRejected = not(pass.mode == "emit" and pass.verified.length() == 2 and pass.drafts.length() == 2 and cursor.p == "thinking" and c.ph == "call")
  val witnessForcedRun = not(pass.mode == "verify" and pass.masks.length() == 3 and pass.masks[1].size() == 1 and pass.masks[2].size() == 1)
  // An accepted delimiter in a pass, and then a token whose penalty depends on the phase.
  val witnessPhaseInPass = not(pass.mode == "emit" and k.grammar == "" and pass.row == 1 and pass.verified == [CS, B] and cursor.p == "output" and count(out, B) > 0)
  val witnessCallInPass = not(pass.mode == "emit" and family == "calls" and pass.row == 1 and pass.verified[0] == CS and cursor.p == "output" and c.ph == "armed")
  val witnessDeadEnd = not(pass.mode == "done" and c.dead)
  val witnessDropCall = not(pass.mode == "idle" and c.hist.length() >= 3 and c.hist[c.hist.length() - 1] == "dropCall")
  val witnessReopen = not(pass.mode == "idle" and c.hist.length() >= 3 and c.hist[c.hist.length() - 1] == "reopen")
  val witnessCloseThought = not(pass.mode == "done" and answering and said.length() == 0 and k.grammar == "answer" and not(c.dead))
  // The answer counts a token of the closed thought, and the constraint took the thought again.
  val witnessCountedThought = not(pass.mode == "done" and said.length() > 0 and family == "reason" and not(c.dead) and count(said, A) > 0)
  val witnessCountedDry = not(pass.mode == "done" and said.length() > 2 and family == "plain" and count(said, A) > 1)
  // The stop token ends a call in a thought.
  val witnessEndedCall = not(pass.mode == "done" and c.ph == "call" and last(lastCall(c)) == DONE)
  // A call start that is text of the thought, and then an answer.
  val witnessCallText = not(pass.mode == "idle" and family == "object" and c.ph == "armed" and count(out, CS) > 0 and last(c.g) > 0)
  val witnessLongDelimiter = not(family == "long" and cursor.p == "call" and pass.mode == "idle" and out.length() >= 4)
  val witnessOverlap = not(pass.mode == "idle" and family == "long" and out == [A, A, A] and cursor == { p: "thinking", m: 2 })
  val witnessDry = not(pass.mode == "done" and k.grammar == "" and cursor.p == "thinking" and repeats(out, A) + repeats(out, B) > 1)
  val witnessAnswer = not(pass.mode == "done" and family == "answer" and last(out) == EOS)
  val witnessBoth = not(pass.mode == "done" and family == "both" and answering)
  val witnessTwoCalls = not(pass.mode == "verify" and c.ph == "armed" and c.calls.length() == 1 and c.opened > 0)
}
