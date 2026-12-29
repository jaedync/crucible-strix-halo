// Formal model of Crucible's speculative decoding MTP and DFlash2 state machine.
// Paths refer to engine/serve/ and engine/runtime/ at commit 8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5.
module specDecoderMtp {
  // AT_SYNC = true models commit 8dd7a77 verbatim (Fork leaves Open's MtpContinues state intact).
  // AT_SYNC = false models the proposed fix in Fork (batch_spec_decoder.h:285-289).
  pure val AT_SYNC = true

  pure val SLOTS = Set(0, 1)
  pure val MAX_ROWS = 8        // engine/gfx1151/limits.h:10 (kMaxRows)
  pure val CTX = 14            // bounded slot context (triggers BoundedDraftDepth == 0 -> mtp_off)
  pure val MTP_CAP = 10        // bounded StreamMtpRows(slot) < CTX (triggers FitMtp / MtpRestart)
  pure val PREFILL_ROWS = 4    // bounded PrefillRows() (triggers PrefillGridPieces split)
  pure val PROMPT_SHORT = 4
  pure val PROMPT_LONG = 6
  pure val STOP_TOK = 99
  pure val BAD_GRAM_TOK = 88
  pure val MODES = Set("lifecycle", "verify", "warmup", "dflash", "fork")

  type MtpHeld = { valid: bool, length: int, origin: int }
  type ClosedSnap = { valid: bool, mpos: int, ctoks: List[int], full: bool }

  // Compact per-slot state covering BatchSpecDecoderT::State, BatchMtpSlots, DFlash2, and device MTP mirror.
  type Slot = {
    active: bool,
    reqId: int,
    promptLen: int,
    cursor: int,
    firstDone: bool,
    trunkLen: int,
    remaining: int,
    lastToken: int,
    // Policy: modeBits = spec (0..3), lookup (0..3), mtpPrefix (0 or 2), flags
    spec: int,
    lookup: int,
    mtpPrefix: int,
    sampled: bool,
    grammar: bool,
    dflash: bool,
    tenant: int,
    // Core MTP state (batch_spec_decoder.h:209-263)
    mpos: int,
    origin: int,
    mtpStart: int,
    cached: int,
    haveCarry: bool,
    continued: bool,
    mtpOff: bool,
    needsReset: bool,
    restarts: int,
    replay: int,
    lead: bool,
    // Pair buffers and carry provenance (row index 0..CTX-1; -1 = zeroed)
    carryRow: int,
    ctoks: List[int],
    stkRows: List[int],
    // Tallies (batch_spec_decoder.h:225-228)
    proposed: int,
    accepted: int,
    steps: int,
    flushes: int,
    lookupProposed: int,
    // BatchMtpSlots + DFlash2 + device MTP mirror
    held: MtpHeld,
    closed: ClosedSnap,
    restoredCarry: bool,
    dflashEnd: int,
    dflashValid: int,
    devMtpLen: int,
    devMtpLastRow: int,
    devMtpGap: bool,
    devMtpDup: bool,
    forkStaleHeld: bool,
  }

  type World = {
    slots: int -> Slot,
    dflashEngine: bool,
    draftLead: bool,
    leadOwner: int,
    draftCommits: int,
    done: bool,
  }

  type Command = { op: str, slot: int, arg: int }

  type StepReport = {
    status: str,
    depth: int,
    cap: int,
    accepted: int,
    base: int,
    truncLen: int,
    overlapped: bool,
    emittedLen: int,
    parityOk: bool,
    draftsOk: bool,
    queriedHeld: MtpHeld,
    dfSoloCommit: bool,
    dfDrained: int,
    lookupUsed: bool,
    didLead: bool,
    consumed: bool,
    mtpCalled: bool,
  }

  type Result = { w: World, r: StepReport }

  pure val NO_HELD: MtpHeld = { valid: false, length: 0, origin: 0 }
  pure val NO_CLOSED: ClosedSnap = { valid: false, mpos: 0, ctoks: [], full: false }
  pure val EMPTY_REPORT: StepReport = {
    status: "ok", depth: 0, cap: 0, accepted: 0, base: 0, truncLen: -1,
    overlapped: false, emittedLen: 0, parityOk: true, draftsOk: true,
    queriedHeld: NO_HELD, dfSoloCommit: false, dfDrained: 0,
    lookupUsed: false, didLead: false, consumed: false, mtpCalled: false,
  }

  pure val EMPTY_SLOT: Slot = {
    active: false, reqId: 0, promptLen: 0, cursor: 0, firstDone: false,
    trunkLen: 0, remaining: 0, lastToken: -1,
    spec: 0, lookup: 0, mtpPrefix: 0, sampled: false, grammar: false, dflash: false, tenant: 0,
    mpos: 0, origin: 0, mtpStart: 0, cached: 0, haveCarry: false, continued: false,
    mtpOff: false, needsReset: false, restarts: 0, replay: 0, lead: false,
    carryRow: -1, ctoks: [], stkRows: [],
    proposed: 0, accepted: 0, steps: 0, flushes: 0, lookupProposed: 0,
    held: NO_HELD, closed: NO_CLOSED, restoredCarry: false,
    dflashEnd: 0, dflashValid: 0,
    devMtpLen: 0, devMtpLastRow: -1, devMtpGap: false, devMtpDup: false, forkStaleHeld: false,
  }

  pure def min2(a: int, b: int): int = if (a < b) a else b
  pure def max2(a: int, b: int): int = if (a > b) a else b
  pure def min3(a: int, b: int, c: int): int = min2(a, min2(b, c))
  pure def min4(a: int, b: int, c: int, d: int): int = min2(min2(a, b), min2(c, d))
  pure def safeSlice(xs: List[int], lo: int, hi: int): List[int] =
    if (hi <= lo or lo >= xs.length()) [] else xs.slice(lo, min2(hi, xs.length()))

  pure def firstTok(slotId: int): int = 20 + slotId
  pure def targetBonusTok(base: int, offset: int): int = 40 + ((base + offset) % 10)
  pure def targetMissTok(base: int, mode: int): int = (if (mode == 1) 50 else 60) + (base % 10)
  pure def withSlot(w: World, id: int, s: Slot): World = { ...w, slots: w.slots.set(id, s) }
  pure def reply(w: World, r: StepReport): Result = { w: w, r: r }
  pure def cmd(op: str, slot: int, arg: int): Command = { op: op, slot: slot, arg: arg }

  // ---- Pure C++ helper mirrors (exact line citations) --------------------------------------
  // engine/runtime/draft_warmup.h:8-13
  pure def draftWarmupStart(prompt: int, limit: int): int =
    if (limit > 0 and prompt > limit) prompt - limit else 0
  pure def draftWarmupRow(offset: int, rows: int, first: int): int =
    if (first > offset) min2(rows, first - offset) else 0

  // engine/runtime/draft_stop.h:17-19
  pure def draftRoom(rem: int): int = if (rem > 1) rem - 1 else 0

  // engine/runtime/bounds.h:14-16,24-37
  pure def contextRowsFit(pos: int, rows: int, ctx: int, maxR: int): bool =
    pos >= 0 and rows > 0 and rows <= maxR and rows <= ctx and pos <= ctx - rows
  pure def boundedDraftDepth(req: int, ctx: int, trunk: int, mtp: int, catchup: int, mtpCtx: int): int =
    if (trunk < 0 or trunk >= ctx or mtp < 0 or catchup <= 0 or catchup > mtpCtx or mtp > mtpCtx - catchup) 0
    else max2(0, min3(req, ctx - trunk - 1, mtpCtx - mtp - catchup + 1))
  pure def mtpRestart(mpos: int, catchup: int, req: int, mtpCtx: int): bool =
    mpos > 0 and catchup > 0 and mpos > mtpCtx - catchup - max2(req, 1) + 1

  // engine/runtime/verify_dispatch.h:109-111
  pure def overlappingMtpWindowFits(mtpPos: int, rows: int, mtpCap: int): bool =
    rows <= MAX_ROWS and contextRowsFit(mtpPos, rows - 1, mtpCap, MAX_ROWS)

  // engine/serve/batch_mtp_history.h:15-17,33-55,77-88
  pure def batchMtpHistory(spec: int, maxTokens: int, mtpPrefix: int): bool =
    spec > 0 and maxTokens > 1 and mtpPrefix == 0
  pure def heldMpos(h: MtpHeld): int = h.length - h.origin - 1
  pure def mtpContinues(spec: int, maxTokens: int, mtpPrefix: int, cached: int, h: MtpHeld): bool =
    cached > 0 and batchMtpHistory(spec, maxTokens, mtpPrefix) and h.valid and h.length == cached and h.origin == 0
  pure def pdMtpWarmupFits(spec: int, promptLen: int, mtpPrefix: int, mtpRows: int): bool =
    if (spec <= 0) true
    else if (promptLen <= 0 or spec > 7 or mtpPrefix < 0 or mtpRows <= 0) false
    else (promptLen - draftWarmupStart(promptLen, mtpPrefix)) <= mtpRows
  pure def mtpTailFlushCarry(mpos: int, pending: int, logical: int, maxRows: int, mtpRows: int): int =
    if (mpos < 0 or pending <= 0 or logical <= mpos or logical > mpos + pending) -1
    else if (logical - 1 > max2(mtpRows, 0)) -1
    else {
      val carry = logical - 1 - mpos
      if (carry > maxRows) -1 else carry
    }

  // BatchSpecDecoderT::State::Full (batch_spec_decoder.h:259)
  pure def stateFull(s: Slot): bool =
    s.origin == 0 and not(s.mtpOff) and s.restarts == 0 and not(s.needsReset)

  // ---- Device MTP feed tracker -------------------------------------------------------------
  pure def feedDeviceMtp(s: Slot, startPos: int, rows: List[int], count: int): Slot =
    if (count <= 0) s
    else {
      val firstRow = rows[0]
      val lastRow = rows[count - 1]
      val posGap = startPos != s.devMtpLen
      val rowGap = s.devMtpLen > 0 and s.devMtpLastRow >= 0 and (firstRow != s.devMtpLastRow + 1)
      val rowDup = s.devMtpLen > 0 and s.devMtpLastRow >= 0 and (firstRow <= s.devMtpLastRow)
      val internalBad = rows.indices().exists(i => i > 0 and rows[i] != rows[i - 1] + 1)
      { ...s, devMtpLen: startPos + count, devMtpLastRow: lastRow,
        devMtpGap: s.devMtpGap or posGap or (rowGap and not(rowDup)) or internalBad,
        devMtpDup: s.devMtpDup or rowDup }
    }

  pure def resetDeviceMtp(s: Slot): Slot =
    { ...s, devMtpLen: 0, devMtpLastRow: -1 }

  // BatchSpecDecoderT::FitMtp (batch_spec_decoder.h:316-322)
  pure def fitMtp(s: Slot, catchup: int, requested: int): Slot =
    if (not(mtpRestart(s.mpos, catchup, requested, MTP_CAP))) s
    else {
      val r = resetDeviceMtp(s)
      { ...r, mpos: 0, restarts: r.restarts + 1 }
    }

  // BatchSpecDecoderT::EnsureMtpReady (batch_spec_decoder.h:342-348)
  pure def ensureMtpReady(s: Slot): Slot =
    if (not(s.needsReset)) s
    else {
      val r = resetDeviceMtp(s)
      { ...r, mpos: 0, needsReset: false }
    }

  // BatchSpecDecoderT::Trim (batch_spec_accept.h:211-225)
  pure def trimSlot(s: Slot, keep: int): Slot =
    if (s.mtpOff or keep < 1 or s.ctoks.length() <= keep) s
    else {
      val n = min2(MAX_ROWS, s.ctoks.length() - keep)
      val s1 = fitMtp(s, n, 1)
      val s2 = feedDeviceMtp(s1, s1.mpos, safeSlice(s1.stkRows, 0, n), n)
      { ...s2, mpos: s2.mpos + n, flushes: s2.flushes + 1,
        ctoks: safeSlice(s2.ctoks, n, s2.ctoks.length()),
        stkRows: safeSlice(s2.stkRows, n, s2.stkRows.length()) }
    }

  // BatchSpecDecoderT::Flush (batch_spec_accept.h:187-206)
  pure def flushSlot(s: Slot): Slot =
    if (s.mtpOff or s.ctoks.length() <= MAX_ROWS) s
    else if (s.needsReset) {
      val lastIdx = s.ctoks.length() - 1
      { ...s, ctoks: [s.ctoks[lastIdx]], stkRows: [s.stkRows[lastIdx]] }
    } else if (s.ctoks.length() > MAX_ROWS + 1) {
      trimSlot(s, s.ctoks.length() - MAX_ROWS)
    } else {
      val s1 = fitMtp(s, MAX_ROWS, 1)
      val s2 = feedDeviceMtp(s1, s1.mpos, safeSlice(s1.stkRows, 0, MAX_ROWS), MAX_ROWS)
      val keepTok = [s2.ctoks[s2.ctoks.length() - 1]]
      val keepRow = [s2.stkRows[s2.stkRows.length() - 1]]
      { ...s2, mpos: s2.mpos + MAX_ROWS, flushes: s2.flushes + 1,
        ctoks: keepTok, stkRows: keepRow }
    }

  // BatchSpecDecoderT::Pending (batch_spec_decoder.h:323-328)
  pure def pendingSlot(s: Slot, last: int): Slot =
    if (s.mtpOff) s
    else if (s.ctoks.length() == 0) { ...s, ctoks: [last] }
    else s

  // ---- Open / Extend / Fork (batch_spec_warmup.h:7-96, batch_spec_decoder.h:285-289) -------
  pure def openCore(w: World, slotId: int, promptLen: int, cached: int, spec: int, lookup: int,
                    mtpPrefix: int, sampled: bool, grammar: bool, tenant: int, pdTicket: bool,
                    extending: bool, sameTenant: bool, keptValid: bool, keptMpos: int,
                    keptOrigin: int, keptRestarts: int): Result = {
    val prev = w.slots.get(slotId)
    val reqId = if (extending) (prev.reqId + 10) else if (grammar) (20 + slotId) else if (lookup > 0) (30 + slotId) else if (spec == 0) (40 + slotId) else (slotId + 1)
    // BatchSession::LeaveSlotState (batch_session_open.h:226-229): cold open resets device stream.
    val preDev = if (not(extending) and cached == 0) resetDeviceMtp(prev) else prev
    val baseSlot = {
      ...EMPTY_SLOT,
      active: true, reqId: reqId, promptLen: promptLen, cursor: cached,
      trunkLen: cached, remaining: CTX - promptLen,
      spec: spec, lookup: lookup, mtpPrefix: mtpPrefix,
      sampled: sampled, grammar: grammar, tenant: tenant, cached: cached,
      carryRow: preDev.carryRow, dflashEnd: preDev.dflashEnd, dflashValid: preDev.dflashValid,
      devMtpLen: preDev.devMtpLen, devMtpLastRow: preDev.devMtpLastRow,
    }
    if (w.dflashEngine) {
      // batch_spec_warmup.h:42-58
      val canExt = extending and sameTenant and prev.dflashValid > 0 and prev.dflashEnd == cached
      val dfSlot = {
        ...baseSlot, dflash: true, mtpOff: true, mtpStart: promptLen,
        dflashEnd: if (canExt) prev.dflashEnd else promptLen,
        dflashValid: if (canExt) prev.dflashValid else 0,
        held: prev.held, closed: prev.closed, restoredCarry: prev.restoredCarry,
      }
      reply(withSlot(w, slotId, dfSlot), EMPTY_REPORT)
    } else {
      val mStart = draftWarmupStart(promptLen, mtpPrefix)
      val held = prev.held
      val rc = prev.restoredCarry
      if (keptValid) {
        // batch_spec_warmup.h:63-68
        val clampedStart = min2(mStart, cached)
        val st = { ...baseSlot, mpos: keptMpos, origin: keptOrigin, restarts: keptRestarts,
                   haveCarry: true, continued: true, mtpStart: clampedStart }
        reply(withSlot(w, slotId, st), EMPTY_REPORT)
      } else if (pdTicket and cached == promptLen) {
        // batch_spec_warmup.h:69-77
        if (not(held.valid) or held.length != cached or held.origin < mStart or held.origin >= cached) {
          val cleared = { ...prev, held: NO_HELD, closed: NO_CLOSED, restoredCarry: false }
          reply(withSlot(w, slotId, cleared), { ...EMPTY_REPORT, status: "throw" })
        } else {
          val st = { ...baseSlot, mpos: heldMpos(held), origin: held.origin, mtpStart: mStart,
                     haveCarry: true, continued: true }
          reply(withSlot(w, slotId, st), EMPTY_REPORT)
        }
      } else if (mtpContinues(spec, CTX - promptLen, mtpPrefix, cached, held)) {
        // batch_spec_warmup.h:78-82
        val st = { ...baseSlot, mpos: heldMpos(held), origin: 0, mtpStart: mStart,
                   haveCarry: true, continued: true }
        reply(withSlot(w, slotId, st), EMPTY_REPORT)
      } else if (rc and cached == promptLen) {
        // batch_spec_warmup.h:83-87
        val r0 = if (cached > 0) resetDeviceMtp(baseSlot) else baseSlot
        val st = { ...r0, mpos: 0, origin: max2(cached, mStart), mtpStart: mStart, haveCarry: true }
        reply(withSlot(w, slotId, st), EMPTY_REPORT)
      } else {
        // batch_spec_warmup.h:88-93
        val r0 = if (cached > 0) resetDeviceMtp(baseSlot) else baseSlot
        val st = { ...r0, mpos: 0, origin: max2(cached, mStart), mtpStart: mStart, carryRow: -1 }
        reply(withSlot(w, slotId, st), EMPTY_REPORT)
      }
    }
  }

  // BatchSpecDecoderT::Extend (batch_spec_warmup.h:7-20)
  pure def doExtend(w: World, slotId: int, extraRows: int, newMtpPrefix: int, newTenant: int): Result = {
    val s0 = w.slots.get(slotId)
    val live = s0.trunkLen
    val sameTenant = s0.tenant == newTenant
    val keepOk = not(s0.dflash) and not(s0.mtpOff) and not(s0.needsReset)
    val s1 = if (keepOk) {
      val trimmed = if (s0.ctoks.length() > 0) trimSlot(s0, 1) else s0
      val carryR = if (trimmed.stkRows.length() > 0) trimmed.stkRows[0] else trimmed.carryRow
      { ...trimmed, lead: false, carryRow: carryR, held: NO_HELD }
    } else {
      { ...s0, held: NO_HELD }
    }
    val baseLookup = if (s0.lookup > 0) 2 else 0
    val res = openCore(withSlot(w, slotId, s1), slotId, live + extraRows, live, s0.spec, baseLookup, newMtpPrefix,
                       s0.sampled, s0.grammar, newTenant, false, true, sameTenant,
                       keepOk, s1.mpos, s1.origin, s1.restarts)
    reply(res.w, { ...res.r, mtpCalled: s1.flushes > s0.flushes })
  }

  // BatchSession::OpenFork + BatchSpecDecoderT::Open + Fork (batch_session_open.h:543,553-554,572-574; batch_spec_decoder.h:285-289)
  pure def doForkOpen(w: World, dstSlot: int, donorSlot: int): Result = {
    val donor = w.slots.get(donorSlot)
    val w0 = withSlot(w, dstSlot, resetDeviceMtp(w.slots.get(dstSlot)))
    val opened = openCore(w0, dstSlot, donor.promptLen, donor.promptLen, donor.spec,
                          if (donor.lookup > 0) 2 else 0, donor.mtpPrefix, donor.sampled, donor.grammar,
                          donor.tenant, false, false, false, false, 0, 0, 0)
    val s = opened.w.slots.get(dstSlot)
    val dNow = opened.w.slots.get(donorSlot)
    val donorAfter = dNow
    val wBase = withSlot(opened.w, donorSlot, donorAfter)
    if (s.dflash) reply(wBase, EMPTY_REPORT)
    else if (AT_SYNC) {
      // batch_spec_decoder.h:285-289 verbatim: copies carry only; does NOT clear stale mpos/origin/continued!
      if (not(dNow.haveCarry)) reply(wBase, EMPTY_REPORT)
      else {
        val stale = s.mpos != 0 or s.continued
        val forked = { ...s, carryRow: dNow.carryRow, haveCarry: true, forkStaleHeld: stale }
        reply(withSlot(wBase, dstSlot, forked), EMPTY_REPORT)
      }
    } else {
      // Proposed fix: Fork ensures empty MTP cache (mpos=0, origin=max(cached, mtpStart), continued=false).
      val sRst = if (s.mpos != 0 or s.continued) resetDeviceMtp(s) else s
      val base = { ...sRst, mpos: 0, origin: max2(s.cached, s.mtpStart), continued: false, forkStaleHeld: false }
      val forked = if (not(dNow.haveCarry)) { ...base, carryRow: -1, haveCarry: false }
                   else { ...base, carryRow: dNow.carryRow, haveCarry: true }
      reply(withSlot(wBase, dstSlot, forked), EMPTY_REPORT)
    }
  }

  // ---- Chunk / ChunkFromPromptStacks / First (batch_spec_warmup.h:101-189, batch_spec_decoder.h:300-308)
  pure def chunkOnePiece(s: Slot, start: int, rows: int): (Slot, bool) = {
    val startRow = draftWarmupRow(start, rows, s.mtpStart)
    if (startRow >= rows) {
      ({ ...s, cursor: start + rows, trunkLen: start + rows }, false)
    } else {
      val warmRows = rows - startRow
      val pairs = warmRows - 1 + (if (s.haveCarry) 1 else 0)
      val s1 = if (pairs > 0) fitMtp(s, pairs, 1) else s
      val pairRows = if (pairs <= 0) [] else
        range(0, pairs).foldl([], (acc, idx) => {
          val r = if (idx == 0 and s1.haveCarry) s1.carryRow
                  else start + startRow + idx - (if (s1.haveCarry) 1 else 0)
          acc.append(r)
        })
      val s2 = if (pairs > 0) feedDeviceMtp(s1, s1.mpos, pairRows, pairs) else s1
      ({ ...s2, cursor: start + rows, trunkLen: start + rows,
         mpos: s2.mpos + pairs, carryRow: start + rows - 1, haveCarry: true }, pairs > 0)
    }
  }

  pure def doChunk(w: World, slotId: int, rows: int, bulk: bool): Result = {
    val s0 = w.slots.get(slotId)
    val start = s0.cursor
    if (s0.dflash) {
      val s1 = { ...s0, cursor: start + rows, trunkLen: start + rows,
                 dflashEnd: start + rows,
                 dflashValid: (if (s0.dflashEnd == start) s0.dflashValid else 0) + rows }
      reply(withSlot(w, slotId, s1), EMPTY_REPORT)
    } else if (not(bulk) or rows <= PREFILL_ROWS) {
      val (s1, fed) = chunkOnePiece(s0, start, rows)
      reply(withSlot(w, slotId, s1), { ...EMPTY_REPORT, mtpCalled: fed })
    } else {
      val p1 = min2(PREFILL_ROWS, rows)
      val (s1, fed1) = chunkOnePiece(s0, start, p1)
      val rem = rows - p1
      val (s2, fed2) = if (rem > 0) chunkOnePiece(s1, start + p1, rem) else (s1, false)
      reply(withSlot(w, slotId, s2), { ...EMPTY_REPORT, mtpCalled: fed1 or fed2 })
    }
  }

  pure def doChunkStacks(w: World, slotId: int, rows: int, skipWarm: bool): Result = {
    val s0 = w.slots.get(slotId)
    val start = s0.cursor
    if (s0.dflash) {
      val s1 = { ...s0, cursor: start + rows, trunkLen: start + rows,
                 dflashEnd: start + rows,
                 dflashValid: (if (s0.dflashEnd == start) s0.dflashValid else 0) + rows }
      reply(withSlot(w, slotId, s1), EMPTY_REPORT)
    } else if (skipWarm) {
      val nextRestarts = if (not(s0.needsReset)) s0.restarts + 1 else s0.restarts
      val s1 = { ...s0, cursor: start + rows, trunkLen: start + rows,
                 carryRow: start + rows - 1, haveCarry: true,
                 needsReset: true, restarts: nextRestarts }
      reply(withSlot(w, slotId, s1), EMPTY_REPORT)
    } else {
      val (s1, fed) = chunkOnePiece(s0, start, rows)
      reply(withSlot(w, slotId, s1), { ...EMPTY_REPORT, mtpCalled: fed })
    }
  }

  pure def doFirst(w: World, slotId: int): Result = {
    val s0 = w.slots.get(slotId)
    val tok = firstTok(slotId)
    if (s0.dflash) {
      val s1 = { ...s0, firstDone: true, lastToken: tok, remaining: s0.remaining - 1, replay: 0 }
      reply(withSlot(w, slotId, s1), { ...EMPTY_REPORT, emittedLen: 1 })
    } else {
      val stk0 = if (s0.haveCarry) [s0.carryRow] else [-1]
      val s1 = { ...s0, firstDone: true, lastToken: tok, remaining: s0.remaining - 1,
                 ctoks: [], stkRows: stk0, replay: 0 }
      reply(withSlot(w, slotId, s1), { ...EMPTY_REPORT, emittedLen: 1 })
    }
  }

  // ---- Proposal & Verification (batch_spec_propose.h, batch_spec_accept.h) -----------------
  // draft_stop.h:27-32
  pure def trimDraftsList(drafts: List[int], room: int): List[int] = {
    val capped = if (drafts.length() > room) safeSlice(drafts, 0, max2(room, 0)) else drafts
    val stopAt = range(0, capped.length()).foldl(-1, (found, i) =>
      if (found >= 0) found else if (capped[i] == STOP_TOK) i else -1)
    if (stopAt >= 0) safeSlice(capped, 0, stopAt + 1) else capped
  }

  // constraint.h:570-576, batch_spec_decoder.h:475-478
  pure def cutGrammarList(drafts: List[int], gram: bool): List[int] =
    if (not(gram)) drafts
    else {
      val badAt = range(0, drafts.length()).foldl(-1, (found, i) =>
        if (found >= 0) found else if (drafts[i] == BAD_GRAM_TOK) i else -1)
      if (badAt >= 0) safeSlice(drafts, 0, badAt) else drafts
    }

  pure def draftsValid(drafts: List[int], rem: int, gram: bool): bool = {
    val stopIdx = range(0, drafts.length()).foldl(-1, (found, i) =>
      if (found >= 0) found else if (drafts[i] == STOP_TOK) i else -1)
    and {
      drafts.length() <= draftRoom(rem),
      stopIdx < 0 or stopIdx == drafts.length() - 1,
      not(gram) or not(drafts.indices().exists(i => drafts[i] == BAD_GRAM_TOK)),
    }
  }

  pure def rawDrafts(depth: int, copyDepth: int, draftMode: int, lookupOn: bool): List[int] =
    if (draftMode == 3 and lookupOn and copyDepth >= 2) safeSlice([12, 13], 0, min2(2, copyDepth))
    else if (depth <= 0) []
    else if (draftMode == 1) (if (depth >= 2) [STOP_TOK, 31] else [STOP_TOK])
    else if (draftMode == 2) (if (depth >= 2) [30, BAD_GRAM_TOK] else [30])
    else range(0, depth).foldl([], (acc, k) => acc.append(30 + k))

  pure def expectedTargetSeq(drafts: List[int], base: int, acceptMode: int): List[int] = {
    val d = drafts.length()
    val acc = if (d == 0) 0 else if (acceptMode == 0) d else if (acceptMode == 1) (if (d >= 2) 1 else 0) else 0
    val prefix = if (acc > 0) safeSlice(drafts, 0, acc) else []
    prefix.append(if (acc == d) targetBonusTok(base, d) else targetMissTok(base, acceptMode))
  }

  pure def verifiedTokens(drafts: List[int], base: int, acceptMode: int): List[int] = {
    val d = drafts.length()
    val acc = if (d == 0) 0 else if (acceptMode == 0) d else if (acceptMode == 1) (if (d >= 2) 1 else 0) else 0
    val prefix = if (acc > 0) safeSlice(drafts, 0, acc) else []
    val missTok = targetMissTok(base, acceptMode)
    prefix.append(if (acc == d) targetBonusTok(base, d) else missTok)
  }

  pure def doSolo(w: World, slotId: int, draftMode: int, acceptMode: int, wantOverlap: bool): Result = {
    val s0 = w.slots.get(slotId)
    val cap = if (s0.spec > 0) max2(s0.spec, s0.lookup) else 0
    val base = s0.trunkLen
    val s1 = pendingSlot(s0, s0.lastToken)
    val s2 = if (cap > 0) ensureMtpReady(s1) else s1
    val s3 = if (not(s2.needsReset)) trimSlot(s2, MAX_ROWS) else s2
    if (s3.dflash) {
      val room = min3(cap, draftRoom(s3.remaining), CTX - base - 1)
      val useLookup = room >= 2 and s3.lookup >= 2 and s3.steps == 0
      val raw = if (room <= 0) []
                else if (useLookup) safeSlice([12, 13], 0, min2(2, min2(s3.lookup, room)))
                else if (s3.spec <= 0) []
                else rawDrafts(min2(s3.spec, room), room, draftMode, false)
      val trimmed = cutGrammarList(trimDraftsList(raw, room), s3.grammar)
      val depth = trimmed.length()
      val ver = verifiedTokens(trimmed, base, acceptMode)
      val exp = expectedTargetSeq(trimmed, base, acceptMode)
      val acc = ver.length() - 1
      val newLen = base + acc + 1
      val didTruncDf = depth > 0
      val didCommit = depth > 0
      val soloQueued = 0
      val sOut = {
        ...s3, trunkLen: newLen, remaining: max2(0, s3.remaining - ver.length()), lastToken: ver[acc],
        replay: acc, proposed: s3.proposed + depth, accepted: s3.accepted + acc, steps: s3.steps + 1,
        lookupProposed: s3.lookupProposed + (if (useLookup) depth else 0),
        dflashEnd: newLen,
        dflashValid: (if (s3.dflashEnd == base) s3.dflashValid else 0) + acc + 1,
      }
      reply({ ...withSlot(w, slotId, sOut), draftCommits: w.draftCommits + soloQueued }, {
        ...EMPTY_REPORT, depth: depth, cap: cap, accepted: acc, base: base,
        truncLen: if (didTruncDf) newLen else -1, emittedLen: ver.length(),
        parityOk: ver == exp, draftsOk: draftsValid(trimmed, s3.remaining, s3.grammar),
        dfSoloCommit: didCommit, lookupUsed: useLookup,
      })
    } else if (s3.mtpOff) {
      val ver = verifiedTokens([], base, acceptMode)
      val mtpOffCtoks = s3.ctoks
      val mtpOffStk = s3.stkRows
      val sOut = { ...s3, trunkLen: base + 1, remaining: max2(0, s3.remaining - 1),
                   lastToken: ver[0], replay: 0, steps: s3.steps + 1, lead: false,
                   ctoks: mtpOffCtoks, stkRows: mtpOffStk }
      reply(withSlot(w, slotId, sOut), { ...EMPTY_REPORT, cap: cap, base: base, emittedLen: 1 })
    } else {
      val s4 = fitMtp(s3, s3.ctoks.length(), max2(s3.spec, s3.lookup))
      val bound = boundedDraftDepth(max2(s4.spec, s4.lookup), CTX, base, s4.mpos, s4.ctoks.length(), MTP_CAP)
      val limit = if (s4.sampled) min2(bound, s4.remaining - 1) else bound
      val room = draftRoom(s4.remaining)
      if (bound <= 0) {
        val ver = verifiedTokens([], base, acceptMode)
        val sOut = { ...s4, mtpOff: true, trunkLen: base + 1, remaining: max2(0, s4.remaining - 1),
                     lastToken: ver[0], replay: 0, steps: s4.steps + 1, lead: false }
        reply(withSlot(w, slotId, sOut), { ...EMPTY_REPORT, cap: cap, base: base, emittedLen: 1 })
      } else if (cap > 0 and limit > 0) {
        val depthReq = min4(s4.spec, limit, cap, room)
        val copyDepth = min4(max2(s4.spec, s4.lookup), limit, cap, room)
        val rc = s4.ctoks.length()
        val useLookup = s4.lookup >= 2 and copyDepth >= 2 and s4.steps == 0
        val sFed = feedDeviceMtp(s4, s4.mpos, safeSlice(s4.stkRows, 0, rc), rc)
        val s5 = { ...sFed, mpos: sFed.mpos + rc, lead: false }
        val raw = rawDrafts(depthReq, copyDepth, if (useLookup) 3 else draftMode, useLookup)
        val trimmed = cutGrammarList(trimDraftsList(raw, if (useLookup) copyDepth else room), s5.grammar)
        val depth = trimmed.length()
        val inputLen = depth + 1
        // batch_spec_accept.h:139-140
        val overlap = wantOverlap and inputLen > 1 and not(s5.grammar) and not(s5.mtpOff) and
                      not(s5.needsReset) and overlappingMtpWindowFits(s5.mpos, inputLen, MTP_CAP)
        val ver = verifiedTokens(trimmed, base, acceptMode)
        val exp = expectedTargetSeq(trimmed, base, acceptMode)
        val acc = ver.length() - 1
        val truncTarget = base + acc + 1
        val didTrunc = depth > 0
        val newRows = range(0, acc + 1).foldl([], (a, r) => a.append(base + r))
        val sPostMtp = if (overlap) {
          val fedOv = if (acc > 0) feedDeviceMtp(s5, s5.mpos, safeSlice(newRows, 0, acc), acc) else s5
          { ...fedOv, mpos: fedOv.mpos + acc, ctoks: [ver[acc]], stkRows: [base + acc] }
        } else {
          { ...s5, ctoks: ver, stkRows: newRows }
        }
        val sTallied = {
          ...sPostMtp,
          trunkLen: base + acc + 1, remaining: max2(0, sPostMtp.remaining - ver.length()),
          lastToken: ver[ver.length() - 1],
          replay: acc, proposed: sPostMtp.proposed + depth, accepted: sPostMtp.accepted + acc,
          steps: sPostMtp.steps + 1,
          lookupProposed: sPostMtp.lookupProposed + (if (useLookup) depth else 0),
        }
        val canLead = w.draftLead and not(sTallied.sampled) and not(sTallied.mtpOff) and
                      not(sTallied.needsReset) and sTallied.spec > 0 and
                      sTallied.ctoks.length() > 0 and sTallied.ctoks.length() <= MAX_ROWS
        val sLeadPrep = if (canLead) fitMtp(sTallied, sTallied.ctoks.length(), max2(sTallied.spec, sTallied.lookup))
                        else sTallied
        val leadBound = if (canLead) boundedDraftDepth(max2(sLeadPrep.spec, sLeadPrep.lookup), CTX,
                                                       sLeadPrep.trunkLen, sLeadPrep.mpos,
                                                       sLeadPrep.ctoks.length(), MTP_CAP)
                        else 0
        val runLead = canLead and leadBound > 0
        val sFinal = if (runLead) { ...sLeadPrep, lead: true } else sLeadPrep
        val nextOwner = if (runLead) slotId else w.leadOwner
        val other = 1 - slotId
        val otherAdj = if (runLead) { ...w.slots.get(other), lead: false } else w.slots.get(other)
        val wOut = { ...withSlot(withSlot(w, slotId, sFinal), other, otherAdj), leadOwner: nextOwner }
        reply(wOut, {
          ...EMPTY_REPORT, depth: depth, cap: cap, accepted: acc, base: base,
          truncLen: if (didTrunc) truncTarget else -1, overlapped: overlap, emittedLen: ver.length(),
          parityOk: ver == exp, draftsOk: draftsValid(trimmed, s4.remaining, s4.grammar),
          lookupUsed: useLookup, didLead: runLead, consumed: true, mtpCalled: true,
        })
      } else {
        val ver = verifiedTokens([], base, acceptMode)
        val sPost = if (s4.needsReset) {
          { ...s4, ctoks: [ver[0]], stkRows: [base] }
        } else {
          { ...s4, ctoks: s4.ctoks.append(ver[0]), stkRows: s4.stkRows.append(base) }
        }
        val sOut = { ...sPost, trunkLen: base + 1, remaining: max2(0, sPost.remaining - 1),
                     lastToken: ver[0], replay: 0, steps: sPost.steps + 1, lead: false }
        reply(withSlot(w, slotId, sOut), { ...EMPTY_REPORT, cap: cap, base: base, emittedLen: 1 })
      }
    }
  }

  // Packed VerifyStep across both active slots: ProposeAll -> Accept(packed=true) -> Settle.
  pure def packedAcceptOne(s0: Slot, cap: int, acceptMode: int, skipDrafts: bool): (Slot, int, int, bool, bool, bool) = {
    val base = s0.trunkLen
    val s1 = pendingSlot(s0, s0.lastToken)
    if (skipDrafts) {
      val ver = verifiedTokens([], base, acceptMode)
      if (s1.mtpOff) {
        val out = { ...s1, trunkLen: base + 1, remaining: max2(0, s1.remaining - 1),
                    lastToken: ver[0], replay: 0, steps: s1.steps + 1, lead: false,
                    dflashEnd: if (s1.dflash) base + 1 else s1.dflashEnd,
                    dflashValid: if (s1.dflash) ((if (s1.dflashEnd == base) s1.dflashValid else 0) + 1) else s1.dflashValid }
        (out, 0, 0, false, false, false)
      } else {
        val nr = if (not(s1.needsReset)) s1.restarts + 1 else s1.restarts
        val out = { ...s1, trunkLen: base + 1, remaining: max2(0, s1.remaining - 1),
                    lastToken: ver[0], replay: 0, steps: s1.steps + 1, lead: false,
                    ctoks: [ver[0]], stkRows: [base], needsReset: true, restarts: nr }
        (out, 0, 0, false, false, false)
      }
    } else if (s1.dflash) {
      val room = min3(cap, draftRoom(s1.remaining), CTX - base - 1)
      val raw = if (room <= 0 or s1.spec <= 0) [] else rawDrafts(min2(s1.spec, room), room, 0, false)
      val trimmed = cutGrammarList(trimDraftsList(raw, room), s1.grammar)
      val depth = trimmed.length()
      val ver = verifiedTokens(trimmed, base, acceptMode)
      val acc = ver.length() - 1
      val newLen = base + acc + 1
      val out = {
        ...s1, trunkLen: newLen, remaining: max2(0, s1.remaining - ver.length()), lastToken: ver[acc],
        replay: acc, proposed: s1.proposed + depth, accepted: s1.accepted + acc,
        steps: s1.steps + 1, dflashEnd: newLen,
        dflashValid: (if (s1.dflashEnd == base) s1.dflashValid else 0) + acc + 1,
      }
      (out, depth, acc, depth > 0, false, false)
    } else if (s1.mtpOff) {
      val ver = verifiedTokens([], base, acceptMode)
      val out = { ...s1, trunkLen: base + 1, remaining: max2(0, s1.remaining - 1),
                  lastToken: ver[0], replay: 0, steps: s1.steps + 1, lead: false }
      (out, 0, 0, false, false, false)
    } else {
      val s2 = if (cap > 0) ensureMtpReady(s1) else s1
      val s3 = if (not(s2.needsReset)) trimSlot(s2, MAX_ROWS) else s2
      val s4 = fitMtp(s3, s3.ctoks.length(), max2(s3.spec, s3.lookup))
      val bound = boundedDraftDepth(max2(s4.spec, s4.lookup), CTX, base, s4.mpos, s4.ctoks.length(), MTP_CAP)
      val limit = if (s4.sampled) min2(bound, s4.remaining - 1) else bound
      val room = draftRoom(s4.remaining)
      if (bound <= 0) {
        val ver = verifiedTokens([], base, acceptMode)
        val out = { ...s4, mtpOff: true, trunkLen: base + 1, remaining: max2(0, s4.remaining - 1),
                    lastToken: ver[0], replay: 0, steps: s4.steps + 1, lead: false }
        (out, 0, 0, false, false, false)
      } else if (cap > 0 and limit > 0) {
        val depthReq = min4(s4.spec, limit, cap, room)
        val rc = s4.ctoks.length()
        val sFed = feedDeviceMtp(s4, s4.mpos, safeSlice(s4.stkRows, 0, rc), rc)
        val s5 = { ...sFed, mpos: sFed.mpos + rc, lead: false }
        val raw = rawDrafts(depthReq, depthReq, 0, false)
        val trimmed = cutGrammarList(trimDraftsList(raw, room), s5.grammar)
        val depth = trimmed.length()
        val ver = verifiedTokens(trimmed, base, acceptMode)
        val acc = ver.length() - 1
        val newLen = base + acc + 1
        val newRows = range(0, acc + 1).foldl([], (a, r) => a.append(base + r))
        val out = {
          ...s5, trunkLen: newLen, remaining: max2(0, s5.remaining - ver.length()), lastToken: ver[acc],
          replay: acc, proposed: s5.proposed + depth, accepted: s5.accepted + acc,
          steps: s5.steps + 1, ctoks: ver, stkRows: newRows,
        }
        (out, depth, acc, depth > 0, true, true)
      } else {
        val ver = verifiedTokens([], base, acceptMode)
        val sPost = if (s4.needsReset) {
          { ...s4, ctoks: [ver[0]], stkRows: [base] }
        } else {
          val nextCtoks = s4.ctoks.append(ver[0])
          val nextStkRows = s4.stkRows.append(base)
          { ...s4, ctoks: nextCtoks, stkRows: nextStkRows }
        }
        val out = { ...sPost, trunkLen: base + 1, remaining: max2(0, sPost.remaining - 1),
                    lastToken: ver[0], replay: 0, steps: sPost.steps + 1, lead: false }
        (out, 0, 0, false, false, false)
      }
    }
  }

  pure def doPackedVerify(w: World, cap0: int, cap1: int, acceptMode: int, skipDrafts: bool): Result = {
    val s0 = w.slots.get(0)
    val s1 = w.slots.get(1)
    val (p0, d0, a0, tr0, c0, m0) = packedAcceptOne(s0, cap0, acceptMode, skipDrafts)
    val (p1, d1, a1, tr1, c1, m1) = packedAcceptOne(s1, cap1, acceptMode, skipDrafts)
    val commitsQueued = if (w.dflashEngine) 2 else 0
    val f0 = flushSlot(p0)
    val f1 = flushSlot(p1)
    val wOut = { ...withSlot(withSlot(w, 0, f0), 1, f1), draftCommits: 0 }
    reply(wOut, {
      ...EMPTY_REPORT, depth: d0, cap: cap0, accepted: a0, base: s0.trunkLen,
      truncLen: if (tr0) s0.trunkLen + a0 + 1 else -1, emittedLen: a0 + 1,
      dfDrained: commitsQueued, consumed: c0,
      mtpCalled: m0 or m1 or (f0.flushes > p0.flushes) or (f1.flushes > p1.flushes),
    })
  }

  // BatchSpecDecoderT::Commit + Packed (batch_spec_decoder.h:333-339, batch_spec_accept.h:159-185)
  pure def doCommitPacked(w: World, slotId: int, highConcSkip: bool): Result = {
    val s0 = w.slots.get(slotId)
    val s1 = pendingSlot(s0, s0.lastToken)
    val tok = targetBonusTok(s1.trunkLen, 0)
    val base = s1.trunkLen
    if (s1.mtpOff) {
      val sOut = { ...s1, trunkLen: base + 1, remaining: max2(0, s1.remaining - 1),
                   lastToken: tok, replay: 0, lead: false,
                   dflashEnd: if (s1.dflash) base + 1 else s1.dflashEnd,
                   dflashValid: if (s1.dflash) ((if (s1.dflashEnd == base) s1.dflashValid else 0) + 1) else s1.dflashValid }
      reply(withSlot(w, slotId, sOut), { ...EMPTY_REPORT, base: base, emittedLen: 1 })
    } else if (highConcSkip or s1.needsReset) {
      val nr = if (not(s1.needsReset)) s1.restarts + 1 else s1.restarts
      val sOut = { ...s1, trunkLen: base + 1, remaining: max2(0, s1.remaining - 1),
                   lastToken: tok, replay: 0, lead: false,
                   ctoks: [tok], stkRows: [base], needsReset: true, restarts: nr }
      reply(withSlot(w, slotId, sOut), { ...EMPTY_REPORT, base: base, emittedLen: 1 })
    } else {
      val sApp = { ...s1, trunkLen: base + 1, remaining: max2(0, s1.remaining - 1),
                   lastToken: tok, replay: 0, lead: false,
                   ctoks: s1.ctoks.append(tok), stkRows: s1.stkRows.append(base) }
      val sOut = flushSlot(sApp)
      reply(withSlot(w, slotId, sOut), {
        ...EMPTY_REPORT, base: base, emittedLen: 1, mtpCalled: sOut.flushes > sApp.flushes,
      })
    }
  }

  // ---- Close / Settle / Restored / RestoredCarry / Queries (batch_spec_decoder.h:86-197) --
  pure def doClose(w: World, slotId: int): Result = {
    val s0 = w.slots.get(slotId)
    val snap: ClosedSnap = { valid: true, mpos: s0.mpos, ctoks: s0.ctoks, full: stateFull(s0) }
    val sClosed = {
      ...EMPTY_SLOT,
      stkRows: s0.stkRows, carryRow: -1, held: s0.held, closed: snap, restoredCarry: false,
      dflashEnd: s0.dflashEnd, dflashValid: s0.dflashValid,
      devMtpLen: s0.devMtpLen, devMtpLastRow: s0.devMtpLastRow,
      devMtpGap: s0.devMtpGap, devMtpDup: s0.devMtpDup,
    }
    reply(withSlot(w, slotId, sClosed), EMPTY_REPORT)
  }

  pure def doSettle(w: World, slotId: int, logical: int): Result = {
    val s0 = w.slots.get(slotId)
    val closed = s0.closed
    val s1 = { ...s0, closed: NO_CLOSED, held: NO_HELD }
    if (not(closed.valid) or not(closed.full)) {
      reply(withSlot(w, slotId, s1), { ...EMPTY_REPORT, status: "none", queriedHeld: NO_HELD })
    } else {
      val carryIdx = mtpTailFlushCarry(closed.mpos, closed.ctoks.length(), logical, MAX_ROWS, MTP_CAP)
      if (carryIdx < 0) {
        reply(withSlot(w, slotId, s1), { ...EMPTY_REPORT, status: "none", queriedHeld: NO_HELD })
      } else {
        val s2 = if (carryIdx > 0) feedDeviceMtp(s1, closed.mpos, safeSlice(s1.stkRows, 0, carryIdx), carryIdx) else s1
        val newHeld: MtpHeld = { valid: true, length: logical, origin: 0 }
        val s3 = { ...s2, carryRow: s2.stkRows[carryIdx], held: newHeld }
        reply(withSlot(w, slotId, s3), {
          ...EMPTY_REPORT, status: "ok", queriedHeld: newHeld, mtpCalled: carryIdx > 0,
        })
      }
    }
  }

  pure def doRestored(w: World, slotId: int, h: MtpHeld): Result = {
    val s0 = w.slots.get(slotId)
    val newDevLen = if (h.valid) heldMpos(h) else 0
    val newLastRow = if (h.valid and heldMpos(h) > 0) h.length - 2 else -1
    val s1 = {
      ...s0, held: h, closed: NO_CLOSED, restoredCarry: false,
      carryRow: if (h.valid) h.length - 1 else -1,
      devMtpLen: newDevLen, devMtpLastRow: newLastRow, devMtpGap: false, devMtpDup: false,
    }
    reply(withSlot(w, slotId, s1), EMPTY_REPORT)
  }

  pure def doRestoredCarry(w: World, slotId: int): Result = {
    val s0 = w.slots.get(slotId)
    reply(withSlot(w, slotId, { ...s0, restoredCarry: true, carryRow: PROMPT_SHORT - 1 }), EMPTY_REPORT)
  }

  pure def doQuery(w: World, slotId: int, kind: int): Result = {
    val s = w.slots.get(slotId)
    if (kind == 0) {
      val ok = s.active and stateFull(s) and s.haveCarry and s.ctoks.length() == 0 and
               s.cursor > 0 and s.mpos == s.cursor - 1
      val h: MtpHeld = if (ok) { valid: true, length: s.cursor, origin: 0 } else NO_HELD
      reply(w, { ...EMPTY_REPORT, status: if (ok) "ok" else "none", queriedHeld: h })
    } else if (kind == 1) {
      val ok = s.active and not(s.dflash) and s.haveCarry and not(s.mtpOff) and
               not(s.needsReset) and s.restarts == 0 and s.ctoks.length() == 0 and
               s.replay == 0 and s.mpos >= 0 and s.origin + s.mpos + 1 == s.cursor
      val h: MtpHeld = if (ok) { valid: true, length: s.cursor, origin: s.origin } else NO_HELD
      reply(w, { ...EMPTY_REPORT, status: if (ok) "ok" else "throw", queriedHeld: h })
    } else if (kind == 2) {
      val hc = s.active and not(s.dflash) and s.haveCarry
      reply(w, { ...EMPTY_REPORT, status: if (hc) "true" else "false" })
    } else {
      val reqSpec = if (kind == 3) 2 else 0
      val can = if (reqSpec <= 0) true
                else if (w.dflashEngine) false
                else pdMtpWarmupFits(reqSpec, PROMPT_LONG, 0, MTP_CAP)
      reply(w, { ...EMPTY_REPORT, status: if (can) "true" else "false" })
    }
  }

  // ---- Initial worlds and command dispatch -------------------------------------------------
  pure def baseWorld(df: bool, lead: bool): World = {
    slots: SLOTS.mapBy(_ => EMPTY_SLOT),
    dflashEngine: df, draftLead: lead, leadOwner: -1, draftCommits: 0, done: false,
  }

  pure def openReady(w: World, slotId: int, promptLen: int, spec: int, lookup: int,
                     mtpPrefix: int, sampled: bool, grammar: bool): World = {
    val r1 = openCore(w, slotId, promptLen, 0, spec, lookup, mtpPrefix, sampled, grammar, 0, false,
                      false, false, false, 0, 0, 0)
    val r2 = doChunk(r1.w, slotId, promptLen, false)
    doFirst(r2.w, slotId).w
  }

  pure def begin(mode: str): World =
    if (mode == "verify") {
      val w1 = openReady(baseWorld(false, true), 0, PROMPT_LONG, 2, 0, 0, false, false)
      openReady(w1, 1, PROMPT_SHORT, 2, 0, 0, true, false)
    } else if (mode == "dflash") {
      baseWorld(true, false)
    } else if (mode == "fork") {
      openReady(baseWorld(false, false), 0, PROMPT_SHORT, 2, 0, 0, false, false)
    } else {
      baseWorld(false, true)
    }

  pure def applyCmd(w: World, c: Command): Result = {
    if (c.op == "finish") {
      reply({ ...w, done: true }, EMPTY_REPORT)
    } else if (c.op == "open") {
      if (c.arg == 0) openCore(w, c.slot, PROMPT_SHORT, 0, 2, 0, 0, false, false, 0, false, false, false, false, 0, 0, 0)
      else if (c.arg == 1) openCore(w, c.slot, PROMPT_LONG, 0, 2, 0, 2, false, false, 0, false, false, false, false, 0, 0, 0)
      else if (c.arg == 2) openCore(w, c.slot, PROMPT_LONG, 4, 2, 0, 0, false, false, 0, false, false, false, false, 0, 0, 0)
      else if (c.arg == 3) openCore(w, c.slot, PROMPT_SHORT, 4, 2, 0, 0, false, false, 0, false, false, false, false, 0, 0, 0)
      else if (c.arg == 4) openCore(w, c.slot, PROMPT_SHORT, 4, 2, 0, 2, false, false, 0, true, false, false, false, 0, 0, 0)
      else if (c.arg == 5) openCore(w, c.slot, PROMPT_LONG, 2, 2, 0, 2, false, false, 0, false, false, false, false, 0, 0, 0)
      else if (c.arg == 6) openCore(w, c.slot, PROMPT_LONG, 5, 2, 0, 2, false, false, 0, false, false, false, false, 0, 0, 0)
      else openCore(w, c.slot, PROMPT_LONG, 4, 2, 0, 2, false, false, 0, false, false, false, false, 0, 0, 0)
    } else if (c.op == "open_df") {
      if (c.arg == 0) openCore(w, c.slot, PROMPT_SHORT, 0, 3, 0, 0, false, false, 0, false, false, false, false, 0, 0, 0)
      else if (c.arg == 1) openCore(w, c.slot, PROMPT_LONG, 0, 3, 2, 0, false, false, 0, false, false, false, false, 0, 0, 0)
      else openCore(w, c.slot, PROMPT_SHORT, 0, 3, 0, 0, false, true, 1, false, false, false, false, 0, 0, 0)
    } else if (c.op == "open_grammar") {
      val closed = if (w.slots.get(c.slot).active) doClose(w, c.slot).w else w
      reply(openReady(closed, c.slot, PROMPT_SHORT, 2, 0, 0, false, true), EMPTY_REPORT)
    } else if (c.op == "open_lookup") {
      val closed = if (w.slots.get(c.slot).active) doClose(w, c.slot).w else w
      reply(openReady(closed, c.slot, PROMPT_LONG, 2, 2, 0, false, false), EMPTY_REPORT)
    } else if (c.op == "open_nospec") {
      val closed = if (w.slots.get(c.slot).active) doClose(w, c.slot).w else w
      reply(openReady(closed, c.slot, PROMPT_SHORT, 0, 0, 0, false, false), EMPTY_REPORT)
    } else if (c.op == "chunk") {
      val s = w.slots.get(c.slot)
      val left = s.promptLen - s.cursor
      if (c.arg == 0) doChunk(w, c.slot, min2(2, left), false)
      else doChunk(w, c.slot, left, true)
    } else if (c.op == "chunk_stacks") {
      val s = w.slots.get(c.slot)
      doChunkStacks(w, c.slot, s.promptLen - s.cursor, c.arg == 1)
    } else if (c.op == "first") {
      doFirst(w, c.slot)
    } else if (c.op == "solo") {
      if (c.arg == 0) doSolo(w, c.slot, 0, 0, false)
      else if (c.arg == 1) doSolo(w, c.slot, 0, 1, true)
      else if (c.arg == 2) doSolo(w, c.slot, 0, 2, false)
      else if (c.arg == 3) doSolo(w, c.slot, 1, 0, false)
      else if (c.arg == 4) doSolo(w, c.slot, 2, 0, true)
      else if (c.arg == 5) doSolo(w, c.slot, 3, 0, false)
      else doSolo(w, c.slot, 3, 1, false)
    } else if (c.op == "solo_df") {
      if (c.arg == 0) doSolo(w, c.slot, 0, 0, false)
      else if (c.arg == 1) doSolo(w, c.slot, 0, 1, false)
      else if (c.arg == 2) doSolo(w, c.slot, 3, 0, false)
      else doSolo(withSlot(w, c.slot, { ...w.slots.get(c.slot), remaining: 1 }), c.slot, 0, 0, false)
    } else if (c.op == "packed_verify") {
      if (c.arg == 0) doPackedVerify(w, 2, 2, 0, false)
      else if (c.arg == 1) doPackedVerify(w, 0, 2, 1, false)
      else doPackedVerify(w, 0, 0, 0, true)
    } else if (c.op == "commit_packed") {
      doCommitPacked(w, c.slot, c.arg == 1)
    } else if (c.op == "flush_overflow") {
      val s0 = w.slots.get(c.slot)
      val need = MAX_ROWS + 1 - max2(1, s0.ctoks.length())
      val stepsToRun = min2(max2(need, 1), CTX - s0.trunkLen)
      val wFin = range(0, stepsToRun).foldl(w, (cur, _) => doCommitPacked(cur, c.slot, false).w)
      reply(wFin, { ...EMPTY_REPORT, mtpCalled: wFin.slots.get(c.slot).flushes > s0.flushes })
    } else if (c.op == "saturate_ctx") {
      val s0 = w.slots.get(c.slot)
      doSolo(withSlot(w, c.slot, { ...s0, trunkLen: CTX - 1 }), c.slot, 0, 0, false)
    } else if (c.op == "extend") {
      if (c.arg == 0) doExtend(w, c.slot, 2, 0, 0)
      else if (c.arg == 1) doExtend(w, c.slot, 3, 2, 0)
      else doExtend(w, c.slot, 2, 0, 1)
    } else if (c.op == "fork_open") {
      doForkOpen(w, c.slot, 1 - c.slot)
    } else if (c.op == "close") {
      doClose(w, c.slot)
    } else if (c.op == "settle") {
      val cl = w.slots.get(c.slot).closed
      val logical = if (c.arg == 0) (if (cl.valid and cl.ctoks.length() > 0) cl.mpos + cl.ctoks.length() else PROMPT_SHORT)
                    else if (c.arg == 1) (if (cl.valid) cl.mpos + 1 else 1)
                    else (if (cl.valid) cl.mpos else 0)
      doSettle(w, c.slot, logical)
    } else if (c.op == "restored") {
      val h: MtpHeld = if (c.arg == 0) NO_HELD
                       else if (c.arg == 1) { valid: true, length: 4, origin: 0 }
                       else if (c.arg == 2) { valid: true, length: 4, origin: 2 }
                       else { valid: true, length: 4, origin: 1 }
      doRestored(w, c.slot, h)
    } else if (c.op == "restored_carry") {
      doRestoredCarry(w, c.slot)
    } else {
      doQuery(w, c.slot, c.arg)
    }
  }

  // ---- Phased per-mode command schedules ---------------------------------------------------
  pure def lifecycleCmds(w: World): Set[Command] = {
    val s0 = w.slots.get(0)
    val s1 = w.slots.get(1)
    if (w.done) Set()
    else if (not(s0.active)) {
      if (s0.closed.valid) Set(cmd("settle", 0, 0), cmd("settle", 0, 1), cmd("settle", 0, 2), cmd("finish", 0, 0))
      else if (s0.held.valid) Set(cmd("open", 0, 2), cmd("open", 0, 4), cmd("restored", 0, 0), cmd("settle", 0, 0), cmd("finish", 0, 0))
      else if (s0.restoredCarry) Set(cmd("open", 0, 3), cmd("restored", 0, 0))
      else Set(cmd("open", 0, 0), cmd("open", 0, 4), cmd("restored", 0, 1), cmd("restored_carry", 0, 0),
               cmd("query", 0, 2), cmd("query", 0, 3))
    } else if (s0.cursor < s0.promptLen) {
      Set(cmd("chunk", 0, 0), cmd("chunk", 0, 1), cmd("chunk_stacks", 0, 0), cmd("chunk_stacks", 0, 1))
    } else if (not(s0.firstDone)) {
      Set(cmd("first", 0, 0), cmd("query", 0, 0), cmd("query", 0, 1), cmd("query", 0, 2))
    } else if (s0.steps == 0) {
      val base = Set(cmd("solo", 0, 0), cmd("solo", 0, 1), cmd("close", 0, 0))
      val withExt = if (s0.reqId < 10 and s0.trunkLen <= CTX - 4) base.union(Set(cmd("extend", 0, 1))) else base
      if (not(s1.active) and not(s1.closed.valid)) withExt.union(Set(cmd("open", 1, 0))) else withExt
    } else if (s0.steps == 1) {
      val base = Set(cmd("close", 0, 0))
      val withExt = if (s0.reqId < 10 and s0.trunkLen <= CTX - 4) base.union(Set(cmd("extend", 0, 0), cmd("extend", 0, 1))) else base
      val withPeer = if (s1.active) withExt.union(Set(cmd("close", 1, 0))) else withExt
      if (s0.trunkLen < CTX - 1) withPeer.union(Set(cmd("solo", 0, 0))) else withPeer
    } else {
      Set(cmd("close", 0, 0))
    }
  }

  pure def verifyCmds(w: World): Set[Command] = {
    val s0 = w.slots.get(0)
    val s1 = w.slots.get(1)
    if (w.done) Set()
    else if (s0.cursor < s0.promptLen) Set(cmd("chunk", 0, 1))
    else if (not(s0.firstDone)) Set(cmd("first", 0, 0))
    else if (s0.steps >= 2 or s1.steps >= 2 or s0.flushes > 0 or s0.trunkLen >= CTX or s1.trunkLen >= CTX) Set(cmd("finish", 0, 0))
    else if (s0.mtpOff) {
      val b0 = Set(cmd("solo", 0, 0), cmd("finish", 0, 0))
      val b1 = if (s0.trunkLen < 7) b0.union(Set(cmd("commit_packed", 0, 0))) else b0
      if (s0.reqId < 50 and s0.trunkLen <= CTX - 4) b1.union(Set(cmd("extend", 0, 0))) else b1
    }
    else if (s0.spec == 0) Set(cmd("solo", 0, 0), cmd("finish", 0, 0))
    else if (s0.grammar) Set(cmd("solo", 0, 4), cmd("finish", 0, 0))
    else if (s0.lookup > 0) (if (s0.steps == 0) Set(cmd("solo", 0, 5), cmd("solo", 0, 6)) else Set(cmd("solo", 0, 0), cmd("finish", 0, 0)))
    else if (s0.needsReset) {
      val base = Set(cmd("solo", 0, 0), cmd("commit_packed", 0, 0))
      if (s0.reqId < 10 and s0.trunkLen <= CTX - 4) base.union(Set(cmd("extend", 0, 0))) else base
    }
    else if (s0.steps == 0 and s1.steps == 0) {
      Set(cmd("solo", 0, 0), cmd("solo", 0, 1), cmd("solo", 0, 2), cmd("solo", 0, 3),
          cmd("solo", 1, 0),
          cmd("packed_verify", 0, 0), cmd("packed_verify", 0, 1), cmd("packed_verify", 0, 2),
          cmd("commit_packed", 0, 1), cmd("flush_overflow", 0, 0),
          cmd("saturate_ctx", 0, 0), cmd("open_grammar", 0, 0), cmd("open_lookup", 0, 0),
          cmd("open_nospec", 0, 0))
    } else {
      val base = Set(cmd("solo", 0, 0), cmd("solo", 0, 1), cmd("commit_packed", 0, 0), cmd("finish", 0, 0))
      if (s0.trunkLen < CTX - 2 and s1.trunkLen < CTX - 2) base.union(Set(cmd("packed_verify", 0, 0))) else base
    }
  }

  pure def warmupCmds(w: World): Set[Command] = {
    val s0 = w.slots.get(0)
    if (w.done) Set()
    else if (not(s0.active)) {
      if (s0.held.valid) Set(cmd("open", 0, 2), cmd("open", 0, 4), cmd("open", 0, 7), cmd("finish", 0, 0))
      else Set(cmd("open", 0, 1), cmd("open", 0, 5), cmd("open", 0, 6),
               cmd("restored", 0, 1), cmd("restored", 0, 2), cmd("restored", 0, 3))
    } else if (s0.cursor < s0.promptLen) {
      Set(cmd("chunk", 0, 0), cmd("chunk", 0, 1))
    } else if (not(s0.firstDone)) {
      Set(cmd("first", 0, 0), cmd("query", 0, 0), cmd("query", 0, 1))
    } else if (s0.steps == 0) {
      val base = Set(cmd("solo", 0, 0), cmd("finish", 0, 0))
      if (s0.reqId < 10 and s0.trunkLen <= CTX - 4) base.union(Set(cmd("extend", 0, 1))) else base
    } else {
      Set(cmd("finish", 0, 0))
    }
  }

  pure def dflashCmds(w: World): Set[Command] = {
    val s0 = w.slots.get(0)
    val s1 = w.slots.get(1)
    if (w.done) Set()
    else if (not(s0.active)) {
      if (s0.closed.valid) Set(cmd("finish", 0, 0))
      else Set(cmd("open_df", 0, 0), cmd("open_df", 0, 1), cmd("open_df", 0, 2),
               cmd("query", 0, 3), cmd("query", 0, 4))
    } else if (s0.cursor < s0.promptLen) {
      Set(cmd("chunk", 0, 1))
    } else if (not(s0.firstDone)) {
      Set(cmd("first", 0, 0), cmd("query", 0, 0), cmd("query", 0, 1), cmd("query", 0, 2))
    } else if (s0.steps == 0) {
      val base = if (s0.lookup > 0) Set(cmd("solo_df", 0, 2), cmd("solo_df", 0, 3))
                 else Set(cmd("solo_df", 0, 0), cmd("solo_df", 0, 1), cmd("solo_df", 0, 3))
      val withExt = if (s0.reqId < 10 and s0.trunkLen <= CTX - 4) base.union(Set(cmd("extend", 0, 0), cmd("extend", 0, 2))) else base
      if (s0.lookup > 0) withExt
      else if (not(s1.active)) withExt.union(Set(cmd("open_df", 1, 0)))
      else if (s1.cursor < s1.promptLen) Set(cmd("chunk", 1, 1))
      else if (not(s1.firstDone)) Set(cmd("first", 1, 0))
      else if (s1.steps == 0 and s1.trunkLen < CTX - 2) Set(cmd("packed_verify", 0, 0), cmd("packed_verify", 0, 1))
      else Set(cmd("finish", 0, 0))
    } else {
      Set(cmd("close", 0, 0), cmd("finish", 0, 0))
    }
  }

  pure def forkCmds(w: World): Set[Command] = {
    val s0 = w.slots.get(0)
    val s1 = w.slots.get(1)
    if (w.done) Set()
    else if (not(s1.active)) {
      if (s1.closed.valid) Set(cmd("settle", 1, 0), cmd("finish", 0, 0))
      else if (s1.held.valid) (if (s0.active) Set(cmd("fork_open", 1, 0), cmd("restored", 1, 0)) else Set(cmd("finish", 0, 0)))
      else if (s0.active) Set(cmd("fork_open", 1, 0), cmd("restored", 1, 1), cmd("open", 1, 0))
      else Set(cmd("finish", 0, 0))
    } else if (s1.cursor < s1.promptLen) {
      Set(cmd("chunk", 1, 1))
    } else if (not(s1.firstDone)) {
      Set(cmd("first", 1, 0), cmd("query", 1, 0))
    } else if (s1.steps == 0) {
      val base = Set(cmd("solo", 1, 0), cmd("close", 1, 0))
      if (s0.active and s0.steps == 0) base.union(Set(cmd("solo", 0, 0), cmd("close", 0, 0))) else base
    } else {
      Set(cmd("close", 1, 0), cmd("finish", 0, 0))
    }
  }

  pure def allowedCmds(mode: str, w: World): Set[Command] =
    if (mode == "lifecycle") lifecycleCmds(w)
    else if (mode == "verify") verifyCmds(w)
    else if (mode == "warmup") warmupCmds(w)
    else if (mode == "dflash") dflashCmds(w)
    else forkCmds(w)

  var family: str
  var event: Command
  var prior: World
  var result: Result

  action init = {
    nondet scenario = MODES.oneOf()
    val w = begin(scenario)
    all {
      family' = scenario,
      event' = cmd("begin", 0, 0),
      prior' = w,
      result' = reply(w, EMPTY_REPORT),
    }
  }

  action step = {
    val w = result.w
    val cmds = allowedCmds(family, w)
    all {
      cmds != Set(),
      nondet request = cmds.oneOf()
      all {
        family' = family,
        event' = request,
        prior' = w,
        result' = applyCmd(w, request),
      },
    }
  }

  // ---- 16 Strong Safety Invariants ---------------------------------------------------------

  // 1. Contiguous MTP progression with zero gap and zero duplicate feed (Finding 1 target).
  val mtpContiguous = SLOTS.forall(i => {
    val s = result.w.slots.get(i)
    and {
      not(s.devMtpGap),
      not(s.devMtpDup),
      not(s.active and not(s.dflash) and not(s.mtpOff) and not(s.needsReset)) or
        (s.mpos >= 0 and s.mpos <= MTP_CAP and s.mpos == s.devMtpLen),
    }
  })

  // 2. Accepted draft bounds and exact replay == accepted tracking.
  val acceptedBounds = {
    val r = result.r
    val verifyOp = event.op == "solo" or event.op == "solo_df" or event.op == "packed_verify" or event.op == "saturate_ctx"
    and {
      not(verifyOp) or (0 <= r.accepted and r.accepted <= r.depth and r.depth <= r.cap and r.emittedLen == r.accepted + 1),
      not(event.op == "solo" or event.op == "solo_df" or event.op == "saturate_ctx") or
        result.w.slots.get(event.slot).replay == r.accepted,
      not(event.op == "first" or event.op == "commit_packed") or
        result.w.slots.get(event.slot).replay == 0,
      SLOTS.forall(i => {
        val s = result.w.slots.get(i)
        not(s.active) or (0 <= s.replay and s.replay <= MAX_ROWS)
      }),
    }
  }

  // 3. Exact Truncate(p.base + accepted + 1) when depth > 0, no Truncate when depth == 0.
  val exactTruncate = {
    val r = result.r
    val verifyOp = event.op == "solo" or event.op == "solo_df" or event.op == "packed_verify" or event.op == "saturate_ctx"
    not(verifyOp) or and {
      (r.truncLen >= 0) == (r.depth > 0),
      r.truncLen < 0 or r.truncLen == r.base + r.accepted + 1,
      result.w.slots.get(event.slot).trunkLen == r.base + r.accepted + 1,
    }
  }

  // 4. Emitted token parity with exact target draw.
  val emittedParity = {
    val r = result.r
    and {
      r.parityOk,
      not(event.op == "solo" or event.op == "solo_df") or r.emittedLen >= 1,
      SLOTS.forall(i => {
        val s = result.w.slots.get(i)
        not(s.active and s.firstDone and s.grammar) or s.lastToken != BAD_GRAM_TOK
      }),
    }
  }

  // 5. Pending-pair conservation across flush, trim, accept, packed, and close.
  val pendingConservation = SLOTS.forall(i => {
    val s = result.w.slots.get(i)
    not(s.active and not(s.dflash) and not(s.mtpOff)) or and {
      s.ctoks.length() <= MAX_ROWS,
      (s.flushes == 0 and s.steps == 0 and s.ctoks.length() == 0) or
        (s.ctoks.length() > 0 and s.ctoks.length() == s.stkRows.length()),
      not(s.firstDone and s.ctoks.length() > 0) or s.ctoks[s.ctoks.length() - 1] == s.lastToken,
      not(not(s.needsReset) and s.ctoks.length() > 0) or
        s.stkRows[s.stkRows.length() - 1] == s.trunkLen - 1,
      not(not(s.needsReset) and s.ctoks.length() > 1) or
        s.stkRows.indices().forall(k => k == 0 or s.stkRows[k] == s.stkRows[k - 1] + 1),
    }
  })

  // 6. Overlapped MTP consistency: eligibility, mpos += accepted, trunk copy at first + accepted.
  val overlapConsistency = {
    val r = result.r
    val pre = prior.slots.get(event.slot)
    val post = result.w.slots.get(event.slot)
    val preRc = max2(1, pre.ctoks.length())
    val preMpos = if (pre.needsReset) 0 else pre.mpos
    val startMpos = if (mtpRestart(preMpos, preRc, max2(pre.spec, pre.lookup), MTP_CAP)) 0 else preMpos
    val postOvMpos = startMpos + preRc + r.accepted
    val expMpos = if (prior.draftLead and not(pre.sampled) and pre.spec > 0 and
                      mtpRestart(postOvMpos, 1, max2(pre.spec, pre.lookup), MTP_CAP)) 0 else postOvMpos
    not(event.op == "solo" and r.overlapped) or and {
      r.depth > 0,
      not(pre.grammar),
      not(pre.mtpOff),
      r.consumed,
      post.mpos == expMpos,
      post.ctoks.length() == 1,
      post.stkRows.length() == 1,
      post.stkRows[0] == r.base + r.accepted,
    }
  }

  // 7. mtp_off bypass: no MTP calls, no mpos/ctoks mutation, and no MTP drafts once mtpOff is set.
  val mtpOffBypass = SLOTS.forall(i => {
    val pre = prior.slots.get(i)
    val post = result.w.slots.get(i)
    val stayedSameReq = pre.active and post.active and pre.reqId == post.reqId
    and {
      not(post.active and post.mtpOff) or not(stateFull(post)),
      not(stayedSameReq and pre.mtpOff) or and {
        post.mtpOff,
        not(event.slot == i and result.r.mtpCalled),
        post.mpos == pre.mpos,
        post.ctoks == pre.ctoks,
        not(not(post.dflash) and event.slot == i and (event.op == "solo" or event.op == "packed_verify")) or
          result.r.depth == 0,
      },
    }
  })

  // 8. Warmup start, Extend clamp, and FitMtp restart bounds.
  val warmupStartBounds = SLOTS.forall(i => {
    val s = result.w.slots.get(i)
    not(s.active) or and {
      0 <= s.mtpStart,
      s.mtpStart <= s.promptLen,
      not(s.continued and not(s.dflash)) or s.mtpStart <= s.cached,
      s.mpos >= 0,
      s.mpos <= MTP_CAP,
      s.restarts >= 0,
    }
  })

  // 9. Tally monotonicity within each open request lifetime.
  val tallyMonotonic = SLOTS.forall(i => {
    val pre = prior.slots.get(i)
    val post = result.w.slots.get(i)
    val sameReq = pre.active and post.active and pre.reqId == post.reqId
    and {
      not(post.active) or (post.proposed >= 0 and post.accepted >= 0 and post.accepted <= post.proposed and post.steps >= 0),
      not(sameReq) or and {
        post.proposed >= pre.proposed,
        post.accepted >= pre.accepted,
        post.steps >= pre.steps,
        post.restarts >= pre.restarts,
        post.flushes >= pre.flushes,
      },
    }
  })

  // 10. DFlash2 invariants: mtpOff, no carry, no PD pair, solo DFlashCommit vs packed draftCommits drain, Extend tenant guard.
  val dflashCommitBounds = {
    val w = result.w
    val r = result.r
    and {
      w.draftCommits == 0,
      SLOTS.forall(i => {
        val s = w.slots.get(i)
        not(s.active and s.dflash) or and {
          s.mtpOff,
          not(s.haveCarry),
          not(event.slot == i and r.mtpCalled),
          not(s.cursor == s.promptLen) or s.dflashEnd == s.trunkLen,
          s.dflashValid >= 0,
        }
      }),
      not(event.op == "solo_df") or (r.dfSoloCommit == (r.depth > 0)),
      not(event.op == "packed_verify" and w.dflashEngine) or (r.dfDrained == 2),
      not(event.op == "extend" and w.dflashEngine and event.arg == 2) or
        w.slots.get(event.slot).dflashValid == 0,
      not(event.op == "query" and w.dflashEngine and event.arg == 3) or r.status == "false",
      not(event.op == "query" and w.dflashEngine and event.arg == 4) or r.status == "true",
    }
  }

  // 11. Fork isolation and donor immutability.
  val forkIsolation = {
    val donorId = 1 - event.slot
    val preDonor = prior.slots.get(donorId)
    val postDonor = result.w.slots.get(donorId)
    val postDst = result.w.slots.get(event.slot)
    not(event.op == "fork_open") or and {
      postDonor == preDonor,
      not(preDonor.haveCarry and not(postDst.dflash)) or
        (postDst.haveCarry and postDst.carryRow == preDonor.carryRow),
    }
  }

  // 12. Close snapshot fidelity and single-use Settle consumption.
  val closedSettleFidelity = {
    val pre = prior.slots.get(event.slot)
    val post = result.w.slots.get(event.slot)
    and {
      not(event.op == "close") or and {
        not(post.active),
        post.closed.valid,
        post.closed.mpos == pre.mpos,
        post.closed.ctoks == pre.ctoks,
        post.closed.full == stateFull(pre),
        post.carryRow == -1,
        not(post.restoredCarry),
      },
      not(event.op == "settle") or and {
        not(post.closed.valid),
        (result.r.status == "ok") == (post.held.valid and post.held == result.r.queriedHeld),
        not(result.r.status == "ok") or (pre.closed.valid and pre.closed.full and post.held.origin == 0 and
          heldMpos(post.held) == post.held.length - 1),
      },
    }
  }

  // 13. BatchMtpHistory / BatchCacheMtpState / BatchMtpSlots compatibility.
  val cacheResumeCompat = {
    val r = result.r
    val s = result.w.slots.get(event.slot)
    and {
      not(event.op == "query" and event.arg == 0 and r.status == "ok") or
        (r.queriedHeld.valid and r.queriedHeld.origin == 0 and r.queriedHeld.length > 0 and
         stateFull(s) and s.haveCarry and s.ctoks.length() == 0 and s.mpos == r.queriedHeld.length - 1),
      not(event.op == "query" and event.arg == 1 and r.status == "ok") or
        (r.queriedHeld.valid and not(s.dflash) and s.haveCarry and not(s.mtpOff) and not(s.needsReset) and
         s.restarts == 0 and s.ctoks.length() == 0 and s.replay == 0 and
         r.queriedHeld.origin + s.mpos + 1 == r.queriedHeld.length),
      not(event.op == "open" and event.arg != 4 and r.status == "ok" and s.continued) or
        (s.mtpPrefix == 0 and s.origin == 0 and s.haveCarry and s.mpos == s.cached - 1),
      not(event.op == "restored" and event.arg == 0) or
        (not(s.held.valid) and not(s.closed.valid) and not(s.restoredCarry) and s.carryRow == -1),
    }
  }

  // 14. Multi-slot separation: single-slot operations never alter the peer slot (except Lead invalidation).
  val slotSeparation = {
    val singleOp = event.op != "begin" and event.op != "packed_verify" and event.op != "finish"
    val peer = 1 - event.slot
    val preP = prior.slots.get(peer)
    val postP = result.w.slots.get(peer)
    and {
      not(singleOp) or { ...postP, lead: preP.lead } == preP,
      not(result.w.slots.get(0).active and result.w.slots.get(1).active) or
        result.w.slots.get(0).reqId != result.w.slots.get(1).reqId,
    }
  }

  // 15. Deferred reset (mtp_needs_reset) recovery: never flushes stale KV; EnsureMtpReady resets before drafting.
  val resetRecovery = SLOTS.forall(i => {
    val pre = prior.slots.get(i)
    val post = result.w.slots.get(i)
    and {
      not(post.active and post.needsReset) or
        (not(stateFull(post)) and post.ctoks.length() <= 1),
      not(event.op == "solo" and event.slot == i and pre.active and pre.needsReset and not(pre.dflash) and pre.spec > 0) or
        (not(post.needsReset) and post.devMtpLen == post.mpos),
      not(event.op == "extend" and event.slot == i and pre.active and pre.needsReset and not(pre.dflash)) or
        (not(post.needsReset) and post.mpos == 0 and post.devMtpLen == 0),
    }
  })

  // 16. Stop-token trimming, DraftRoom bound, and grammar draft cutting.
  val stopAndGrammarDraftBounds = {
    val r = result.r
    val pre = prior.slots.get(event.slot)
    val post = result.w.slots.get(event.slot)
    and {
      r.draftsOk,
      not(event.op == "solo" and r.lookupUsed) or
        (post.lookupProposed == pre.lookupProposed + r.depth),
    }
  }

  // ---- Witnesses (each invariant must be broken to generate a named trace) -----------------
  val witnessLifecycleSettle = not(family == "lifecycle" and event.op == "settle" and result.r.status == "ok")
  val witnessLifecycleSettleTwice = not(family == "lifecycle" and event.op == "settle" and
    prior.slots.get(0).held.valid and prior.slots.get(0).held.length > PROMPT_SHORT and result.r.status == "none")
  val witnessLifecycleExtend = not(family == "lifecycle" and event.op == "extend" and event.arg == 1 and result.w.slots.get(0).continued)
  val witnessLifecycleEndResume = not(family == "lifecycle" and event.op == "open" and event.arg == 3 and result.w.slots.get(0).haveCarry and not(result.w.slots.get(0).continued))
  val witnessLifecyclePdReject = not(family == "lifecycle" and event.op == "open" and event.arg == 4 and result.r.status == "throw")
  val witnessLifecycleSkipWarm = not(family == "lifecycle" and event.op == "chunk_stacks" and event.arg == 1)
  val witnessVerifyOverlap = not(family == "verify" and event.op == "solo" and result.r.overlapped and result.r.accepted > 0)
  val witnessVerifySampled = not(family == "verify" and event.op == "solo" and event.slot == 1 and result.r.accepted > 0)
  val witnessVerifyGrammar = not(family == "verify" and event.op == "solo" and event.arg == 4 and prior.slots.get(0).grammar)
  val witnessVerifyLookup = not(family == "verify" and event.op == "solo" and result.r.lookupUsed and result.r.accepted > 0)
  val witnessVerifyPostLookup = not(family == "verify" and event.op == "solo" and prior.slots.get(0).lookupProposed > 0)
  val witnessVerifyStopTrim = not(family == "verify" and event.op == "solo" and event.arg == 3 and result.r.depth == 1)
  val witnessVerifyPacked = not(family == "verify" and event.op == "packed_verify" and event.arg == 0)
  val witnessVerifyMixedCap = not(family == "verify" and event.op == "packed_verify" and event.arg == 1)
  val witnessVerifySkipDrafts = not(family == "verify" and event.op == "packed_verify" and event.arg == 2)
  val witnessVerifyFlush = not(family == "verify" and event.op == "flush_overflow" and result.w.slots.get(0).flushes > 0)
  val witnessVerifyMtpOff = not(family == "verify" and event.op == "saturate_ctx" and result.w.slots.get(0).mtpOff)
  val witnessVerifyPostMtpOff = not(family == "verify" and event.op == "solo" and prior.slots.get(0).mtpOff and not(prior.slots.get(0).dflash))
  val witnessVerifyMtpOffPacked = not(family == "verify" and event.op == "commit_packed" and prior.slots.get(0).mtpOff and not(prior.slots.get(0).dflash))
  val witnessVerifyMtpOffExtend = not(family == "verify" and event.op == "extend" and prior.slots.get(0).mtpOff and not(prior.slots.get(0).dflash))
  val witnessVerifyLead = not(family == "verify" and event.op == "solo" and result.r.didLead)
  val witnessVerifyResetRecover = not(family == "verify" and event.op == "solo" and prior.slots.get(0).needsReset and not(result.w.slots.get(0).needsReset))
  val witnessWarmupGridSplit = not(family == "warmup" and event.op == "chunk" and event.arg == 1 and result.w.slots.get(0).cursor == PROMPT_LONG)
  val witnessWarmupBounded = not(family == "warmup" and event.op == "open" and event.arg == 6 and result.w.slots.get(0).origin == 5)
  val witnessWarmupContinues = not(family == "warmup" and event.op == "open" and event.arg == 2 and result.w.slots.get(0).continued)
  val witnessWarmupPdPaired = not(family == "warmup" and event.op == "query" and event.arg == 1 and result.r.status == "ok")
  val witnessWarmupPdResume = not(family == "warmup" and event.op == "open" and event.arg == 4 and result.r.status == "ok")
  val witnessDFlashSoloCommit = not(family == "dflash" and event.op == "solo_df" and result.r.dfSoloCommit)
  val witnessDFlashZeroDepth = not(family == "dflash" and event.op == "solo_df" and event.arg == 3 and not(result.r.dfSoloCommit))
  val witnessDFlashPacked = not(family == "dflash" and event.op == "packed_verify" and result.r.dfDrained == 2)
  val witnessDFlashExtendSame = not(family == "dflash" and event.op == "extend" and event.arg == 0 and result.w.slots.get(0).dflashValid > 0)
  val witnessDFlashExtendDiff = not(family == "dflash" and event.op == "extend" and event.arg == 2 and result.w.slots.get(0).dflashValid == 0)
  val witnessForkClean = not(family == "fork" and event.op == "fork_open" and not(result.w.slots.get(1).forkStaleHeld))
  val witnessForkStaleHeld = not(family == "fork" and event.op == "fork_open" and result.w.slots.get(1).forkStaleHeld)
  val witnessForkStaleGap = not(family == "fork" and event.op == "solo" and event.slot == 1 and result.w.slots.get(1).devMtpGap)
}
