// Writers that share one TSV2 store. Each call of TapSegmentWriter holds flock on the folder from its first read to its last
// write (tap_segment_writer.h:247), so one action is one call. A call can also stop inside: a system call fails and the call
// throws, or the process is killed. The cut names that place. Lines are of engine/runtime/tap_segment_writer.h.
module writers {
  // Bounds. A length is a number of chunks of 128 bytes. The header of a record is in its first chunk.
  pure val WRITERS = Set("a", "b")
  pure val GROUPS = Set(1, 2)          // sync_group_records
  pure val CAPS = Set(5)               // max_segment_bytes
  pure val SIZES = Set(2, 3)           // record sizes
  pure val TAGS = Set(1, 2)            // the content of a record. Two writers can write the same record
  pure val MAX_APPENDS = 4
  pure val MAX_CUTS = 1
  pure val MAX_ROWS = 4                // max_index_bytes
  pure val BUDGET = 1108               // max_store_bytes, in bytes: 8 chunks and 3 rows
  pure val MAX_SEGMENT = 5             // more segments than the appends can reach

  // The fixes of this suite. false is the code of commit 2c66375.
  pure val FIX_FLUSH_INDEX = true      // a flush compares the index with the one of the group
  pure val FIX_BUFFER_CHECK = true     // name, end and headers of the buffered records
  pure val FIX_REOPEN = true           // an open file without a name is opened again
  pure val FIX_RESEAL = true           // the flush of a new segment seals the segment before it, not the write
  pure val FIX_CUT_FIRST = true        // no old byte stays behind the first bytes of a new record
  pure val FIX_FAILED_WRITE = true     // a failed write leaves no part of its record
  pure val FIX_STUCK = true            // a failed flush needs Recover
  pure val FIX_STAGING = true          // one staging name, and Recover removes it

  type Entry = { seg: int, off: int, size: int, tag: int }
  type Chunk = { size: int, tag: int, pos: int }
  type Writer = { up: bool, group: int, cap: int, committed: List[Entry], pending: List[Entry], fd: int, named: bool, stuck: bool }
  type Disk = { there: Set[int], data: int -> List[Chunk], index: bool, rows: List[Entry], staging: bool }
  // stop: "none", "fail" (the call throws) or "kill". at: the first system call that does not run.
  type Cut = { stop: str, at: str, k: int }
  // out: "ok", or why the call ended early: "failed", "killed", "recover", "changed", "buffer", "truncated", "budget", "full".
  type World = { d: Disk, w: str -> Writer, log: List[Entry], out: str, fired: bool }

  pure val DOWN: Writer = { up: false, group: 1, cap: 5, committed: [], pending: [], fd: -1, named: false, stuck: false }
  pure val NO_CUT: Cut = { stop: "none", at: "none", k: 0 }
  pure val FLUSH_CUTS: Set[Cut] = tuples(Set("fail", "kill"), Set("sync", "stage", "rename")).map(c => { stop: c._1, at: c._2, k: 0 })
  // A write that fails has at least one chunk left. A kill can also come after the last chunk.
  pure val WRITE_CUTS: Set[Cut] = tuples(Set("fail", "kill"), 0.to(3)).map(c => { stop: c._1, at: "write", k: c._2 })
  pure val CUTS = FLUSH_CUTS.union(WRITE_CUTS).union(Set(NO_CUT))

  var disk: Disk
  var w: str -> Writer
  var log: List[Entry]                 // ghost: each committed record, in the order of the commits
  var appends: int
  var cuts: int
  var refused: bool                    // ghost: an append with no buffered record was refused as changed by another writer

  pure def endOf(e: Entry): int = e.off + e.size
  pure def lastOf(l: List[Entry]): Entry = l[l.length() - 1]
  pure def elems(l: List[Entry]): Set[Entry] = l.indices().map(i => l[i])
  pure def record(len: int, tag: int): List[Chunk] = range(0, len).foldl([], (l, p) => l.append({ size: len, tag: tag, pos: p }))
  pure def chunks(l: List[Entry]): int = l.foldl(0, (sum, e) => sum + e.size)
  pure def setW(s: World, x: str, value: Writer): World = { ...s, w: s.w.set(x, value) }
  pure def done(s: World, out: str): World = { ...s, out: out }
  // The file after the first chunks of a new record. The code cuts the file at the offset before it writes.
  pure def overwrite(old: List[Chunk], off: int, new: List[Chunk]): List[Chunk] =
    if (not(FIX_CUT_FIRST) and old.length() > off + new.length()) old.slice(0, off).concat(new).concat(old.slice(off + new.length(), old.length()))
    else old.slice(0, off).concat(new)

  // SealCommittedSegmentLocked (:1369)
  pure def seal(d: Disk, e: Entry): Disk =
    if (d.data.get(e.seg).length() > endOf(e)) { ...d, data: d.data.set(e.seg, d.data.get(e.seg).slice(0, endOf(e))) } else d

  // VerifyBufferedEndLocked (:1353)
  pure def endIsMine(d: Disk, m: Writer): bool = m.named and d.data.get(m.fd).length() == endOf(lastOf(m.pending))
  // VerifyBufferedHeadersLocked (:1361)
  pure def headersAreMine(d: Disk, m: Writer): bool =
    elems(m.pending).forall(e => d.data.get(e.seg)[e.off] == { size: e.size, tag: e.tag, pos: 0 })

  // The process is gone. The kernel closes its files and drops its flock.
  pure def killed(s: World, x: str, d: Disk): World = { ...s, d: d, w: s.w.set(x, DOWN), out: "killed", fired: true }
  // A flush that throws after its first check.
  pure def failedFlush(s: World, x: str, d: Disk, out: str, fired: bool): World =
    { ...s, d: d, w: s.w.set(x, { ...s.w.get(x), stuck: FIX_STUCK }), out: out, fired: fired }

  // FlushLocked (:1290), with at least one buffered record.
  pure def flushLocked(s: World, x: str, cut: Cut): World = {
    val m = s.w.get(x)
    val front = m.pending[0]
    if (FIX_FLUSH_INDEX and s.d.rows != m.committed) failedFlush(s, x, s.d, "changed", false)
    else if (FIX_BUFFER_CHECK and not(if (endIsMine(s.d, m)) headersAreMine(s.d, m) else false)) failedFlush(s, x, s.d, "buffer", false)
    else {
      val d = if (FIX_RESEAL and front.off == 0 and m.committed.length() > 0) seal(s.d, lastOf(m.committed)) else s.d
      val rows = m.committed.concat(m.pending)
      // The rename (AtomicPublishAt, :400) shows the new index to all processes at once.
      val published = { ...s, d: { ...d, rows: rows, staging: if (FIX_STAGING) false else d.staging }, log: s.log.concat(m.pending) }
      if (cut.at == "sync") {
        if (cut.stop == "kill") killed(s, x, d) else failedFlush(s, x, d, "failed", true)
      } else if (cut.at == "stage") {
        // The guard of AtomicPublishAt removes the staging file of a failed write. A kill leaves it.
        if (cut.stop == "kill") killed(s, x, { ...d, staging: true })
        else failedFlush(s, x, { ...d, staging: if (FIX_STAGING) false else d.staging }, "failed", true)
      } else if (cut.at == "rename") {
        // The rename is done. The fsync of the folder after it does not run or fails.
        if (cut.stop == "kill") killed(published, x, published.d) else failedFlush(published, x, published.d, "failed", true)
      } else
        done(setW(published, x, { ...m, committed: rows, pending: [], stuck: false }), "ok")
    }
  }

  // EnsureActiveSegmentLocked (:1240) and WritePreparedLocked (:1247). Then Append buffers the record (:1084).
  pure def writeRecord(s: World, x: str, seg: int, off: int, len: int, tag: int, cut: Cut): World = {
    val m = s.w.get(x)
    val same = m.fd == seg and (m.named or not(FIX_REOPEN))
    val named = if (same) m.named else true
    val file = if (seg.in(s.d.there)) s.d.data.get(seg) else []
    val open = { ...s, d: if (named) { ...s.d, there: s.d.there.union(Set(seg)) } else s.d,
                 w: s.w.set(x, { ...m, fd: seg, named: named }) }
    val left = { val torn = overwrite(file, off, record(len, tag).slice(0, cut.k))
                 if (cut.stop == "fail" and FIX_FAILED_WRITE) torn.slice(0, off) else torn }
    if (named and file.length() < off) done(open, "truncated")
    else if (cut.at == "write") {
      val d = if (named) { ...open.d, data: open.d.data.set(seg, left) } else open.d
      if (cut.stop == "kill") killed(open, x, d) else { ...open, d: d, out: "failed", fired: true }
    } else {
      val d = if (named) { ...open.d, data: open.d.data.set(seg, file.slice(0, off).concat(record(len, tag))) } else open.d
      val n = { ...open.w.get(x), pending: m.pending.append({ seg: seg, off: off, size: len, tag: tag }) }
      val s2 = { ...setW(open, x, n), d: d, out: "ok" }
      if (n.pending.length() >= m.group) flushLocked(s2, x, cut) else s2
    }
  }

  // The part of Append before the write that refuses the record: the buffered ones become durable first (:1072).
  pure def refuse(s: World, x: str, out: str, cut: Cut): World = {
    val s2 = if (s.w.get(x).pending.length() > 0) flushLocked(s, x, cut) else done(s, "ok")
    if (s2.out == "ok") done(s2, out) else s2
  }

  // Append (:1061)
  pure def appendCall(s: World, x: str, len: int, tag: int, cut: Cut): World = {
    val old = s.w.get(x)
    val buffered = old.pending.length() > 0
    if (old.stuck) done(s, "recover")
    else if (buffered and s.d.rows != old.committed) done(s, "changed")
    else if (buffered and FIX_BUFFER_CHECK and not(endIsMine(s.d, old))) done(s, "buffer")
    else {
      val m = if (buffered) old else { ...old, committed: s.d.rows }
      val s1 = setW(s, x, m)
      val rows = m.committed.concat(m.pending)
      val n = rows.length() + 1
      // WouldExceedBudget (:1204)
      if (128 * (chunks(rows) + len) + 12 + 24 * n > BUDGET) refuse(s1, x, "budget", cut)
      else if (n > MAX_ROWS) refuse(s1, x, "full", cut)
      else {
        // NextSlotLocked (:1213)
        val back = if (n > 1) lastOf(rows) else { seg: 0, off: 0, size: 0, tag: 0 }
        if (endOf(back) + len <= m.cap) writeRecord(s1, x, back.seg, endOf(back), len, tag, cut)
        else {
          val s2 = if (buffered) flushLocked(s1, x, cut) else done(s1, "ok")
          if (s2.out != "ok") s2
          else writeRecord(if (FIX_RESEAL) s2 else { ...s2, d: seal(s2.d, back) }, x, back.seg + 1, 0, len, tag, cut)
        }
      }
    }
  }

  // Recover (:1028)
  pure def recovered(s: World, x: str): World = {
    val rows = s.d.rows
    val sealed = if (rows.length() > 0) seal(s.d, lastOf(rows)) else s.d
    val orphan = if (rows.length() > 0) lastOf(rows).seg + 1 else 0
    val d = { ...sealed, there: sealed.there.exclude(Set(orphan)), data: sealed.data.set(orphan, []),
              staging: if (FIX_STAGING) false else sealed.staging }
    // unlinkat (:1381): an open file of another writer loses its name.
    val others = s.w.keys().mapBy(y => {
      val m = s.w.get(y)
      if (y == x) { ...m, committed: rows, pending: [], fd: -1, named: false, stuck: false }
      else if (m.fd == orphan) { ...m, named: false } else m
    })
    { ...s, d: d, w: others, out: "ok" }
  }

  pure def world(d: Disk, ws: str -> Writer, l: List[Entry]): World = { d: d, w: ws, log: l, out: "ok", fired: false }
  action take(s: World): bool = all { disk' = s.d, w' = s.w, log' = s.log }

  action init = all {
    disk' = { there: Set(), data: 0.to(MAX_SEGMENT).mapBy(_ => []), index: false, rows: [], staging: false },
    w' = WRITERS.mapBy(_ => DOWN),
    log' = [],
    appends' = 0,
    cuts' = 0,
    refused' = false,
  }

  // The constructor (:990). It makes the first index. A kill before the rename leaves the staging file.
  action open(x: str, group: int, cap: int, killedAtStage: bool): bool = all {
    not(w.get(x).up),
    killedAtStage implies (not(disk.index) and cuts < MAX_CUTS),
    disk' = if (killedAtStage) { ...disk, staging: true } else { ...disk, index: true, staging: disk.staging and (disk.index or not(FIX_STAGING)) },
    w' = if (killedAtStage) w else w.set(x, { ...DOWN, up: true, group: group, cap: cap, committed: disk.rows }),
    log' = log,
    appends' = appends,
    refused' = refused,
    cuts' = if (killedAtStage) cuts + 1 else cuts,
  }

  // The pick of the result puts the result of the call into each trace.
  action add(x: str, len: int, tag: int, cut: Cut): bool = all {
    w.get(x).up,
    appends < MAX_APPENDS,
    len <= w.get(x).cap,
    cut.at == "write" implies (cut.k < len or (cut.stop == "kill" and cut.k == len)),
    cut.stop != "none" implies cuts < MAX_CUTS,
    val s = appendCall(world(disk, w, log), x, len, tag, cut)
    nondet result = Set(s.out).oneOf()
    all {
      s.fired == (cut.stop != "none"),
      result == s.out,
      take(s),
      appends' = appends + 1,
      refused' = (refused or (w.get(x).pending.length() == 0 and s.out.in(Set("changed", "buffer", "truncated")))),
      cuts' = if (cut.stop != "none") cuts + 1 else cuts,
    }
  }

  // Flush (:1047) and Close (:1055), which also closes the segment file.
  action flush(x: str, close: bool, cut: Cut): bool = all {
    w.get(x).up,
    w.get(x).pending.length() > 0 or w.get(x).stuck or close,
    cut.stop != "none" implies cuts < MAX_CUTS,
    val m = w.get(x)
    val s0 = world(disk, w, log)
    val s1 = if (m.stuck) done(s0, "recover") else if (m.pending.length() > 0) flushLocked(s0, x, cut) else s0
    val s = if (close and s1.out == "ok") setW(s1, x, { ...s1.w.get(x), fd: -1, named: false }) else s1
    nondet result = Set(s.out).oneOf()
    all {
      s.fired == (cut.stop != "none"),
      result == s.out,
      take(s),
      appends' = appends,
      refused' = refused,
      cuts' = if (cut.stop != "none") cuts + 1 else cuts,
    }
  }

  action recover(x: str): bool = all {
    w.get(x).up,
    take(recovered(world(disk, w, log), x)),
    refused' = refused,
    appends' = appends,
    cuts' = cuts,
  }

  // The destructor (:1015) or a kill between two calls. Both drop the buffered records.
  action stop(x: str): bool = all {
    w.get(x).up,
    w' = w.set(x, DOWN),
    disk' = disk,
    log' = log,
    appends' = appends,
    cuts' = cuts,
    refused' = refused,
  }

  action step = {
    nondet x = WRITERS.oneOf()
    any {
      { nondet group = GROUPS.oneOf() nondet cap = CAPS.oneOf() nondet killedAtStage = Set(false, true).oneOf()
        open(x, group, cap, killedAtStage) },
      { nondet len = SIZES.oneOf() nondet tag = TAGS.oneOf() nondet cut = CUTS.oneOf()
        add(x, len, tag, cut) },
      { nondet close = Set(false, true).oneOf() nondet cut = FLUSH_CUTS.union(Set(NO_CUT)).oneOf()
        flush(x, close, cut) },
      recover(x),
      stop(x),
    }
  }

  // ---- The properties ----

  // Each committed record has its own bytes, all of them, in a segment that has a name.
  val committedIsReadable = elems(disk.rows).forall(e => and {
    e.seg.in(disk.there),
    disk.data.get(e.seg).length() >= endOf(e),
    disk.data.get(e.seg).slice(e.off, endOf(e)) == record(e.size, e.tag),
  })
  // A commit never leaves the index, and no other record takes its row.
  val commitsStay = disk.rows == log
  // The index follows the rules of UnpackTsi2Index (:770) and of _unpack_index in tools/spec_train/segment.py.
  val indexShape = disk.rows.indices().forall(i => {
    val e = disk.rows[i]
    val before = if (i > 0) disk.rows[i - 1] else { seg: 0, off: 0, size: 0, tag: 0 }
    or { and { e.seg == before.seg, e.off == endOf(before) }, and { e.seg == before.seg + 1, e.off == 0, i > 0 } }
  })
  // Store.snapshot in segment.py accepts only segments that end at their last committed byte. Recover can cut the last one.
  val fullSegmentsAreSealed = disk.rows.indices().forall(i =>
    i + 1 < disk.rows.length() implies
      (disk.rows[i + 1].seg != disk.rows[i].seg implies disk.data.get(disk.rows[i].seg).length() == endOf(disk.rows[i])))
  // max_store_bytes covers the committed records and the index.
  val capHolds = 128 * chunks(disk.rows) + 12 + 24 * disk.rows.length() <= BUDGET
  // At each time, Recover of one writer leaves only the committed bytes and the index.
  val recoverLeavesOnlyCommits = {
    val d = recovered(world(disk, WRITERS.mapBy(_ => { ...DOWN, up: true }), log), "a").d
    and {
      not(d.staging),
      d.there == elems(d.rows).map(e => e.seg),
      d.there.forall(n => d.data.get(n).length() == chunks(d.rows.select(e => e.seg == n))),
    }
  }
  // The constructor never finds segments without an index.
  val indexComesFirst = disk.index or disk.there == Set()
  // One lock covers a whole Append. So when no record waits before the call, another writer cannot be the reason for an error.
  val freshAppendIsNeverRefused = not(refused)
  // With one writer alone, no other writer can be the reason for a refused group.
  val aloneIsNeverRefused = WRITERS.size() == 1 implies WRITERS.forall(x => {
    val m = w.get(x)
    m.pending.length() > 0 and not(m.stuck) implies
      (disk.rows == m.committed and (if (endIsMine(disk, m)) headersAreMine(disk, m) else false))
  })

  // ---- Witnesses: rare states that the traces must reach ----
  val witnessLostGroup = not(WRITERS.exists(x => w.get(x).stuck and w.get(x).pending.length() > 0 and w.get(x).committed != disk.rows))
  val witnessUnnamedFile = not(WRITERS.exists(x => w.get(x).fd >= 0 and not(w.get(x).named) and w.get(x).pending.length() > 0))
  val witnessThirdSegment = not(2.in(disk.there))
  val witnessFullIndex = disk.rows.length() < MAX_ROWS
  val witnessBudget = 128 * (chunks(disk.rows) + 2) + 36 + 24 * disk.rows.length() <= BUDGET
  val witnessTwoGroups = not(WRITERS.forall(x => w.get(x).pending.length() > 0 and not(w.get(x).stuck)))
}
