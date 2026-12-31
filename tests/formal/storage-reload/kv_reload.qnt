// The reload of KV pages from the SSD with threads that read ahead.
// Code: engine/runtime/kv_read_ahead.h (RA): KvReadAhead, and engine/runtime/kv_spill_io.h (IO): PageReload, ReadPageAhead,
// TouchDiskEntry and TryReloadPage. store.qnt of the state-spill suite has the steps of one reload and one write.
// Promise (IO:589-591): the disk index changes only when the caller takes a page. The index, its LRU order and the counters
// are then those of one TryReloadPage per page.
module kv_reload {
  pure val COUNT = 4                     // pages of the reload
  pure val WINDOW = 3                    // slots
  pure val WORKERS = Set("w1", "w2")     // LimitsFor: fewer threads than slots
  pure val MAX_WRITES = 2                // pages that the spill thread writes during the reload
  pure val MAX_DAMAGE = 1                // files that get wrong bytes
  pure val CAP = 4                       // files on the disk

  pure val ITEMS = 0.to(COUNT - 1)
  // state: Reading, Read, NotRead (RA:84). item: whose bytes the buffer has; -1: no page or a part of one.
  type Slot = { state: str, item: int }
  // pc: start (before its first lock), asleep, awake, reading (it claimed item), read (before the lock after the read), exit.
  type Worker = { pc: str, item: int, ok: bool }
  // pc: ready, asleep and awake in the wait of Next, got (Next returned), use (the caller has the payload), closing (the
  // destructor joins), closed. source: slot, own (the buffer of TryReloadPage) or none.
  type Consumer = { pc: str, item: int, source: str }

  // probation_lru_ and protected_lru_, oldest first. Together they are disk_map_.
  type Lru = { prob: List[int], prot: List[int] }

  var claimed: int     // claimed_
  var taken: int        // head_: the calls of Next
  var stop: bool       // stop_
  var slots: int -> Slot
  var w: str -> Worker
  var c: Consumer
  var lru: Lru         // the files on the disk. Pages 10 and up are not in the reload.
  var bad: Set[int]    // files with wrong bytes
  var reloaded: int    // pages_reloaded_
  var writes: int
  var damages: int
  // Ghosts: what one TryReloadPage per page would leave, the reads of each item, and an answer that differs.
  var serial: Lru
  var serialHits: int
  var reads: int -> int
  var wrongAnswer: bool

  pure def within(l: List[int], x: int): bool = l.foldl(false, (found, y) => found or y == x)
  pure def has(q: Lru, x: int): bool = within(q.prob, x) or within(q.prot, x)
  pure def drop(q: Lru, x: int): Lru = { prob: q.prob.select(y => y != x), prot: q.prot.select(y => y != x) }
  // TouchDiskEntry and DemoteProtectedToCapLocked (IO:941-955, IO:865-878): the page goes to the end of the protected part,
  // which holds at most half of the cap.
  pure def touch(q: Lru, x: int): Lru = {
    val kept = drop(q, x)
    val prot = kept.prot.append(x)
    if (not(has(q, x))) q
    else if (2 * prot.length() > CAP) { prob: kept.prob.append(prot[0]), prot: prot.tail() }
    else { ...kept, prot: prot }
  }
  // RecordDiskEntryLocked and EnforceDiskCapLocked (IO:880-935): the oldest file of the probation part leaves first.
  pure def record(q: Lru, x: int): Lru = {
    val kept = drop(q, x)
    val roomy = if (kept.prob.length() + kept.prot.length() < CAP) kept
                else if (kept.prob.length() > 0) { ...kept, prob: kept.prob.tail() } else { ...kept, prot: kept.prot.tail() }
    { ...roomy, prob: roomy.prob.append(x) }
  }

  action init = {
    // A page of the reload can be gone at the start: the index said yes, and the cap took it before the first read.
    nondet gone = Set(-1, 1, 3).oneOf()
    val written = { prob: [0, 1, 2, 3].select(x => x != gone), prot: List() }
    // With all pages there, an earlier reload used pages 0 and 2.
    val files = if (gone == -1) touch(touch(written, 0), 2) else written
    all {
      claimed' = 0, taken' = 0, stop' = false, slots' = 0.to(WINDOW - 1).mapBy(_ => { state: "NotRead", item: -1 }),
      w' = WORKERS.mapBy(_ => { pc: "start", item: 0, ok: false }), c' = { pc: "ready", item: 0, source: "none" },
      lru' = files, bad' = Set(), reloaded' = 0, writes' = 0, damages' = 0, serial' = files, serialHits' = 0,
      reads' = ITEMS.mapBy(_ => 0), wrongAnswer' = false,
    }
  }
  action keepDisk = all { lru' = lru, bad' = bad, reloaded' = reloaded, writes' = writes, damages' = damages, serial' = serial,
                          serialHits' = serialHits, wrongAnswer' = wrongAnswer }
  // LimitLocked (RA:94).
  def limitAt(h: int): int = {
    val end = (if (h > 0) h - 1 else 0) + WINDOW
    if (end < COUNT) end else COUNT
  }
  def wakeAll(ws: str -> Worker): str -> Worker =
    WORKERS.mapBy(x => if (ws.get(x).pc == "asleep") { ...ws.get(x), pc: "awake" } else ws.get(x))

  // The top of the loop in Work, with the lock (RA:99-104). `now` are the slots after a result of this thread.
  action claimOr(x: str, now: int -> Slot): bool =
    if (stop or claimed == COUNT) all { w' = w.setBy(x, r => { ...r, pc: "exit" }), slots' = now, claimed' = claimed }
    else if (claimed < limitAt(taken)) all {
      w' = w.set(x, { pc: "reading", item: claimed, ok: false }),
      slots' = now.setBy(claimed % WINDOW, r => { ...r, state: "Reading" }), claimed' = claimed + 1,
    }
    else all { w' = w.setBy(x, r => { ...r, pc: "asleep" }), slots' = now, claimed' = claimed }
  // The first lock of a thread, or the lock after a notify.
  action claim(x: str): bool = all {
    Set("start", "awake").contains(w.get(x).pc), claimOr(x, slots),
    c' = c, taken' = taken, stop' = stop, reads' = reads, keepDisk,
  }
  // ReadPageAhead with no lock (RA:105, IO:975-983): the file at this time. A wrong or missing file is not read, and stays.
  action read(x: str): bool = {
    val page = w.get(x).item
    val ok = has(lru, page) and not(bad.contains(page))
    all {
      w.get(x).pc == "reading",
      w' = w.set(x, { pc: "read", item: page, ok: ok }),
      slots' = slots.setBy(page % WINDOW, r => { ...r, item: if (has(lru, page) and not(bad.contains(page))) page else -1 }),
      reads' = reads.setBy(page, n => n + 1), claimed' = claimed, c' = c, taken' = taken, stop' = stop, keepDisk,
    }
  }
  // The result, done_.notify_one, and the top of the loop with the same lock (RA:106-108).
  action publish(x: str): bool = {
    val r = w.get(x)
    all {
      r.pc == "read",
      claimOr(x, slots.setBy(r.item % WINDOW, v => { ...v, state: if (r.ok) "Read" else "NotRead" })),
      c' = if (c.pc == "asleep") { ...c, pc: "awake" } else c,
      taken' = taken, stop' = stop, reads' = reads, keepDisk,
    }
  }
  // Next up to its return or its wait (RA:67-79).
  action nextPage = {
    val page = taken
    val slot = slots.get(page % WINDOW)
    all {
      Set("ready", "use").contains(c.pc), taken < COUNT,
      taken' = taken + 1, w' = wakeAll(w), stop' = stop, slots' = slots, reads' = reads, keepDisk,
      if (claimed <= page) all { claimed' = page + 1, c' = { pc: "got", item: page, source: "none" } }
      else all {
        claimed' = claimed,
        c' = { item: page, pc: if (slot.state == "Reading") "asleep" else "got",
               source: if (slot.state == "Read") "slot" else "none" },
      },
    }
  }
  // The wait of Next after a notify (RA:77-78).
  action look = {
    val slot = slots.get(c.item % WINDOW)
    all {
      c.pc == "awake",
      c' = if (slot.state == "Reading") { ...c, pc: "asleep" } else { ...c, pc: "got", source: if (slot.state == "Read") "slot" else "none" },
      claimed' = claimed, taken' = taken, stop' = stop, slots' = slots, w' = w, reads' = reads, keepDisk,
    }
  }
  // The rest of PageReload::Next (IO:604-610): a page of a thread counts only when the index still has it. Else, and for a page
  // that no thread read, TryReloadPage reads the file and removes a wrong one.
  action take = {
    val x = c.item
    val listed = has(lru, x)
    val fromSlot = c.source == "slot" and listed
    val good = listed and not(bad.contains(x))
    val hit = fromSlot or good
    // The read of the thread can be older than the damage. Its bytes are right, so the serial reload counts it too.
    val serialHit = has(serial, x) and (fromSlot or not(bad.contains(x)))
    all {
      c.pc == "got",
      c' = { ...c, pc: "use", source: if (fromSlot) "slot" else if (hit) "own" else "none" },
      lru' = if (hit) touch(lru, x) else drop(lru, x),
      bad' = if (hit) bad else bad.exclude(Set(x)),
      reloaded' = if (hit) reloaded + 1 else reloaded,
      serial' = if (serialHit) touch(serial, x) else drop(serial, x),
      serialHits' = if (serialHit) serialHits + 1 else serialHits,
      wrongAnswer' = (wrongAnswer or hit != serialHit or (fromSlot and slots.get(x % WINDOW).item != x)),
      claimed' = claimed, taken' = taken, stop' = stop, slots' = slots, w' = w, reads' = reads, writes' = writes, damages' = damages,
    }
  }
  // The spill thread writes a page of the reload again or another page, and the cap evicts a file (IO:1020-1087).
  action spill(x: int): bool = {
    val after = record(lru, x)
    all {
      writes < MAX_WRITES, c.pc != "closed", x >= 10 implies not(has(lru, x)),
      writes' = writes + 1, bad' = bad.exclude(Set(x)).filter(y => has(after, y)),
      lru' = after, serial' = record(serial, x),
      claimed' = claimed, taken' = taken, stop' = stop, slots' = slots, w' = w, c' = c, reads' = reads, reloaded' = reloaded,
      damages' = damages, serialHits' = serialHits, wrongAnswer' = wrongAnswer,
    }
  }
  action damage(x: int): bool = all {
    damages < MAX_DAMAGE, c.pc != "closed", has(lru, x), not(bad.contains(x)),
    damages' = damages + 1, bad' = bad.union(Set(x)),
    claimed' = claimed, taken' = taken, stop' = stop, slots' = slots, w' = w, c' = c, reads' = reads, reloaded' = reloaded,
    lru' = lru, writes' = writes, serial' = serial, serialHits' = serialHits, wrongAnswer' = wrongAnswer,
  }
  // The destructor (RA:55-62): the caller can stop early.
  action close = all {
    Set("ready", "use").contains(c.pc),
    stop' = true, w' = wakeAll(w), c' = { ...c, pc: "closing", source: "none" },
    claimed' = claimed, taken' = taken, slots' = slots, reads' = reads, keepDisk,
  }
  action joined = all {
    c.pc == "closing", WORKERS.forall(x => w.get(x).pc == "exit"),
    c' = { ...c, pc: "closed" },
    claimed' = claimed, taken' = taken, stop' = stop, slots' = slots, w' = w, reads' = reads, keepDisk,
  }
  action workerStep = {
    nondet x = WORKERS.oneOf()
    any { claim(x), read(x), publish(x) }
  }
  action callerStep = any { nextPage, look, take, close, joined }
  action threadStep = any { workerStep, callerStep }
  // An any with one action gives the traces the name of that action.
  action spillStep = {
    nondet page = Set(0, 1, 2, 3, 10, 11).oneOf()
    any { spill(page) }
  }
  action damageStep = {
    nondet page = ITEMS.oneOf()
    any { damage(page) }
  }
  action step = any { workerStep, callerStep, spillStep, damageStep }

  // The caller gets the bytes of its page, and a miss only when TryReloadPage would miss.
  val answersAreRight = not(wrongAnswer)
  // The threads change no index entry, no LRU order and no counter.
  val booksAreSerial = lru == serial and reloaded == serialHits
  // The slot of the caller stays as it is until the next call.
  val callerSlotStays = (c.source == "slot" and Set("got", "use").contains(c.pc)) implies and {
    slots.get(c.item % WINDOW) == { state: "Read", item: c.item },
    WORKERS.forall(x => Set("reading", "read").contains(w.get(x).pc) implies w.get(x).item % WINDOW != c.item % WINDOW),
  }
  val oneReaderPerSlot = WORKERS.forall(x => WORKERS.forall(y =>
    (x != y and Set("reading", "read").contains(w.get(x).pc) and Set("reading", "read").contains(w.get(y).pc))
      implies w.get(x).item % WINDOW != w.get(y).item % WINDOW))
  val oneReadPerItem = ITEMS.forall(i => reads.get(i) <= 1)
  // At most `window` items are in memory: the item of the caller and the items after it.
  val windowHolds = claimed <= limitAt(taken) or claimed == taken
  // An item that the caller read itself has a reader, so no thread reads it later.
  val noReadBehindCaller = claimed >= taken
  // A thread or the caller sleeps only while its condition is false.
  val noLostWakeup = and {
    c.pc == "asleep" implies slots.get(c.item % WINDOW).state == "Reading",
    // A caller that claims the last item wakes nobody: the destructor does.
    WORKERS.forall(x => w.get(x).pc == "asleep" implies not(stop or (claimed < COUNT and claimed < limitAt(taken)))),
  }
  // The caller always gets its answer, and the destructor always ends (temporal.py).
  temporal reloadEnds = weakFair(threadStep, (claimed, taken, stop, slots, w, c)) implies and {
    always(c.pc == "asleep" implies eventually(c.pc != "asleep")),
    always(c.pc == "closing" implies eventually(c.pc == "closed")),
  }

  val witnessCallerWaits = not(c.pc == "awake" and slots.get(c.item % WINDOW).state == "Read")
  val witnessOtherSlotWakes = not(c.pc == "awake" and slots.get(c.item % WINDOW).state == "Reading")
  val witnessCallerClaims = not(c.pc == "got" and c.source == "none" and c.item == 2 and reads.get(2) == 0)
  val witnessEvictedAfterRead = not(c.pc == "got" and c.source == "slot" and not(has(lru, c.item)))
  val witnessDamageAfterRead = not(c.pc == "use" and c.source == "slot" and bad.contains(c.item))
  val witnessBadFile = not(c.pc == "got" and c.source == "none" and bad.contains(c.item))
  val witnessWrittenAgain = not(c.pc == "use" and c.source == "own" and c.item == 1 and reads.get(1) == 1)
  val witnessCloseDuringRead = not(c.pc == "closing" and WORKERS.forall(x => w.get(x).pc == "reading"))
  val witnessAllPages = not(c.pc == "closed" and reloaded == 4)
  val witnessSlotUsedAgain = not(c.pc == "use" and c.source == "slot" and c.item == 3)
  val witnessLastByCaller = not(c.pc == "use" and c.item == 3 and reads.get(3) == 0 and claimed == 4)
}
