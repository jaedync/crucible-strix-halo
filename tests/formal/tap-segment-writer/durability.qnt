// One writer process at a time, with each system call as one step. A step can fail, the process can be killed between two
// steps, and the machine can lose power. Lines are of engine/runtime/tap_segment_writer.h.
//
// The platform rules (platform_probe.py names their sources): a write lives in the page cache until fdatasync. A failed fdatasync
// reports the error one time and marks the pages clean, so the next one gives 0. A cut of the file stays for the next fdatasync,
// because the size is in the journal of the file system and not in the pages. The names in a folder are durable only after an
// fsync of the folder, and a power loss can keep any part of the newer ones. A kill loses nothing that the kernel has.
module durability {
  pure val PER_SEGMENT = 2             // records of one segment
  pure val CAPS = Set(1, 2)            // max_segment_bytes of a writer, in records. With 1, a segment of another writer can stay half full
  pure val MAX_ROWS = 3
  pure val MAX_WRITES = 4
  pure val MAX_KILLS = 2
  pure val MAX_LOSSES = 1
  pure val MAX_ERRORS = 1

  // The fixes of this suite. false is the code of commit 2c66375.
  pure val FIX_STUCK = true            // a failed flush needs Recover
  pure val FIX_PARENT_SYNC = true      // the open makes the name of the store folder durable
  pure val FIX_NAMES_SYNC = true       // the constructor and Recover make the index that they report durable
  pure val FIX_STAGING = true          // Recover removes the staging file of a killed publish
  pure val FIX_SEAL_SYNC = true        // a seal syncs the segment also when it has nothing to cut

  // A row has the number of the record in its slot. 0: a rollover has skipped this slot.
  type Index = { there: bool, rows: List[int] }
  // slot: the record in each place of the segments. 0: nothing. -1: torn bytes.
  type Store = { folder: bool, segments: Set[int], slot: int -> int, index: Index, staging: bool }
  type Writer = { cap: int, committed: List[int], pending: List[int], stuck: bool }

  pure val SLOTS = 0.to(MAX_ROWS - 1)
  pure val NO_INDEX: Index = { there: false, rows: [] }
  pure val TORN_INDEX: Index = { there: true, rows: [-1] }
  pure val NOTHING: Store = { folder: false, segments: Set(), slot: SLOTS.mapBy(_ => 0), index: NO_INDEX, staging: false }
  pure val FRESH: Writer = { cap: PER_SEGMENT, committed: [], pending: [], stuck: false }

  var pc: str                          // the next system call, or "down", "idle", "clean" (idle after Recover), "refused"
  var m: Writer
  var live: Store                      // what each process sees
  var disk: Store                      // what a power loss leaves in each case
  var dirty: Set[int]                  // slots with bytes that wait for an fdatasync
  var renamed: Set[Index]              // each index that a rename gave since the last fsync of the folder
  var staged: bool                     // a staging name is new since the last fsync of the folder
  var acked: List[int]                 // ghost: the records that a call reported as committed
  var used: { writes: int, kills: int, losses: int, errors: int }

  pure def segmentOf(s: int): int = s / PER_SEGMENT
  pure def slotsOf(n: int): Set[int] = SLOTS.filter(s => segmentOf(s) == n)
  pure def segmentsOf(rows: List[int]): Set[int] = rows.indices().map(s => segmentOf(s))
  val idle = pc == "idle" or pc == "clean"
  val rowsNow = m.committed.concat(m.pending)
  // The next slot after these rows. A segment that has the records of the cap is full.
  def slotAfter(rows: int): int = if (rows % PER_SEGMENT == 0 or rows % PER_SEGMENT < m.cap) rows else (segmentOf(rows) + 1) * PER_SEGMENT
  // The first slot of the group
  val front = if (m.pending != [] and m.pending[0] == 0) (segmentOf(m.committed.length()) + 1) * PER_SEGMENT else m.committed.length()
  // The bytes behind the committed records in the segment of the last one
  pure def tailOf(rows: List[int], store: Store): Set[int] =
    if (rows == []) Set() else slotsOf(segmentOf(rows.length() - 1)).filter(s => s >= rows.length() and store.slot.get(s) != 0)

  action init = all {
    pc' = "down", m' = FRESH, live' = NOTHING, disk' = NOTHING, dirty' = Set(), renamed' = Set(), staged' = false, acked' = [],
    used' = { writes: 0, kills: 0, losses: 0, errors: 0 },
  }

  action keepStore = all { live' = live, disk' = disk, dirty' = dirty, renamed' = renamed, staged' = staged }
  // fsync of the folder: the names that the processes see are the names on the disk.
  action syncNames = all {
    disk' = { ...live, folder: disk.folder, slot: SLOTS.mapBy(s => if (segmentOf(s).in(live.segments)) disk.slot.get(s) else 0) },
    live' = live, dirty' = dirty, renamed' = Set(), staged' = false,
  }
  // A call throws. The constructor then leaves no object.
  action throws = all {
    pc' = if (m.pending == []) "down" else "idle",
    m' = if (m.pending == []) FRESH else { ...m, stuck: FIX_STUCK },
    acked' = acked,
    used' = { ...used, errors: used.errors + 1 },
  }
  val mayFail = used.errors < MAX_ERRORS
  // The slots that still wait for a sync after an fdatasync of these slots
  def waiting(slots: Set[int], ok: bool, d: Set[int], store: Store): Set[int] =
    d.filter(s => not(s.in(slots)) or (not(ok) and store.slot.get(s) == 0))

  // ---- The constructor (:990) ----

  // mkdirat (:286). The folder can be there.
  action makeFolder(cap: int): bool = all {
    pc == "down", pc' = "parentSync", m' = { ...FRESH, cap: cap }, live' = { ...live, folder: true }, disk' = disk, dirty' = dirty,
    renamed' = renamed, staged' = staged, acked' = acked, used' = used,
  }
  // SyncParentFolder (:269). Then the constructor looks for the index and for segments without an index.
  action parentSync(ok: bool): bool = all {
    pc == "parentSync", ok or mayFail,
    live' = live, dirty' = dirty, renamed' = renamed, staged' = staged,
    if (ok) all {
      pc' = if (live.index.there) "openSync" else if (live.segments == Set()) "stage" else "refused",
      disk' = { ...disk, folder: disk.folder or FIX_PARENT_SYNC },
      m' = m, acked' = acked, used' = used,
    } else all { disk' = disk, throws },
  }
  // The index that an earlier process renamed becomes durable, and the writer reports its records (:1010).
  action openSync(ok: bool): bool = all {
    pc == "openSync", ok or mayFail,
    if (ok) all {
      if (FIX_NAMES_SYNC) syncNames else keepStore,
      pc' = "idle", m' = { ...m, committed: live.index.rows }, acked' = live.index.rows, used' = used,
    } else all { keepStore, throws },
  }

  // ---- Append (:1247) ----

  // A record goes to the next slot. A full segment needs a flush before the next one. The old tail of the file leaves first.
  // stop: "cut" is a kill between that cut and the first byte, "kill" is a kill in the record, and "fail" is a failed write.
  action write(stop: str): bool = {
    val s = slotAfter(rowsNow.length())
    val id = used.writes + 1
    val old = slotsOf(segmentOf(s)).filter(t => t >= s and live.slot.get(t) != 0)
    val bytes = if (stop == "none") id else if (stop == "kill") -1 else 0
    val killed = stop.in(Set("cut", "kill"))
    all {
      idle, not(m.stuck), used.writes < MAX_WRITES, s < MAX_ROWS,
      s % PER_SEGMENT == 0 implies m.pending == [],
      killed implies used.kills < MAX_KILLS,
      stop == "fail" implies used.errors < MAX_ERRORS,
      stop == "cut" implies old != Set(),
      live' = { ...live, segments: live.segments.union(Set(segmentOf(s))),
                slot: SLOTS.mapBy(t => if (t == s) bytes else if (t.in(old)) 0 else live.slot.get(t)) },
      dirty' = dirty.union(old).union(if (bytes == 0) Set() else Set(s)),
      pc' = if (killed) "down" else "idle",
      m' = if (killed) FRESH
           else if (stop == "fail") m
           else { ...m, pending: range(rowsNow.length(), s).foldl(m.pending, (rows, _) => rows.append(0)).append(id) },
      // A new file takes the name. An old file of this name had no committed record (Recover removed it).
      disk' = if (segmentOf(s).in(live.segments)) disk
              else { ...disk, slot: SLOTS.mapBy(t => if (segmentOf(t) == segmentOf(s)) 0 else disk.slot.get(t)) },
      renamed' = renamed, staged' = staged, acked' = acked,
      used' = { ...used, writes: id, kills: if (killed) used.kills + 1 else used.kills,
                errors: if (stop == "fail") used.errors + 1 else used.errors },
    }
  }

  // ---- FlushLocked (:1290) ----

  // The first flush of a segment seals the one before it (SealCommittedSegmentLocked, :1369).
  val sealsBefore = m.pending != [] and front % PER_SEGMENT == 0 and m.committed != []
  action sealBefore(ok: bool): bool = {
    val rest = tailOf(m.committed, live)
    val here = slotsOf(segmentOf(m.committed.length() - 1))
    val syncs = FIX_SEAL_SYNC or rest != Set()
    val now = { ...live, slot: SLOTS.mapBy(s => if (rest.contains(s)) 0 else live.slot.get(s)) }
    all {
      idle, not(m.stuck), sealsBefore, ok or (mayFail and syncs),
      live' = now, renamed' = renamed, staged' = staged,
      dirty' = if (syncs) waiting(here, ok, dirty.union(rest), now) else dirty,
      disk' = if (ok and syncs)
                { ...disk, slot: SLOTS.mapBy(s => if (here.contains(s) and dirty.union(rest).contains(s)) now.slot.get(s) else disk.slot.get(s)) }
              else disk,
      if (ok) all { pc' = "dataSync", m' = m, acked' = acked, used' = used } else throws,
    }
  }
  // fdatasync of the segment (:1303). An error drops the data: the pages are clean, and the disk has the old bytes.
  action dataSync(ok: bool): bool = {
    val first = front
    val here = slotsOf(segmentOf(first))
    all {
      pc == "dataSync" or (idle and not(m.stuck) and m.pending != [] and not(sealsBefore)), ok or mayFail,
      live' = live, renamed' = renamed, staged' = staged,
      dirty' = waiting(here, ok, dirty, live),
      if (ok) all {
        disk' = { ...disk, slot: SLOTS.mapBy(s => if (s.in(here) and s.in(dirty)) live.slot.get(s) else disk.slot.get(s)) },
        pc' = if (first % PER_SEGMENT == 0) "segmentSync" else "stage",
        m' = m, acked' = acked, used' = used,
      } else all { disk' = disk, throws },
    }
  }
  // The name of a new segment (:1306)
  action segmentSync(ok: bool): bool = all {
    pc == "segmentSync", ok or mayFail,
    if (ok) all { syncNames, pc' = "stage", m' = m, acked' = acked, used' = used } else all { keepStore, throws },
  }
  // AtomicPublishAt (:400): make and write the staging file.
  action stage(ok: bool): bool = all {
    pc == "stage", ok or mayFail,
    live' = { ...live, staging: ok }, staged' = true,
    disk' = disk, dirty' = dirty, renamed' = renamed,
    if (ok) all { pc' = "stageSync", m' = m, acked' = acked, used' = used } else throws,
  }
  // fsync of the staging file. After an error the guard removes it.
  action stageSync(ok: bool): bool = all {
    pc == "stageSync", ok or mayFail,
    live' = { ...live, staging: ok }, staged' = staged,
    disk' = disk, dirty' = dirty, renamed' = renamed,
    if (ok) all { pc' = "rename", m' = m, acked' = acked, used' = used } else throws,
  }
  pure val STAGING_IS_SYNCED = true
  action rename = {
    val new: Index = { there: true, rows: rowsNow }
    all {
      pc == "rename", pc' = "nameSync",
      live' = { ...live, index: new, staging: false },
      renamed' = renamed.union(if (STAGING_IS_SYNCED) Set(new) else Set(new, TORN_INDEX)),
      m' = m, disk' = disk, dirty' = dirty, staged' = staged, acked' = acked, used' = used,
    }
  }
  // fsync of the folder. Only now the call returns.
  action nameSync(ok: bool): bool = all {
    pc == "nameSync", ok or mayFail,
    if (ok) all { syncNames, pc' = "idle", m' = { ...m, committed: rowsNow, pending: [] }, acked' = rowsNow, used' = used }
    else all { keepStore, throws },
  }

  // ---- Recover (:1028) ----

  // SealCommittedSegmentLocked (:1369): cut the tail of the last segment, and fdatasync. A cut of an earlier call can wait for it.
  action seal(ok: bool): bool = {
    val rows = live.index.rows
    val here = if (rows == []) Set() else slotsOf(segmentOf(rows.length() - 1))
    val rest = tailOf(rows, live)
    val syncs = rows != [] and (FIX_SEAL_SYNC or rest != Set())
    val cut = { ...live, slot: SLOTS.mapBy(s => if (s.in(rest)) 0 else live.slot.get(s)) }
    all {
      idle, ok or (mayFail and syncs),
      live' = cut, renamed' = renamed, staged' = staged, acked' = acked,
      dirty' = if (syncs) waiting(here, ok, dirty.union(rest), cut) else dirty,
      disk' = if (ok and syncs)
                { ...disk, slot: SLOTS.mapBy(s => if (s.in(here) and s.in(dirty.union(rest))) cut.slot.get(s) else disk.slot.get(s)) }
              else disk,
      m' = { ...m, committed: rows, pending: [] },
      pc' = if (ok) "unlink" else "idle",
      used' = if (ok) used else { ...used, errors: used.errors + 1 },
    }
  }
  // unlinkat of the orphan segment (:1381) and of the staging file (:1327)
  action unlink = {
    val orphan = if (live.index.rows == []) 0 else segmentOf(live.index.rows.length() - 1) + 1
    all {
      pc == "unlink", pc' = "recoverSync",
      live' = { ...live, segments: live.segments.exclude(Set(orphan)), staging: live.staging and not(FIX_STAGING),
                slot: SLOTS.mapBy(s => if (segmentOf(s) == orphan) 0 else live.slot.get(s)) },
      dirty' = dirty.exclude(slotsOf(orphan)),
      // The bytes of a segment go with its last name.
      disk' = if (orphan.in(disk.segments)) disk
              else { ...disk, slot: SLOTS.mapBy(s => if (segmentOf(s) == orphan) 0 else disk.slot.get(s)) },
      m' = m, renamed' = renamed, staged' = staged, acked' = acked, used' = used,
    }
  }
  // fsync of the folder (:1041). Commit 2c66375 does it only after it removed an orphan.
  action recoverSync(ok: bool): bool = all {
    pc == "recoverSync", ok or mayFail,
    if (ok and (FIX_NAMES_SYNC or live.segments != disk.segments)) syncNames else keepStore,
    pc' = if (ok) "clean" else "idle",
    m' = if (ok) { ...m, stuck: false } else m,
    acked' = if (ok) live.index.rows else acked,
    used' = if (ok) used else { ...used, errors: used.errors + 1 },
  }

  // ---- The platform ----

  // The kernel drops the clean pages of the segments. POSIX_FADV_DONTNEED (:1305) asks for it.
  val lost = SLOTS.filter(s => not(s.in(dirty)) and live.slot.get(s) > 0 and live.slot.get(s) != disk.slot.get(s))
  action evict = all {
    lost != Set(),
    // A slot that the disk never got gives zeros. The file keeps its length.
    live' = { ...live, slot: SLOTS.mapBy(s =>
      if (not(s.in(lost))) live.slot.get(s) else if (disk.slot.get(s) == 0) -1 else disk.slot.get(s)) },
    pc' = pc, m' = m, disk' = disk, dirty' = dirty, renamed' = renamed, staged' = staged, acked' = acked, used' = used,
  }
  action kill = all {
    pc != "down", pc != "refused", used.kills < MAX_KILLS,
    pc' = "down", m' = FRESH, keepStore, acked' = acked, used' = { ...used, kills: used.kills + 1 },
  }
  // The picks say what the disk got from the newer state. kept: slots with the new bytes. torn: slots with a part of them.
  action powerLoss(folder: bool, index: Index, segments: Set[int], kept: Set[int], torn: Set[int], staging: bool): bool = {
    val there = live.segments.intersect(disk.segments).union(segments)
    val left = if (not(disk.folder or folder)) NOTHING else {
      folder: true, segments: there, index: index, staging: staging,
      slot: SLOTS.mapBy(s => if (not(segmentOf(s).in(there))) 0 else if (s.in(kept)) live.slot.get(s)
                             else if (s.in(torn)) -1 else disk.slot.get(s)),
    }
    all {
      live' = left, disk' = left, dirty' = Set(), renamed' = Set(), staged' = false,
      pc' = "down", m' = FRESH, acked' = acked, used' = { ...used, losses: used.losses + 1 },
    }
  }

  action step = any {
    rename, unlink, evict, kill,
    { nondet cap = CAPS.oneOf() makeFolder(cap) },
    { nondet stop = Set("none", "cut", "kill", "fail").oneOf() write(stop) },
    { nondet ok = Set(false, true).oneOf()
      any { parentSync(ok), openSync(ok), sealBefore(ok), dataSync(ok), segmentSync(ok), stage(ok), stageSync(ok), nameSync(ok), seal(ok), recoverSync(ok) } },
    all {
      used.losses < MAX_LOSSES,
      nondet folder = (if (live.folder and not(disk.folder)) Set(false, true) else Set(live.folder)).oneOf()
      nondet index = renamed.union(Set(disk.index)).oneOf()
      nondet segments = live.segments.exclude(disk.segments).union(disk.segments.exclude(live.segments)).powerset().oneOf()
      nondet kept = dirty.powerset().oneOf()
      nondet torn = dirty.exclude(kept).powerset().oneOf()
      nondet staging = (if (staged or live.staging != disk.staging) Set(false, true) else Set(disk.staging)).oneOf()
      powerLoss(folder, index, segments, kept, torn, staging),
    },
  }

  // ---- The properties ----

  // Each row of the index has its record: at each time, after an eviction and after a power loss.
  val indexedIsReadable = live.index.rows.indices().forall(s =>
    live.index.rows[s] == 0 or (segmentOf(s).in(live.segments) and live.slot.get(s) == live.index.rows[s]))
  // A segment before the last one ends at its last committed byte, also after a power loss. Recover cuts only the last segment.
  val fullSegmentsAreSealed = live.index.rows.indices().forall(s => live.index.rows[s] == 0 implies live.slot.get(s) == 0)
  // A record that a call reported as committed stays committed.
  val reportedStays = acked.length() <= live.index.rows.length() and acked.indices().forall(s => acked[s] == live.index.rows[s])
  // The constructor never finds segments without an index.
  val storeOpens = pc != "refused"
  // Recover leaves only the committed records and the index.
  val recoverLeavesOnlyCommits = pc == "clean" implies and {
    live.segments == segmentsOf(live.index.rows), not(live.staging),
    SLOTS.forall(s => s >= live.index.rows.length() implies live.slot.get(s) == 0),
  }

  // ---- Witnesses ----
  val witnessLossOfTwoRows = not(pc == "down" and used.losses > 0 and live.index.rows.length() == 2 and acked.length() == 2)
  val witnessTornSlot = not(SLOTS.exists(s => live.slot.get(s) == -1 and used.losses > 0))
  val witnessFolderLoss = not(used.losses > 0 and not(live.folder))
  val witnessLostWrite = not(m.stuck and lost != Set())
  val witnessRetryAfterError = not(used.errors == 1 and pc == "nameSync" and m.pending != [] and used.writes > 1)
  // The old tail of a segment is cut, and the disk still has it.
  val witnessOldCut = not(idle and m.pending != [] and live.slot.get(1) == 0 and disk.slot.get(1) > 0)
  val witnessOldIndex = not(used.losses > 0 and live.index.rows == [] and live.segments != Set())
}
