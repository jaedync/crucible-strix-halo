// Direct probes cover platform details outside the finite state space.
#pragma once

void MeminfoGuards() {
  where = "meminfo";
  Eq("CMA subtraction", uint64_t(4096), HostMemoryFromMeminfo(
      "MemAvailable: 6 kB\nCmaFree: 2 kB\nGPUReclaim: 200 kB\n").value_or(UINT64_MAX));
  Eq("CMA clamp", uint64_t(0), HostMemoryFromMeminfo("MemAvailable: 1 kB\nCmaFree: 2 kB").value_or(UINT64_MAX));
  Eq("optional CMA", uint64_t(1024), HostMemoryFromMeminfo("MemAvailable: 1 kB").value_or(0));
  for (auto line : {"MemAvailable: 1 MB", "MemAvailable: -1 kB", "MemAvailable: 1 kB extra",
                    "MemAvailable: 18014398509481984 kB", "MemAvailable: 2 kB\nCmaFree: ? kB", "MemFree: 1 kB"}) {
    Eq("invalid meminfo", false, HostMemoryFromMeminfo(line).has_value());
  }
  Eq("target 256", 256u, ParseKvReleaseTarget(256));
  bool rejected = false;
  try { ParseKvReleaseTarget(257); } catch (const std::runtime_error&) { rejected = true; }
  Eq("target range", true, rejected);
}

void SignalGuards() {
  where = "headroom";
  for (auto k : {"full", "near", "atReserve", "gpu", "noHost", "stale"})
    Eq(k, true, PsiContractionEligible(Sample(k), kReserve, kPage));
  for (auto k : {"low", "quiet", "edge", "missing"})
    Eq(k, false, PsiContractionEligible(Sample(k), kReserve, kPage));
  Eq("equality", false, HostBelowReserve(Sample("atReserve"), kReserve));
  Eq("deficit", true, HostBelowReserve(Sample("deficit"), kReserve));
  auto s = Sample("missing");
  s.host_available_bytes = kReserve + 4 * kPage - 1;
  Eq("one byte inside", true, PsiContractionEligible(s, kReserve, kPage));
  s.valid = false;
  s.host_available_bytes = 0;
  Eq("invalid host", false, HostBelowReserve(s, kReserve));
  s.valid = true;
  const auto inf = std::numeric_limits<double>::infinity();
  for (double bad : {inf, -inf, std::numeric_limits<double>::quiet_NaN()}) {
    s.psi_some_avg10 = s.psi_full_avg10 = bad;
    Eq("nonfinite", false, PsiContractionEligible(s, kReserve, kPage));
  }
  Eq("malformed PSI", false, ParsePsiSomeAvg10("some avg10=10x").has_value());
  Eq("nonfinite PSI", false, ParsePsiFullAvg10("full avg10=inf").has_value());
  s = Sample("missing");
  s.host_available_bytes = UINT64_MAX - 1;
  Eq("saturated multiply", true, PsiContractionEligible(s, kReserve, UINT64_MAX));
  Eq("saturated sum", true, PsiContractionEligible(s, UINT64_MAX, kPage));
  s.gpu = GpuMemCounters{.gtt_used = UINT64_MAX, .gtt_total = kReserve, .vram_used = 1, .vram_total = kReserve};
  Eq("saturated use", true, PsiContractionEligible(s, kReserve, kPage));
}

void ReaderGuards(const fs::path& root) {
  where = "pressure reader";
  const auto live = HostPressureReader::ProbeHost();
  if (fs::exists("/proc/meminfo")) Eq("live meminfo", true, live.valid);
  if (live.psi_full_avg10) Eq("live PSI", true, std::isfinite(*live.psi_full_avg10));
  HostPressureReader reader;
  reader.SetDrmRootForTest(root);
  reader.SetProbeHookForTest([] { return Sample("missing"); });
  reader.RefreshGpuMem(0);
  Eq("never seen", false, reader.ReadFresh().gpu_stale);
  auto device = root / "card0" / "device";
  fs::create_directories(device);
  std::ofstream(device / "mem_info_gtt_total") << 10 * kPage;
  std::ofstream(device / "mem_info_gtt_used") << 2 * kPage;
  reader.RefreshGpuMem(kPage);
  auto fresh = reader.ReadFresh();
  Eq("GPU present", true, fresh.gpu.has_value());
  Eq("sample baseline", uint64_t(kPage), fresh.gpu->pool_bytes_at_sample);
  Eq("sibling", false, PsiContractionEligible(fresh, kReserve, kPage));
  // kv_spill_io.h:105-116. Expansion charges growth since the sample; PSI uses the sample itself.
  Eq("room at sample", true, GpuMemHasRoomForSegment(fresh, kPage, kPage, kReserve));
  Eq("growth delta", false, GpuMemHasRoomForSegment(fresh, 5 * kPage, kPage, kReserve));
  seconds += 2;
  Eq("two seconds", false, reader.ReadFresh().gpu_stale);
  ++seconds;
  auto stale = reader.ReadFresh();
  Eq("older", true, stale.gpu_stale);
  Eq("stale response", true, PsiContractionEligible(stale, kReserve, kPage));
  reader.SetDrmRootForTest(root / "absent");
  reader.RefreshGpuMem(kPage);
  Eq("lost GPU", true, reader.ReadFresh().gpu_stale);
}

void PaddingGuard() {
  where = "padded segment";
  MockQsaKvSlab slab(kPage, 0, kSlots);
  slab.ConfigureDynamic(1, 1, kSlots, kSlots);
  auto config = Options<KvSegmentControllerConfig>(1, {});
  config.segment_alloc_bytes = 2 * kPage;
  Shared c(Storage{slab}, config, 0, 0);
  Probe(c, "missing");
  Eq("growth", true, c.EnsurePagesOrExpand(2, 0));
  Probe(c, "edge");
  c.TickMaintenance();
  Eq("padding reduces headroom", 2u, c.Pool().AllocatedSegments());
}

void ReleaseGuards() {
  where = "release";
  Pair floor(2);
  floor.forBoth([](auto& c) {
    Eq("requested floor", Reply(0, 2, 3, 2, 0), c.ReleaseSegmentsJson(0));
    Eq("above count", Reply(3, 2, 2, 2, 0), c.ReleaseSegmentsJson(3));
  });
  floor.Tick("deficit");
  floor.forBoth([](auto& c) { Eq("floor", 2u, c.Pool().AllocatedSegments()); });
  Pair rig;
  rig.Open();
  rig.forBoth([](auto& c) {
    Eq("full", false, c.Pool().CanShrinkTailSegment());
    Eq("active cap", Reply(0, 1, 3, 3, 0), c.ReleaseSegmentsJson(0));
  });
  rig.Close(0, false);
  rig.Close(1, false);
  rig.forBoth([](auto& c) { Eq("target", Reply(2, 1, 3, 2, 0), c.ReleaseSegmentsJson(2)); });
  CheckRows(rig.a, 3, 0);
  CheckRows(rig.b, 3, 0);
  rig.Tick("full");
  rig.forBoth([](auto& c) { Eq("manual keeps PSI ready", 1u, c.Pool().AllocatedSegments()); });
}

void ForkGuard() {
  where = "shared page";
  Pair rig;
  rig.Open();
  rig.Close(0, false);
  rig.Close(1, false);
  auto& pool = rig.shared.Pool();
  Eq("fork", true, pool.ForkSequence(3, 1, 4));
  rig.a.BindSlotPages(0, rig.shared.PageSpan(1), false);
  Eq("fork release", Reply(0, 1, 3, 1, 0), rig.shared.ReleaseSegmentsJson(0));
  Eq("both refs", 2u, pool.GetPageActiveRef(0));
  Eq("fork binding", 0, rig.a.BoundPages(0).at(0));
  CheckRows(rig.a, 3, 0);
  pool.CheckInvariants();
}

void DelayedGuard(const std::string& kind, bool ok) {
  where = "delayed " + kind;
  Pair rig;
  rig.Open();
  rig.Close(0, false);
  rig.Close(2, true);
  rig.Spill();
  rig.Tick(kind);
  rig.forBoth([](auto& c) {
    Eq("pressure pending", true, c.retiring_from_pressure_);
    Eq("pinned", false, c.Pool().CanFinalizeRetiringSegment());
    Eq("reject wrong id", false, c.Pool().FinalizeShrinkTailSegment(1));
    Eq("reject pending id", false, c.Pool().FinalizeShrinkTailSegment(2));
  });
  seconds += 11;
  try {
    rig.forBoth([](auto& c) { Eq("pinned release", Reply(0, 1, 3, 3, 0), c.ReleaseSegmentsJson(0)); });
  } catch (const std::logic_error&) {
    Eq("no device free while pinned", 0, rig.a.free_calls + rig.b.free_calls);
    throw;
  }
  rig.Complete(ok);
  rig.Tick("full");
  rig.forBoth([](auto& c) {
    Eq("completion time", c.ElapsedSeconds(), c.last_psi_shrink_s_);
    Eq("one free", 2u, c.Pool().AllocatedSegments());
  });
  seconds += 9;
  rig.Tick("near");
  rig.forBoth([](auto& c) { Eq("still cooling", 2u, c.Pool().AllocatedSegments()); });
  ++seconds;
  rig.Tick("near");
  rig.forBoth([](auto& c) { Eq("ten seconds", 1u, c.Pool().AllocatedSegments()); });
}

// kv_spill_io.h:825-846. The gate holds real writes until Flush. No wall-clock delay decides the order.
void DiskGuard(const fs::path& scratch) {
  where = "worker completion in release";
  Pair rig(1, scratch);
  rig.Open();
  rig.Close(0, false);
  rig.Close(2, true);
  rig.forBoth([](auto& c) {
    Eq("disk enabled", true, c.SpillStore() != nullptr);
    c.SpillStore()->SetWorkerPausedForTest(true);
  });
  Eq("shared write", size_t(1), rig.shared.EvictColdPages(1, true).enqueued);
  Eq("QSA write", size_t(1), rig.qsa.SpillColdPages(1));
  rig.Tick("gpu");
  seconds += 12;
  rig.forBoth([](auto& c) {
    Eq("hold", true, c.Pool().HasRetiringSegment());
    c.SpillStore()->Flush();
    Eq("one per callback", Reply(2, 1, 3, 2, 0), c.ReleaseSegmentsJson(2));
    Eq("disk completion", uint64_t(1), c.Pool().Stats().spills_completed);
    Eq("disk timestamp", c.ElapsedSeconds(), c.last_psi_shrink_s_);
    c.Pool().CheckInvariants();
  });
  rig.Tick("full");
  rig.forBoth([](auto& c) { Eq("cooldown after release", 2u, c.Pool().AllocatedSegments()); });
}

void OutsideSpillGuard() {
  where = "outside spill";
  Pair rig;
  rig.Open();
  rig.Close(0, true);
  rig.Spill();
  rig.Tick("deficit");
  rig.forBoth([](auto& c) {
    Eq("outside pin", false, c.Pool().CanShrinkTailSegment());
    Eq("no stranded tail", false, c.Pool().HasRetiringSegment());
    Eq("capacity", Reply(0, 1, 3, 3, 0), c.ReleaseSegmentsJson(0));
  });
  rig.Complete(false);
  rig.Tick("deficit");
  rig.forBoth([](auto& c) { Eq("room after failed write", 2u, c.Pool().AllocatedSegments()); });
}

void RetryGuard() {
  where = "free retry";
  Pair rig;
  rig.a.fail_next_free_ = rig.b.fail_next_free_ = true;
  rig.forBoth([](auto& c) {
    Probe(c, "full");
    bool failed = false;
    try { c.TickMaintenance(); } catch (const std::runtime_error& e) {
      if (std::string_view(e.what()) != "injected segment free failure") throw;
      failed = true;
    }
    Eq("free failure", true, failed);
    Eq("ready for retry", true, c.Pool().CanFinalizeRetiringSegment());
    Eq("keep pending cause", true, c.retiring_from_pressure_);
    Eq("no early stamp", true, c.last_psi_shrink_s_ < 0);
  });
  seconds += 15;
  rig.Tick("full");
  rig.forBoth([](auto& c) {
    Eq("retry frees one", 2u, c.Pool().AllocatedSegments());
    Eq("retry stamp", c.ElapsedSeconds(), c.last_psi_shrink_s_);
    Eq("consume cause", false, c.retiring_from_pressure_);
  });
}

void IdleGuards() {
  where = "idle";
  Pair rig;
  rig.Tick("near");
  seconds += kIdle - 1;
  rig.Tick("near");
  rig.forBoth([](auto& c) { Eq("before idle", 2u, c.Pool().AllocatedSegments()); });
  ++seconds;
  rig.Tick("near");
  rig.forBoth([](auto& c) {
    Eq("idle during cooldown", 1u, c.Pool().AllocatedSegments());
    Eq("idle keeps stamp", 0.0, c.last_psi_shrink_s_);
  });
  Pair cold;
  cold.Open();
  cold.Close(0, false);
  cold.Close(1, false);
  seconds += kIdle;
  cold.Close(2, true);
  ++seconds;
  cold.Tick("quiet");
  cold.forBoth([](auto& c) {
    Eq("protect fresh tail", 3u, c.Pool().AllocatedSegments());
    Eq("scan age", 0u, c.Pool().ExpiredColdPages());
  });
  ++seconds;
  cold.Tick("quiet");
  cold.forBoth([](auto& c) {
    Eq("idle all", 1u, c.Pool().AllocatedSegments());
    Eq("expired evictions", uint64_t(1), c.Pool().Stats().idle_shrink_evicted_pages);
  });
}

void DisabledIdleGuard() {
  where = "disabled idle";
  Pair rig;
  rig.forBoth([](auto& c) { c.SetIdleShrinkSecondsForTest(0); });
  rig.Tick("full");
  seconds += 86400;
  rig.Tick("edge");
  rig.forBoth([](auto& c) { Eq("no idle", 2u, c.Pool().AllocatedSegments()); });
  rig.Tick("full");
  rig.forBoth([](auto& c) { Eq("cooldown elapsed", 1u, c.Pool().AllocatedSegments()); });
}

void DeficitGuards() {
  where = "deficit";
  Pair rig;
  rig.Tick("recover");
  rig.Tick("full");
  rig.forBoth([](auto& c) { Eq("fresh recovery", 2u, c.Pool().AllocatedSegments()); });
  rig.Tick("deficit");
  rig.forBoth([](auto& c) { Eq("ignore cooldown", 1u, c.Pool().AllocatedSegments()); });
  Pair sustained;
  sustained.Tick("deficit");
  sustained.forBoth([](auto& c) { Eq("sustained", 1u, c.Pool().AllocatedSegments()); });
}

void Guards(const fs::path& scratch) {
  MeminfoGuards();
  SignalGuards();
  ReaderGuards(scratch);
  PaddingGuard();
  ReleaseGuards();
  ForkGuard();
  DelayedGuard("full", true);
  DelayedGuard("deficit", false);
  DiskGuard(scratch);
  OutsideSpillGuard();
  RetryGuard();
  IdleGuards();
  DisabledIdleGuard();
  DeficitGuards();
  std::cout << "Direct controller and platform checks passed\n";
}
