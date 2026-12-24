// The start-time refusal text: the numbers the user needs, and suggested settings that the check really accepts.
// The suggestion is tried with the engine's own admission calculation, so a printed value must pass
// AdmissionFits and the next step up must fail.
#include "../engine/runtime/batch_admission.h"
#include "../engine/gfx1151/limits.h"
#include "../engine/layers/cache_storage.h"
#include "../engine/model/flashnext/geometry.h"
#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <tuple>
#include <unistd.h>

using namespace crucible;

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t MiB = 1ull << 20;
constexpr int kMtpRows = 33280;              // MtpSlotRows(262144, 256): the serve default --mtp-window
constexpr int kMaxRows = 8;                  // kMaxRows: a short slot keeps kMaxRows rows of headroom
constexpr int kVisionChunk = 8;              // VisionReserveRows(0, 0): --prefill 0
constexpr uint64_t kVisionScratch = 478150656;   // the encoder scratch that VisionReserveBytes charges once
constexpr uint64_t kVisionResidual = 75497472;   // VisionSlotBytes: 4096 patches * 4 * 1152 * sizeof(float)
constexpr int kVisionMaxTokens = 4095;       // one image, 4096 patches

// One pack's state bytes, with the shape and the constants of SequenceState::ServeBytes (sequence_state.h,
// cache_storage.h, fixed_state.h) and VisionReserveBytes (engine/engine.hip). FixedBytes is 151,770,112.
struct Pack {
  bool compact = false, vision = false;
  int shorts = 0, short_ctx = 0;  // --short-streams and --short-ctx (0: no short slot)
  uint64_t Cache(int rows) const {
    return uint64_t(rows) * (compact ? 2048 : 2560) + (compact ? 8192 : 0) + 16384 * uint64_t((rows + 127) / 128);
  }
  uint64_t Serve(int context) const { return 151770112ull + 12 * Cache(context) + Cache(std::min(context, kMtpRows)); }
  // What a slot holds before the check. Compact storage omits the MTP cache until the warmup promotes it; full
  // storage always holds it (cache_storage.h, MissingMtpCacheBytes).
  uint64_t Missing(int context) const { return compact ? Cache(std::min(context, kMtpRows)) : 0; }
  uint64_t FirstSlot(int context) const { return Serve(context) - Missing(context); }
  uint64_t VisionSlot(int context) const {
    const uint64_t rows = std::min(context, kVisionChunk + 2 * kVisionMaxTokens);
    return kVisionResidual + rows * 2560 * 2;
  }
  // The server refuses --short-streams unless 0 < --short-ctx < --ctx and short streams < streams
  // (server/batch_backend.py, validate). A short slot keeps kMaxRows rows above --short-ctx, so its capacity can be
  // larger than the full context of a candidate setting.
  bool Allowed(int streams, int context) const {
    return shorts == 0 || (shorts < streams && short_ctx > 0 && short_ctx < context);
  }
  int SlotContext(int slot, int streams, int context) const {
    return slot < streams - (Allowed(streams, context) ? shorts : 0) ? context : short_ctx + kMaxRows;
  }
  // What a fresh start with `streams` slots at `context` charges: slot 0 is allocated before the check, the other
  // slots, the vision reserve and a missing MTP cache of slot 0 after it.
  AdmissionCharge Charge(int streams, int context) const {
    AdmissionCharge charge;
    if (streams < 1 || !Allowed(streams, context)) {
      charge.allowed = false;  // the request's own options refuse this setting
      return charge;
    }
    charge.allowed = true;
    for (int slot = 0; slot < streams; ++slot) charge.states_bytes += Serve(SlotContext(slot, streams, context));
    charge.first_slot_bytes = FirstSlot(SlotContext(0, streams, context));
    for (int slot = 1; slot < streams; ++slot) charge.new_states_bytes += Serve(SlotContext(slot, streams, context));
    charge.new_states_bytes += Missing(SlotContext(0, streams, context));
    if (vision) charge.new_states_bytes += kVisionScratch + uint64_t(streams) * VisionSlot(context);
    return charge;
  }
};

AdmissionTry Trial(const Pack& pack) {
  return [&pack](int streams, int context) { return pack.Charge(streams, context); };
}

// The inputs that Engine::ConfigureServeStreams passes now: values from the pack, and the requested setting.
AdmissionMemory Memory(const Pack& pack, uint64_t available, uint64_t cache, int streams, int context) {
  AdmissionMemory memory;
  memory.host_free = available;
  memory.device_free = available;
  memory.states_bytes = pack.Charge(streams, context).states_bytes;
  memory.allocated_bytes = pack.FirstSlot(context);  // slot 0, which exists before the check
  memory.first_slot_bytes = pack.FirstSlot(context);
  memory.new_states_bytes = pack.Charge(streams, context).new_states_bytes;
  memory.cache_budget = cache;
  memory.streams = streams;
  memory.context = context;
  return memory;
}

bool Has(const std::string& text, const std::string& part) {
  const bool found = text.find(part) != std::string::npos;
  if (!found) std::printf("missing: [%s]\n--- text ---\n%s\n---", part.c_str(), text.c_str());
  return found;
}
bool HasNot(const std::string& text, const std::string& part) { return text.find(part) == std::string::npos; }

// --admission-reserve-mib sets one value for the whole process. A test that changes it holds this guard, so the value
// goes back when the test ends and does not leak into a later test.
class ReserveGuard {
 public:
  explicit ReserveGuard(uint64_t mib) : saved_(AdmissionReserveBytes()) {
    SetAdmissionReserveBytes(AdmissionReserveFromMib(mib));
  }
  ~ReserveGuard() { SetAdmissionReserveBytes(saved_); }
  ReserveGuard(const ReserveGuard&) = delete;
  ReserveGuard& operator=(const ReserveGuard&) = delete;

 private:
  uint64_t saved_;
};

// The value that the text prints after `label`, -1 for "none", -2 for a label that the text does not have.
int Printed(const std::string& text, const char* label) {
  size_t at = text.find(label);
  if (at == std::string::npos) return -2;
  at = text.find(": ", at);
  if (at == std::string::npos) return -2;
  at += 2;
  if (text.compare(at, 4, "none") == 0) return -1;
  int value = 0;
  for (; at < text.size() && (std::isdigit((unsigned char)text[at]) || text[at] == ','); ++at)
    if (text[at] != ',') value = value * 10 + (text[at] - '0');
  return value;
}

// The number that the text prints right after `label`, or -2.
int After(const std::string& text, const char* label) {
  size_t at = text.find(label);
  if (at == std::string::npos) return -2;
  at += std::strlen(label);
  while (at < text.size() && text[at] == ' ') ++at;
  int value = 0;
  bool digits = false;
  for (; at < text.size() && (std::isdigit((unsigned char)text[at]) || text[at] == ','); ++at)
    if (text[at] != ',') value = value * 10 + (text[at] - '0'), digits = true;
  return digits ? value : -2;
}

// A candidate setting, tried with the engine's calculation: the requested slot 0 is allocated now, the candidate's
// slot 0 before the check. A setting that the request's other options refuse does not count as a suggestion.
bool Passes(const Pack& pack, uint64_t available, uint64_t cache, int streams, int context, uint64_t slot_now) {
  const AdmissionCharge charge = pack.Charge(streams, context);
  if (!charge.allowed) return false;
  return AdmissionFits(AdmissionAvailableAt(available, slot_now, charge.first_slot_bytes), charge.new_states_bytes, cache);
}

// Every printed suggestion must pass the predicate, and one step more must fail. Nothing at or above the request
// may be printed, because the request does not fit.
void CheckSuggestions(const std::string& text, const Pack& pack, uint64_t available, uint64_t cache, int streams,
                      int context) {
  const uint64_t slot_now = pack.FirstSlot(context);
  const int best_streams = Printed(text, "Largest --streams at --ctx");
  const int best_context = Printed(text, "Largest --ctx at --streams");
  // A candidate that the request's other options refuse (short streams below the stream count, --short-ctx below
  // --ctx) cannot pass, so the expected answer includes that rule.
  for (int other = 1; other < streams; ++other)
    assert(Passes(pack, available, cache, other, context, slot_now) ==
           (pack.Allowed(other, context) && best_streams > 0 && other <= best_streams));
  for (int other = kAdmissionContextGrain; other < context; other += kAdmissionContextGrain)
    assert(Passes(pack, available, cache, streams, other, slot_now) ==
           (pack.Allowed(streams, other) && best_context > 0 && other <= best_context));
  assert(best_streams != streams && best_context != context);
  // The stream suggestion must be usable: the user keeps --short-streams, so it must stay below --streams.
  if (best_streams > 0) assert(pack.Allowed(best_streams, context));
  if (best_context > 0) assert(pack.Allowed(streams, best_context));
}

// BytesText with one decimal for the unit and the exact bytes once.
void CheckFormat() {
  assert(GibText(GiB) == "1.0 GiB");
  assert(GibText(8 * GiB + GiB / 2) == "8.5 GiB");
  assert(MibText(512 * MiB) == "512.0 MiB");
  assert(GroupDigits(0) == "0" && GroupDigits(999) == "999" && GroupDigits(1000) == "1,000");
  assert(BytesText(8544751616ull) == "8.0 GiB (8,544,751,616 bytes)");
  assert(BytesText(0) == "0.0 GiB (0 bytes)");
  assert(BytesText(std::numeric_limits<uint64_t>::max()).find("17179869184.0 GiB") == 0);
  assert(kAdmissionReserve == 9 * GiB);
  assert(kAdmissionOsReserve == 8 * GiB && kAdmissionPlanReserve == 512 * MiB && kAdmissionHostReserve == 512 * MiB);
  // --admission-reserve-mib: the default until set, then the value, never below the plans and host part.
  assert(AdmissionReserveBytes() == kAdmissionReserve);
  assert(AdmissionReserveFromMib(4096) == 4 * GiB);
  assert(AdmissionReserveFromMib(9216) == kAdmissionReserve);
  assert(AdmissionReserveFromMib(1024) == 1 * GiB);
  assert(AdmissionReserveFromMib(1023) == 1 * GiB);
  assert(AdmissionReserveFromMib(1) == 1 * GiB);
  {
    const ReserveGuard guard(4096);
    assert(AdmissionReserveBytes() == 4 * GiB);
  }
  assert(AdmissionReserveBytes() == kAdmissionReserve);
}

// Memory stage 2, the start-time fit (FitServeLayout). Each fitted layout must pass the check that the engine runs next,
// and one step more in the dimension that the fit changed must fail. The order is fixed: the conversation cache budget,
// then the slot count at the same --ctx, then --ctx at the smallest slot count. --ctx moves only when no slot count fits.
FitLayout Fit(const Pack& pack, uint64_t available, uint64_t cache, int streams, int context, FitLimits limits = {}) {
  if (pack.shorts) limits.min_streams = pack.shorts + 1;
  return FitServeLayout(Memory(pack, available, cache, streams, context), Trial(pack), limits);
}
// The fitted layout passes the engine's check with kFitMargin to spare (H1: the check measures again after the fit).
// The check runs at the requested --ctx on slot 0 that exists now.
bool FitPasses(const Pack& pack, uint64_t available, const FitLayout& layout, int context) {
  return Passes(pack, available - kFitMargin, layout.cache_budget, layout.streams, layout.context, pack.FirstSlot(context));
}
constexpr uint64_t kM = kFitMargin;

// --admission-reserve-mib changes what the check accepts: a layout that the default reserve refuses fits with a lower
// one. This is the behaviour, not just the stored value.
void CheckReserveChangesTheCheck() {
  const uint64_t available = 6 * GiB;
  const uint64_t states = 2 * GiB;
  const uint64_t cache = 1 * GiB;
  assert(AdmissionReserveBytes() == kAdmissionReserve);
  assert(!AdmissionFits(available, states, cache));
  const ReserveGuard guard(1024);
  assert(AdmissionReserveBytes() == 1 * GiB);
  assert(AdmissionFits(available, states, cache));
  // The refusal text names the parts of the reserve in force. At 1024 MiB the plans and the host part fill it, so the
  // system part is 0, not the whole reserve.
  AdmissionMemory memory;
  memory.host_free = 3 * GiB;
  memory.device_free = 3 * GiB;
  memory.states_bytes = 4 * GiB;
  memory.new_states_bytes = 4 * GiB;
  memory.streams = 1;
  memory.context = 262144;
  const Pack pack;
  const std::string text = BatchAdmissionError(memory, Trial(pack));
  assert(Has(text, "start-time reserve: 1.0 GiB (1,073,741,824 bytes): system 0.0 GiB, plans 512.0 MiB, host 512.0 MiB"));
}

void CheckFitRequested() {
  // A setting that fits keeps every value, exactly (the default stays bit-identical).
  for (const auto& [pack, available, cache, streams, context] :
       {std::tuple{Pack{}, 64 * GiB, 9700 * MiB, 4, 262144}, std::tuple{Pack{}, 64 * GiB, uint64_t(0), 8, 32768}}) {
    const FitLayout layout = Fit(pack, available, cache, streams, context);
    assert(layout.step == FitStep::kRequested);
    assert(layout.streams == streams && layout.context == context && layout.cache_budget == cache);
    assert(layout.reason.empty());
  }
  // The exact boundary: the requested setting at the last byte still fits.
  const Pack full;
  const AdmissionCharge charge = full.Charge(4, 262144);
  for (const uint64_t cache : {2048 * MiB, 9700 * MiB}) {
    const uint64_t exact = kAdmissionReserve + charge.new_states_bytes + cache;
    assert(Fit(full, exact, cache, 4, 262144).step == FitStep::kRequested);
    // At the 2048 MiB floor, a one-byte shortfall must reduce streams, not cache.
    const auto below = Fit(full, exact - 1, cache, 4, 262144);
    assert(below.step == (cache == 2048 * MiB ? FitStep::kStreams : FitStep::kCache));
    assert(below.cache_budget >= 2048 * MiB);
  }
}

void CheckFitCache() {
  // Step 1: the state fits, the cache budget does not. Only the budget moves, to the largest whole MiB that fits.
  const Pack full;
  const uint64_t cache = 9700 * MiB;
  const AdmissionCharge charge = full.Charge(4, 262144);
  const uint64_t available = kAdmissionReserve + charge.new_states_bytes + 5000 * MiB + 123;
  const FitLayout layout = Fit(full, available, cache, 4, 262144);
  assert(layout.step == FitStep::kCache);
  assert(layout.streams == 4 && layout.context == 262144);
  assert(layout.cache_budget == 5000 * MiB - kM);  // the fit keeps the margin free
  assert(FitPasses(full, available, layout, 262144));
  assert(!AdmissionFits(available - kM, charge.new_states_bytes, layout.cache_budget + MiB));
  // The measured numbers for the start line: the free memory and what the request needs.
  assert(layout.free_bytes == available);
  assert(layout.need_bytes == kAdmissionReserve + charge.new_states_bytes + cache);
  // The floor (2,048 MiB) still fits: the cache step, not the slot step.
  const uint64_t at_floor = kAdmissionReserve + charge.new_states_bytes + kFitCacheFloor + kM;
  const FitLayout floor = Fit(full, at_floor, cache, 4, 262144);
  assert(floor.step == FitStep::kCache && floor.cache_budget == kFitCacheFloor && floor.streams == 4);
  // A budget below the floor is the slot step: the cache never goes below min(budget, floor).
  const FitLayout below = Fit(full, at_floor - 1, cache, 4, 262144);
  assert(below.step == FitStep::kStreams && below.streams == 3);
  assert(below.cache_budget >= kFitCacheFloor && below.cache_budget <= cache);
}

// Issue 18: free CMA pages (Ubuntu 26.04 kernel 7.0 keeps the Kexec HandOver scratch as CMA) are in MemAvailable, but
// GTT and pinned host pages are unmovable and cannot use them. Every guard reads HostMemoryFromMeminfo, so the reader
// must not count them.
std::string Meminfo(uint64_t available_kb, std::optional<uint64_t> cma_free_kb) {
  std::string text = "MemTotal:       131156752 kB\nMemFree:        11017780 kB\nMemAvailable:   " +
                     std::to_string(available_kb) + " kB\nCached:          1948760 kB\nCmaTotal:              0 kB\n";
  if (cma_free_kb) text += "CmaFree:        " + std::to_string(*cma_free_kb) + " kB\n";
  return text + "Unaccepted:            0 kB\n";
}

void CheckHostMemoryCma() {
  // the test machine (Arch 7.2, no KHO scratch): CmaFree 0 keeps MemAvailable, so the default path does not change.
  assert(HostMemoryFromMeminfo(Meminfo(13303604, 0)) == 13303604ull * 1024);
  assert(HostMemoryFromMeminfo(Meminfo(13303604, std::nullopt)) == 13303604ull * 1024);  // a kernel without CMA
  // The reporter's host, idle: MemAvailable 125,586,676 kB with CmaFree 13,771,364 kB (3 KHO scratch areas).
  assert(HostMemoryFromMeminfo(Meminfo(125586676, 13771364)) == (125586676ull - 13771364) * 1024);
  // At the kill (the OOM block of the kernel log): Normal free 13,118,328 kB, of it free_cma 13,041,820 kB. The
  // guards saw about 13.4 GB; the real room for GTT pages was 76,508 kB (0.078 GB).
  const uint64_t available_kb = 13118328, cma_kb = 13041820;
  assert(HostMemoryFromMeminfo(Meminfo(available_kb, cma_kb)) == 76508ull * 1024);
  assert(HostMemoryFromMeminfo(Meminfo(cma_kb - 1, cma_kb)) == 0);  // never below zero
  assert(!HostMemoryFromMeminfo("CmaFree: 1 kB\n"));                   // no MemAvailable: no number
  assert(!HostMemoryFromMeminfo(Meminfo(available_kb, cma_kb) + "CmaFree: x kB\n"));  // a bad line: no number
  // The start fit on that host: MemAvailable is exactly what the default layout needs, but 13,771,364 kB of it is CMA.
  // The fit must not start the requested layout.
  const Pack full;
  const uint64_t cache = 9700 * MiB;
  const uint64_t exact = kAdmissionReserve + full.Charge(4, 262144).new_states_bytes + cache;
  const auto free_bytes = HostMemoryFromMeminfo(Meminfo(exact / 1024 + 1, 13771364));
  assert(free_bytes && Fit(full, *free_bytes, cache, 4, 262144).step != FitStep::kRequested);
  const auto no_cma = HostMemoryFromMeminfo(Meminfo(exact / 1024 + 1, 0));
  assert(no_cma && Fit(full, *no_cma, cache, 4, 262144).step == FitStep::kRequested);  // the test machine: as before
}

// Kernels 7.x list the amdgpu TTM page pool of freed GPU buffers as GPUReclaim. A start fit credits it (bounded by the memory
// that no other meminfo line accounts for, and by MemTotal); the run-time guards read HostMemoryFromMeminfo, which does not.
void CheckStartHostMemoryGpuReclaim() {
  // Meminfo(): MemTotal 131156752 kB, MemFree 11017780 kB, Cached 1948760 kB; the rest is 118,190,212 kB (112.7 GiB).
  const std::string base = Meminfo(41943040, std::nullopt);  // MemAvailable 40 GiB
  const std::string pool = base + "GPUActive: 1024 kB\nGPUReclaim: 31457280 kB\n";
  assert(HostMemoryFromMeminfo(pool) == 41943040ull * 1024);  // the run-time guards do not credit the pool
  assert(StartHostMemoryFromMeminfo(base) == 41943040ull * 1024);
  assert(StartHostMemoryFromMeminfo(pool) == (41943040ull + 31457280) * 1024);
  assert(StartHostMemoryFromMeminfo(base + "GPUReclaim: 0 kB\n") == 41943040ull * 1024);  // a running GPU program
  assert(StartHostMemoryFromMeminfo(Meminfo(41943040, 9437184) + "GPUReclaim: 31457280 kB\n") ==
         (41943040ull - 9437184 + 31457280) * 1024);  // CMA still comes off
  assert(StartHostMemoryFromMeminfo(base + "GPUReclaim: 104857600 kB\n") == 131156752ull * 1024);  // never above MemTotal
  // A counter above MemTotal (seen: 296,884,436 kB on a 123 GiB host) is cut to the memory that no line accounts for.
  const std::string seen =
      "MemTotal: 129451432 kB\nMemFree: 60215928 kB\nMemAvailable: 61401508 kB\nBuffers: 0 kB\nCached: 7615768 kB\n"
      "AnonPages: 99784 kB\nGPUActive: 0 kB\nGPUReclaim: 296884436 kB\n";
  assert(StartHostMemoryFromMeminfo(seen) == (61401508ull + 129451432 - 60215928 - 7615768 - 99784) * 1024);
  // No credit when a line that the rest needs is missing or bad; a bad GPUReclaim line gives no number.
  assert(StartHostMemoryFromMeminfo("MemTotal: 134217728 kB\nMemAvailable: 41943040 kB\nGPUReclaim: 31457280 kB\n") ==
         41943040ull * 1024);
  assert(StartHostMemoryFromMeminfo(base + "Slab: x kB\nGPUReclaim: 31457280 kB\n") == 41943040ull * 1024);
  // A malformed or duplicate GPUReclaim line gives no credit (the same as in Rust), and no number is lost.
  const uint64_t none = 41943040ull * 1024;
  for (const char* bad : {"x kB", "9 KiB", "9 kB x", "-0 kB", "-18446744073600000000 kB", "+9 kB", "18446744073709551615 kB", ""})
    assert(StartHostMemoryFromMeminfo(base + "GPUReclaim: " + bad + "\n") == none);
  assert(StartHostMemoryFromMeminfo(base + "GPUReclaim: 31457280 kB\nGPUReclaim: 31457280 kB\n") == none);
  assert(StartHostMemoryFromMeminfo(base + "GPUReclaim:extra 31457280 kB\n") == none);   // prefix spoofing
  assert(StartHostMemoryFromMeminfo(base + "GPUReclaim:pages 0\n") == none);
  // Without MemAvailable there is no base, so the pool credit has nothing to add to (the DeepSeek head screen reads the same).
  assert(!MemAvailableLessCmaFromMeminfo("MemTotal: 134217728 kB\nGPUReclaim: 31457280 kB\n"));
  assert(!StartHostMemoryFromMeminfo("MemTotal: 134217728 kB\nMemFree: 1 kB\nCached: 1 kB\nGPUReclaim: 31457280 kB\n"));
  assert(!MemAvailableLessCmaFromMeminfo("MemAvailable:extra 5 kB\n"));  // exact key
  assert(!MemAvailableLessCmaFromMeminfo("MemAvailable: -0 kB\n"));      // digits only
  assert(MemAvailableLessCmaFromMeminfo("MemAvailable: 4 kB\nCmaFree: 1 kB\n") == 3 * 1024);
  // A rest line twice, MemTotal twice, a bad rest line: no credit.
  for (const char* dup : {"Slab: 1 kB\nSlab: 1 kB\n", "MemTotal: 131156752 kB\n", "Slab: x kB\n", "Zswap: 9 KiB\n"})
    assert(StartHostMemoryFromMeminfo(base + dup + "GPUReclaim: 31457280 kB\n") == none);
  // The sum of rest lines saturates and does not wrap to 0 (it would credit all of MemTotal).
  const std::string wrap = "MemTotal: 131156752 kB\nMemFree: 0 kB\nMemAvailable: 41943040 kB\nCached: 9007199254740992 kB\n"
                           "VmallocUsed: 9007199254740992 kB\nGPUReclaim: 31457280 kB\n";
  assert(StartHostMemoryFromMeminfo(wrap) == none);
  assert(GpuReclaimCreditFromMeminfo(wrap) == 0);
  // Zswap and balloon memory come off the rest.
  assert(StartHostMemoryFromMeminfo(base + "Zswap: 8388608 kB\nBalloon: 8388608 kB\nGPUReclaim: 99999999 kB\n") ==
         std::min<uint64_t>(none + (131156752ull - 11017780 - 1948760 - 16777216) * 1024, 131156752ull * 1024));
  // MemAvailable above MemTotal with CmaFree: the sum is cut to MemTotal, or stays at the base if that is larger.
  const std::string above = "MemTotal: 100663296 kB\nMemFree: 1 kB\nCached: 1 kB\nMemAvailable: 104857600 kB\n"
                            "CmaFree: 2097152 kB\nGPUReclaim: 41943040 kB\n";
  assert(StartHostMemoryFromMeminfo(above) == 98ull * 1024 * 1024 * 1024);
  // The start fit: the default layout needs more than MemAvailable alone shows, and fits with the pool credited.
  const Pack full;
  const uint64_t cache = 9700 * MiB;
  const uint64_t exact = kAdmissionReserve + full.Charge(4, 262144).new_states_bytes + cache;
  const auto without = StartHostMemoryFromMeminfo(Meminfo(exact / 1024 / 2, std::nullopt));
  const auto with = StartHostMemoryFromMeminfo(Meminfo(exact / 1024 / 2, std::nullopt) + "GPUReclaim: " +
                                               std::to_string(exact / 1024 / 2 + 1024) + " kB\n");
  assert(without && Fit(full, *without, cache, 4, 262144).step != FitStep::kRequested);
  assert(with && Fit(full, *with, cache, 4, 262144).step == FitStep::kRequested);

  // DRM cap (parity with Rust uma_fit::cap_host / gpu_room): drifted GPUReclaim cannot exceed free GTT+VRAM.
  namespace fs = std::filesystem;
  const fs::path drm = fs::temp_directory_path() / ("crucible-drm-cap-test-" + std::to_string(getpid()));
  fs::remove_all(drm);
  auto write_file = [](const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p);
    out << content;
  };
  assert(!ProbeDrmRoomBytes(drm).has_value());  // missing root -> uncapped
  // Drifted kernel 7.x GPUReclaim on a 123 GiB host where loaded weights hold 88 GiB of a 96 GiB GTT + 512 MiB VRAM.
  const uint64_t gtt_total = 96ull << 30;
  const uint64_t gtt_used = 88ull << 30;
  const uint64_t vram_total = 512ull << 20;
  write_file(drm / "card0/device/mem_info_gtt_total", std::to_string(gtt_total) + "\n");
  write_file(drm / "card0/device/mem_info_gtt_used", std::to_string(gtt_used) + "\n");
  write_file(drm / "card0/device/mem_info_vram_total", std::to_string(vram_total) + "\n");
  write_file(drm / "card0/device/mem_info_vram_used", "0\n");
  // Connectors must be ignored even if they had larger numbers.
  write_file(drm / "card0-DP-1/device/mem_info_gtt_total", std::to_string(512ull << 30) + "\n");
  write_file(drm / "card0-DP-1/device/mem_info_gtt_used", "0\n");
  const auto room = ProbeDrmRoomBytes(drm);
  assert(room && *room == (8ull << 30) + vram_total);
  const std::string drifted =
      "MemTotal: 129451432 kB\nMemFree: 1048576 kB\nMemAvailable: 1048576 kB\nCached: 0 kB\n"
      "GPUActive: 0 kB\nGPUReclaim: 126877696 kB\n";
  const uint64_t expected_drifted = (1048576ull + 126877696ull) * 1024;
  assert(StartHostMemoryFromMeminfo(drifted) == expected_drifted);
  assert(StartHostMemoryFromMeminfoCapped(drifted, room) == *room);
  assert(StartHostMemoryFromMeminfoCapped(drifted, std::nullopt) == expected_drifted);
  // Missing vram_used must NOT count vram_total as free.
  fs::remove(drm / "card0/device/mem_info_vram_used");
  assert(ProbeDrmRoomBytes(drm) == (8ull << 30));
  // Missing gtt_used fails GTT closed to 0 free, while readable VRAM counters still contribute VRAM headroom.
  write_file(drm / "card0/device/mem_info_vram_used", std::to_string(128ull << 20) + "\n");
  fs::remove(drm / "card0/device/mem_info_gtt_used");
  assert(ProbeDrmRoomBytes(drm) == vram_total - (128ull << 20));
  fs::remove(drm / "card0/device/mem_info_vram_used");
  assert(ProbeDrmRoomBytes(drm) == 0u);
  // Zero gtt_total and malformed counter text are ignored.
  write_file(drm / "card2/device/mem_info_gtt_total", "0\n");
  write_file(drm / "card3/device/mem_info_gtt_total", "unknown\n");
  write_file(drm / "card4/device/mem_info_gtt_total", "1 2\n");
  // Multi-digit card10 with larger GTT beats smaller card0.
  write_file(drm / "card0/device/mem_info_gtt_used", "0\n");
  write_file(drm / "card10/device/mem_info_gtt_total", std::to_string(112ull << 30) + "\n");
  write_file(drm / "card10/device/mem_info_gtt_used", std::to_string(100ull << 30) + "\n");
  assert(ProbeDrmRoomBytes(drm) == (12ull << 30));
  // 64-bit carry/borrow overflow safety: used > total clamps to 0, and gtt_total + vram_total > UINT64_MAX never wraps.
  write_file(drm / "card10/device/mem_info_gtt_used", std::to_string(120ull << 30) + "\n");
  assert(ProbeDrmRoomBytes(drm) == 0u);
  write_file(drm / "card10/device/mem_info_gtt_total", std::to_string(UINT64_MAX) + "\n");
  write_file(drm / "card10/device/mem_info_gtt_used", "0\n");
  write_file(drm / "card10/device/mem_info_vram_total", "100\n");
  write_file(drm / "card10/device/mem_info_vram_used", "50\n");
  assert(ProbeDrmRoomBytes(drm) == UINT64_MAX);
  write_file(drm / "card10/device/mem_info_gtt_used", "100\n");
  write_file(drm / "card10/device/mem_info_vram_used", "10\n");
  assert(ProbeDrmRoomBytes(drm) == UINT64_MAX - 10);
  fs::remove_all(drm);
}

void CheckFitStreams() {
  // Step 2: no budget at or above the floor fits 4 slots; 3 slots at the same --ctx do. The budget then takes the
  // largest value that fits 3 slots, up to the request.
  const Pack full;
  const uint64_t cache = 9700 * MiB;
  const uint64_t slot = full.Serve(262144);
  for (const uint64_t spare : {uint64_t(0), 3000 * MiB, slot - MiB}) {
    const AdmissionCharge three = full.Charge(3, 262144);
    const uint64_t available = kAdmissionReserve + three.new_states_bytes + kFitCacheFloor + spare + kM;
    const FitLayout layout = Fit(full, available, cache, 4, 262144);
    assert(layout.step == FitStep::kStreams);
    assert(layout.streams == 3 && layout.context == 262144);
    assert(layout.cache_budget == std::min(cache, (kFitCacheFloor + spare) / MiB * MiB));
    assert(FitPasses(full, available, layout, 262144));
    // One slot more fails even at the floor budget, so the slot step was needed.
    assert(!AdmissionFits(available - kM, full.Charge(4, 262144).new_states_bytes, kFitCacheFloor));
  }
  // No cache requested: the slot step comes first, and the budget stays 0.
  {
    const uint64_t available = kAdmissionReserve + full.Charge(2, 262144).new_states_bytes + kM;
    const FitLayout layout = Fit(full, available, 0, 4, 262144);
    assert(layout.step == FitStep::kStreams && layout.streams == 2 && layout.cache_budget == 0);
  }
  // A budget below the floor is kept as requested in the slot step (min(budget, floor)).
  {
    const uint64_t available = kAdmissionReserve + full.Charge(2, 262144).new_states_bytes + 1000 * MiB + kM;
    const FitLayout layout = Fit(full, available, 1000 * MiB, 4, 262144);
    assert(layout.step == FitStep::kStreams && layout.streams == 2 && layout.cache_budget == 1000 * MiB);
  }
  // --short-streams 2 of 4: the fit keeps the short slots, so 3 slots is the smallest count (2 short + 1 full).
  {
    Pack shorted;
    shorted.shorts = 2;
    shorted.short_ctx = 4096;
    const uint64_t available = kAdmissionReserve + shorted.Charge(3, 262144).new_states_bytes + kM;
    const FitLayout layout = Fit(shorted, available, 0, 4, 262144);
    assert(layout.step == FitStep::kStreams && layout.streams == 3);
    assert(FitPasses(shorted, available, layout, 262144));
  }
}

void CheckFitContext() {
  // Step 3: not even one slot fits at --ctx, so --ctx moves down in steps of 128 at one slot.
  const Pack full;
  const uint64_t cache = 9700 * MiB;
  // The last value: the reserve fits, but one slot plus the floor budget does not.
  for (const uint64_t available : {uint64_t(8'544'751'616ull), kAdmissionReserve + 1, kAdmissionReserve + kFitCacheFloor - 1}) {
    const FitLayout layout = Fit(full, available, cache, 4, 262144);
    assert(layout.step == FitStep::kContext);
    assert(layout.streams == 1 && layout.context % kAdmissionContextGrain == 0 && layout.context < 262144);
    assert(layout.cache_budget >= std::min(cache, kFitCacheFloor) && layout.cache_budget <= cache);
    assert(FitPasses(full, available, layout, 262144));
    // The next step up fails at the floor budget.
    FitLayout up = layout;
    up.context += kAdmissionContextGrain;
    up.cache_budget = kFitCacheFloor;
    assert(!FitPasses(full, available, up, 262144));
    // And it equals the refusal text's largest --ctx at one stream with the floor budget.
    AdmissionMemory memory = Memory(full, available - kM, kFitCacheFloor, 1, 262144);
    assert(LargestAdmissionContext(memory, Trial(full)) == layout.context);
  }
  // A YaRN layout (--ctx above 262,144) keeps --ctx above 262,144: a lower --ctx that still holds YaRN is used.
  {
    const uint64_t available = kAdmissionReserve + full.Serve(400000) - full.FirstSlot(524288) + kFitCacheFloor + kM;
    const FitLayout layout = Fit(full, available, cache, 2, 524288, FitLimits{1, kNativeCtx});
    assert(layout.step == FitStep::kContext && layout.streams == 1);
    assert(layout.context > kNativeCtx && layout.context < 524288);
    assert(FitPasses(full, available, layout, 524288));
  }
}

void CheckFitRefused() {
  const Pack full;
  // A YaRN layout whose only fit is at or below 262,144: the fit refuses and says why, and changes nothing.
  {
    // At the check, a lower --ctx frees the difference of slot 0: only a --ctx at or below 262,144 frees enough.
    const uint64_t available = kAdmissionReserve + 1 - (full.FirstSlot(524288) - full.FirstSlot(262144)) + kM;
    const FitLayout layout = Fit(full, available, 0, 2, 524288, FitLimits{1, kNativeCtx});
    assert(layout.step == FitStep::kRefused);
    assert(layout.streams == 2 && layout.context == 524288 && layout.cache_budget == 0);
    assert(Has(layout.reason, "YaRN"));
    assert(Has(layout.reason, "262,144"));
    // Without the YaRN limit the same memory fits --ctx 262,144.
    const FitLayout plain = Fit(full, available, 0, 2, 524288);
    assert(plain.step == FitStep::kContext && plain.context == kNativeCtx);
  }
  // Nothing fits at all: refused, with the reason.
  {
    const FitLayout layout = Fit(full, GiB, 9700 * MiB, 4, 262144);
    assert(layout.step == FitStep::kRefused);
    assert(layout.streams == 4 && layout.context == 262144 && layout.cache_budget == 9700 * MiB);
    assert(Has(layout.reason, "no smaller layout fits"));
  }
  assert(std::string(FitStepName(FitStep::kRequested)) == "requested");
  assert(std::string(FitStepName(FitStep::kCache)) == "cache");
  assert(std::string(FitStepName(FitStep::kStreams)) == "streams");
  assert(std::string(FitStepName(FitStep::kContext)) == "context");
  assert(std::string(FitStepName(FitStep::kRefused)) == "refused");
}

// H1: the margin. A fitted layout keeps kFitMargin free beyond the check, so a small drop of the free memory between the
// fit and the second check does not refuse it. The requested layout never pays the margin (exact default).
void CheckFitMargin() {
  assert(kFitMargin == 256 * MiB);
  const Pack full;
  const AdmissionCharge four = full.Charge(4, 262144);
  // The request fits with no byte to spare: no margin, no change.
  assert(Fit(full, kAdmissionReserve + four.new_states_bytes + 9700 * MiB, 9700 * MiB, 4, 262144).step ==
         FitStep::kRequested);
  // The sweep: every fitted layout still passes after the free memory falls by the margin less one byte.
  for (uint64_t available = 48 * GiB; available > 6 * GiB; available -= 37 * MiB) {
    const FitLayout layout = Fit(full, available, 9700 * MiB, 4, 262144);
    if (layout.step == FitStep::kRequested || layout.step == FitStep::kRefused) continue;
    assert(Passes(full, available - kFitMargin, layout.cache_budget, layout.streams, layout.context,
                  full.FirstSlot(262144)));
  }
  // After FitContext the engine measures again (FitCacheAgain): the budget follows the measured memory, up to the
  // request, with the margin; a measure that cannot hold the floor gives nullopt (the engine keeps the fitted budget
  // and the check then decides; the refusal note names the measure, not a drop of free memory).
  const uint64_t one = full.Charge(1, 131072).new_states_bytes;
  const uint64_t measured = kAdmissionReserve + one + 3000 * MiB + kM;
  assert(FitCacheAgain(measured, one, 9700 * MiB) == 3000 * MiB);
  assert(FitCacheAgain(measured + 20 * GiB, one, 9700 * MiB) == 9700 * MiB);
  assert(!FitCacheAgain(kAdmissionReserve + one + 1000 * MiB + kM, one, 9700 * MiB));
  assert(!FitCacheAgain(kAdmissionReserve, one, 9700 * MiB));
  assert(FitCacheAgain(measured, one, 1000 * MiB) == 1000 * MiB);  // a request below the floor
}

// H1: a refusal at the second check after a fit names the fit and the requested layout.
void CheckFitRefusalNote() {
  FitLayout layout;
  layout.step = FitStep::kStreams;
  layout.streams = 3;
  layout.context = 262144;
  layout.cache_budget = 2048 * MiB;
  const std::string note = FitRefusalNote(layout, 4, 262144, 9700 * MiB);
  assert(Has(note, "The memory fit ran (step streams): the request was 4 streams at 262,144 context with a "
                   "9,700 MiB conversation cache, and the fit chose 3 streams at 262,144 context with a 2,048 MiB "
                   "conversation cache."));
  assert(Has(note, "The free memory fell before the slots were allocated."));
  assert(note.back() == '\n');
  layout.step = FitStep::kContext;
  layout.streams = 1;
  layout.context = 131072;
  layout.cache_budget = 0;
  const std::string plain = FitRefusalNote(layout, 1, 262144, 0);
  assert(Has(plain, "the request was 1 stream at 262,144 context, and the fit chose 1 stream at 131,072 context."));
  // After FitContext the new measure did not fit the layout: the note says so, not that the free memory fell.
  const std::string short_measure = FitRefusalNote(layout, 1, 262144, 0, true);
  assert(Has(short_measure, "The measure after the fit did not fit that layout."));
  assert(HasNot(short_measure, "fell"));
}

// The fit's order on a sweep of free memory: the steps never go back (a smaller free memory never gives a later
// step a larger layout), and each result passes the check.
void CheckFitOrder() {
  const Pack full;
  const uint64_t cache = 9700 * MiB;
  FitStep last = FitStep::kRequested;
  int last_streams = 4, last_context = 262144;
  for (uint64_t available = 64 * GiB; available > 4 * GiB; available -= 64 * MiB) {
    const FitLayout layout = Fit(full, available, cache, 4, 262144);
    assert(uint8_t(layout.step) >= uint8_t(last));
    if (layout.step == FitStep::kRefused) break;
    assert(layout.streams <= last_streams && layout.context <= last_context);
    if (layout.step <= FitStep::kStreams) assert(layout.context == 262144);
    if (layout.step == FitStep::kCache) assert(layout.streams == 4);
    // The request pays no margin; a fitted layout keeps kFitMargin free.
    if (layout.step == FitStep::kRequested) assert(Passes(full, available, cache, 4, 262144, full.FirstSlot(262144)));
    else assert(FitPasses(full, available, layout, 262144));
    last = layout.step;
    last_streams = layout.streams;
    last_context = layout.context;
  }
  assert(last == FitStep::kContext || last == FitStep::kRefused);
}

// --admission-reserve-mib: a layout that the default reserve refuses fits with a lower reserve, and the check, the fit,
// the cache step and the refusal text all use the same value.
void CheckReserveFlag() {
  const Pack full;
  const uint64_t cache = 9700 * MiB;
  const AdmissionCharge four = full.Charge(4, 262144);
  // 4 GiB of reserve, the state of 3 new slots and the cache, to the byte.
  const uint64_t available = 4 * GiB + four.new_states_bytes + cache;
  assert(!AdmissionFits(available, four.new_states_bytes, cache));
  const FitLayout refused = Fit(full, available, cache, 4, 262144);
  assert(refused.step != FitStep::kRequested);
  assert(refused.need_bytes == kAdmissionReserve + four.new_states_bytes + cache);
  {
    const ReserveGuard guard(4096);
    assert(AdmissionReserveBytes() == 4 * GiB);
    // The check: the exact boundary moves with the reserve.
    assert(AdmissionFits(available, four.new_states_bytes, cache));
    assert(!AdmissionFits(available - 1, four.new_states_bytes, cache));
    // The cache step: the whole request fits, and one MiB less of free memory gives one MiB less of cache.
    assert(LargestAdmissionCache(available, four.new_states_bytes, cache) == cache);
    assert(LargestAdmissionCache(available - MiB, four.new_states_bytes, cache) == cache - MiB);
    assert(!LargestAdmissionCache(4 * GiB, four.new_states_bytes, cache));
    // The fit keeps the request, and its need counts the same reserve.
    const FitLayout layout = Fit(full, available, cache, 4, 262144);
    assert(layout.step == FitStep::kRequested);
    assert(layout.streams == 4 && layout.context == 262144 && layout.cache_budget == cache);
    assert(layout.need_bytes == 4 * GiB + four.new_states_bytes + cache);
    // One byte less: the fit lowers the cache only, and the result passes the check at 4 GiB.
    const FitLayout less = Fit(full, available - 1, cache, 4, 262144);
    assert(less.step == FitStep::kCache && less.streams == 4 && less.context == 262144);
    assert(FitPasses(full, available - 1, less, 262144));
    // The refusal text below the reserve names the same reserve and the same need.
    const std::string text = BatchAdmissionError(Memory(full, 4 * GiB, 0, 1, 131072), Trial(full));
    assert(Has(text, "start-time reserve: 4.0 GiB (4,294,967,296 bytes): system 3.0 GiB, plans 512.0 MiB, host 512.0 MiB"));
    assert(Has(text, "Free memory is at or below the reserve"));
    assert(Has(text, "more than 4.0 GiB (4,294,967,296 bytes) free now"));
    CheckSuggestions(text, full, 4 * GiB, 0, 1, 131072);
    // Above the reserve, the state of 4 slots does not fit: the suggestions pass the check at 4 GiB.
    const uint64_t tight = 4 * GiB + full.Charge(2, 262144).new_states_bytes + MiB;
    const std::string over = BatchAdmissionError(Memory(full, tight, 0, 4, 262144), Trial(full));
    assert(Has(over, "start-time reserve: 4.0 GiB (4,294,967,296 bytes)"));
    assert(Has(over, "free for new state after the reserve and the cache: " +
                         BytesText(full.Charge(2, 262144).new_states_bytes + MiB)));
    assert(Printed(over, "Largest --streams at --ctx") == 2);
    CheckSuggestions(over, full, tight, 0, 4, 262144);
  }
  assert(AdmissionReserveBytes() == kAdmissionReserve);
  assert(!AdmissionFits(available, four.new_states_bytes, cache));
}

// The system part is the reserve less the plans and host parts. At the lowest value (1024 MiB) it is 0, not the reserve.
void CheckReserveParts() {
  const Pack full;
  for (const auto& [mib, line] : {std::tuple{uint64_t(1024), "start-time reserve: 1.0 GiB (1,073,741,824 bytes): system 0.0 GiB"},
                                  std::tuple{uint64_t(1), "start-time reserve: 1.0 GiB (1,073,741,824 bytes): system 0.0 GiB"},
                                  std::tuple{uint64_t(1536), "start-time reserve: 1.5 GiB (1,610,612,736 bytes): system 0.5 GiB"},
                                  std::tuple{uint64_t(9216), "start-time reserve: 9.0 GiB (9,663,676,416 bytes): system 8.0 GiB"}}) {
    const ReserveGuard guard(mib);
    const std::string text = BatchAdmissionError(Memory(full, GiB / 2, 0, 1, 131072), Trial(full));
    assert(Has(text, std::string(line) + ", plans 512.0 MiB, host 512.0 MiB"));
    // The start line and the refusal text give the same system part.
    const uint64_t system = AdmissionSystemReserve(AdmissionReserveBytes());
    assert(Has(text, ": system " + GibText(system) + ","));
    assert(Has(AdmissionReserveLine(), "(system " + std::to_string(system >> 20) + ","));
  }
  assert(AdmissionSystemReserve(0) == 0 && AdmissionSystemReserve(GiB) == 0 && AdmissionSystemReserve(GiB + 1) == 1);
  // The start line (engine/serve/batched_serve.h prints it at each batched start, before the memory fit).
  assert(AdmissionReserveLine() == "admission reserve: 9216 MiB (system 8192, plans 512, host part 512)");
  {
    const ReserveGuard guard(4096);
    assert(AdmissionReserveLine() == "admission reserve: 4096 MiB (system 3072, plans 512, host part 512)");
  }
  {
    const ReserveGuard guard(1024);
    assert(AdmissionReserveLine() == "admission reserve: 1024 MiB (system 0, plans 512, host part 512)");
  }
  assert(AdmissionReserveBytes() == kAdmissionReserve);
}

// Compact state (CRUCIBLE_COMPACT_STATE=1): the MTP caches are allocated after the check (BatchedServe calls
// EnsureServeMtpCaches after the slots). The check charges them, so a layout that the check accepts must also pass
// each MTP step, at every reserve. The default stays 9 GiB, as before the option.
void CheckMtpStepFollowsReserve() {
  static_assert(kAdmissionReserve == 9ull << 30);
  assert(MtpCacheReserveBytes() == kAdmissionReserve);
  Pack compact;
  compact.compact = true;
  const int streams = 4, context = 131072;
  const uint64_t mtp = compact.Missing(context);
  assert(mtp > 0);
  const AdmissionCharge charge = compact.Charge(streams, context);
  for (const uint64_t mib : {uint64_t(9216), uint64_t(4096), uint64_t(1024)}) {
    const ReserveGuard guard(mib);
    // The free memory at the check: the reserve, the new state and no cache, to the byte (and 6 GiB above it).
    for (const uint64_t spare : {uint64_t(0), uint64_t(1), 6 * GiB}) {
      const uint64_t available = AdmissionReserveBytes() + charge.new_states_bytes + spare;
      assert(AdmissionFits(available, charge.new_states_bytes, 0));
      // The slots without their MTP caches, then one MTP cache per slot (slot 0 exists before the check).
      uint64_t free = available - (charge.new_states_bytes - uint64_t(streams) * mtp);
      for (int slot = 0; slot < streams; ++slot) {
        assert(CacheAllocationFits(free, mtp, MtpCacheReserveBytes()));
        free -= mtp;
      }
    }
  }
  assert(MtpCacheReserveBytes() == kAdmissionReserve);
}

// The MTP refusal at each start names only the options of its own command. The serial serve (serve without --streams,
// the server's --serial) has no --streams: the server refuses that option with --serial (review pr16-2 L4).
void CheckMtpRefusalText() {
  const std::string batched = MtpCacheRefusal(MtpCacheCaller::kBatchedServe);
  const std::string serial = MtpCacheRefusal(MtpCacheCaller::kSerialServe);
  const std::string gen = MtpCacheRefusal(MtpCacheCaller::kGen);
  assert(batched == "not enough device memory for the MTP cache at start; reduce --streams or --ctx, or stop other "
                    "programs that use memory");
  assert(serial == "not enough device memory for the MTP cache at start; reduce --ctx, or stop other programs that use "
                   "memory");
  assert(HasNot(serial, "--streams") && HasNot(serial, "--admission-reserve-mib"));
  assert(gen == "not enough device memory for the MTP cache; reduce the context, or use --spec 0 in gen");
}

// The accept or refuse decision is the trunk one, so a change here is a change of behaviour.
void CheckPredicate() {
  const uint64_t huge = std::numeric_limits<uint64_t>::max();
  for (const uint64_t available : {uint64_t(0), uint64_t(1), kAdmissionReserve - 1, kAdmissionReserve,
                                   kAdmissionReserve + 1, uint64_t(12) * GiB, huge})
    for (const uint64_t states : {uint64_t(0), uint64_t(1), GiB, uint64_t(30) * GiB, huge})
      for (const uint64_t cache : {uint64_t(0), uint64_t(1), GiB, huge}) {
        bool trunk;
        if (available <= kAdmissionReserve) trunk = false;
        else if (states > available - kAdmissionReserve) trunk = false;
        else trunk = cache <= available - kAdmissionReserve - states;
        assert(AdmissionFits(available, states, cache) == trunk);
      }
}
}  // namespace

int main() {
  try {
    throw AdmissionRefused("batch memory does not fit: test");
  } catch (const AdmissionRefused& error) {
    assert(std::string(error.what()) == "batch memory does not fit: test");
  }
  // Each check starts and ends at the default reserve: a check that changes it must use ReserveGuard.
  for (void (*check)() : {CheckFormat, CheckPredicate, CheckReserveChangesTheCheck, CheckReserveFlag, CheckReserveParts,
                          CheckMtpStepFollowsReserve, CheckMtpRefusalText,
                          CheckFitRequested, CheckFitCache, CheckFitStreams, CheckFitContext, CheckFitRefused,
                          CheckFitOrder, CheckFitMargin, CheckFitRefusalNote, CheckHostMemoryCma, CheckStartHostMemoryGpuReclaim}) {
    assert(AdmissionReserveBytes() == kAdmissionReserve);
    check();
    assert(AdmissionReserveBytes() == kAdmissionReserve);
  }
  const Pack full;
  Pack compact_pack; compact_pack.compact = true;
  Pack vision_pack; vision_pack.vision = true;

  // The user's report has two measurements: MemAvailable 9,331,200 kB and device free 8,544,751,616 bytes. The check
  // keeps the smaller one, and the text shows both.
  {
    AdmissionMemory memory = Memory(full, 8'544'751'616ull, 0, 1, 256000);
    memory.host_free = 9'555'148'800ull;
    const std::string text = BatchAdmissionError(memory, Trial(full));
    assert(Has(text, "free host memory: 8.9 GiB (9,555,148,800 bytes)"));
    assert(Has(text, "free device memory: 8.0 GiB (8,544,751,616 bytes)"));
    assert(Has(text, "Free memory is at or below the reserve"));
    CheckSuggestions(text, full, 8'544'751'616ull, 0, 1, 256000);
  }

  // The user's report: 8.0 GiB free against a 9.0 GiB reserve. A lower --ctx does help, because the first slot is
  // allocated at --ctx before the check and a smaller one leaves more free.
  {
    const uint64_t available = 8'544'751'616ull;
    const std::string text = BatchAdmissionError(Memory(full, available, 0, 1, 256000), Trial(full));
    assert(!text.empty());
    assert(Has(text, "1 stream at 256,000 context needs 7.9 GiB (8,498,762,752 bytes) of state"));
    assert(Has(text, "All of that state is already allocated."));
    assert(Has(text, "free host memory: 8.0 GiB (8,544,751,616 bytes)"));
    assert(Has(text, "free device memory: 8.0 GiB (8,544,751,616 bytes)"));
    assert(Has(text, "start-time reserve: 9.0 GiB (9,663,676,416 bytes): system 8.0 GiB, plans 512.0 MiB, host 512.0 MiB"));
    assert(Has(text, "conversation cache budget: 0.0 GiB (0 bytes)"));
    assert(Has(text, "Free memory is at or below the reserve"));
    assert(Has(text, "no stream count fits"));
    assert(Has(text, "more than 9.0 GiB (9,663,676,416 bytes) free now"));
    assert(Has(text, "Stop other memory-heavy programs, if any"));
    assert(Has(text, "start with a lower --ctx"));
    assert(Has(text, "text only"));
    // The old text sent the user to --streams and --ctx, and claimed that other programs caused it.
    assert(HasNot(text, "cannot help"));
    assert(HasNot(text, "other programs hold"));
    // The largest --ctx that passes is printed, and it passes.
    assert(Printed(text, "Largest --ctx at --streams") > 0);
    CheckSuggestions(text, full, available, 0, 1, 256000);
  }
  // available == reserve: still the below-reserve case, and a lower --ctx can pass.
  {
    const uint64_t available = kAdmissionReserve;
    const std::string text = BatchAdmissionError(Memory(full, available, 0, 1, 131072), Trial(full));
    assert(Has(text, "Free memory is at or below the reserve"));
    CheckSuggestions(text, full, available, 0, 1, 131072);
  }
  // The host can be the tighter side.
  {
    AdmissionMemory memory = Memory(full, 7 * GiB, 0, 4, 32768);
    memory.device_free = 40 * GiB;
    const std::string text = BatchAdmissionError(memory, Trial(full));
    assert(Has(text, "free host memory: 7.0 GiB (7,516,192,768 bytes)"));
    assert(Has(text, "Free memory is at or below the reserve"));
    CheckSuggestions(text, full, 7 * GiB, 0, 4, 32768);
  }

  // Reviewer repro (a): the cache budget alone is bigger than the room, so no stream count fits. The old text
  // printed --streams 1, which fails.
  {
    const uint64_t available = 27'057'563'648ull, cache = 16'589ull * MiB;
    const std::string text = BatchAdmissionError(Memory(full, available, cache, 4, 262144), Trial(full));
    assert(!text.empty());
    assert(Printed(text, "Largest --streams at --ctx") == -1);
    assert(Printed(text, "Largest --ctx at --streams") > 0);
    CheckSuggestions(text, full, available, cache, 4, 262144);
  }

  // Reviewer repro (b): compact state. ServeBytes already includes the compact MTP cache, and the check charges the
  // missing MTP cache of slot 0 again. The old text printed --streams 2, which needs one byte too many.
  {
    const uint64_t available = 16'805'499'903ull;
    const std::string text = BatchAdmissionError(Memory(compact_pack, available, 0, 3, 262144), Trial(compact_pack));
    assert(!text.empty());
    assert(Printed(text, "Largest --streams at --ctx") == 1);
    assert(Printed(text, "Largest --ctx at --streams") > 0);
    assert(Has(text, "6.5 GiB (6,996,972,544 bytes) of it is already allocated"));
    CheckSuggestions(text, compact_pack, available, 0, 3, 262144);
  }

  // Reviewer round-2 repro (1): compact with --prefill 0 at a context below the MTP window. The compact constructor
  // omits the MTP cache, so the add-back of slot 0 must not include it: the old text printed --ctx 16384, which
  // needs 651,006,976 bytes against a room of 615,355,392.
  {
    Pack small; small.compact = true;  // --prefill 0 does not change the state, only the vision policy
    const uint64_t available = 9'851'212'800ull;
    const std::string text = BatchAdmissionError(Memory(small, available, 0, 2, 32768), Trial(small));
    assert(!text.empty());
    assert(Printed(text, "Largest --ctx at --streams") > 0);
    assert(Printed(text, "Largest --ctx at --streams") != 16384);
    CheckSuggestions(text, small, available, 0, 2, 32768);
  }

  // Reviewer round-2 repro (2): --short-streams 3 with --streams 4. The user keeps --short-streams, so --streams 3
  // cannot start (the server needs short streams below the stream count). The old text printed --streams 3.
  {
    Pack shorted;
    shorted.shorts = 3;
    shorted.short_ctx = 128;
    const uint64_t available = 9'977'120'768ull;
    const std::string text = BatchAdmissionError(Memory(shorted, available, 0, 4, 262144), Trial(shorted));
    assert(!text.empty());
    assert(Printed(text, "Largest --streams at --ctx") == -1);
    CheckSuggestions(text, shorted, available, 0, 4, 262144);
  }
  // A short slot keeps kMaxRows rows above --short-ctx, so a candidate whose full context is just below that capacity
  // still allocates the short slot, not a full one. The server rule is --short-ctx below --ctx, nothing more.
  {
    Pack shorted;
    shorted.shorts = 1;
    shorted.short_ctx = 128;
    const AdmissionCharge charge = shorted.Charge(2, 129);
    assert(charge.allowed);
    assert(charge.new_states_bytes == shorted.Serve(136));  // the short slot alone, at 128 + kMaxRows
    assert(!shorted.Charge(1, 129).allowed);               // short streams must stay below streams
    assert(!shorted.Charge(2, 128).allowed);               // --short-ctx must stay below --ctx
    const std::string text = BatchAdmissionError(Memory(shorted, 9'763'676'416ull, 0, 2, 200000), Trial(shorted));
    assert(!text.empty());
    CheckSuggestions(text, shorted, 9'763'676'416ull, 0, 2, 200000);
  }

  // Reviewer repro (c): vision on and --prefill 0. The vision reserve is charged for every slot, so a suggestion
  // that ignores it fails. The old text printed --streams 2 and --ctx 172,160, which both fail.
  {
    const uint64_t available = 18'360'620'032ull;
    const std::string text = BatchAdmissionError(Memory(vision_pack, available, 0, 3, 262144), Trial(vision_pack));
    assert(!text.empty());
    assert(Printed(text, "Largest --streams at --ctx") == 1);
    assert(Printed(text, "Largest --ctx at --streams") > 0);
    CheckSuggestions(text, vision_pack, available, 0, 3, 262144);
  }

  // The state fits, but the cache budget does not: the largest budget that fits.
  {
    const uint64_t available = 14 * GiB, cache = 4900ull * MiB;
    const std::string text = BatchAdmissionError(Memory(full, available, cache, 2, 65536), Trial(full));
    assert(!text.empty());
    assert(Has(text, "conversation cache budget: 4.8 GiB (5,138,022,400 bytes)"));
    assert(Has(text, "The state fits, but the conversation cache budget does not."));
    const int mib = After(text, "Reduce --conversation-cache-mib to");
    assert(mib > 0);
    const AdmissionCharge charge = full.Charge(2, 65536);
    assert(AdmissionFits(available, charge.new_states_bytes, uint64_t(mib) * MiB));
    assert(!AdmissionFits(available, charge.new_states_bytes, uint64_t(mib + 1) * MiB));
  }

  // A setting that fits has no text.
  assert(BatchAdmissionError(Memory(full, 64 * GiB, 0, 4, 262144), Trial(full)).empty());
  assert(BatchAdmissionError(Memory(compact_pack, 64 * GiB, 4 * GiB, 8, 262144), Trial(compact_pack)).empty());
  // The exact boundary of the predicate: one byte less does not fit.
  {
    const AdmissionCharge charge = full.Charge(2, 65536);
    const uint64_t exact = kAdmissionReserve + charge.new_states_bytes;
    assert(BatchAdmissionError(Memory(full, exact, 0, 2, 65536), Trial(full)).empty());
    assert(!BatchAdmissionError(Memory(full, exact - 1, 0, 2, 65536), Trial(full)).empty());
  }

  // Integer edges: no overflow and no underflow, and no suggestion when nothing can fit.
  {
    AdmissionMemory memory = Memory(full, std::numeric_limits<uint64_t>::max(), 0, 2, 262144);
    memory.new_states_bytes = std::numeric_limits<uint64_t>::max();
    const std::string text = BatchAdmissionError(memory, [](int, int) {
      AdmissionCharge charge;
      charge.states_bytes = charge.first_slot_bytes = charge.new_states_bytes = std::numeric_limits<uint64_t>::max();
      return charge;
    });
    assert(Has(text, "Largest --streams at --ctx 262,144: none."));
    assert(Has(text, "Largest --ctx at --streams 2: none."));
  }
  {
    // A huge cache budget with free memory at the top: the state fits, so the cache budget is the cause.
    const std::string text = BatchAdmissionError(
        Memory(full, std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(), 2, 262144), Trial(full));
    assert(Has(text, "Reduce --conversation-cache-mib to"));
    assert(AdmissionFits(std::numeric_limits<uint64_t>::max(), full.Charge(2, 262144).new_states_bytes, 0));
  }
  {
    // One byte of room: only the minimum stream count fits, and the byte counts do not underflow.
    const std::string text = BatchAdmissionError(Memory(full, kAdmissionReserve + 1, 0, 2, 1), Trial(full));
    assert(Has(text, "Largest --streams at --ctx 1: 1."));
    assert(Has(text, "Largest --ctx at --streams 2: none."));
    assert(Has(text, "free for new state after the reserve and the cache: 0.0 GiB (1 bytes)"));
    CheckSuggestions(text, full, kAdmissionReserve + 1, 0, 2, 1);
  }

  const auto available = AvailableHostMemory();
  assert(available && *available > 0);
  std::printf("batch admission text: PASS\n");
  return 0;
}
