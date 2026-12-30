// SPDX-License-Identifier: Apache-2.0
// Host test of the Flash state: page addressing, copy-on-write, overflow, segments, checkpoints and rollback.
#include "../../engine/model/nemochonk/dsa.h"
#include "../../engine/model/nemochonk/flash_state.h"
#include "../../engine/runtime/kv_page_pool.h"

#include "../../engine/model/nemochonk/flash_batch.h"
#include <numeric>
#include <random>
#include <cstdio>
#include <set>

namespace {
using namespace crucible::nemochonk;
using flash::State;

#define CHECK(cond)                                                                                     \
  do {                                                                                                  \
    if (!(cond)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " + #cond);           \
  } while (false)

template <class F>
bool Throws(F run) {
  try {
    run();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// Each step reads the previous row, all GDP layers and the anchor chain, so any misplaced byte changes later tokens.
struct Toy : State {
  static constexpr int kVocabulary = 16;
  std::vector<float> hidden;
  std::vector<std::vector<float>> logits;
  bool rebase = false;
  bool identity = true;
  int replays = 0;

  using State::State;
  bool NeedsRebase() const override { return rebase; }
  std::string CheckpointIdentity() const override { return identity ? "weights=toy" : State::CheckpointIdentity(); }

  static uint32_t Mix(uint32_t h, uint32_t x) { return (h ^ x) * 16777619u; }
  static void Fill(uint8_t* row, size_t bytes, uint32_t seed) {
    for (size_t i = 0; i < bytes; ++i) row[i] = uint8_t((seed = Mix(seed, uint32_t(i))) >> 13);
  }
  static uint32_t Hash(const uint8_t* row, size_t bytes) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < bytes; ++i) h = Mix(h, row[i]);
    return h;
  }
  static int Draw(const float* h) { return int(uint32_t(h[0]) % kVocabulary); }

  void Target(std::span<const int> tokens, int pos, int rows) override {
    if (!rows) ++replays;
    hidden.assign(tokens.size() * size_t(kAnchorWidth), 0.f);
    for (size_t i = 0; i < tokens.size(); ++i) {
      const int p = pos + int(i);
      uint32_t h = Mix(2166136261u, uint32_t(tokens[i]));
      for (int l = 0; l < kGdpLayers; ++l) {
        float* g = Gdp(l);
        for (int at : {0, kGdpMatrix, kGdpFloats - 1}) {
          g[at] = float(Mix(uint32_t(g[at]), h + uint32_t(l + at)) & 0xffff);
          h = Mix(h, uint32_t(g[at]));
        }
      }
      for (int l = 0; l < kDsaLayers; ++l) {
        for (int back : {1, 63, 64, 65}) {
          if (p >= back) h = Mix(h, Hash(Row(l, p - back), RowBytes(l)));
        }
        Fill(Row(l, p), RowBytes(l), Mix(h, uint32_t(l)));
      }
      float* out = hidden.data() + i * kAnchorWidth;
      out[0] = float(h & 0xffff);
      out[kAnchorWidth - 1] = float(h >> 16);
    }
    if (!rows) return;
    logit_rows_ = rows;
    logits.clear();
    for (int r = 0; r < rows; ++r) {
      logits.emplace_back(kVocabulary, 0.f)[Draw(hidden.data() + (tokens.size() - rows + r) * kAnchorWidth)] = 1.f;
    }
  }
  void DraftRow(int token, const float* h, int position) {
    Fill(Row(kDraftLayer, position), RowBytes(kDraftLayer),
         Mix(Mix(uint32_t(token), uint32_t(h[0])), uint32_t(h[kAnchorWidth - 1])));
  }
  void Commit(std::span<const int> tokens, int pos, bool mtp) override {
    if (mtp) {
      for (int i = pos ? 0 : 1; i < int(tokens.size()); ++i)
        DraftRow(tokens[i], i ? hidden.data() + (i - 1) * kAnchorWidth : Anchor(), pos + i - 1);
    }
    StoreAnchor(hidden.data() + (tokens.size() - 1) * kAnchorWidth);
  }
  std::vector<int> Propose(int token, int pos, int depth) override {
    std::vector<int> out;
    for (int i = 0; i < depth; ++i) {
      DraftRow(token, Anchor(), pos + i - 1);
      out.push_back(token = (token * 5 + pos + i) % kVocabulary);
    }
    return out;
  }
  std::span<const float> Logits(int row) override { return logits.at(size_t(row)); }
  void Readout() override {
    logits.assign(1, std::vector<float>(kVocabulary, 0.f));
    logits[0][Draw(Anchor())] = 1.f;
    logit_rows_ = 1;
  }
  int NextToken(int row) {
    const auto l = Logits(row);
    return int(std::max_element(l.begin(), l.end()) - l.begin());
  }
};

// Everything that a later pass can read after `rows` committed tokens.
std::vector<uint8_t> Snapshot(Toy& m, int rows, bool mtp) {
  std::vector<uint8_t> out(m.SnapshotBytes(rows, mtp));
  m.Transfer(rows, out.data(), false, mtp);
  return out;
}

void Geometry() {
  static_assert(State::kGdpBankBytes == 65945600 && State::kGdpFloats == 412160);
  static_assert(State::RowBytes(0) == dsa_row_bytes(false) && State::RowBytes(12) == dsa_row_bytes(true));
  static_assert(State::PartialTailBytes(0, 5, false) == 5 * 7920);
  static_assert(State::PartialTailBytes(0, 1, true) == 7920);
  static_assert(State::PartialTailBytes(0, 5, true) == 5 * 7920 + 4 * 1156);
  static_assert(State::PartialTailBytes(3, 5, true) == 5 * (7920 + 1156));
  Toy m(300, true);
  CHECK(m.Gdp(0)[0] == 0.f && m.Anchor()[State::kAnchorWidth - 1] == 0.f);
  CHECK(m.Gdp(39) - m.Gdp(0) == 39 * State::kGdpFloats);
  CHECK(m.Anchor() == m.Gdp(39) + State::kGdpFloats);
  CHECK(Throws([&] { m.Gdp(40); }) && Throws([&] { m.Gdp(-1); }));
  CHECK(Throws([&] { m.Row(0, 0); }));  // No pool yet.
  m.Reset();
  CHECK(m.Row(0, 299) && m.Row(12, 298));
  CHECK(Throws([&] { m.Row(0, 300); }) && Throws([&] { m.Row(12, 299); }));
  CHECK(Throws([&] { m.Row(0, -1); }) && Throws([&] { m.Row(12, -1); }) && Throws([&] { m.Row(13, 0); }));
  CHECK(Throws([] { Toy bad(0, false); }) && Throws([] { Toy bad(kNemoContext + 1, false); }));
  Toy plain(64, false);
  plain.Reset();
  CHECK(Throws([&] { plain.Row(12, 0); }));
  CHECK(Throws([&] { plain.SnapshotBytes(4, true); }));
}

// Every row of every page has its own bytes, and the kernel tables give the same addresses as Row.
void Addressing() {
  Toy m(1024, true);
  CHECK(m.ConfigureDynamicKvPool(3, 2, 4, 2, true) == 6);
  const std::array<int32_t, 3> pages{5, 0, 3};
  m.BindSlotPages(0, pages);
  std::set<const uint8_t*> seen;
  for (int l = 0; l <= State::kDraftLayer; ++l) {
    const bool draft = l == State::kDraftLayer;
    for (int p = 0; p < 256 - int(draft); ++p) {  // Three pages, then the overflow page.
      const uint8_t* row = m.Row(l, p);
      CHECK(seen.insert(row).second);
      const void* kernel = draft
          ? static_cast<const void*>(&dsa_detail::paged_row_const<true>(nullptr, m.LayerSegments(l), m.PageIds(), p))
          : static_cast<const void*>(&dsa_detail::paged_row_const<false>(nullptr, m.LayerSegments(l), m.PageIds(), p));
      CHECK(kernel == row);
    }
    CHECK(Throws([&] { m.Row(l, 256 - int(draft)); }));  // After the overflow page.
  }
  // Neighbours do not overlap.
  for (auto it = seen.begin(), next = std::next(it); next != seen.end(); ++it, ++next) CHECK(*next - *it >= 660);
  const uint8_t* own = m.Row(0, 192);
  m.Select(1);
  CHECK(m.Row(0, 0) != own);  // One overflow page per slot.
  CHECK(Throws([&] { m.Row(0, 64); }));
  CHECK(Throws([&] { m.Select(2); }) && Throws([&] { m.BindSlotPages(2, pages); }));
  CHECK(Throws([&] { m.BindSlotPages(0, std::array<int32_t, 1>{12}); }));
  CHECK(Throws([&] { m.BindSlotPages(0, std::array<int32_t, 1>{-1}); }));
}

void Segments() {
  Toy m(1024, false);
  CHECK(!m.TryAllocateKvSegment(0) && Throws([&] { m.FreeKvSegment(0); }));
  CHECK(Throws([&] { m.ConfigureDynamicKvPool(1025, 1, 1, 1, false); }));
  CHECK(Throws([&] { m.ConfigureDynamicKvPool(4, 2, 1, 1, false); }));
  CHECK(Throws([&] { m.ConfigureDynamicKvPool(4, 1, 257, 1, false); }));
  CHECK(Throws([&] { m.ConfigureDynamicKvPool(4, 1, 1, 17, false); }));
  CHECK(Throws([&] { m.ConfigureKvPool(0, 1, false); }));
  CHECK(m.ConfigureDynamicKvPool(4, 1, 3, 1, false) == 4);
  CHECK(Throws([&] { m.ConfigureKvPool(4, 1, false); }));
  CHECK(Throws([&] { m.Configure(2, false); }));  // One overflow page only.
  m.Configure(1, false);
  const std::array<int32_t, 2> pages{1, 6};
  m.BindSlotPages(0, pages);
  m.Row(0, 0)[0] = 42;
  CHECK(Throws([&] { m.Row(0, 64); }));  // Segment 1 does not exist yet.
  CHECK(!m.TryAllocateKvSegment(0) && !m.TryAllocateKvSegment(3) && m.TryAllocateKvSegment(1));
  CHECK(Throws([&] { m.AllocateKvSegment(1); }));
  Toy::Fill(m.Row(0, 64), 660, 9);
  m.CopyPageRows(2, 0, 6, 0, 64, false);
  m.BindSlotPages(0, std::array<int32_t, 2>{1, 2});
  m.FreeKvSegment(1);
  CHECK(Throws([&] { m.FreeKvSegment(1); }) && Throws([&] { m.CopyPageRows(2, 0, 6, 0, 1, false); }));
  std::vector<uint8_t> want(660);
  Toy::Fill(want.data(), 660, 9);
  CHECK(m.Row(0, 0)[0] == 42 && !std::memcmp(m.Row(0, 64), want.data(), 660));
  CHECK(m.TryAllocateKvSegment(1));
  // The fixed pool rounds up to full segments.
  Toy fixed(64, false);
  CHECK(fixed.ConfigureKvPool(1025, 1, false) == 2048);
}

void Copies() {
  Toy m(1024, true);
  m.ConfigureDynamicKvPool(4, 1, 1, 1, false);
  std::vector<uint8_t> a(State::PageBytes(true)), b(a.size()), got(a.size()), want;
  Toy::Fill(a.data(), a.size(), 1);
  Toy::Fill(b.data(), b.size(), 2);
  m.RestoreKvPage(0, a.data());
  m.RestoreKvPage(1, b.data());
  m.ExtractKvPage(0, got.data());
  CHECK(got == a);
  // Copy rows 5..11 of page 0 to rows 20..26 of page 1. All other bytes stay.
  for (bool draft : {false, true}) {
    m.RestoreKvPage(1, b.data());
    m.CopyPageRows(1, 20, 0, 5, 7, draft);
    want = b;
    size_t base = 0;
    for (int l = 0; l < 12 + int(draft); ++l) {
      const size_t rb = State::RowBytes(l);
      std::memcpy(want.data() + base + 20 * rb, a.data() + base + 5 * rb, 7 * rb);
      base += 64 * rb;
    }
    m.ExtractKvPage(1, got.data());
    CHECK(got == want);
  }
  CHECK(Throws([&] { m.CopyPageRows(1, 60, 0, 0, 5, true); }) && Throws([&] { m.CopyPageRows(1, 0, 0, 60, 5, true); }));
  CHECK(Throws([&] { m.CopyPageRows(1, 0, 0, 0, -1, true); }) && Throws([&] { m.CopyPageRows(4, 0, 0, 0, 1, true); }));
  CHECK(Throws([&] { m.CopyOverflowToPage(1, 0, 1, true); }));
  // The page image starts with layer 0, and the draft image keeps its unused row 0.
  m.BindSlotPages(0, std::array<int32_t, 1>{0});
  CHECK(!std::memcmp(m.Row(0, 3), a.data() + 3 * 660, 660));
  CHECK(!std::memcmp(m.Row(12, 3), a.data() + 64 * 7920 + 4 * 1156, 1156));

  // Partial tails round trip on the first page (draft row 0 is absent) and on a later page.
  m.BindSlotPages(0, std::array<int32_t, 2>{0, 1});
  for (int page : {0, 1}) {
    std::vector<uint8_t> tail(State::PartialTailBytes(page, 9, true) + 1, 0xa5);
    m.TransferPartialTail(0, page, 9, tail.data(), false, true);
    CHECK(tail.back() == 0xa5);  // Exactly PartialTailBytes.
    m.RestoreKvPage(page + 2, b.data());
    m.BindSlotPages(0, page ? std::array<int32_t, 2>{0, 3} : std::array<int32_t, 2>{2, 1});
    m.TransferPartialTail(0, page, 9, tail.data(), true, true);
    for (int l = 0; l < 13; ++l) {
      for (int r = l == 12 && !page ? 1 : 0; r < 9; ++r) {
        const uint8_t* now = m.Row(l, page * 64 + r - (l == 12));
        m.ExtractKvPage(page, got.data());
        CHECK(!std::memcmp(now, got.data() + size_t(l) * 64 * 660 + size_t(r) * State::RowBytes(l), State::RowBytes(l)));
      }
    }
    m.BindSlotPages(0, std::array<int32_t, 2>{0, 1});
  }
  std::vector<uint8_t> host(State::PageBytes(true));
  CHECK(Throws([&] { m.TransferPartialTail(0, 0, 64, host.data(), false, true); }));
  CHECK(Throws([&] { m.TransferPartialTail(0, 0, 0, host.data(), false, true); }));
  CHECK(Throws([&] { m.TransferPartialTail(0, 3, 1, host.data(), false, true); }));
}

void Checkpoints() {
  Toy m(256, true);
  m.Configure(2, true);
  m.Reset();
  std::vector<int> ids{3, 1, 4, 1, 5};
  m.Target(ids, 0, 1);
  m.Commit(ids, 0, true);
  std::vector<uint8_t> first(State::kCheckpointBytes), now(first.size());
  m.ExtractGdpCheckpoint(0, first.data());
  CHECK(!std::memcmp(first.data() + State::kGdpBankBytes, m.Anchor(), State::kAnchorBytes));
  CHECK(!m.ExtractPromptGdpCheckpoint(0, now.data()));
  m.SavePrompt();
  CHECK(!m.ExtractPromptGdpCheckpoint(0, now.data()));  // No rebase, no prompt bank.
  m.rebase = true;
  m.SavePrompt();
  m.Target(std::array<int, 1>{9}, 5, 1);
  m.Commit(std::array<int, 1>{9}, 5, true);
  CHECK(m.ExtractPromptGdpCheckpoint(0, now.data()) && now == first);
  m.ExtractGdpCheckpoint(0, now.data());
  CHECK(now != first);

  CHECK(m.CopyGdpState(1, 0) && Throws([&] { m.CopyGdpState(0, 0); }));
  std::vector<uint8_t> copied(first.size());
  m.ExtractGdpCheckpoint(1, copied.data());
  CHECK(copied == now);
  m.Save();
  m.RestoreGdpCheckpoint(0, first.data());
  CHECK(m.LogitRows() == 0);
  CHECK(!m.ExtractPromptGdpCheckpoint(0, now.data()));
  CHECK(Throws([&] { m.Rollback(ids, 0); }));  // The restore dropped the saved window.
  m.ExtractGdpCheckpoint(0, now.data());
  CHECK(now == first);
  m.ExtractGdpCheckpoint(1, now.data());
  CHECK(now == copied);
  m.Reset();
  m.ExtractGdpCheckpoint(0, now.data());
  CHECK(std::all_of(now.begin(), now.end(), [](uint8_t x) { return x == 0; }));

  // Flat snapshots move between slots.
  m.Select(1);
  m.Reset();
  std::vector<int> prompt(100);
  for (int i = 0; i < 100; ++i) prompt[i] = i * 7 % 16;
  m.Target(prompt, 0, 1);
  m.Commit(prompt, 0, true);
  auto flat = Snapshot(m, 100, true);
  CHECK(flat.size() == State::kCheckpointBytes + 100 * 7920 + 99 * 1156);
  m.Select(0);
  m.Transfer(100, flat.data(), true, true);
  CHECK(Snapshot(m, 100, true) == flat);
  CHECK(m.SnapshotBytes(0, true) == State::kCheckpointBytes);

  CHECK(m.SpillIdentityKey(true) != m.SpillIdentityKey(false));
  CHECK(m.SpillIdentityKey(true).find("weights=toy") != std::string::npos);
  m.identity = false;
  CHECK(Throws([&] { m.SpillIdentityKey(true); }));
}

void WindowOwnership() {
  Toy m(64, true);
  m.Configure(2, false);
  std::array<int, 2> pair{3, 7};
  std::array<int, 1> one{3};
  std::vector<uint8_t> checkpoint(State::kCheckpointBytes);
  // A shared verification panel cannot survive a change of its owner, even on a round trip.
  for (int event = 0; event < 5; ++event) {
    m.Select(0);
    m.Reset();
    m.Save();
    m.Target(pair, 0, 2);
    if (event == 0) { m.Select(1); m.Select(0); }
    if (event == 1) m.Reset();
    if (event == 2) m.RestoreGdpCheckpoint(0, checkpoint.data());
    if (event == 3) m.CopyGdpState(0, 1);
    if (event == 4) m.Commit(pair, 0, true);
    m.Target(pair, 0, 2);
    CHECK(Throws([&] { m.Rollback(one, 0); }));
  }
}

void HostFences() {
  struct Traced : Toy {
    using Toy::Toy;
    int waits = 0;
    void Synchronize() override { ++waits; }
  } m(64, true);
  m.Configure(2, false);
  std::vector<uint8_t> data(State::kCheckpointBytes);
  auto fenced = [&](auto fn) { m.waits = 0; fn(); CHECK(m.waits > 0); };
  fenced([&] { m.Reset(); });
  fenced([&] { m.Save(); });
  fenced([&] { m.CopyPageRows(0, 0, 1, 0, 1, true); });
  fenced([&] { m.ExtractKvPage(0, data.data()); });
  fenced([&] { m.RestoreKvPage(1, data.data()); });
  fenced([&] { m.ExtractGdpCheckpoint(0, data.data()); });
  fenced([&] { m.RestoreGdpCheckpoint(1, data.data()); });
  fenced([&] { m.CopyGdpState(1, 0); });
  fenced([&] { m.TransferPartialTail(0, 0, 1, data.data(), false, true); });
}

void TailIndex() {
  Toy m(64, false);
  m.Reset();
  std::vector<uint8_t> data(State::PartialTailBytes(0, 1, false));
  CHECK(Throws([&] { m.TransferPartialTail(0, 1 << 26, 1, data.data(), false, false); }));
}

// Exercise the same gate as the HIP snapshot path, including stale windows
// that still have live logits. Every bit mask defines one event sequence.
void CapturedPrefixes() {
  struct Captured : Toy {
    using Toy::Toy;
    int restores = 0;
    bool RestoreCaptured(std::span<const int>, int) override { ++restores; return true; }
  } m(64, false);
  m.Configure(2,false);
  const std::array<int,2> pair{1,2};
  const std::array<int,1> one{1};
  for (int mask = 0; mask < 16; ++mask) {
    m.Select(0);
    m.Reset();
    if (mask & 1) m.Save();
    m.Target(pair,0,2);
    if (mask & 2) m.Select(1);
    if (mask & 4) m.Reset();
    if (mask & 8) m.CopyGdpState(0,1);
    const int before = m.restores;
    CHECK(Throws([&] { m.Rollback(std::array<int,3>{1,2,3},0); }));
    CHECK(Throws([&] { m.Rollback(one,0); }) == (mask != 1));
    CHECK(Throws([&] { m.Rollback(one,0); }));
    CHECK(m.restores == before + (mask == 1));
  }
}

// Model::DecodeBatch with rejected drafts leaves the bytes of plain decode.
void SpeculationMatchesPlain() {
  constexpr int kEnd = 150;
  auto run = [](int depth, int& replays) {
    Toy m(256, true);
    m.Configure(1, false);
    m.Reset();
    std::vector<int> ids{3, 1, 4, 1, 5};
    m.Prefill(ids, 0, 1, true);
    int next = m.NextToken(0), pos = 5;
    while (pos < kEnd) {
      const DecodeRow row{0, next, pos, std::min(depth, kEnd - pos - 1), true};
      m.DecodeBatch({&row, 1}, [&](int, int, std::span<const int> input, TreeFork) {
        int kept = 0;
        do {
          ids.push_back(input[kept]);
          next = m.NextToken(kept++);
        } while (kept < int(input.size()) && input[kept] == next);
        pos += kept;
        return kept;
      });
      if (pos < kEnd) CHECK(m.LogitRows() >= 1);
    }
    CHECK(int(ids.size()) == kEnd);
    replays = m.replays;
    return std::pair(ids, Snapshot(m, kEnd, true));
  };
  int none = 0, some = 0;
  const auto plain = run(0, none);
  const auto spec = run(3, some);
  CHECK(none == 0 && some > 10);
  CHECK(plain == spec);

  Toy m(64, true);
  m.Reset();
  std::vector<int> ids{1, 2};
  m.Prefill(ids, 0, 1, true);
  CHECK(Throws([&] { m.Rollback(std::array<int, 1>{1}, 0); }));  // No Save.
  m.Save();
  m.Target(ids, 2, 2);
  CHECK(Throws([&] { m.Rollback({}, 2); }) && Throws([&] { m.Rollback(std::array<int, 3>{1, 2, 3}, 2); }));
  m.Rollback(std::array<int, 1>{1}, 2);
  CHECK(m.LogitRows() == 1);
  CHECK(Throws([&] { m.Rollback(std::array<int, 1>{1}, 2); }));  // One Save, one rollback.
  m.Save();
  m.Target(ids, 2, 2);
  m.Commit(ids, 2, true);
  CHECK(Throws([&] { m.Rollback(std::array<int, 1>{1}, 2); }));  // Commit closed the window.
}

// The call order of NemoSession on a real page pool: grow, overflow, fork with a shared tail, copy-on-write,
// relocation out of a retired segment. Each slot must hold the bytes of a run with private, fixed pages.
struct PagedRun {
  Toy& model;
  crucible::KvPagePool& pool;
  std::array<std::vector<int>, 2> ids;
  static uint64_t Seq(int slot) { return uint64_t(slot) + 1; }
  int overflow_rows = 0, cow_copies = 0;

  void Bind(int slot) {
    const auto view = pool.GetPageTableView(Seq(slot));
    model.BindSlotPages(slot, {view.page_ids, size_t(view.num_pages)});
  }
  void EnsureRoom(size_t pages) {
    while (pool.AllocatableFreePages() < pages) {
      CHECK(model.TryAllocateKvSegment(pool.NextExpandSegmentId()));
      CHECK(pool.ExpandSegment().has_value());
    }
  }
  // The pass writes first. The pool commits the rows after it.
  void Decode(int slot, std::vector<int> tokens) {
    model.Select(slot);
    const int pos = int(ids[slot].size());
    model.Target(tokens, pos, 1);
    model.Commit(tokens, pos, true);
    EnsureRoom(2);
    const int before = pool.GetPageTableView(Seq(slot)).num_pages;
    const auto grown = pool.AppendTokens(Seq(slot), tokens, {}, false);
    CHECK(grown.status == crucible::GrowStatus::Ok);
    if (grown.cow_copy) {
      model.CopyPageRows(grown.cow_copy->dst_page_id, 0, grown.cow_copy->src_page_id, 0,
                         int(grown.cow_copy->partial_len), true);
    }
    const auto view = pool.GetPageTableView(Seq(slot));
    if (view.num_pages > before) {
      const int rows = view.token_count - before * 64;
      model.CopyOverflowToPage(slot, view.page_ids[before], rows, true);
      overflow_rows += rows;
    }
    Bind(slot);
    ids[slot].insert(ids[slot].end(), tokens.begin(), tokens.end());
  }
  void CheckBytes(int slot) {
    Toy cold(1024, true);
    cold.Configure(1, false);
    cold.Reset();
    const int n = int(ids[slot].size());
    cold.Prefill(ids[slot], 0, 1, true);
    model.Select(slot);
    CHECK(Snapshot(model, n, true) == Snapshot(cold, n, true));
  }
};

void PagePoolLifecycle() {
  crucible::KvPagePoolConfig config;
  config.pages_per_segment = 4;
  config.initial_segments = 1;
  config.max_segments = 6;
  crucible::KvPagePool pool(config);
  Toy model(1024, true);
  CHECK(model.ConfigureDynamicKvPool(4, 1, 6, 2, true) == pool.TotalPages());
  PagedRun run{model, pool, {}};

  std::vector<int> prompt(70);
  for (int i = 0; i < 70; ++i) prompt[i] = i * 3 % 16;
  CHECK(pool.OpenSequence(1, {}, prompt, {}, {}, 1));
  model.Select(0);
  model.Reset();
  run.Bind(0);
  model.Prefill(prompt, 0, 1, true);
  run.ids[0] = prompt;
  // Windows of one to four rows cross page ends at each offset.
  for (int i = 0; i < 60; ++i) run.Decode(0, std::vector<int>(size_t(1 + i % 4), i % 16));
  CHECK(run.overflow_rows > 0 && pool.AllocatedSegments() > 1);
  run.CheckBytes(0);

  // Fork, then give the fork its own tail before it decodes.
  pool.CanonicalizeCompletedBlocks(1);
  run.Bind(0);
  CHECK(run.ids[0].size() % 64 != 0);
  CHECK(pool.ForkSequence(1, 2, 2));
  run.ids[1] = run.ids[0];
  run.EnsureRoom(1);
  const auto own = pool.MakeTailPrivate(2, {});
  CHECK(own.ok && own.cow_copy);
  model.CopyPageRows(own.cow_copy->dst_page_id, 0, own.cow_copy->src_page_id, 0, int(own.cow_copy->partial_len), true);
  run.Bind(1);
  CHECK(model.CopyGdpState(1, 0));
  for (int i = 0; i < 64; ++i) {
    run.Decode(0, {i % 16, 2});
    run.Decode(1, {(i + 5) % 16, 3, 1});
  }
  CHECK(run.ids[0] != run.ids[1]);
  run.CheckBytes(0);
  run.CheckBytes(1);

  // Drop slot 1, then retire tail segments under the live pages of slot 0.
  CHECK(pool.ReleaseSequence(2, false));
  model.BindSlotPages(1, {});
  int moved = 0, freed = 0;
  while (pool.CanShrinkTailSegment()) {
    const auto shrink = pool.BeginShrinkTailSegment({}, false, crucible::ShrinkReason::Manual);
    CHECK(shrink.started && shrink.ready_to_finalize);
    for (const auto& r : shrink.relocations) model.CopyPageRows(r.dst_page_id, 0, r.src_page_id, 0, int(r.rows), true);
    moved += int(shrink.relocations.size());
    for (uint64_t seq : shrink.remapped_seq_ids) run.Bind(int(seq) - 1);
    model.FreeKvSegment(shrink.segment_id);
    CHECK(pool.FinalizeShrinkTailSegment(shrink.segment_id));
    ++freed;
  }
  CHECK(moved > 0 && freed > 0);
  run.CheckBytes(0);
  run.Decode(0, {7, 7, 7});
  run.CheckBytes(0);
}

// Reorder live slots, vary the continuation margin, and reject arbitrary
// suffixes. A capture always belongs to the prefix ending on that row.
void PackedWindows() {
  std::array<DecodeRow,5> full{};
  for (int i=0;i<5;i++) full[i]={i,i+1,2047,3,true};
  flash::Batch worst(full);
  for (int d=0;d<3;d++) {
    worst.DraftStep(d);
    for (int i=0;i<5;i++) worst.Append(i,11,99.f);
  }
  worst.Pack();
  CHECK(worst.extra==flash::Batch::kExtra && worst.count==20);
  full[1].slot=full[0].slot;
  CHECK(Throws([&]{flash::Batch duplicate(full);}));
  full[1].slot=1;
  full[1].depth=-1;
  CHECK(Throws([&]{flash::Batch negative(full);}));
  std::mt19937 rng(422);
  for (int trial=0;trial<2000;trial++) {
    std::array<int,kMaxSlots> order;
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    std::vector<DecodeRow> rows;
    const int n=1+int(rng()%kMaxSlots);
    for (int i=0;i<n;i++) rows.push_back({order[i],i,1+int(rng()%4000),int(rng()%4),true});
    flash::Batch batch(rows);
    std::vector<int> feedback(n,-1);
    for (int d=0;d<3;d++) {
      batch.DraftStep(d);
      int live=0;
      for (int i=0;i<n;i++) if (batch.Wants(i,d)) {
        CHECK(d<rows[i].depth && live<batch.count);
        CHECK(batch.rows[live].window==i && batch.rows[live].pos==rows[i].pos+d-1);
        CHECK(batch.rows[live].previous==feedback[i]);
        CHECK(batch.tokens[live]==(d?100*(i+1)+d-1:rows[i].token));
        feedback[i]=live++;
        batch.Append(i,100*(i+1)+d,float(rng()%8));
      }
      CHECK(live==batch.count);
    }
    batch.Pack();
    int end=0,extra=0;
    for (int i=0;i<n;i++) {
      const auto input=batch.Input(i);
      CHECK(batch.windows[i].first==end && input.front()==i);
      CHECK(input.size()<=size_t(1+BatchProposeDepth(rows[i].depth,n,false)));
      const int kept=1+int(rng()%input.size());
      for (int j=0;j<int(input.size());j++) {
        const auto& r=batch.rows[end+j];
        CHECK(r.pos==rows[i].pos+j && r.window==i);
        CHECK(!j || input[j]==100*(i+1)+j-1);
        if (j+1==int(input.size())) CHECK(r.capture==-1);
        else if (j==0) CHECK(r.capture==-2);
        else CHECK(r.capture==extra++);
      }
      batch.Keep(i,kept);
      CHECK(batch.windows[i].kept==kept);
      CHECK(Throws([&]{batch.Keep(i,0);}));
      CHECK(Throws([&]{batch.Keep(i,int(input.size())+1);}));
      end+=int(input.size());
    }
    CHECK(end==batch.count && end<=kPackedRows && extra<=flash::Batch::kExtra);
  }
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"geometry", Geometry},       {"addressing", Addressing},   {"segments", Segments},
      {"copies", Copies},           {"checkpoints", Checkpoints}, {"speculation", SpeculationMatchesPlain},
      {"page_pool", PagePoolLifecycle}, {"window", WindowOwnership}, {"fences", HostFences}, {"tail", TailIndex},
      {"captured_prefix", CapturedPrefixes}, {"packed_windows", PackedWindows},
  };
  int failed = 0;
  for (const auto& [name, run] : cases) {
    try {
      run();
      std::printf("PASS %s\n", name);
    } catch (const std::exception& e) {
      std::printf("FAIL %s: %s\n", name, e.what());
      ++failed;
    }
  }
  return failed ? 1 : 0;
}
