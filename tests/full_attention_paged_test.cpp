// SPDX-License-Identifier: Apache-2.0
// Exercise the actual host sessions, including the same turn boundaries as batch-v1.
#include "../engine/ffi/inkling2_backend.h"
#include "../engine/ffi/muse_glimmer_backend.h"
#include "inkling2/synthetic_checkpoint.h"
#include "full_attention_page_cases.h"

#include <cassert>
#include <filesystem>
#include <iostream>
#include <random>

namespace {
namespace fs = std::filesystem;
using namespace crucible::ffi;
constexpr int kContext = 256;

struct Scratch {
  std::string root = (fs::temp_directory_path() / "full-kv-XXXXXX").string();
  Scratch() { if (!mkdtemp(root.data())) throw std::runtime_error("mkdtemp"); }
  ~Scratch() { fs::remove_all(root); }
};

// A smaller head keeps the sanitizer run short. Use nonconstant values so a misplaced row changes logits.
crucible::muse_glimmer::HostModelWeights MuseWeights(bool vision = false) {
  using namespace crucible::muse_glimmer;
  HostModelWeights w;
  auto& g = w.geom;
  g = kMuseGlimmerTiny;
  g.max_context = kContext;
  g.hidden = vision ? kTinyVision.text : 16;
  g.head_dim = 8;
  g.intermediate = 32;
  if (!vision) g.vocab = 48;
  assert(g.IsValid());
  std::mt19937 random(42);
  auto matrix = [&](int out, int in) {
    HostLinear m;
    m.in_dim = in;
    m.out_dim = out;
    m.dense.resize(size_t(in) * out);
    for (float& v : m.dense) v = (int(random() % 200) - 100) * 0.001f;
    return m;
  };
  w.embed_tokens = matrix(g.vocab, g.hidden).dense;
  w.final_norm.assign(g.hidden, 1.0f);
  w.lm_head = matrix(g.vocab, g.hidden);
  for (int i = 0; i < g.layers; ++i) {
    auto& l = w.layers.emplace_back();
    l.input_norm = l.post_attn_norm = l.pre_ffn_norm = l.post_ffn_norm = std::vector<float>(g.hidden);
    l.q_proj = matrix(g.QDim(), g.hidden);
    l.k_proj = matrix(g.KvDim(), g.hidden);
    l.v_proj = matrix(g.KvDim(), g.hidden);
    l.gate_proj = matrix(g.QDim(), g.hidden);
    l.o_proj = matrix(g.hidden, g.QDim());
    l.mlp_gate = matrix(g.intermediate, g.hidden);
    l.mlp_up = matrix(g.intermediate, g.hidden);
    l.mlp_down = matrix(g.hidden, g.intermediate);
  }
  return w;
}

OpenRequest Prompt(size_t n, int first = 3) {
  OpenRequest r;
  r.max_tokens = 6;
  r.default_stop = false;
  while (r.ids.size() < n) r.ids.push_back(int((r.ids.size() + first) % 34));
  return r;
}

SessionConfig Config() {
  SessionConfig cfg;
  cfg.slots = 2;
  cfg.kv_pages_per_segment = 2;
  cfg.kv_min_segments = 1;
  cfg.kv_max_segments = 4;
  cfg.cache_mib = 8;
  cfg.host_reserve_mib = 1;
  return cfg;
}

void Pressure(auto make, std::vector<float>& logits) {
  auto s = make(Config());
  auto& manager = s->Paged();
  auto& pool = manager.Pool();
  manager.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{64ULL << 30, 0, true, {}});
  s->Open(1, Prompt(100));
  s->Open(2, Prompt(64, 5));
  s->Prefill(2, {}, 0, {});
  assert(pool.AllocatedSegments() >= 2);
  s->Close(1);
  manager.SetHostPressureOverrideForTest(crucible::nemochonk::HostPressureSample{1, 0, true, {}});
  s->TickMaintenance();
  assert(pool.AllocatedSegments() == 1 && pool.Stats().page_relocations > 0);
  s->Step({2});
  const auto reference = logits;
  assert(!reference.empty());
  s->Close(2);
  auto r = Prompt(64, 5);
  r.cache_control = "bypass";
  s->Open(3, r);
  s->Prefill(3, {}, 0, {});
  s->Step({3});
  assert(logits == reference);
  s->Close(3);
  pool.CheckInvariants();
}

void Spill(auto make, std::vector<float>& logits) {
  Scratch disk;
  auto cfg = Config();
  cfg.state_dir = disk.root;
  auto r = Prompt(64);
  {
    auto tight = cfg;
    tight.kv_max_segments = tight.kv_pages_per_segment = 1;
    auto s = make(tight);
    s->Open(1, r);
    s->Prefill(1, {}, 0, {});
    s->Close(1);
    // A full pool spills on release. Do not request an eviction from the test.
    s->Settle();
    assert(s->Paged().SpillStore()->SpilledPagesOnDisk() == 1);
  }
  r.ids.push_back(9);
  auto s = make(cfg);
  assert(s->Open(2, r).at(0).cached_tokens == 64);
  s->Prefill(2, {}, 0, {});
  const auto restored = logits;
  assert(s->Paged().SpillStore()->PagesReloadedTotal() == 1);
  s->Close(2);
  r.tenant[7] ^= 1;
  assert(s->Open(3, r).at(0).cached_tokens == 0);
  s->Prefill(3, {}, 0, {});
  assert(!restored.empty() && restored == logits);
  s->Close(3);
  s->Paged().Pool().CheckInvariants();
}

void Rotation(auto make, std::vector<float>& logits) {
  auto cfg = Config();
  cfg.kv_max_segments = 12;
  auto s = make(cfg);
  std::mt19937 random(27);
  std::vector<OpenRequest> clients;
  for (int i = 0; i < 7; ++i) clients.push_back(Prompt(61 + random() % 5, i));
  for (int round = 0; round < 4; ++round) {
    std::shuffle(clients.begin(), clients.end(), random);
    for (auto& r : clients) {
      auto open = s->Open(1, r);
      if (round) assert(open.at(0).cached_tokens == r.ids.size() - 1);
      auto first = s->Prefill(1, {}, 0, {});
      auto hot = logits;
      auto next = s->Step({1});
      auto decoded = logits;
      s->Close(1);
      auto cold = r;
      cold.cache_control = "bypass";
      assert(!s->Open(2, cold).at(0).cached_tokens);
      s->Prefill(2, {}, 0, {});
      assert(!hot.empty() && hot == logits);
      s->Step({2});
      assert(decoded == logits);
      s->Close(2);
      r.penalty_prompt = 61;
      r.ids.push_back(first.at(0).token);
      r.ids.push_back(next.at(0).token);
      s->Paged().Pool().CheckInvariants();
    }
  }
}

void Pause(auto make) {
  auto cfg = Config();
  cfg.kv_max_segments = 1;
  auto s = make(cfg);
  for (int id : {1, 2}) {
    s->Open(id, Prompt(64, id));
    s->Prefill(id, {}, 0, {});
  }
  const Events events = s->VerifyStep({2, 1});
  assert(events.size() == 2 && events[0].kind == kEventPaused && events[0].request_id == 2);
  assert(events[1].kind == CRUCIBLE_EVENT_TOKEN && events[1].request_id == 1);
  s->Close(1);
  assert(s->Paged().Pool().Stats().preemptions == 1);
  s->Paged().Pool().CheckInvariants();
}

void Ceiling(auto make) {
  auto cfg = Config();
  cfg.kv_max_segments = cfg.kv_pages_per_segment = 1;
  auto s = make(cfg);
  s->Open(1, Prompt(64));
  s->Prefill(1, {}, 0, {});
  bool refused = false;
  try {
    s->Open(2, Prompt(32, 12));
  } catch (const Failure& e) {
    refused = e.Status() == CRUCIBLE_E_REFUSED && std::string_view(e.what()).starts_with("kv_pool_busy");
  }
  assert(refused && !s->Poisoned());
  // The stop pass needs a prompt whose first two tokens differ.
  auto reference = make(Config());
  int first = 2, expected = -1;
  for (int before = -1; before == expected;) {
    assert(++first < 34);
    reference->Open(1, Prompt(64, first));
    before = reference->Prefill(1, {}, 0, {}).at(0).token;
    expected = reference->Step({1}).at(0).token;
    reference->Close(1);
  }
  s->Close(1);
  for (int pass = 0; pass < 5; ++pass) {
    const bool length = pass == 3, stop = pass == 4;
    auto req = Prompt(64, first);
    if (length) req.max_tokens = 2;
    if (stop) req.stop_ids = {expected};
    s->Open(1, req);
    s->Prefill(1, {}, 0, {});
    const Events events = pass == 1 ? s->VerifyStep({1}) : pass == 2 ? s->SpecStep(1) : s->Step({1});
    // Batch-v1 validates the completion against tokens in this command, not previous steps.
    assert(events.size() == 2 && events[0].kind == CRUCIBLE_EVENT_TOKEN && events[0].token == expected);
    const auto& done = events[1];
    assert(done.kind == CRUCIBLE_EVENT_DONE && done.stopped == stop && done.pool_limit == (!length && !stop));
    assert(events[0].request_id == 1 && done.request_id == 1 && done.slot_generation == events[0].slot_generation);
    assert(done.prompt_tokens == 64 && done.completion_tokens == 2);
    assert(!s->Poisoned() && !s->Paged().Pool().ActiveSequenceCount());
    s->Paged().Pool().CheckInvariants();
  }
  s->Open(2, Prompt(32, 12));
  s->Close(2);
  assert(!s->Paged().Pool().ActiveSequenceCount());
  s->Paged().Pool().CheckInvariants();
}

void ImageCheckpoint(const crucible::muse_glimmer::HostModelWeights& model, std::vector<float>& logits) {
  if (crucible::NumericsExact()) return;
  const auto cfg = Config();
  const crucible::muse_glimmer::HostVisionWeights tower{};
  muse_glimmer::MuseGlimmerHostSession s(model, 1, kContext, kContext, cfg.cache_mib, &logits, &tower, cfg);
  auto req = Prompt(150);
  req.cache_breakpoints = {128};
  muse_glimmer::MuseImage image;
  image.offset = 120;
  image.tokens = 16;
  std::fill_n(req.ids.begin() + image.offset, image.tokens, crucible::muse_glimmer::kTinyVision.image_id);
  image.embedding.assign(image.tokens * model.geom.hidden, 0.25f);
  s.OpenWithImages(1, req, {image});
  size_t cursor = 0;
  assert(s.PrefillChunk(1, cursor).empty());
  // The last complete grid before the image is 64. Never cut through patch rows.
  assert(cursor == 64);
  assert(!s.PrefillChunk(1, cursor).empty() && cursor == req.ids.size());
  const auto cold = logits;
  s.Close(1);
  req.ids.push_back(9);
  req.ids[100] += 1;
  assert(s.OpenWithImages(2, req, {image}).at(0).cached_tokens == 64);
  assert(!s.PrefillChunk(2, cursor).empty() && cursor == req.ids.size());
  const auto hot = logits;
  s.Close(2);
  req.cache_control = "bypass";
  s.OpenWithImages(3, req, {image});
  assert(!s.PrefillChunk(3, cursor).empty());
  assert(!cold.empty() && logits == hot);
  s.Close(3);
}

void DraftReuse(const fs::path& path) {
  inkling2_test::WriteSyntheticTinyMtpSidecar(path);
  LoadConfig load;
  load.checkpoint = path.string();
  load.context = 64;
  inkling2::Inkling2HostEngine engine(load);
  auto session = engine.CreateSession(Config());
  auto& host = dynamic_cast<inkling2::Inkling2HostSession&>(*session);
  for (int n : {7, 11}) {
    auto r = Prompt(n);
    r.spec = 3;
    assert(session->Open(n, r).at(0).cached_tokens == (n == 7 ? 0 : 7));
    session->Prefill(n, {}, 0, {});
    const auto& tail = host.Paged().Checkpoints().OffGrid().front();
    assert(tail.tokens == size_t(n) && tail.draft_rows == n && !tail.draft.empty());
    session->Close(n);
  }
}

// The ceiling has a row for one token and none for a guess, so the last pass of a request with a draft runs without it.
void DraftCeiling(const crucible::inkling2::Inkling2Weights& model, const fs::path& path) {
  st::Checkpoint ck(path.string());
  const auto geometry = inkling2::TryReadInkling2MtpGeometry(ck, path.string(), crucible::inkling2::kInkling2Tiny);
  auto draft = crucible::inkling2::LoadMtpFloatWeights(ck, *geometry, inkling2::ValidateInkling2Draft(ck, *geometry));
  draft.geom.max_context = kContext;
  std::vector<float> logits;
  for (const bool spec : {false, true}) {
    int expected = -1;
    for (const bool tight : {false, true}) {
      auto cfg = Config();
      if (tight) cfg.kv_max_segments = cfg.kv_pages_per_segment = 1;
      inkling2::Inkling2HostSession s(model, cfg.slots, kContext, &logits, &draft, cfg.cache_mib, 256, cfg);
      auto r = Prompt(64, 4);
      r.spec = 3;
      s.Open(1, r);
      s.Prefill(1, {}, 0, {});
      const auto step = [&] { return spec ? s.SpecStep(1) : s.VerifyStep({1}); };
      Events events = step();
      assert(events.at(0).kind == CRUCIBLE_EVENT_TOKEN);
      if (!tight) {
        expected = events[0].token;
        while (events.back().kind != CRUCIBLE_EVENT_DONE) events = step();
        assert(events.back().draft_steps > 0 && !events.back().pool_limit);
        continue;
      }
      assert(events.size() == 2 && events[0].token == expected && events[1].kind == CRUCIBLE_EVENT_DONE);
      assert(events[1].pool_limit && events[1].draft_steps == 0 && events[1].completion_tokens == 2);
      assert(!s.Poisoned() && !s.Paged().Pool().ActiveSequenceCount());
    }
  }
}

void CancelAndTelemetry(auto make) {
  auto done_event = [](const auto& evs) -> const auto& {
    assert(!evs.empty() && evs.back().kind == CRUCIBLE_EVENT_DONE);
    return evs.back();
  };
  auto s = make(Config());
  auto r1 = Prompt(40, 3);
  r1.max_tokens = 1;
  s->Open(1, r1);
  auto ev1 = s->Prefill(1, {}, 0, {});
  const auto& done1 = done_event(ev1);
  const size_t saved_bytes = s->Paged().Checkpoints().TotalBytes();
  assert(saved_bytes > 0 && done1.cache_bytes == saved_bytes);

  // A bypass miss must still report live checkpoint pool bytes, never 0.
  auto r2 = Prompt(30, 17);
  r2.max_tokens = 1;
  r2.cache_control = "bypass";
  s->Open(2, r2);
  auto ev2 = s->Prefill(2, {}, 0, {});
  assert(done_event(ev2).cache_bytes == saved_bytes);

  // Mid-stream cancellation before finish must leave caching healthy on subsequent turns.
  auto r3 = Prompt(50, 9);
  s->Open(3, r3);
  s->Prefill(3, {}, 0, {});
  s->Close(3);
  assert(!s->Poisoned());

  auto r4 = r3;
  r4.ids.push_back(11);
  r4.max_tokens = 1;
  auto open4 = s->Open(4, r4);
  assert(open4.at(0).cached_tokens == 50);
  auto ev4 = s->Prefill(4, {}, 0, {});
  assert(done_event(ev4).cache_bytes == s->Paged().Checkpoints().TotalBytes() &&
         done_event(ev4).cache_bytes > 0);
  s->Paged().Pool().CheckInvariants();
}

void Check(auto make, std::vector<float>& logits) {
  Pressure(make, logits);
  Spill(make, logits);
  Pause(make);
  Ceiling(make);
  CancelAndTelemetry(make);
  Rotation(make, logits);
}
}  // namespace

int main() {
  CheckFullPageViews();
  CheckDraftAdmission();
  CheckReserveEviction();
  Scratch scratch;
  inkling2_test::WriteSyntheticTinyCheckpoint(scratch.root);
  st::Checkpoint ck(scratch.root);
  auto ink = crucible::inkling2::LoadDenseWeights(ck, crucible::inkling2::kInkling2Tiny);
  ink.geom.max_context = kContext;
  DraftReuse(scratch.root);
  DraftCeiling(ink, scratch.root);
  std::vector<float> logits;
  auto muse = MuseWeights();
  ImageCheckpoint(MuseWeights(true), logits);
  const auto& mini = crucible::inkling2::kInkling2Mini;
  const auto layout = FullKvShape(mini, mini.max_context, 2);
  assert(layout.PageBytes() == 2097152 && layout.convolution == 3833856);
  const auto& large = crucible::muse_glimmer::kMuseGlimmer15_30B;
  assert(FullKvShape(large, large.max_context, 2).PageBytes() == 851968);
  Check([&](SessionConfig sc) {
    return std::make_unique<inkling2::Inkling2HostSession>(ink, sc.slots, kContext, &logits, nullptr,
                                                           sc.cache_mib, 256, sc, "tiny");
  }, logits);
  Check([&](SessionConfig sc) {
    return std::make_unique<muse_glimmer::MuseGlimmerHostSession>(muse, sc.slots, kContext, 256, sc.cache_mib,
                                                                 &logits, nullptr, sc, "tiny");
  }, logits);
  muse.geom.sliding_window = 128;
  auto sc = Config();
  muse_glimmer::MuseGlimmerHostSession session(muse, sc.slots, kContext, 256, sc.cache_mib, &logits, nullptr, sc);
  const auto r = Prompt(64);
  session.Open(1, r);
  session.Prefill(1, {}, 0, {});
  auto cold = logits;
  session.Close(1);
  assert(session.Open(2, r).at(0).cached_tokens == 63);
  session.Prefill(2, {}, 0, {});
  assert(logits == cold);
  session.Close(2);
  std::cout << "Both full-attention pools: relocation, disk restart, pause and seven clients passed.\n";
}
