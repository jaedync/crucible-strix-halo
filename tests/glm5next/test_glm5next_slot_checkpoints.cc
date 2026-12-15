// Exercise the production region walker, leases and admission with CPU memory transfers.
#include "../../engine/ffi/glm5next_backend.h"
#include "../../engine/serve/glm5next_reserved_frontiers.h"
#include "../../engine/runtime/sampling_penalty.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

using namespace crucible;
using namespace crucible::glm5next;

namespace {
Glm5NextConfig Config(Glm5NextGeometry geometry = kGlm5NextTiny, bool shared = true) {
  Glm5NextConfig cfg;
  cfg.geom = geometry;
  cfg.geom.index_share_for_mtp_iteration = shared;
  cfg.layer_types = geometry.DefaultLayerTypes();
  cfg.mlp_layer_types = geometry.DefaultMlpTypes();
  return cfg;
}

struct HostBuffer {
  std::unique_ptr<uint8_t[]> bytes;
  uint8_t* Allocate(size_t n) {
    assert(n <= (2u << 20));
    bytes = std::make_unique_for_overwrite<uint8_t[]>(n);
    return bytes.get();
  }
};

struct State {
  Glm5NextConfig cfg;
  int max_ctx, pos = 0, mtp_warmed_pos = 0;
  size_t total_bytes;
  std::vector<Glm5NextKdaSlotState> kda;
  std::vector<Glm5NextMlaSlotState> mla, mtp_mla;
  float* last_hidden;
  std::vector<uint8_t> data;
  static inline int live = 0;
  static inline bool fail_copy = false;

  State(const Glm5NextConfig& config, int ctx) : cfg(config), max_ctx(ctx),
      total_bytes(ComputeGlm5NextDeviceStateAllocBytes(cfg, ctx)), data(total_bytes) {
    const auto& g = cfg.geom;
    size_t offset = 0;
    auto take = [&]<class T>(T*& ptr, size_t n) {
      ptr = reinterpret_cast<T*>(data.data() + offset);
      offset += Align256(n * sizeof(T));
      assert(offset <= total_bytes);
    };
    for (int i = 0; i < cfg.NumKdaLayers(); ++i) {
      auto& k = kda.emplace_back();
      take(k.conv_state, (g.kda_short_conv_kernel - 1) * 3 * g.KdaProjWidth());
      take(k.recurrent_state_bf16, g.kda_num_heads * g.kda_head_dim * g.kda_head_dim);
    }
    for (bool mtp : {false, true}) {
      auto& layer = (mtp ? mtp_mla : mla).emplace_back();
      take(layer.latent_kv_fp8, ctx * g.kv_lora_rank);
      take(layer.latent_kv_scale, ctx);
      if (mtp && g.index_share_for_mtp_iteration) continue;
      take(layer.idx_kpool_bf16, CeilDiv(ctx, g.index_kpool) * g.index_head_dim);
      take(layer.idx_tail_k, g.index_kpool * g.index_head_dim);
      take(layer.idx_tail_gate, g.index_kpool * g.index_head_dim);
    }
    take(last_hidden, g.hidden_size);
    assert(offset == total_bytes);
    ++live;
  }
  ~State() { --live; }
  void Reset() { std::fill(data.begin(), data.end(), 0); pos = mtp_warmed_pos = 0; }
  static void CopyToHost(void* to, const void* from, size_t n) {
    if (fail_copy) throw std::runtime_error("injected copy failure");
    std::memcpy(to, from, n);
  }
  static void CopyFromHost(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }

  // Every suffix changes the recurrent state and the pooled block under construction.
  void Append(int token, bool mtp) {
    assert(pos < max_ctx);
    const auto& g = cfg.geom;
    const int value = (int(*last_hidden) * 7 + token + pos) % 251;
    for (const auto& k : kda) {
      std::fill_n(k.conv_state, (g.kda_short_conv_kernel - 1) * 3 * g.KdaProjWidth(), float(value));
      std::fill_n(k.recurrent_state_bf16, g.kda_num_heads * g.kda_head_dim * g.kda_head_dim, value);
    }
    auto row = [&](auto& layer, int p) {
      std::fill_n(layer.latent_kv_fp8 + p * g.kv_lora_rank, g.kv_lora_rank, value);
      layer.latent_kv_scale[p] = float(value);
      if (!layer.idx_kpool_bf16) return;
      std::fill_n(layer.idx_kpool_bf16 + p / g.index_kpool * g.index_head_dim, g.index_head_dim, value);
      for (float* tail : {layer.idx_tail_k, layer.idx_tail_gate})
        std::fill_n(tail + p % g.index_kpool * g.index_head_dim, g.index_head_dim, float(value));
    };
    row(mla.front(), pos);
    if (mtp && pos) row(mtp_mla.front(), mtp_warmed_pos++);
    std::fill_n(last_hidden, g.hidden_size, float(value));
    ++pos;
  }
};
using Pool = ReservedFrontiers<State, HostBuffer>;
using Tokens = std::vector<int>;
constexpr size_t budget = 1u << 20;
constexpr int ctx = 128;

void Equal(const State& a, const State& b) {
  assert(a.pos == b.pos && a.mtp_warmed_pos == b.mtp_warmed_pos);
  const auto& g = a.cfg.geom;
  for (size_t i = 0; i < a.kda.size(); ++i) {
    assert(!std::memcmp(a.kda[i].conv_state, b.kda[i].conv_state,
                        (g.kda_short_conv_kernel - 1) * 3 * g.KdaProjWidth() * sizeof(float)));
    assert(!std::memcmp(a.kda[i].recurrent_state_bf16, b.kda[i].recurrent_state_bf16,
                        g.kda_num_heads * g.kda_head_dim * g.kda_head_dim * sizeof(uint16_t)));
  }
  auto history = [&](auto& x, auto& y, int n) {
    assert(!std::memcmp(x.latent_kv_fp8, y.latent_kv_fp8, n * g.kv_lora_rank));
    assert(!std::memcmp(x.latent_kv_scale, y.latent_kv_scale, n * sizeof(float)));
    if (!x.idx_kpool_bf16) return;
    assert(!std::memcmp(x.idx_kpool_bf16, y.idx_kpool_bf16, CeilDiv(n, g.index_kpool) * g.index_head_dim * 2));
    assert(!std::memcmp(x.idx_tail_gate, y.idx_tail_gate, g.index_kpool * g.index_head_dim * sizeof(float)));
    assert(!std::memcmp(x.idx_tail_k, y.idx_tail_k, g.index_kpool * g.index_head_dim * sizeof(float)));
  };
  history(a.mla[0], b.mla[0], a.pos);
  history(a.mtp_mla[0], b.mtp_mla[0], a.mtp_warmed_pos);
  assert(!std::memcmp(a.last_hidden, b.last_hidden, g.hidden_size * sizeof(float)));
}

std::vector<float> Logits(const State& s) {
  std::vector<float> result(s.cfg.geom.vocab_size);
  result[0] = float(int(*s.last_hidden) % 3);
  return result;
}

struct Replay {
  Glm5NextConfig cfg;
  Pool pool;
  ConversationPolicy policy;
  explicit Replay(int count, bool share = true, int grid = 8)
      : cfg(Config(kGlm5NextTiny, share)), pool(cfg, std::vector<int>(count, ctx), budget, 0, UINT64_MAX) {
    policy.prefill_rows = grid;
  }

  int Run(const Tokens& ids, bool mtp, unsigned seed = 0) {
    auto lease = pool.Acquire(ctx, ids, policy, mtp);
    State& s = *lease->state;
    const int restored = s.pos;
    State ref(cfg, ctx);
    for (int i = 0; i < restored; ++i) ref.Append(ids[i], mtp);
    Equal(s, ref);
    const bool exact = restored == int(ids.size());
    assert(exact == !lease->logits.empty());
    if (!exact) assert(restored % policy.prefill_rows == 0);
    for (int i = restored; i < int(ids.size()); ++i) {
      s.Append(ids[i], mtp);
      ref.Append(ids[i], mtp);
      if (s.pos == int(ids.size())) assert(lease->Save(ids, policy, mtp, Logits(s)));
      else if (s.pos == int((ids.size() - 1) / policy.prefill_rows * policy.prefill_rows))
        assert(lease->Save(std::span(ids).first(s.pos), policy, mtp, {}));
    }
    auto logits = exact ? std::vector<float>(lease->logits.begin(), lease->logits.end()) : Logits(s);
    assert(logits == Logits(ref));
    for (int j = 0; j < 5; ++j) {
      Equal(s, ref);
      const int tok = sampling::Draw(logits, {.temperature = 1, .seed = seed}, {}, s.pos);
      assert(tok == sampling::Draw(Logits(ref), {.temperature = 1, .seed = seed}, {}, ref.pos));
      s.Append(tok, mtp);
      ref.Append(tok, mtp);
      logits = Logits(s);
    }
    return restored;
  }
};

void Branches() {
  const Tokens a(19, 1), b(19, 2);
  Replay one(1), four(4);
  assert(one.Run(a, true) == 0 && one.Run(b, true) == 0 && one.Run(a, true) == 0);
  assert(four.Run(a, true) == 0 && four.Run(b, true) == 0 && four.Run(a, true, 123) == 19);
  assert(one.Run(a, true, 789) == 19);
  auto edited = a;
  edited.back() = 7;
  assert(one.Run(edited, true) == 16 && one.Run(a, true) == 16);
  auto extended = a;
  extended.resize(24, 3);
  assert(one.Run(extended, true) == 16);
  extended.push_back(4);
  assert(one.Run(extended, true) == 24);
  // A shorter sibling does not replace the stale 25-row key by length. It must invalidate it.
  auto sibling = extended;
  sibling.resize(21);
  sibling[18] ^= 1;
  assert(one.Run(sibling, true) <= 18);
  assert(one.Run(extended, true) <= 18);
  one.policy.tenant[5] ^= 1;
  assert(one.Run(a, false) == 0 && one.Run(a, true) == 0);
  assert(one.Run(a, true) == 19);
  one.policy.prefill_rows = 7;
  assert(one.Run(a, true) == 0);
  std::vector<Pool::Lease> busy;
  for (int i = 0; i < 4; ++i) busy.push_back(four.pool.Acquire(ctx, a, four.policy, true));
  assert(busy.front()->state->pos == 19);
  for (int i = 1; i < 4; ++i) assert(!busy[i]->state->pos);
  assert(four.pool.DeviceBytes() == 4 * ComputeGlm5NextDeviceStateAllocBytes(four.cfg, ctx));
  assert(!four.pool.PendingBytes());
  busy.clear();
  auto held = four.pool.Acquire(ctx, a, four.policy, true);
  assert(held->state->pos == 19);
  assert(four.Run(a, true) == 0);  // live owners cannot lend their rows
  held.reset();
  for (int i = 3; i <= 7; ++i) four.Run(Tokens(19, i), true);
  assert(four.Run(a, true) == 0);
}

void RouteIsolation() {
  Replay r(1);
  ffi::OpenRequest req;
  req.ids.assign(19, 1);
  req.phases.in_thinking = true;
  req.phases.think_end_id = 3;
  auto run = [&] {
    r.policy.tenant = PhaseTenant(req.tenant, req.phases);
    return r.Run(req.ids, true);
  };
  assert(run() == 0 && run() == 19);
  req.phases.output_sampling = sampling::Options{.temperature = .3};
  assert(run() == 19);  // New draws may reuse the same raw logits.
  req.phases.think_moe_top_k = 4;
  assert(run() == 0 && run() == 19);
  req.phases.think_moe_alpha_norm = true;
  assert(run() == 0 && run() == 19);
  req.phases.think_moe_top_k = 5;
  assert(run() == 0 && run() == 19);
  req.tenant[0] = 1;
  assert(run() == 0 && run() == 19);
  req.phases.in_thinking = false;
  req.phases.think_moe_end = 9;
  assert(run() == 0 && run() == 19);
  req.phases.think_moe_end = 10;
  assert(run() == 0 && run() == 19);
}

void Exhaustive() {
  for (bool shared : {true, false}) for (int grid : {4, 7, 8}) for (bool mtp : {false, true}) {
    Replay r(1, shared, grid);
    for (int n = 1; n <= 32; ++n) {
      Tokens ids(n, n);
      assert(r.Run(ids, mtp) == 0);
      assert(r.Run(ids, mtp, 123) == n);
      Tokens longer(ids);
      longer.push_back(0);
      assert(r.Run(longer, mtp) == n / grid * grid);
      for (int edit = 0; edit < n; ++edit) {
        auto branch = ids;
        branch[edit] ^= 1;
        assert(r.Run(branch, mtp) <= edit);
        assert(r.Run(ids, mtp) <= edit);
      }
    }
  }
  std::mt19937 rng(1729);
  Replay r(4, false);
  for (int trial = 0; trial < 1500; ++trial) {
    Tokens ids(1 + rng() % 70, 2);
    ids.back() = int(rng() % 4);
    r.policy.tenant[0] = uint8_t(rng() % 3);
    r.Run(ids, true, rng());
  }
}

// Count real production regions without allocating or touching a multi-GiB device arena.
struct ProductionShape {
  Glm5NextConfig cfg = Config(kGlm5NextFlash);
  int pos, mtp_warmed_pos;
  float f = 0;
  uint16_t u = 0;
  uint8_t byte = 0;
  std::vector<Glm5NextKdaSlotState> kda{size_t(cfg.NumKdaLayers()), {&f, &u}};
  std::vector<Glm5NextMlaSlotState> mla{size_t(cfg.NumMlaLayers()), {&byte, &f, &u, &f, &f}};
  std::vector<Glm5NextMlaSlotState> mtp_mla{{&byte, &f}};
  float* last_hidden = &f;
  explicit ProductionShape(int rows) : pos(rows), mtp_warmed_pos(rows - 1) {}
};

void Transitions() {
  const auto cfg = Config();
  ConversationPolicy p;
  p.prefill_rows = 8;
  Pool pool(cfg, {ctx}, budget, 0, UINT64_MAX);
  Tokens ids(16, 4);
  auto lease = pool.Acquire(ctx, ids, p, true);
  for (int t : ids) lease->state->Append(t, true);
  assert(lease->Save(ids, p, true, Logits(*lease->state)));
  PrefixSnapshot portable(*lease->state, PrefixSnapshot::Bytes(*lease->state));
  State target(cfg, ctx);
  portable.Restore(target);
  Equal(target, *lease->state);
  lease.reset();
  auto ar = pool.Acquire(ctx, ids, p, false);
  assert(ar->state->pos == 16 && ar->state->mtp_warmed_pos == 15);
  Equal(*ar->state, target);
  ar.reset();  // Close before prefill leaves a valid cut.
  ids.resize(25, 4);
  auto host = pool.Acquire(ctx, ids, p, true, 24);
  assert(!host->state->pos && !pool.UsedBytes());
  host.reset();
  Pool disabled(cfg, {ctx}, 0, 0, UINT64_MAX);
  auto cold = disabled.Acquire(ctx, ids, p, false);
  for (int t : ids) cold->state->Append(t, false);
  assert(!cold->Save(ids, p, false, Logits(*cold->state)));
  cold.reset();
  assert(!disabled.DeviceBytes());
}

void Budget() {
  const auto cfg = Config(kGlm5NextFlash);
  for (int n : {104448, 106496, 245760}) for (size_t count : {1u, 4u}) {
    const size_t fixed = 81391616, device = fixed + size_t(n) * 6896;
    const size_t key = size_t(n) * 4;
    const auto plan = PlanSlotCheckpoints(cfg, std::vector<int>(count, n), size_t(2) << 30);
    ProductionShape shape(n);
    assert(PrefixSnapshot::Bytes(shape) == device && PrefixSnapshot::Bytes(shape, true) == fixed);
    assert(plan.device == count * device);
    assert(plan.cut_capacity == Align256(ComputeGlm5NextDeviceStateAllocBytes(cfg, 1) + key + 619520));
    assert(plan.cut_capacity >= fixed + key + 619520);
    assert(plan.reserved == count * plan.cuts * plan.cut_capacity && plan.cuts == 3);
    assert(plan.reserved <= size_t(1536) << 20);
    assert((device + key <= (768u << 20)) == (n == 104448));
    std::printf("rows=%d slots=%zu device=%zu legacy=%zu cut=%zu end=%zu pinned=%zu\n",
                n, count, plan.device, device + key, fixed + key, fixed + key + 619520, plan.reserved);
  }
  const auto tiny = Config();
  auto plan = PlanSlotCheckpoints(tiny, {ctx, 64}, budget);
  const auto floor = plan.device + plan.reserved + 1234;
  const auto two = PlanSlotCheckpoints(tiny, {ctx}, plan.cut_capacity * 3);
  assert(two.cuts == 2 && two.reserved == plan.cut_capacity * 2);
  assert(!PlanSlotCheckpoints(tiny, {ctx}, plan.cut_capacity * 2).reserved);
  Pool shortfall(tiny, {ctx, 64}, budget, 1234, floor - 1);
  assert(shortfall.ReservedBytes() == 0);
  Pool pool(tiny, {ctx, 64}, budget, 1234, floor);
  assert(pool.ReservedBytes() == plan.reserved && !pool.DeviceBytes());
  ConversationPolicy p;
  p.prefill_rows = 4;
  auto lease = pool.Acquire(ctx, {}, p, false);
  Tokens key(8, 5);
  for (int t : key) lease->state->Append(t, false);
  assert(!lease->Save(key, p, true, {}));
  assert(lease->Save(key, p, false, {}));
  assert(pool.UsedBytes() == key.size() * sizeof(int) + PrefixSnapshot::Bytes(*lease->state, true));
  auto other = pool.Acquire(64, key, p, false);
  assert(!other->state->pos && pool.DeviceBytes() == plan.device);
  other.reset();
  lease.reset();
  assert(pool.DeviceBytes() == ComputeGlm5NextDeviceStateAllocBytes(tiny, ctx));
  auto fresh = pool.Acquire(ctx, key, p, false);
  assert(!fresh->state->pos);  // no end logits
  for (int t : key) fresh->state->Append(t, false);
  State::fail_copy = true;
  try { fresh->Save(key, p, false, Logits(*fresh->state)); assert(false); }
  catch (const std::runtime_error&) { State::fail_copy = false; }
  fresh.reset();
  assert(!pool.UsedBytes() && !pool.DeviceBytes());
}
}  // namespace

int main() {
  Budget();
  Transitions();
  Branches();
  RouteIsolation();
  Exhaustive();
  assert(State::live == 0);
  std::puts("GLM slot checkpoints: PASS");
}
