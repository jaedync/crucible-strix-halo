// Answers the cases of cpp_parity.rs with the C++ planner: one line of input gives one line of output.
// Build it with -I <repository root>.
#include <engine/model/kimi_k3/byte_plan.h>
#include <engine/model/kimi_k3/config.h>
#include <engine/model/kimi_k3/inventory.h>

#include <bit>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace k3 = crucible::kimi_k3;

namespace {

using Row = std::vector<uint64_t>;

std::string Text(const Row& row) {
  std::string out = "ok";
  for (const uint64_t value : row) out += " " + std::to_string(value);
  return out;
}

// The values, or only the kind of the refusal: each language has its own error text.
template <class Fn>
std::string Outcome(Fn&& fn) {
  try {
    return fn();
  } catch (const std::overflow_error&) {
    return "overflow";
  } catch (const std::invalid_argument&) {
    return "invalid";
  } catch (const std::runtime_error&) {
    return "json";  // only the JSON reader gives this type
  }
}

k3::KimiK3Geometry ReadGeometry(std::istream& in) {
  k3::KimiK3Geometry g;
  for (int* field :
       {&g.hidden,       &g.layers,      &g.vocab,         &g.max_positions,  &g.dense_intermediate,
        &g.first_k_dense, &g.moe_layer_freq, &g.attn_res_block, &g.kda_heads,     &g.kda_head_dim,
        &g.kda_conv_taps, &g.mla_heads,   &g.q_rank,        &g.kv_rank,        &g.qk_nope_dim,
        &g.qk_extra_dim, &g.v_dim,       &g.index_heads,   &g.index_head_dim, &g.index_topk,
        &g.experts,      &g.experts_per_token, &g.shared_experts, &g.latent_dim, &g.moe_intermediate}) {
    in >> *field;
  }
  g.rms_eps = 1e-5f;
  g.kda_gate_lower_bound = -5.0f;
  g.route_scale = 1.0f;
  g.situ_gate_cap = 4.0f;
  g.situ_up_cap = 25.0f;
  return g;
}

// One letter for each layer: K is a KDA layer and G is a global layer.
k3::KimiK3Schedule ReadSchedule(std::istream& in, const k3::KimiK3Geometry& g) {
  std::string kinds;
  in >> kinds;
  std::vector<int> kda, global;
  for (size_t l = 0; l < kinds.size(); ++l) (kinds[l] == 'K' ? kda : global).push_back(int(l) + 1);
  return k3::BuildKimiK3Schedule(g, kda, global, g.HasDsa() ? global : std::vector<int>{});
}

Row PagedRow(const k3::PagedState& p) {
  return {p.page_bytes, p.segment_bytes,        p.pages_per_slot, p.segments,
          p.pool_bytes, p.recurrent_slot_bytes, p.recurrent_bytes};
}

Row MemoryRow(const k3::MemoryPlan& m) {
  Row row = PagedRow(m.state);
  row.insert(row.end(), {m.attn_res_bytes, m.snapshot_bytes, m.load_peak_bytes, m.serve_peak_bytes, m.peak_bytes,
                         m.largest_allocation_bytes});
  return row;
}

std::string Plan(std::istream& in) {
  const k3::KimiK3Geometry g = ReadGeometry(in);
  const k3::KimiK3Schedule s = ReadSchedule(in, g);
  k3::StorageFormats formats;
  for (k3::ElementFormat* f : {&formats.kda_state, &formats.conv_history, &formats.latent, &formats.extra_key,
                               &formats.index_key, &formats.attn_res}) {
    int value = 0;
    in >> value;
    *f = k3::ElementFormat(value);
  }
  k3::PageLayout pages;
  in >> pages.page_tokens >> pages.pages_per_segment >> pages.min_segments;
  k3::FixedBytes fixed;
  in >> fixed.weights >> fixed.largest_weight_allocation >> fixed.media >> fixed.largest_media_allocation >>
      fixed.draft >> fixed.largest_draft_allocation >> fixed.load_staging >> fixed.prefill_scratch >>
      fixed.host_reserve >> fixed.conversation_cache >> fixed.other_reserve;
  k3::SlotRequest request;
  in >> request.slots >> request.context >> request.live_rows >> request.snapshots >> request.min_context;
  k3::MemoryLimits limits;
  in >> limits.device_bytes >> limits.host_available_bytes >> limits.largest_allocation_bytes;
  uint64_t weights = 0;
  int milli_bpw = 0;
  in >> weights >> milli_bpw;
  if (!in) throw std::logic_error("a plan case is too short");

  std::string out = Outcome([&] {
    const auto p = k3::ExactStatePayload(g, s, formats);
    return Text({p.recurrent_bytes, p.global_bytes_per_token, p.attn_res_bytes_per_row,
                 k3::ExactSequenceBytes(p, uint64_t(request.context))});
  });
  out += " | " + Outcome([&] { return Text({k3::WeightBytesAtRate(weights, milli_bpw)}); });
  out += " | " + Outcome([&] {
    return Text(PagedRow(k3::PlanPagedState(g, s, formats, pages, request.slots, request.context)));
  });
  out += " | " + Outcome([&] { return Text(MemoryRow(k3::PlanMemory(g, s, formats, pages, fixed, request))); });
  out += " | " + Outcome([&] {
    const k3::Admission a = k3::AdmitSlots(g, s, formats, pages, fixed, request, limits);
    const Row head = {a.admitted, a.reduced, uint64_t(a.slots), uint64_t(a.context)};
    Row row = MemoryRow(a.plan);
    row.insert(row.begin(), head.begin(), head.end());
    return Text(row);
  });
  return out;
}

std::string Config(const std::string& json) {
  const k3::KimiK3Descriptor d = k3::ParseKimiK3Config(json);
  const k3::KimiK3Geometry& g = d.geometry;
  const auto bits = [](float value) { return uint64_t(std::bit_cast<uint32_t>(value)); };
  Row row;
  for (const int value :
       {g.hidden,        g.layers,     g.vocab,          g.max_positions, g.dense_intermediate, g.first_k_dense,
        g.moe_layer_freq, g.attn_res_block, g.kda_heads, g.kda_head_dim,  g.kda_conv_taps,      g.mla_heads,
        g.q_rank,        g.kv_rank,    g.qk_nope_dim,    g.qk_extra_dim,  g.v_dim,              g.index_heads,
        g.index_head_dim, g.index_topk, g.experts,       g.experts_per_token, g.shared_experts, g.latent_dim,
        g.moe_intermediate}) {
    row.push_back(uint64_t(value));
  }
  row.insert(row.end(), {bits(g.rms_eps), bits(g.kda_gate_lower_bound), bits(g.route_scale), bits(g.situ_gate_cap),
                         bits(g.situ_up_cap), g.renormalize_routes, d.variant == k3::Variant::kK31, d.has_vision,
                         d.mxfp4_experts});
  std::string out = Text(row) + " ";
  for (const auto kind : d.schedule.attention) out += kind == k3::AttentionKind::kKda ? 'K' : 'G';
  for (const std::string& name : d.unrecognized_fields) out += " " + name;
  return out;
}

// The counts and one FNV-1a hash of each name, role and shape in order.
std::string Specs(std::istream& in) {
  k3::KimiK3Descriptor d;
  d.geometry = ReadGeometry(in);
  d.schedule = ReadSchedule(in, d.geometry);
  d.variant = d.geometry.HasDsa() ? k3::Variant::kK31 : k3::Variant::kK3;
  d.mxfp4_experts = true;
  uint64_t tensors = 0, dense = 0, weights = 0, hash = 0xcbf29ce484222325ull;
  const auto mix = [&](uint64_t byte) { hash = (hash ^ byte) * 0x100000001b3ull; };
  const auto mix_shape = [&](const std::vector<int64_t>& shape) {
    for (const int64_t n : shape) mix(uint64_t(n));
    mix(0);
  };
  k3::ForEachTensorSpec(d, [&](const k3::TensorSpec& spec) {
    for (const char c : spec.name) mix(uint8_t(c));
    mix(uint64_t(spec.role));
    mix_shape(spec.shape);
    for (const auto& shape : spec.other_shapes) mix_shape(shape);
    uint64_t elements = 1;
    for (const int64_t n : spec.shape) elements = k3::CheckedProduct({elements, uint64_t(n)});
    ++tensors;
    if (spec.role == k3::TensorRole::kDense) dense = k3::CheckedSum({dense, elements});
    if (spec.role == k3::TensorRole::kMxfp4Codes) weights = k3::CheckedSum({weights, k3::CheckedProduct({2, elements})});
  });
  return Text({tensors, dense, weights, hash});
}

}  // namespace

int main() {
  std::string command;
  while (std::cin >> command) {
    std::string rest;
    std::getline(std::cin, rest);
    std::istringstream in(rest);
    std::cout << Outcome([&] {
      if (command == "plan") return Plan(in);
      if (command == "config") return Config(rest);
      if (command == "specs") return Specs(in);
      throw std::logic_error("unknown command " + command);
    }) << '\n';
  }
}
