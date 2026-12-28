#include "../engine/serve/batched_serve_protocol.h"
#include "../engine/serve/batched_serve_settings.h"
#include "../engine/serve/batch_event.h"
#include "../engine/serve/plugin_batch_protocol.h"
#include "../engine/runtime/constraint_helper.h"
#include "../engine/runtime/draft_warmup.h"
#include <cassert>
#include <random>

static void GeneratedRequests() {
  std::mt19937_64 rng(70143);
  for (int trial = 0; trial < 4096; ++trial) {
    const uint64_t id = rng() | 1, seed = rng();
    const int token = int(rng() % crucible::kVocab), k = int(rng() % 65);
    const int eighths = int(rng() % 9);
    const std::string base = R"("ids":[)" + std::to_string(token) + R"(],"spec":0,"max_tokens":1,"seed":)" +
        std::to_string(seed) + R"(,"temperature":5e-1,"top_k":)" + std::to_string(k);
    const std::string patch = R"("output_sampling":{"top_p":)" + std::to_string(eighths * 125) + "e-3}";
    const std::string fields = trial % 2 ? base + "," + patch : patch + "," + base;
    const auto open = [&](const std::string& body) {
      return crucible::ParseBatchCommand(R"({"op":"open","request_id":)" + std::to_string(id) +
          R"(,"request":{)" + body + "}}", 32);
    };
    const auto cmd = open(fields);
    assert(cmd.request_id == id && cmd.request && cmd.request->ids == std::vector<int>{token});
    const auto direct = crucible::ParseServeRequest("{" + fields + "}", 32);
    assert(direct.sampling == cmd.request->sampling && direct.output_sampling == cmd.request->output_sampling);
    assert(direct.sampling.seed == seed && direct.sampling.temperature == 0.5 && direct.sampling.top_k == k);
    auto expected = direct.sampling;
    expected.top_p = eighths / 8.;
    assert(direct.output_sampling == expected);
    const char* invalid[] = {R"(,"\u0073eed":1)", R"(,"unknown":0)", R"(,"min_p":1.01)",
                             R"(,"min_p":01)", R"(,"min_p":1e+)", R"(,"min_p":1e999)",
                             R"(,"penalty_prompt":2)", R"(,"think_end_id":2147483648)",
                             R"(,"tool_sampling":{"top_p":1,"top_p":0},"tool_start_id":1,"tool_end_id":2)"};
    try {
      open(fields + invalid[rng() % std::size(invalid)]);
      assert(false);
    } catch (const std::runtime_error&) {}
  }
}

// OpenAI n > 1: a donor open names how many siblings will fork it, and a sibling open names its donor.
static void ForkFields() {
  const auto open = [](const std::string& envelope) {
    return crucible::ParseBatchCommand(R"({"op":"open","request_id":7)" + envelope +
                                       R"(,"request":{"ids":[1,2],"max_tokens":3,"spec":0}})", 32);
  };
  assert(open("").fork.from == 0 && open("").fork.children == 0);
  assert(open(R"(,"fork_children":1)").fork.children == 1 && open(R"(,"fork_children":15)").fork.children == 15);
  const auto child = open(R"(,"fork_from":5)");
  assert(child.fork.from == 5 && child.fork.children == 0 && child.request_id == 7 && child.request->ids.size() == 2);
  assert(crucible::ParseBatchCommand(R"({"request":{"ids":[1],"max_tokens":3,"spec":0},"fork_from":9,"request_id":8,"op":"open"})",
                                     32).fork.from == 9);
  for (const char* bad : {R"(,"fork_children":0)", R"(,"fork_children":16)", R"(,"fork_children":-1)",
                          R"(,"fork_children":4294967297)", R"(,"fork_children":"2")", R"(,"fork_children":1.5)",
                          R"(,"fork_children":null)", R"(,"fork_children":2,"fork_children":2)", R"(,"fork_from":0)",
                          R"(,"fork_from":7)", R"(,"fork_from":-5)", R"(,"fork_from":"5")", R"(,"fork_from":true)",
                          R"(,"fork_from":5,"fork_children":2)", R"(,"fork_from":0,"fork_children":0)"}) {
    try { open(bad); assert(false); } catch (const std::runtime_error&) {}
  }
  // The fields belong to an open only.
  for (const char* bad : {R"({"op":"prefill","request_id":1,"fork_from":2})", R"({"op":"close","request_id":1,"fork_children":2})",
                          R"({"op":"append","request_id":1,"fork_from":2})", R"({"op":"step","request_ids":[1],"fork_from":2})",
                          R"({"op":"append","request_id":1,"fork_from":2,"request":{"ids":[1,2],"max_tokens":3,"spec":0}})",
                          R"({"op":"stage","fork_from":2,"request":{"ids":[1,2],"max_tokens":3,"spec":0}})",
                          R"({"op":"ping","fork_children":1})", R"({"op":"open","request_id":1,"fork_from":2})"}) {
    try { crucible::ParseBatchCommand(bad, 32); assert(false); } catch (const std::runtime_error&) {}
  }
}

static void ConstraintSpecSizeLimit() {
  for (bool spec_first : {false, true}) {
    for (size_t bytes : {crucible::kMaxSpecBytes, crucible::kMaxSpecBytes + 1}) {
      const std::string kind = R"("kind":"json_schema")";
      const std::string spec = R"("spec":")" + std::string(bytes, ' ') + '"';
      const std::string obj = "{" + (spec_first ? spec + "," + kind : kind + "," + spec) + "}";
      const auto check = [&](auto parse) {
        try {
          const auto parsed = parse();
          assert(bytes == crucible::kMaxSpecBytes && parsed.spec.size() == bytes);
        } catch (const std::runtime_error& error) {
          assert(bytes > crucible::kMaxSpecBytes);
          assert(std::string(error.what()) == "constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB");
          assert(!crucible::IsRecoverableBatchError(error, "open", false));
        }
      };
      check([&] {
        const auto cmd = crucible::ParseBatchCommand(
            R"({"op":"open","request_id":1,"request":{"ids":[1],"spec":0,"constraint":)" + obj + "}}", 32);
        assert(cmd.request && cmd.request->constraint);
        return *cmd.request->constraint;
      });
      check([&] {
        st::Scanner scanner(obj, "constraint", true);
        return crucible::ParseConstraintSpecObj(scanner);
      });
    }
  }
}

int main() {
  ConstraintSpecSizeLimit();
  GeneratedRequests();
  ForkFields();
  using crucible::ParseBatchCommand;
  const auto open = ParseBatchCommand(R"({"op":"open","request_id":1,"request":{"ids":[1,2],"max_tokens":3,"spec":0}})", 32);
  assert(open.op == "open" && open.request_id == 1 && open.request->spec == 0);
  const auto spec = ParseBatchCommand(R"({"op":"open","request_id":3,"request":{"ids":[1,2],"max_tokens":3,"spec":7}})", 32);
  assert(spec.request->spec == 7);
  // A raw client can omit mtp_prefix. The server's window must then select both storage and warm-up.
  for (const auto* window : {"0", "4096"}) {
    const std::string_view args[] = {"--streams", "1", "--mtp-window", window};
    const auto settings = crucible::ParseBatchedServeSettings(args);
    const int width = settings.mtp_window;
    const auto line = R"({"op":"open","request_id":3,"request":{"ids":[1,2],"max_tokens":3,"spec":7)";
    for (int custom : {-1, 0, 4096}) {
      const std::string field = custom < 0 ? "" : ",\"mtp_prefix\":" + std::to_string(custom);
      const auto command = ParseBatchCommand(line + field + "}}", 262144, width);
      const int limit = custom < 0 ? width : custom;
      assert(crucible::DraftWarmupStart(130323, command.request->mtp_prefix) == (limit ? 126227 : 0));
      assert(crucible::MtpSlotRows(262144, width) == (width ? 37120 : 262144));
    }
  }
#ifdef QWEN4_MODEL_TARGET
  assert(spec.request->draft_value == 1);
#else
  assert(spec.request->draft_value == 0);
#endif
  // Explicit per-request draft_q disables Qwen4's default draft_value=1 unless draft_value is also set.
  const auto q_override = ParseBatchCommand(
      R"({"op":"open","request_id":4,"request":{"ids":[1,2],"max_tokens":3,"spec":7,"draft_q":0.4}})", 32);
  assert(q_override.request->draft_q == 0.4 && q_override.request->draft_value == 0);
  const auto val_explicit = ParseBatchCommand(
      R"({"op":"open","request_id":5,"request":{"ids":[1,2],"max_tokens":3,"spec":7,"draft_q":0.3,"draft_value":1}})", 32);
  assert(val_explicit.request->draft_q == 0.3 && val_explicit.request->draft_value == 1);
  assert(ParseBatchCommand(R"({"op":"spec_step","request_id":3})", 32).request_id == 3);
  assert((ParseBatchCommand(R"({"op":"verify_step","request_ids":[4,2]})", 32).request_ids == std::vector<uint64_t>{4, 2}));
  assert((ParseBatchCommand(R"({"op":"prefill_batch","request_ids":[7,5,2]})", 32).request_ids == std::vector<uint64_t>{7, 5, 2}));
  const auto step = ParseBatchCommand(R"({"request_ids":[2,1],"op":"step"})", 32);
  assert(step.request_ids == std::vector<uint64_t>({2,1}));
  const auto step16 = ParseBatchCommand(R"({"op":"verify_step","request_ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]})", 32);
  assert(step16.request_ids.size() == 16);
  const auto close = ParseBatchCommand(R"({"op":"close","request_id":2})", 32);
  assert(close.request_id == 2);
  const auto plain = ParseBatchCommand(R"({"op":"prefill","request_id":5})", 32);
  assert(plain.request_id == 5 && plain.request_ids.empty() && plain.every == 0);
  const auto interleaved = ParseBatchCommand(R"({"op":"prefill","request_id":5,"request_ids":[2,3],"every":8})", 32);
  assert(interleaved.request_id == 5 && (interleaved.request_ids == std::vector<uint64_t>{2, 3}) && interleaved.every == 8);
  // The disk tier: stage names a request only, so the engine can start a disk read before the open.
  const auto stage = ParseBatchCommand(R"({"op":"stage","request":{"ids":[1,2],"max_tokens":3,"spec":0}})", 32);
  assert(stage.op == "stage" && stage.request && stage.request->ids.size() == 2 && stage.request_id == 0);
  assert(stage.position == 0 && stage.read);
  // An earlier change: the turn's place in the server's queue, and a turn that may not start a read.
  const auto queued = ParseBatchCommand(R"({"op":"stage","request":{"ids":[1,2],"max_tokens":3,"spec":0},"position":3,"read":0})", 32);
  assert(queued.position == 3 && !queued.read && queued.job == 0);
  // Fix 2 (cause.md item 10): the server's tag of the turn, for the stage and host_evict lines.
  const auto tagged = ParseBatchCommand(R"({"op":"stage","request":{"ids":[1,2],"max_tokens":3,"spec":0},"position":0,"read":1,"job":42})", 32);
  assert(tagged.job == 42 && tagged.read);
  // ping (service watchdog): no fields, no state change. It parses to an empty command.
  const auto ping = ParseBatchCommand(R"({"op":"ping"})", 32);
  assert(ping.op == "ping" && ping.request_id == 0 && ping.request_ids.empty() && !ping.request && !ping.refusal &&
         ping.every == 0 && ping.position == 0 && ping.read && ping.job == 0);
  assert(ParseBatchCommand(R"({ "op" : "ping" })", 32).op == "ping");
  // thinking_dry parses cleanly inside open and rejects invalid or duplicate fields.
  const auto dry_open = ParseBatchCommand(
      R"({"op":"open","request_id":9,"request":{"ids":[1,2],"max_tokens":4,"spec":0,"temperature":0.7,)"
      R"("thinking_dry":{"multiplier":0.8,"base":1.75,"allowed_length":8,"range":1024,"penalty_cap":12.0},)"
      R"("think_end_id":14,"in_thinking":1}})",
      32);
  assert(dry_open.request && dry_open.request->thinking_sampling.has_value());
  assert(dry_open.request->thinking_sampling->DryActive());
  assert(!dry_open.request->sampling.DryActive());
  for (const auto& bad : {
    R"({"op":"open","request_id":1,"request":{"ids":[1],"spec":0,"thinking_dry":{"multiplier":-0.1},"think_end_id":14,"in_thinking":1}})",
    R"({"op":"open","request_id":1,"request":{"ids":[1],"spec":0,"thinking_dry":{"unknown":1},"think_end_id":14,"in_thinking":1}})",
    R"({"op":"open","request_id":1,"request":{"ids":[1],"spec":0,"thinking_dry":{"base":1.5,"base":1.5},"think_end_id":14,"in_thinking":1}})",
    R"({"op":"ping","request_id":1})",
    R"({"op":"ping","request_ids":[1]})",
    R"({"op":"ping","request":{"ids":[1,2],"max_tokens":3,"spec":0}})",
    R"({"op":"ping","every":8})",
    R"({"op":"ping","position":0})",
    R"({"op":"ping","read":1})",
    R"({"op":"ping","job":1})",
    R"({"op":"ping","unknown":1})",
    R"({"op":"ping","op":"ping"})",
    R"({"op":"ping"} [])",
    R"({"op":"Ping"})",
    R"({"request_id":1})",
    R"({"op":"stage","request_id":1,"request":{"ids":[1,2],"max_tokens":3,"spec":0}})",
    R"({"op":"stage"})",
    R"({"op":"stage","request":{"ids":[1,2],"max_tokens":3,"spec":0},"read":2})",
    R"({"op":"stage","request":{"ids":[1,2],"max_tokens":3,"spec":0},"position":4097})",
    R"({"op":"close","request_id":1,"position":1})",
    R"({"op":"open","request_id":1,"request":{"ids":[1,2],"max_tokens":3,"spec":0},"job":1})",
    R"({"op":"prefill","request_id":5,"request_ids":[2]})",
    R"({"op":"prefill","request_id":5,"every":8})",
    R"({"op":"prefill","request_id":5,"request_ids":[5,2],"every":8})",
    R"({"op":"prefill","request_id":5,"request_ids":[2,2],"every":8})",
    R"({"op":"prefill","request_id":5,"request_ids":[],"every":8})",
    R"({"op":"prefill","request_id":5,"request_ids":[2],"every":0})",
    R"({"op":"prefill","request_id":5,"request_ids":[2],"every":48})",
    R"({"op":"verify_step","request_ids":[2],"every":8})",
    R"({"op":"prefill","request_ids":[2],"every":8})",
    R"({"op":"step","request_ids":[]})",
    R"({"op":"step","request_ids":[1,1]})",
    R"({"op":"verify_step","request_ids":[]})",
    R"({"op":"verify_step","request_id":3})",
    R"({"op":"prefill_batch","request_ids":[]})",
    R"({"op":"prefill_batch","request_ids":[3,3]})",
    R"({"op":"prefill_batch","request_id":3})",
    R"({"op":"close","request_id":0})",
    R"({"op":"close","request_id":1,"op":"close"})",
    R"({"op":"close","request_id":1,"unknown":2})",
    R"({"op":"close","request_id":1,"request_ids":[1]})",
    R"({"op":"open","request_id":1,"request":{"ids":[1],"spec":8}})",
    R"({"op":"spec_step","request_id":0})",
    R"({"op":"spec_step","request_ids":[1]})",
    R"({"op":"open","request_id":1,"request":{"ids":[1]}})",
    R"({"op":"open","request_id":-1,"request":{"ids":[1],"spec":0}})",
    R"({"op":"step","request_ids":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]})",
    R"({"op":"close","request_id":1} [])"
  }) {
    try { ParseBatchCommand(bad, 32); assert(false); } catch (const std::runtime_error&) {}
  }
}
