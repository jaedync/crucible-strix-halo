// The Python runner includes the real driver, without GPU CLI entry points.
#include "gen_cli_cpu_fixture.h"
#include "gen_cli_cpu.h"

// The prefill 16 and 64 cases must run the bulk path of RunPrompt, not the Forward fallback.
static_assert(HasGemmPrefill<Engine>);

int main() {
  for (double temperature : {0., 0.7}) for (int prefill : {0, 16, 64})
    for (int prompt : {1, 24, 65, 257, 3000}) for (int cap : {0, 8, 256}) {
      GenOptions options = CliGenOptions();
      options.n = 1; options.ctx = 4096; options.ids.assign(prompt, 1);
      options.sampling.temperature = temperature; options.mtp_prefix = cap;
      std::vector<int> emitted;
      options.emit = [&](int token) { emitted.push_back(token); };
      Engine engine(4096, prefill);
      const auto first = RunGen(engine, options, {});
      assert(first.gen.size() == 1 && engine.mtp_calls == 0 && first.gen == emitted);
      emitted.clear();
      const auto repeated = RunGen(engine, options, {});
      assert(first.gen == repeated.gen && engine.mtp_calls == 0 && repeated.gen == emitted);
      if (prompt > 1) {
        options.n = 2;
        const auto longer = RunGen(engine, options, {});
        assert(longer.gen.size() == 2 && engine.mtp_calls > 0);
      }
    }
  // Draft stop (draft_stop.h): no verify row follows a stop ID or goes past the token limit. The target always
  // answers 2 and the draft head always answers 7.
  const auto run = [](std::vector<int> ids, std::vector<int> stops, int lookup, int n) {
    GenOptions options = CliGenOptions();
    options.n = n; options.ctx = 4096; options.ids = ids; options.stop_ids = stops;
    options.spec = 7; options.lookup = lookup; options.lookup_min = 1; options.draft_q = 0;
    Engine engine(4096, 0);
    engine.forward_token = 2; engine.mtp_token = 7;
    RunGen(engine, options, {});
    return engine.forwards;
  };
  const auto decode = [](const std::vector<std::vector<int>>& forwards, size_t prompt) {
    return std::vector<std::vector<int>>(forwards.begin() + prompt, forwards.end());  // prompt rows go through Forward when prefill is 0
  };
  const std::vector<int> plain_prompt{1, 3, 4};
  const size_t prompt_calls = run(plain_prompt, {}, 0, 1).size();
  // MTP chain: the first draft is a stop ID, so the chain stops and the step carries one draft.
  for (const auto& rows : decode(run(plain_prompt, {7}, 0, 20), prompt_calls)) {
    assert(rows.size() <= 2);
    for (size_t i = 0; i + 1 < rows.size(); ++i) assert(rows[i] != 7);
  }
  // Lookup copy: the prompt holds "1 2" followed by 7 3 3 3, and the copy crosses the stop ID 3.
  const std::vector<int> copy_prompt{1, 2, 7, 3, 3, 3, 1, 2};
  const size_t copy_calls = run(copy_prompt, {}, 0, 1).size();
  bool copied = false;
  for (const auto& rows : decode(run(copy_prompt, {3}, 7, 20), copy_calls)) {
    for (size_t i = 0; i + 1 < rows.size(); ++i) assert(rows[i] != 3);
    copied = copied || rows.size() == 3;
  }
  assert(copied);
  // Calibrated DFlash2 default: --dflash defaults draft_q to kDFlashDefaultDraftQ (0.15) with --draft-q 0 opt-out,
  // while standard MTP keeps kDefaultDraftQ (0.3).
  {
    auto parse = [](std::initializer_list<const char*> args) {
      std::vector<std::string> owned{"gen", "ckpt"};
      for (const char* a : args) owned.emplace_back(a);
      std::vector<char*> argv;
      for (auto& s : owned) argv.push_back(s.data());
      GenOptions o = CliGenOptions();
      assert(ParseGenOptions(int(argv.size()), argv.data(), 2, o));
      return o;
    };
    const auto mtp_def = parse({"--ids", "1,2"});
    assert(!mtp_def.draft_q_set && mtp_def.draft_q == crucible::kDefaultDraftQ);
    const auto df_def = parse({"--ids", "1,2", "--dflash", "/tmp/dflash"});
    assert(!df_def.draft_q_set && std::fabs(df_def.draft_q - crucible::kDFlashDefaultDraftQ) < 1e-6f);
    const auto df_zero = parse({"--ids", "1,2", "--dflash", "/tmp/dflash", "--draft-q", "0"});
    assert(df_zero.draft_q_set && df_zero.draft_q == 0.f);
    const auto df_opt = parse({"--ids", "1,2", "--dflash", "/tmp/dflash", "--draft-q", "0.2"});
    assert(df_opt.draft_q_set && std::fabs(df_opt.draft_q - 0.2f) < 1e-6f);
    // --draft-value and --draft-overlap option parsing & validation.
    std::vector<int> blocks;
    const auto val_on = parse({"--ids", "1,2", "--draft-value", "1"});
    assert(val_on.draft_value_set && val_on.draft_value == 1 && CheckGenOptions(val_on, blocks) == 0);
    const auto val_bad = parse({"--ids", "1,2", "--draft-value", "2"});
    assert(CheckGenOptions(val_bad, blocks) == 2);
    const auto ovl_sampled_explicit = parse({"--ids", "1,2", "--temperature", "0.7", "--draft-overlap", "1"});
    assert(CheckGenOptions(ovl_sampled_explicit, blocks) == 2);
    // H3 regression: --moe-top-k -1, 0, and 33 must be rejected; valid 16 + --moe-alpha-norm accepted.
    const auto moe_neg1 = parse({"--ids", "1,2", "--moe-top-k", "-1"});
    assert(moe_neg1.moe_top_k_set && CheckGenOptions(moe_neg1, blocks) == 2);
    const auto moe_zero = parse({"--ids", "1,2", "--moe-top-k", "0"});
    assert(moe_zero.moe_top_k_set && CheckGenOptions(moe_zero, blocks) == 2);
    const auto moe_33 = parse({"--ids", "1,2", "--moe-top-k", "33"});
    assert(moe_33.moe_top_k_set && CheckGenOptions(moe_33, blocks) == 2);
    const auto moe_ok = parse({"--ids", "1,2", "--moe-top-k", "16", "--moe-alpha-norm"});
    assert(moe_ok.moe_top_k_set && moe_ok.moe_top_k == 16 && moe_ok.moe_alpha_norm_set && moe_ok.moe_alpha_norm == 1);
    assert(CheckGenOptions(moe_ok, blocks) == 0);
    // Dense checkpoints must refuse --moe-top-k and --moe-alpha-norm cleanly with exit 2.
    {
      namespace fs = std::filesystem;
      const fs::path base = fs::temp_directory_path() / "crucible_gen_cli_dense_moe_test";
      fs::remove_all(base);
      const fs::path d_q4 = base / "qwen4_dense";
      const fs::path d_q4t = base / "qwen4_dense_text";
      const fs::path d_ne0 = base / "num_experts_zero";
      const fs::path d_moe = base / "qwen4_moe";
      for (const auto& [p, cfg] : std::vector<std::pair<fs::path, const char*>>{
               {d_q4, "{\"model_type\":\"qwen4\",\"hidden_size\":2048}"},
               {d_q4t, "{\"text_config\":{\"model_type\":\"qwen4_text\",\"hidden_size\":2048}}"},
               {d_ne0, "{\"model_type\":\"custom_dense\",\"num_experts\":0}"},
               {d_moe, "{\"model_type\":\"qwen4_moe\",\"num_experts\":256}"},
           }) {
        fs::create_directories(p);
        std::ofstream f(p / "config.json");
        f << cfg;
      }
      const auto moe_k_only = parse({"--ids", "1,2", "--moe-top-k", "12"});
      const auto moe_a_only = parse({"--ids", "1,2", "--moe-alpha-norm"});
      const auto moe_a_zero = parse({"--ids", "1,2", "--moe-alpha-norm", "0"});
      for (const fs::path& dp : {d_q4, d_q4t, d_ne0}) {
        assert(CheckGenCheckpointOptions(dp.string(), mtp_def) == 0);
        assert(CheckGenCheckpointOptions(dp.string(), moe_k_only) == 2);
        assert(CheckGenCheckpointOptions(dp.string(), moe_a_only) == 2);
        assert(CheckGenCheckpointOptions(dp.string(), moe_a_zero) == 2);
        assert(CheckGenCheckpointOptions(dp.string(), moe_ok) == 2);
      }
      assert(CheckGenCheckpointOptions(d_moe.string(), moe_ok) == 0);
      assert(CheckGenCheckpointOptions(d_moe.string(), moe_k_only) == 0);
      assert(CheckGenCheckpointOptions(d_moe.string(), moe_a_only) == 0);
      fs::remove_all(base);
    }
    auto ovl_sampled_auto = parse({"--ids", "1,2", "--temperature", "0.7"});
    ovl_sampled_auto.overlap = 1;
    ovl_sampled_auto.overlap_set = false;
    assert(CheckGenOptions(ovl_sampled_auto, blocks) == 0);
    // RunGen with --draft-value 1 and --draft-overlap 1 (including depth=0 final step).
    GenOptions dv_opt = CliGenOptions();
    dv_opt.ids = plain_prompt; dv_opt.n = 10; dv_opt.ctx = 4096; dv_opt.spec = 7;
    dv_opt.draft_value = 1; dv_opt.overlap = 1;
    Engine dv_eng(4096, 0);
    dv_eng.forward_token = 2; dv_eng.mtp_token = 7;
    const auto dv_res = RunGen(dv_eng, dv_opt, {});
    assert(dv_res.gen.size() == 10 && dv_res.forwards > 0);
  }
  // Token limit: a step never carries more rows than the tokens still allowed.
  for (int n : {2, 3, 4, 5, 9}) {
    size_t committed = 1;
    for (const auto& rows : decode(run(plain_prompt, {}, 0, n), prompt_calls)) {
      assert(rows.size() <= size_t(n) - committed);
      ++committed;  // the draft 7 never matches the target 2, so each step commits one token
    }
  }
  std::puts("PASS: actual greedy and sampled RunGen skip all MTP work for one-token requests");
}
