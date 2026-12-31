// LookupIndex must propose exactly what LookupDraft proposes over the same history (drafts change only speed,
// but the serve default and its measurements assume the same drafts at a fraction of the CPU time).
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>
#include "../engine/runtime/draft_policy.h"

using crucible::LookupDraft;
using crucible::LookupIndex;

// A token at a time keeps the original bucket chains, including expired entries.
static void CheckWindowAndReuse() {
  std::mt19937 rng(414);
  for (int minimum : {2, 4, 8, 19}) {
    LookupIndex bulk(minimum, 47);
    for (int trial = 0; trial < 100; ++trial) {
      bulk.Clear();
      LookupIndex single(minimum, 47);
      std::vector<int> prompt(47 + rng() % 300);
      for (auto& token : prompt) token = int(rng() % 3);
      bulk.AppendPrompt(prompt, nullptr);
      for (const int& token : prompt) single.Append({&token, 1});
      for (int step = 0; step < 50; ++step) {
        assert(single.Size() == bulk.Size() && single.LiveSize() == bulk.LiveSize());
        assert(single.StackedMin() == bulk.StackedMin());
        assert(single.Draft(8) == bulk.Draft(8));
        assert(single.StackedDraft(8) == bulk.StackedDraft(8));
        assert(single.Direct(8) == bulk.Direct(8));
        const int first = int(rng() % 4) - 1;
        assert(single.Continue(8, first) == bulk.Continue(8, first));
        if (rng() % 4 == 0) {
          const size_t keep = single.Size() - std::min(single.Size(), size_t(rng() % 12));
          bulk.Truncate(keep);
          single.Truncate(keep);
        } else {
          const std::vector<int> more(1 + rng() % 8, int(rng() % 3));
          bulk.Append(more);
          single.Append(more);
        }
        const int accepted = int(rng() % 9);
        bulk.ObserveCopy(8, accepted);
        single.ObserveCopy(8, accepted);
      }
    }
  }
}

int main() {
  CheckWindowAndReuse();
  {
    LookupIndex index(3);
    assert(index.Empty() && index.Draft(4).empty());
    index.Append(std::vector<int>{1, 2, 3, 4, 5, 1, 2, 3});
    assert(!index.Empty() && index.Back() == 3 && index.Size() == 8);
    assert(index.Draft(4) == std::vector<int>({4, 5, 1, 2}));
    assert(index.Draft(0).empty());
    index.Append(std::vector<int>{9});
    assert(index.Draft(4).empty());
  }
  std::mt19937 rng(7);
  for (int trial = 0; trial < 4000; ++trial) {
    const int alphabet = 2 + int(rng() % 6), min_match = 1 + int(rng() % 9);
    LookupIndex index(min_match);
    LookupIndex fixed(min_match, 512, LookupIndex::Mode::PrimaryOnly);
    std::vector<int> history;
    const int steps = int(rng() % 120);
    for (int step = 0; step < steps; ++step) {
      // Prompts arrive as one block, verified tokens in small groups.
      std::vector<int> tokens(step == 0 ? rng() % 300 : 1 + rng() % 8);
      for (auto& token : tokens) token = int(rng() % alphabet);
      history.insert(history.end(), tokens.begin(), tokens.end());
      index.Append(tokens);
      fixed.Append(tokens);
      const int depth = int(rng() % 9);
      assert(index.Size() == history.size());
      assert(index.Draft(depth) == LookupDraft(history, depth, min_match));
      const auto start = history.size() - fixed.LiveSize();
      assert(fixed.Draft(depth) == LookupDraft({history.begin() + start, history.end()}, depth, min_match));
    }
  }
  // Long runs of one token stress the 32-token match cap.
  LookupIndex runs(8);
  std::vector<int> same(5000, 11);
  runs.Append(same);
  assert(runs.Draft(7) == LookupDraft(same, 7, 8));

  // MIT list-spliced prompt lookup tests (gufo#1655):
  // Token IDs:
  //   10 = "\n" (line break + blank), 11 = " " (blank), 12 = "- " (non-blank bullet)
  //   100..105 = template "<call>" "<arg>" etc., 106 = "</arg>", 107 = "</call>"
  //   200..209 = entry 0 tokens, 300..309 = entry 1 tokens, 400..409 = entry 2 tokens
  {
    crucible::LookupTokenClasses cls;
    cls.flags.assign(512, 0u);
    cls.flags[10] = crucible::kLookupTokLineBreak | crucible::kLookupTokBlank;
    cls.flags[11] = crucible::kLookupTokBlank;

    // 1. Next list entry spliced in (whole field present, non-blank shared prefix "- ").
    std::vector<int> prompt = {
        12, 200, 201, 202, 203, 204, 205, 10,  // "- e0[0..5]\n"
        12, 300, 301, 302, 303, 304, 305, 10,  // "- e1[0..5]\n"
        12, 400, 401, 402, 403, 404, 405, 10,  // "- e2[0..5]\n"
    };
    LookupIndex idx(4);
    idx.AppendPrompt(prompt, &cls);
    // Answer already emitted call 0 (with entry 0) and the template prefix for call 1:
    std::vector<int> answer = {
        100, 101, 102, 103, 200, 201, 202, 203, 204, 205, 106, 107, 10,
        100, 101, 102, 103,
    };
    idx.Append(answer);
    // StackedDraft must splice entry 1 (300..305) + closing tag 106!
    const auto d1 = idx.StackedDraft(7);
    assert(d1 == std::vector<int>({300, 301, 302, 303, 304, 305, 106}));
    // A missing owner is invalid, not an empty prompt. Reject it before changing existing splice state.
    const auto size = idx.Size();
    bool rejected = false;
    try {
      idx.AppendSharedPrompt(nullptr, &cls);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected && idx.Size() == size && idx.StackedDraft(7) == d1);
    // Keep list lines outside the ring, including when the splice table indexes only a suffix.
    for (size_t padding : {0u, 270000u}) {
      std::vector<int> padded(padding, 10);
      padded.insert(padded.end(), prompt.begin(), prompt.end());
      auto shared = std::make_shared<const std::vector<int>>(padded);
      std::weak_ptr<const std::vector<int>> owner = shared;
      LookupIndex borrowed(4, 32);
      borrowed.AppendSharedPrompt(shared, &cls);
      shared.reset();
      assert(!owner.expired());
      borrowed.Append(answer);
      assert(borrowed.StackedDraft(7) == d1);
      borrowed.Clear();
      assert(owner.expired());
      borrowed.Append(answer);
      assert(borrowed.StackedDraft(7) != d1);
    }
    // Limit honored: depth=4 returns only 4 tokens.
    assert(idx.StackedDraft(4) == std::vector<int>({300, 301, 302, 303}));
    // Continue(depth, first) with neural first token = 300 also returns spliced entry 1!
    assert(idx.Continue(7, 300) == std::vector<int>({300, 301, 302, 303, 304, 305, 106}));
    // Continue(depth, first=200) still honors plain copy when neural first agrees with plain copy.
    assert(idx.Continue(7, 200) == std::vector<int>({200, 201, 202, 203, 204, 205, 106}));

    // 2. Shared path prefix already emitted before match.end (rs < anchor_pos):
    // Prompt: "- src/dir/alpha_0.h\n- src/dir/beta_1.h\n" where 200..202 = "src/dir/" shared!
    std::vector<int> shared_prompt = {
        12, 200, 201, 202, 203, 204, 205, 206, 10,
        12, 200, 201, 202, 303, 304, 305, 306, 10,
    };
    LookupIndex sidx(4);
    sidx.AppendPrompt(shared_prompt, &cls);
    std::vector<int> shared_ans = {
        100, 101, 102, 103, 200, 201, 202, 203, 204, 205, 206, 106, 107, 10,
        100, 101, 102, 103, 200, 201, 202,
    };
    sidx.Append(shared_ans);
    assert(sidx.StackedDraft(6) == std::vector<int>({303, 304, 305, 306, 106, 107}));

    // 3. No splice when source is inside the prompt (not answer history).
    LookupIndex pidx(4);
    pidx.AppendPrompt(prompt, &cls);
    pidx.Append(std::vector<int>{12, 200, 201, 202, 203});  // matches inside prompt!
    assert(pidx.StackedDraft(4) == std::vector<int>({204, 205, 10, 12}));

    // 4. No splice when the entry ends right at the scan-window boundary (re == ctx_len)
    // or when only a partial entry (missing the tail) was emitted.
    LookupIndex widx(4);
    widx.AppendPrompt(prompt, &cls);
    std::vector<int> boundary_ans = {100, 101, 102, 103};
    for (int f = 0; f < 58; ++f) boundary_ans.push_back(700 + f);  // 58 + 6 == kSpliceScanMax (64)
    for (int t : {200, 201, 202, 203, 204, 205, 106, 10, 100, 101, 102, 103}) boundary_ans.push_back(t);
    widx.Append(boundary_ans);
    // Request depth=64 so anchor+depth > rs (kills any re <= ctx_len mutation); tail must stay unspliced 200..205.
    const auto bdraft = widx.StackedDraft(64);
    assert(bdraft.size() == 64);
    assert(std::vector<int>(bdraft.end() - 6, bdraft.end()) == std::vector<int>({200, 201, 202, 203, 204, 205}));
    LookupIndex part_idx(4);
    part_idx.AppendPrompt(prompt, &cls);
    std::vector<int> partial_ans = {
        100, 101, 102, 103, 200, 201, 202, 203, 204, 106, 10,
        100, 101, 102, 103,
    };
    part_idx.Append(partial_ans);
    assert(part_idx.StackedDraft(6) == std::vector<int>({200, 201, 202, 203, 204, 106}));

    // 5. No splice when shared prefix between prompt lines is blank only ("    ").
    std::vector<int> blank_prompt = {
        11, 11, 200, 201, 202, 203, 204, 205, 10,
        11, 11, 300, 301, 302, 303, 304, 305, 10,
    };
    LookupIndex bidx(4);
    bidx.AppendPrompt(blank_prompt, &cls);
    bidx.Append(answer);
    assert(bidx.StackedDraft(7) == std::vector<int>({200, 201, 202, 203, 204, 205, 106}));

    // 6. ByteLevel vocab.json parser classifies newline and blank tokens accurately,
    // including when vocab.json itself contains a token literally named "vocab".
    const std::string sample_vocab =
        R"({"vocab": 53, "Ċ": 198, "ĊĊ": 271, "Ġ": 220, "ĠĠĠĠ": 262, "ĉ": 197, "foo": 50, "fooĊ": 51, "-\u0020": 52})";
    const auto parsed = crucible::BuildLookupTokenClassesFromVocabJson(sample_vocab, 300);
    assert(parsed.IsLineBreak(198) && parsed.IsBlank(198));
    assert(parsed.IsLineBreak(271) && parsed.IsBlank(271));
    assert(!parsed.IsLineBreak(220) && parsed.IsBlank(220));
    assert(!parsed.IsLineBreak(262) && parsed.IsBlank(262));
    assert(!parsed.IsLineBreak(197) && parsed.IsBlank(197));
    assert(!parsed.IsLineBreak(50) && !parsed.IsBlank(50));
    assert(parsed.IsLineBreak(51) && !parsed.IsBlank(51));
    assert(!parsed.IsLineBreak(52) && !parsed.IsBlank(52));
    assert(!parsed.IsLineBreak(53) && !parsed.IsBlank(53));
    // Also verify tokenizer.json skips earlier `"vocab": 1` fields until `"vocab": {`.
    const std::string sample_tok =
        R"({"added_tokens": [{"content": "vocab", "vocab": 1}], "model": {"vocab": {"Ċ": 198, "Ġ": 220}}})";
    const auto parsed_tok = crucible::BuildLookupTokenClassesFromVocabJson(sample_tok, 300);
    assert(parsed_tok.IsLineBreak(198) && parsed_tok.IsBlank(198));
    assert(!parsed_tok.IsLineBreak(220) && parsed_tok.IsBlank(220));
    // 7. MemoryBytes() accounts for prompt list-splice buffers (prompt_tokens_, prompt_lines_, line_end_*).
    {
      LookupIndex plain(4);
      plain.Append(prompt);
      LookupIndex spliced(4);
      spliced.AppendPrompt(prompt, &cls);
      const size_t min_splice_bytes = prompt.size() * sizeof(int) + 4096u * sizeof(int32_t);
      assert(spliced.MemoryBytes() >= plain.MemoryBytes() + min_splice_bytes);
    }
  }

  std::puts("PASS: LookupIndex proposes the LookupDraft and list-spliced drafts");
}
