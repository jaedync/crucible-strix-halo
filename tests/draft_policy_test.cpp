#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <random>
#include "../engine/runtime/draft_policy.h"

using crucible::LookupDraft;
std::vector<int> Brute(const std::vector<int>& h, int depth) {
  for (int len = std::min(32, (int)h.size() - 1); len >= 3; --len)
    for (int end = (int)h.size() - 1; end >= len; --end)
      if (std::equal(h.begin() + end - len, h.begin() + end, h.end() - len))
        return {h.begin() + end, h.begin() + std::min(end + depth, (int)h.size())};
  return {};
}
int main() {
  using crucible::ParseDraftSelection;
  using crucible::ValidDraftSelection;
  assert(ParseDraftSelection(" 0, 42,1939\n") == std::vector<int>({0, 42, 1939}));
  for (const auto* invalid : {"", "1,", "1,,2", "1junk", "1.5", "2147483648", "x"}) {
    bool caught = false;
    try { ParseDraftSelection(invalid); } catch (const std::invalid_argument&) { caught = true; }
    assert(caught);
  }
  assert(ValidDraftSelection({0, 1, 1939}, 1940));
  assert(!ValidDraftSelection({}, 1940));
  assert(!ValidDraftSelection({-1}, 1940));
  assert(!ValidDraftSelection({1940}, 1940));
  assert(!ValidDraftSelection({1, 1}, 1940));
  assert(!ValidDraftSelection({2, 1}, 1940));
  // serve --draft-blocks: a block file for the served head; any fault is one fixed text.
  assert(crucible::ServeDraftBlocks("1,5,1937\n", 1940) == std::vector<int>({1, 5, 1937}));
  for (const char* invalid : {"", "1,x", "5,1", "1,1", "1940", "-1"}) {
    bool caught = false;
    try { crucible::ServeDraftBlocks(invalid, 1940); } catch (const std::invalid_argument&) { caught = true; }
    assert(caught);
  }
  // An empty or blank file gets its own text.
  for (const char* blank : {"", " \n\t"}) {
    std::string what;
    try { crucible::ServeDraftBlocks(blank, 1940); } catch (const std::invalid_argument& e) { what = e.what(); }
    assert(what == "draft-blocks file is empty");
  }
  // The file read of serve --draft-blocks: a regular file of at most 64 KiB.
  {
    namespace fs = std::filesystem;
    struct AlarmGuard {
      explicit AlarmGuard(unsigned sec) { ::alarm(sec); }
      ~AlarmGuard() { ::alarm(0); }
    } guard(5);
    const fs::path dir = fs::temp_directory_path() / ("draft_policy_test." + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    auto write = [&](const char* name, const std::string& text) {
      std::ofstream(dir / name, std::ios::binary) << text;
      return (dir / name).string();
    };
    auto fault = [](const std::string& path) {
      try { crucible::ReadServeDraftBlocks(path, 1940); } catch (const std::exception& e) { return std::string(e.what()); }
      return std::string();
    };
    assert(crucible::ReadServeDraftBlocks(write("head.txt", "1,5,1937\n"), 1940) == std::vector<int>({1, 5, 1937}));
    std::string full;
    for (int block = 0; block < 1940; ++block) full += (block ? "," : "") + std::to_string(block);
    assert(crucible::ReadServeDraftBlocks(write("full.txt", full + "\n"), 1940).size() == 1940);
    assert(fault((dir / "missing.txt").string()) == "draft-blocks file could not be read");
    assert(fault(dir.string()) == "draft-blocks file must be a regular file");
    assert(fault(write("empty.txt", "")) == "draft-blocks file is empty");
    assert(fault(write("big.txt", "1" + std::string(64 * 1024, ' '))) == "draft-blocks file is larger than 64 KiB");
    assert(crucible::ReadServeDraftBlocks(write("edge.txt", "1" + std::string(64 * 1024 - 1, ' ')), 1940) ==
           std::vector<int>({1}));
    // RSC-06: ReadServeDraftBlocks rejects symlinks and FIFOs without blocking.
    const fs::path sym = dir / "head_link.txt";
    fs::create_symlink(dir / "head.txt", sym);
    assert(fault(sym.string()) == "draft-blocks file must be a regular file");
    const fs::path fifo = dir / "head_fifo.txt";
    assert(::mkfifo(fifo.c_str(), 0600) == 0);
    assert(fault(fifo.string()) == "draft-blocks file must be a regular file");

    // RSC-06: LoadLookupTokenClasses follows HF-style symlinks and skips FIFOs without hanging.
    const fs::path blobs = dir / "blobs";
    fs::create_directories(blobs);
    { std::ofstream(blobs / "vocab_blob.json", std::ios::binary) << R"({"\n": 1, " ": 2, "hello": 3})"; }
    const fs::path ckpt_sym = dir / "ckpt_sym";
    fs::create_directories(ckpt_sym);
    fs::create_symlink(blobs / "vocab_blob.json", ckpt_sym / "vocab.json");
    const auto sym_cls = crucible::LoadLookupTokenClasses(ckpt_sym.string(), 8);
    assert(!sym_cls.Empty() && sym_cls.IsLineBreak(1) && sym_cls.IsBlank(1) && !sym_cls.IsLineBreak(2) &&
           sym_cls.IsBlank(2) && !sym_cls.IsBlank(3));

    const fs::path ckpt_fifo = dir / "ckpt_fifo";
    fs::create_directories(ckpt_fifo);
    assert(::mkfifo((ckpt_fifo / "vocab.json").c_str(), 0600) == 0);
    { std::ofstream(ckpt_fifo / "tokenizer.json", std::ios::binary) << R"({"model": {"vocab": {"\n": 4, "world": 5}}})"; }
    const auto fifo_cls = crucible::LoadLookupTokenClasses(ckpt_fifo.string(), 8);
    assert(!fifo_cls.Empty() && fifo_cls.IsLineBreak(4) && !fifo_cls.IsBlank(5));

    const fs::path ckpt_fifo_only = dir / "ckpt_fifo_only";
    fs::create_directories(ckpt_fifo_only);
    assert(::mkfifo((ckpt_fifo_only / "vocab.json").c_str(), 0600) == 0);
    assert(crucible::LoadLookupTokenClasses(ckpt_fifo_only.string(), 8).Empty());

    fs::remove_all(dir);
  }
  // The startup line gives the head size and the built-in head size.
  assert(crucible::ServeDraftHeadLine(1940, 512, 2560 * 5 / 8 + 2) ==
         "serve draft head: 1940 blocks from --draft-blocks, 397.81 MB (the built-in head: 512 blocks, 104.99 MB)");
  assert(LookupDraft({}, 4).empty());
  assert(LookupDraft({1, 2, 3}, 4).empty());
  assert(LookupDraft({1, 2, 3, 4, 5, 1, 2, 3}, 4) == std::vector<int>({4, 5, 1, 2}));
  assert(LookupDraft({1, 2, 3, 4, 5, 1, 2, 3}, 1) == std::vector<int>({4}));
  assert(LookupDraft({1, 2, 7, 1, 2}, 4).empty());
  assert(LookupDraft({1, 2, 3, 4, 1, 2, 3, 9, 1, 2, 3}, 2) == std::vector<int>({9, 1}));
  assert(LookupDraft({0, 1, 2, 3, 8, 1, 2, 3, 9, 0, 1, 2, 3}, 2) == std::vector<int>({8, 1}));
  assert(LookupDraft({1, 2, 3, 4, 1, 2, 3}, 0).empty());
  assert(LookupDraft({1, 2, 3, 4, 1, 2, 3}, 4, 4).empty());
  std::mt19937 rng(42);
  for (int trial = 0; trial < 10000; ++trial) {
    std::vector<int> history(rng() % 500);
    for (auto& token : history) token = rng() % 8;
    const int depth = 1 + rng() % 7;
    assert(LookupDraft(history, depth) == Brute(history, depth));
  }
  // Regression test (High #2): Solo overlap -> Truncate -> non-overlap Head advancing back to the same length
  // must never read stale overlap logits in CopyLogits().
  {
    int seq0 = 0, seq1 = 0;
    crucible::OverlapLogitsState state;
    assert(!state.Matches(&seq0, 104, 1, 0, 8));
    state.Set(&seq0, 104);
    assert(state.Matches(&seq0, 104, 4, 0, 8));
    assert(!state.Matches(&seq1, 104, 4, 0, 8));  // different sequence
    assert(!state.Matches(&seq0, 103, 4, 0, 8));  // different length
    assert(!state.Matches(&seq0, 104, 5, 4, 8));  // exceeds overlap kMaxRows
    // Truncate(102) clears overlap state; advancing seq0 back to 104 via non-overlap Head/VerifySpans stays cleared.
    state.Clear();
    assert(!state.Matches(&seq0, 104, 4, 0, 8));
    // Re-setting on a new overlap step and clearing in Head/Prefill invalidates it again.
    state.Set(&seq0, 108);
    assert(state.Matches(&seq0, 108, 1, 0, 8));
    state.Clear();
    assert(!state.Matches(&seq0, 108, 1, 0, 8));
  }
}
