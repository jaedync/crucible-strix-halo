// The grammar library side of structured output: a vocabulary and its compiled grammars (xgrammar 0.2.9,
// third_party/xgrammar, built into build/third_party/libcrucible_constraint.a by constraint_xgr.cc).
// The library compiles grammars only in the helper process (constraint_helper.h); this process loads the results.
#pragma once
#include "constraint.h"
#include "constraint_helper.h"
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace crucible {
// Opaque: the tokenizer view, the helper process, and the grammar cache.
struct ConstraintVocab;

// The checkpoint's tokenizer.json: at the top of the folder, or in tokenizer-compat/ (Qwen4 FP8, deepseek_v41). Empty
// when neither exists. A FIFO, a folder or a broken link is returned too, so that the load refuses it.
inline std::string FindTokenizerJson(const std::string& checkpoint) {
  const std::filesystem::path root(checkpoint);
  for (const auto& candidate : {root / "tokenizer.json", root / "tokenizer-compat" / "tokenizer.json"}) {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(candidate, ec);
    if (st.type() != std::filesystem::file_type::not_found) return candidate.string();
  }
  return {};
}

// The model's vocabulary from the checkpoint's tokenizer.json: byte-level BPE tokens, `rows` IDs (pad rows are never
// legal). Of the added tokens only the call tags (<tool_call>, </tool_call>) are text; `stop` is the one stop token
// (<|im_end|>). Every other added token is never legal inside a grammar. Throws ConstraintError.
std::shared_ptr<ConstraintVocab> LoadConstraintVocab(const std::string& tokenizer_json_path, int rows, int stop);
// A model family's view of its vocabulary: `rows` IDs, the one stop token, the think-end token that arms a grammar
// (MakeConstraint, ServeConstraintFactory), and the added tokens that are text inside a grammar (the call tags).
struct ConstraintFamily {
  int rows = 0;
  int stop = -1;
  int think_end = kConstraintThinkEnd;
  std::vector<int> text_tokens;
};
// Hy4-flash (tencent/Hy4-flash tokenizer.json; server/hy4_format.py SPECIAL_IDS, which a server test compares):
// <|hy_end:opensource|>, </think:opensource>, and the call tags of server/hy4_structured.py: <tool_call>,
// </tool_call>, <tool_calls>, </tool_calls>, <arg_key>, </arg_key>, <arg_value>, </arg_value> (each with ":opensource").
inline ConstraintFamily Hy4ConstraintFamily() {
  return {120832, 120025, 120030, {120033, 120034, 120035, 120036, 120040, 120041, 120042, 120043}};
}
// The same load for a family: its text tokens in place of the Qwen call tags.
std::shared_ptr<ConstraintVocab> LoadConstraintVocab(const std::string& tokenizer_json_path,
                                                     const ConstraintFamily& family);
// Mistral Tekken v15 vocabulary (tekken.json): raw byte tokens offset by special token count,
// `stop` (e.g. 2 = </s>) as stop token, and `control_tokens` (e.g. 9 = [TOOL_CALLS], 32 = [ARGS])
// given unique non-UTF-8 sentinels so only explicit {"type":"token","token":id} rules match them.
std::shared_ptr<ConstraintVocab> LoadTekkenConstraintVocab(const std::string& tekken_json_path, int rows, int stop,
                                                           const std::vector<int>& control_tokens);
// A raw vocabulary (tests): token i is the text tokens[i]; an empty text is never legal; `stop` ends the grammar.
std::shared_ptr<ConstraintVocab> MakeConstraintVocab(const std::vector<std::string>& tokens, int stop);
int ConstraintVocabRows(const ConstraintVocab& vocab);
// Compiles (in the helper; this call waits for it) or takes from the cache the grammar of `spec`, and returns the
// request's constraint in its first phase. Throws ConstraintError with a fixed message (no schema text). The serve
// loop never calls this: it uses ConstraintService.
std::shared_ptr<Constraint> MakeConstraint(ConstraintVocab& vocab, const ConstraintSpec& spec,
                                           int think_end = kConstraintThinkEnd, int think_start = -1);
// The vendored library version (a CPU test checks the pin).
std::string ConstraintLibraryVersion();

// The last compile of this vocabulary in the helper (tests and the fuzz runner): its result, wall time and the
// child's peak RSS. And the bytes and entries of the grammar cache.
struct HelperRun {
  HelperStatus status = HelperStatus::kOk;
  double wall_ms = 0;
  uint64_t max_rss_kb = 0;
};
HelperRun LastHelperRun(const ConstraintVocab& vocab);
size_t ConstraintCacheBytes(const ConstraintVocab& vocab);
size_t ConstraintCacheEntries(const ConstraintVocab& vocab);

// The serve path: the compile never runs on the serve loop. A worker thread loads the
// vocabulary (at the first compile) and compiles in the helper; the serve loop only asks for the state and opens a
// grammar that is ready. Both calls return at once.
enum class CompileState { kReady, kCompiling, kRefused };
struct CompileStatus {
  CompileState state = CompileState::kCompiling;
  std::string message;  // kRefused: the fixed ConstraintError text
};
class ConstraintService;
std::shared_ptr<ConstraintService> StartConstraintService(std::function<std::shared_ptr<ConstraintVocab>()> load);
// The first call queues the compile. A full queue refuses (constraint_busy). A poll or open returns a
// transient failure once, then the next compile retries. Invalid grammars stay refused until eviction.
CompileStatus CompileConstraint(ConstraintService& service, const ConstraintSpec& spec);
// The constraint of a compiled `spec`. Throws ConstraintError: constraint_pending when it is not compiled (the serve
// loop never waits for a compile), or the refusal of its compile.
std::shared_ptr<Constraint> OpenCompiledConstraint(ConstraintService& service, const ConstraintSpec& spec,
                                                   int think_end = kConstraintThinkEnd, int think_start = -1);
// The serve loop's factory (BatchSession::SetConstraintFactory): it never waits. A spec that is not compiled yet
// queues its compile and throws ConstraintError kPendingMessage (the server opens it again, server/batch_backend.py);
// a refused compile throws its refusal at once.
ConstraintFactory ServeConstraintFactory(std::shared_ptr<ConstraintService> service,
                                         int think_end = kConstraintThinkEnd, int think_start = -1);
}  // namespace crucible
