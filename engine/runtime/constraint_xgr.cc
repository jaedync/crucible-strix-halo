// The xgrammar 0.2.9 backend of structured output (constraint_vocab.h). The only engine file that includes the
// library. Library messages never reach a log: XGRAMMAR_LOG_CUSTOMIZE routes them here, warnings are dropped, and a
// fatal library error becomes a ConstraintError with a fixed message (no schema or output text).
//
// The grammar compiler runs only in the helper process (constraint_helper.h):
// - The helper's first process (ConstraintHelperMain) builds the vocabulary and forks one child for each compile.
//   The child sets its limits, compiles, checks a matcher, and writes the grammar in the binary form below.
// - This process (the engine) loads the binary form and runs the per-token matcher. It never compiles.
// The binary form is the upstream JSON form of the grammar (Grammar::SerializeJSON) and the token mask cache as
// arrays or, for a long index list, as bits: the upstream JSON form of the mask cache is 8 times the compile time
// (10 MB for a small schema at the 248,320-token vocabulary), and the arrays of an object with free fields are 12 MB
// at the 262,144-token vocabulary, where the bits are under 1 MB. Loading checks every index as upstream
// DeserializeJSONValue does (compiled_grammar.cc:528) and rebuilds the derived repeat bitsets
// (PopulateRepeatInteriorBitsets).
#include "constraint_vocab.h"
#include "sha256.h"
#include <xgrammar/xgrammar.h>
#include <picojson.h>
// xgrammar internals (third_party/xgrammar/cpp, not changed): the mask cache of a compiled grammar.
#include "constraint_repeat.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <list>
#include <malloc.h>
#include <map>
#include <mutex>
#include <poll.h>
#include <spawn.h>
#include <sstream>
#include <string_view>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <variant>

#if !XGRAMMAR_LOG_CUSTOMIZE
#error "build the constraint library with -DXGRAMMAR_LOG_CUSTOMIZE=1 (Makefile XGR_DEFINES)"
#endif

namespace xgrammar {
[[noreturn]] void LogFatalImpl(const std::string& file, int lineno, const std::string& message) {
  throw XGrammarError(message);
}
void LogMessageImpl(const std::string&, int, int, const std::string&) {}
}  // namespace xgrammar

namespace crucible {
namespace {
constexpr int kCallOpen = 248058, kCallClose = 248059;  // <tool_call>, </tool_call>: text inside a grammar
constexpr const char* kSpecTooLargeMessage = "constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB";
using HelperClock = std::chrono::steady_clock;

struct HelperRefusal final : ConstraintError {
  explicit HelperRefusal(HelperStatus status) : ConstraintError(HelperMessage(status)), status(status) {}
  HelperStatus status;

  bool InvalidGrammar() const {
    return status == HelperStatus::kSchema || status == HelperStatus::kTag || status == HelperStatus::kKind ||
           status == HelperStatus::kSpec;
  }
};

[[noreturn]] void Refuse(HelperStatus status) { throw HelperRefusal(status); }

void TrimHeap() {
#if defined(__GLIBC__)
  malloc_trim(0);
#endif
}

void CapHelperArenas() {
#if defined(__GLIBC__)
  // The helper is spawned with an empty envp (HelperClient::Start) and handles one request at a time.
  mallopt(M_ARENA_MAX, 2);
#endif
}

// ---- The binary form of a compiled grammar ----
constexpr uint32_t kGrammarMagic = 0x32475843;  // "CXG2"

void Put(std::string& out, const void* data, size_t bytes) {
  if (bytes > 0) out.append(static_cast<const char*>(data), bytes);
}
template <class T> void PutValue(std::string& out, T value) { Put(out, &value, sizeof(value)); }
// The number of 32-bit words that hold an index list as bits, or 0 when the plain list is the shorter form.
uint32_t BitWords(const std::vector<int32_t>& values) {
  if (values.empty() || values.front() < 0) return 0;
  const size_t words = size_t(values.back()) / 32 + 1;
  // The bits keep no order and no repeats, so only an ascending list has this form.
  if (values.back() < 0 || words >= values.size() ||
      std::adjacent_find(values.begin(), values.end(), std::greater_equal<>()) != values.end())
    return 0;
  return uint32_t(words);
}
// The list as its length, the number of bit words, and the bits (0 words: the plain list).
void PutInts(std::string& out, const std::vector<int32_t>& values) {
  PutValue<uint64_t>(out, values.size());
  const uint32_t words = BitWords(values);
  PutValue<uint32_t>(out, words);
  if (words == 0) return Put(out, values.data(), values.size() * sizeof(int32_t));
  std::vector<uint32_t> bits(words);
  for (const int32_t value : values) bits[size_t(value) / 32] |= 1u << (value % 32);
  Put(out, bits.data(), bits.size() * sizeof(uint32_t));
}

class Reader {
 public:
  explicit Reader(std::string_view data) : data_(data) {}
  void Bytes(void* out, size_t bytes) {
    if (bytes > data_.size() - at_) throw std::runtime_error("short grammar");
    if (bytes > 0) std::memcpy(out, data_.data() + at_, bytes);
    at_ += bytes;
  }
  template <class T> T Value() {
    T value;
    Bytes(&value, sizeof(value));
    return value;
  }
  // A count of `unit`-byte items: never more than the bytes left, so a bad count allocates nothing.
  size_t Count(size_t unit) {
    const uint64_t count = Value<uint64_t>();
    if (count > (data_.size() - at_) / unit) throw std::runtime_error("bad grammar count");
    return size_t(count);
  }
  // An index list (PutInts). kMaxGrammarBytes also limits the lists in memory, where the bits take 32 times the space.
  std::vector<int32_t> Ints() {
    const uint64_t count = Value<uint64_t>();
    const uint32_t words = Value<uint32_t>();
    if (count > (kMaxGrammarBytes - list_bytes_) / sizeof(int32_t)) throw std::runtime_error("bad grammar count");
    list_bytes_ += size_t(count) * sizeof(int32_t);
    if (words == 0) {
      if (count > (data_.size() - at_) / sizeof(int32_t)) throw std::runtime_error("bad grammar count");
      std::vector<int32_t> values(static_cast<size_t>(count));
      Bytes(values.data(), values.size() * sizeof(int32_t));
      return values;
    }
    if (words > (data_.size() - at_) / sizeof(uint32_t)) throw std::runtime_error("bad grammar count");
    std::vector<uint32_t> bits(words);
    Bytes(bits.data(), bits.size() * sizeof(uint32_t));
    uint64_t set = 0;
    for (const uint32_t word : bits) set += uint64_t(std::popcount(word));
    if (set != count) throw std::runtime_error("bad grammar count");
    std::vector<int32_t> values(static_cast<size_t>(count));
    int32_t* at = values.data();
    for (uint32_t w = 0; w < words; ++w)
      for (uint32_t word = bits[w]; word != 0; word &= word - 1)
        *at++ = int32_t(w * 32 + uint32_t(std::countr_zero(word)));
    return values;
  }
  std::string Text() {
    std::string text(Count(1), '\0');
    Bytes(text.data(), text.size());
    return text;
  }
  bool Done() const { return at_ == data_.size(); }

 private:
  std::string_view data_;
  size_t at_ = 0, list_bytes_ = 0;
};

// The bytes of the index lists in memory: the engine holds the plain lists, whatever their form in the message.
size_t ListBytes(const xgrammar::CompiledGrammar& compiled) {
  size_t values = 0;
  for (const auto& [state, mask] : compiled.ImplPtr()->adaptive_token_mask_cache)
    values += mask.accepted_indices.size() + mask.rejected_indices.size() + mask.uncertain_indices.size();
  return values * sizeof(int32_t);
}

std::string EncodeGrammar(const xgrammar::CompiledGrammar& compiled) {
  const auto* impl = compiled.ImplPtr();
  std::string out;
  PutValue(out, kGrammarMagic);
  const std::string grammar = impl->grammar.SerializeJSON();
  PutValue<uint64_t>(out, grammar.size());
  out += grammar;
  PutValue<uint64_t>(out, impl->adaptive_token_mask_cache.size());
  for (const auto& [state, mask] : impl->adaptive_token_mask_cache) {
    const int32_t fields[10] = {state.rule_id, state.sequence_id, state.element_id, state.rule_start_pos,
                                state.budget_deadline, state.sub_element_id, state.repeat_count,
                                state.partial_codepoint, state.active_temperature_rule_id, state.char_budget_deadline};
    Put(out, fields, sizeof(fields));
    PutValue<uint32_t>(out, uint32_t(mask.store_type));
    PutInts(out, mask.accepted_indices);
    PutInts(out, mask.rejected_indices);
    PutInts(out, mask.uncertain_indices);
    const int bits = mask.accepted_bitset.Size();
    std::vector<uint32_t> words(size_t(xgrammar::DynamicBitset::GetBufferSize(bits)), 0);
    if (bits > 0) {
      xgrammar::DynamicBitset view(bits, words.data());
      view |= mask.accepted_bitset;
    }
    PutValue<int32_t>(out, bits);
    Put(out, words.data(), words.size() * sizeof(uint32_t));
  }
  return out;
}

xgrammar::CompiledGrammar DecodeGrammar(std::string_view data, const xgrammar::TokenizerInfo& info) {
  Reader in(data);
  if (in.Value<uint32_t>() != kGrammarMagic) throw std::runtime_error("bad grammar magic");
  auto parsed = xgrammar::Grammar::DeserializeJSON(in.Text());
  if (!std::holds_alternative<xgrammar::Grammar>(parsed)) throw std::runtime_error("bad grammar");
  auto impl = std::make_shared<xgrammar::CompiledGrammar::Impl>();
  impl->grammar = std::get<xgrammar::Grammar>(std::move(parsed));
  if (impl->grammar.IsNull()) throw std::runtime_error("null grammar");
  impl->tokenizer_info = info;
  const int64_t sorted = int64_t(info.GetSortedDecodedVocab().size());
  const int rules = impl->grammar->NumRules();
  const auto check = [&](const std::vector<int32_t>& indices) {
    for (const int32_t index : indices)
      if (index < 0 || index >= sorted) throw std::runtime_error("bad mask index");
  };
  using StoreType = xgrammar::AdaptiveTokenMask::StoreType;
  const size_t masks = in.Count(10 * sizeof(int32_t));
  for (size_t m = 0; m < masks; ++m) {
    int32_t f[10];
    in.Bytes(f, sizeof(f));
    const xgrammar::ParserState state(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9]);
    if (state.rule_id < 0 || state.rule_id >= rules) throw std::runtime_error("bad mask rule");
    xgrammar::AdaptiveTokenMask mask;
    const uint32_t store = in.Value<uint32_t>();
    if (store > uint32_t(StoreType::kAcceptedBitset)) throw std::runtime_error("bad mask store");
    mask.store_type = StoreType(store);
    mask.accepted_indices = in.Ints();
    mask.rejected_indices = in.Ints();
    mask.uncertain_indices = in.Ints();
    check(mask.accepted_indices);
    check(mask.rejected_indices);
    check(mask.uncertain_indices);
    const int32_t bits = in.Value<int32_t>();
    if (bits != 0 && bits != info.GetVocabSize()) throw std::runtime_error("bad mask bitset");
    if (mask.store_type == StoreType::kAcceptedBitset && bits != info.GetVocabSize())
      throw std::runtime_error("bad mask bitset");
    if (bits > 0) {
      std::vector<uint32_t> words(size_t(xgrammar::DynamicBitset::GetBufferSize(bits)));
      in.Bytes(words.data(), words.size() * sizeof(uint32_t));
      mask.accepted_bitset = xgrammar::DynamicBitset(bits);
      mask.accepted_bitset |= xgrammar::DynamicBitset(bits, words.data());
    }
    if (!impl->adaptive_token_mask_cache.emplace(state, std::move(mask)).second)
      throw std::runtime_error("duplicate mask state");
  }
  if (!in.Done()) throw std::runtime_error("grammar has extra bytes");
  xgrammar::PopulateRepeatInteriorBitsets(impl->grammar, info, &impl->adaptive_token_mask_cache);
  constraint_detail::repeat_mask::Populate(*impl);
  return xgrammar::CompiledGrammar(std::move(impl));
}

// ---- The matcher ----
class XgrammarState final : public GrammarState {
 public:
  XgrammarState(const xgrammar::CompiledGrammar& grammar, int rows, std::shared_ptr<const std::vector<uint8_t>> special)
      : matcher_(grammar, std::nullopt, false, kConstraintRollback), rows_(rows), special_(std::move(special)) {}
  bool Accept(int token) override {
    // The library logs and refuses these; refuse them here, before any library call.
    if (token < 0 || token >= rows_ || (*special_)[size_t(token)] || matcher_.IsTerminated()) return false;
    return matcher_.AcceptToken(token);
  }
  void Rollback(int tokens) override { if (tokens > 0) matcher_.Rollback(tokens); }
  void FillMask(std::span<uint32_t> words) override {
    const int32_t size = xgrammar::GetBitmaskSize(rows_);
    if (words.size() != size_t(size)) throw std::logic_error("constraint mask has the wrong size");
    int64_t shape[1] = {size};
    DLTensor tensor{};
    tensor.data = words.data();
    tensor.device = DLDevice{kDLCPU, 0};
    tensor.ndim = 1;
    tensor.dtype = DLDataType{kDLInt, 32, 1};
    tensor.shape = shape;
    matcher_.FillNextTokenBitmask(&tensor);
  }
  bool Terminated() const override { return matcher_.IsTerminated(); }

 private:
  xgrammar::GrammarMatcher matcher_;
  int rows_;
  std::shared_ptr<const std::vector<uint8_t>> special_;
};

constexpr size_t kMaxTokenizerBytes = size_t(64) << 20;

std::string ReadFile(const std::string& path) {
  if (path.empty() || path.find('\0') != std::string::npos)
    throw ConstraintError("constraint_vocab: the tokenizer file does not open");
  int raw_fd = -1;
  do {
    raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  } while (raw_fd < 0 && errno == EINTR);
  if (raw_fd < 0) throw ConstraintError("constraint_vocab: the tokenizer file does not open");
  struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() {
      if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
  } file{raw_fd};
  struct stat st{};
  if (::fstat(file.fd, &st) != 0) throw ConstraintError("constraint_vocab: the tokenizer file does not open");
  if (!S_ISREG(st.st_mode)) throw ConstraintError("constraint_vocab: the tokenizer file is not a regular file");
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > kMaxTokenizerBytes)
    throw ConstraintError("constraint_vocab: the tokenizer file exceeds 64 MiB");
  std::string text;
  text.reserve(static_cast<size_t>(st.st_size));
  std::array<char, 65536> buf{};
  for (;;) {
    const size_t want = std::min(buf.size(), (kMaxTokenizerBytes + 1) - text.size());
    const ssize_t got = ::read(file.fd, buf.data(), want);
    if (got < 0) {
      if (errno == EINTR) continue;
      throw ConstraintError("constraint_vocab: the tokenizer file could not be read");
    }
    if (got == 0) break;
    if (static_cast<size_t>(got) > kMaxTokenizerBytes - text.size())
      throw ConstraintError("constraint_vocab: the tokenizer file exceeds 64 MiB");
    text.append(buf.data(), static_cast<size_t>(got));
  }
  return text;
}

std::vector<uint8_t> SpecialRows(const std::vector<std::string>& tokens, int rows, int stop) {
  std::vector<uint8_t> special(size_t(rows), 1);
  for (size_t i = 0; i < tokens.size() && i < size_t(rows); ++i) special[i] = tokens[i].empty();
  if (stop >= 0 && stop < rows) special[size_t(stop)] = 0;
  return special;
}
// The matcher can consume control tokens that are invisible in the answer. Mandatory answers use
// a text-only mask, with the phase delimiter and the grammar stop added only where legal.
std::vector<uint32_t> TextMask(const std::vector<uint8_t>& special, int stop, int first) {
  std::vector<uint32_t> mask((special.size() + 31) / 32);
  for (size_t i = size_t(first); i < special.size(); ++i)
    if (!special[i] && i != size_t(stop)) mask[i / 32] |= 1u << (i % 32);
  return mask;
}
// The phase prefix of a reasoning request: the template writes up to two newlines after </think>.
xgrammar::Grammar ReasoningPrefix() { return xgrammar::Grammar::FromEBNF("root ::= [ \\t\\n]{0,4}"); }

uint32_t KindCode(const std::string& kind) {
  return kind == "json_schema" ? 0 : kind == "json_object" ? 1 : kind == "structural_tag" ? 2 : 3;
}

// The compile itself (only in a helper child). Throws ConstraintError with a fixed message.
xgrammar::CompiledGrammar Compile(xgrammar::GrammarCompiler& compiler, const xgrammar::TokenizerInfo& info,
                                  uint32_t kind, const std::string& spec, bool reasoning) {
  try {
    std::optional<xgrammar::Grammar> grammar;
    if (kind == 0 || kind == 1) {
      if (kind == 1 && !spec.empty()) Refuse(HelperStatus::kSpec);
      const std::string schema = kind == 1 ? std::string(R"({"type":"object"})") : spec;
      grammar = xgrammar::Grammar::FromJSONSchema(schema, true, std::nullopt, std::nullopt, true, kConstraintMaxWhitespace);
    } else if (kind == 2) {
      auto result = xgrammar::Grammar::FromStructuralTag(spec, info);
      if (std::holds_alternative<xgrammar::StructuralTagError>(result)) Refuse(HelperStatus::kTag);
      grammar = std::get<xgrammar::Grammar>(std::move(result));
    } else {
      Refuse(HelperStatus::kKind);
    }
    if (reasoning) grammar = xgrammar::Grammar::Concat({ReasoningPrefix(), *grammar});
    return compiler.CompileGrammar(*grammar);
  } catch (const xgrammar::XGrammarError&) {
    Refuse(kind == 2 ? HelperStatus::kTag : HelperStatus::kSchema);
  } catch (const std::overflow_error&) {
    // picojson rejects a JSON number outside the finite double range.
    Refuse(kind == 2 ? HelperStatus::kTag : HelperStatus::kSchema);
  } catch (const std::runtime_error& error) {
    // The pinned picojson GET macro throws this fixed assertion for a field of the wrong type.
    // Other runtime errors, including thread creation failures, are not grammar diagnostics.
    constexpr std::string_view mismatch = R"msg("type mismatch! call is<type>() before get<type>()" && is<)msg";
    if (!std::string_view(error.what()).starts_with(mismatch)) throw;
    Refuse(kind == 2 ? HelperStatus::kTag : HelperStatus::kSchema);
  }
}

// The child's matcher check: the first mask, then up to kHelperWalkTokens legal tokens (the lowest legal ID that is
// not the stop, else the stop), then a rollback and the mask again. A fault here stays in the child.
void CheckMatcher(const xgrammar::CompiledGrammar& compiled, int rows, int stop, const std::vector<uint8_t>& special) {
  auto special_rows = std::make_shared<const std::vector<uint8_t>>(special);
  XgrammarState state(compiled, rows, special_rows);
  std::vector<uint32_t> words(size_t(xgrammar::GetBitmaskSize(rows)));
  int accepted = 0;
  for (int step = 0; step < kHelperWalkTokens && !state.Terminated(); ++step) {
    state.FillMask(words);
    int pick = -1;
    bool stop_legal = false;
    for (int t = 0; t < rows && pick < 0; ++t) {
      if (!(words[size_t(t) / 32] >> (t % 32) & 1u) || special[size_t(t)]) continue;
      if (t == stop) stop_legal = true;
      else pick = t;
    }
    if (pick < 0 && stop_legal) pick = stop;
    if (pick < 0) break;
    if (!state.Accept(pick)) throw std::runtime_error("matcher refused a legal token");
    ++accepted;
  }
  state.Rollback(std::min(accepted, kConstraintRollback));
  state.FillMask(words);
}

// ---- Socket and pipe IO ----
int MsLeft(HelperClock::time_point deadline) {
  const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - HelperClock::now()).count();
  return left <= 0 ? 0 : int(std::min<int64_t>(left, 1 << 30));
}
bool WaitFd(int fd, short events, HelperClock::time_point deadline) {
  for (;;) {
    pollfd p{fd, events, 0};
    const int left = MsLeft(deadline);
    const int rc = poll(&p, 1, left);
    if (rc > 0) return true;
    if (rc == 0) return false;
    if (errno != EINTR) return false;
  }
}
// With a deadline: the engine side (never blocks past it; MSG_NOSIGNAL, so a dead helper is no SIGPIPE).
bool SendAll(int fd, const void* data, size_t bytes, HelperClock::time_point deadline) {
  const char* at = static_cast<const char*>(data);
  while (bytes) {
    if (!WaitFd(fd, POLLOUT, deadline)) return false;
    const ssize_t sent = send(fd, at, bytes, MSG_NOSIGNAL | MSG_DONTWAIT);
    if (sent < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (sent <= 0) return false;
    at += sent;
    bytes -= size_t(sent);
  }
  return true;
}
bool RecvAll(int fd, void* data, size_t bytes, HelperClock::time_point deadline) {
  char* at = static_cast<char*>(data);
  while (bytes) {
    if (!WaitFd(fd, POLLIN, deadline)) return false;
    const ssize_t got = read(fd, at, bytes);
    if (got < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (got <= 0) return false;
    at += got;
    bytes -= size_t(got);
  }
  return true;
}
// Blocking: the helper side (the engine closes the socket to stop it).
bool WriteAll(int fd, const void* data, size_t bytes) {
  const char* at = static_cast<const char*>(data);
  while (bytes) {
    const ssize_t sent = write(fd, at, bytes);
    if (sent < 0 && errno == EINTR) continue;
    if (sent <= 0) return false;
    at += sent;
    bytes -= size_t(sent);
  }
  return true;
}
bool ReadAll(int fd, void* data, size_t bytes) {
  char* at = static_cast<char*>(data);
  while (bytes) {
    const ssize_t got = read(fd, at, bytes);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) return false;
    at += got;
    bytes -= size_t(got);
  }
  return true;
}
template <class T> bool ReadValue(int fd, T& value) { return ReadAll(fd, &value, sizeof(value)); }

constexpr uint32_t kInitMagic = 0x494758ab, kReadyMagic = 0x524758ab, kRequestMagic = 0x514758ab,
                   kReplyMagic = 0x504758ab;
constexpr uint64_t kMaxInitTokens = uint64_t(1) << 22, kMaxTokenBytes = uint64_t(1) << 16;
constexpr int kExitMemory = 3;

struct ReplyHeader {
  uint32_t magic = kReplyMagic;
  uint32_t status = 0;
  uint32_t wall_ms = 0;
  uint32_t pad = 0;
  uint64_t max_rss_kb = 0;
  uint64_t bytes = 0;
};

// ---- The helper child: one compile under its limits ----
uint64_t AddressSpaceBytes() {
  std::ifstream statm("/proc/self/statm");
  uint64_t pages = 0;
  statm >> pages;
  return pages * uint64_t(sysconf(_SC_PAGESIZE));
}

[[noreturn]] void CompileChild(xgrammar::GrammarCompiler& compiler, const xgrammar::TokenizerInfo& info, int rows,
                               int stop, const std::vector<uint8_t>& special, uint32_t kind, bool reasoning,
                               const std::string& spec, int out) {
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  prctl(PR_SET_DUMPABLE, 0);  // no core file, no ptrace
  rlimit core{0, 0};
  setrlimit(RLIMIT_CORE, &core);
  rlimit stack{};
  getrlimit(RLIMIT_STACK, &stack);
  if (stack.rlim_cur == RLIM_INFINITY || stack.rlim_cur > kHelperStackBytes) {
    stack.rlim_cur = kHelperStackBytes;
    setrlimit(RLIMIT_STACK, &stack);
  }
  rlimit cpu{rlim_t(kHelperCpuSeconds), rlim_t(kHelperCpuSeconds + 1)};
  setrlimit(RLIMIT_CPU, &cpu);
  CapHelperArenas();  // few arenas, so the address-space limit measures memory, not reservations
  rlimit memory{rlim_t(AddressSpaceBytes() + kHelperMemoryBytes), rlim_t(AddressSpaceBytes() + kHelperMemoryBytes)};
  setrlimit(RLIMIT_AS, &memory);
  uint32_t status = uint32_t(HelperStatus::kOk);
  std::string payload;
  try {
    const auto compiled = Compile(compiler, info, kind, spec, reasoning);
    try {
      CheckMatcher(compiled, rows, stop, special);
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception&) {
      status = uint32_t(HelperStatus::kMatcher);
    }
    if (status == uint32_t(HelperStatus::kOk)) {
      if (ListBytes(compiled) <= kMaxGrammarBytes) payload = EncodeGrammar(compiled);
      if (payload.empty() || payload.size() > kMaxGrammarBytes) {
        status = uint32_t(HelperStatus::kTooBig);
        payload.clear();
      }
    }
  } catch (const std::bad_alloc&) {
    _exit(kExitMemory);
  } catch (const HelperRefusal& error) {
    status = uint32_t(error.status);
  } catch (const std::exception&) {
    status = uint32_t(HelperStatus::kHelper);
  }
  const uint64_t bytes = payload.size();
  if (!WriteAll(out, &status, sizeof(status)) || !WriteAll(out, &bytes, sizeof(bytes)) ||
      !WriteAll(out, payload.data(), payload.size()))
    _exit(1);
  _exit(0);
}

// The helper's first process: runs one child, classifies its end, and reads its result within the deadline.
ReplyHeader RunChild(xgrammar::GrammarCompiler& compiler, const xgrammar::TokenizerInfo& info, int rows, int stop,
                     const std::vector<uint8_t>& special, int engine_fd, uint32_t kind, bool reasoning,
                     const std::string& spec, std::string& payload) {
  ReplyHeader reply;
  payload.clear();
  const auto start = HelperClock::now();
  const auto deadline = start + std::chrono::milliseconds(kHelperDeadlineMs);
  int pipe_fds[2];
  if (pipe2(pipe_fds, O_CLOEXEC) != 0) {
    reply.status = uint32_t(HelperStatus::kHelper);
    return reply;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    reply.status = uint32_t(HelperStatus::kHelper);
    return reply;
  }
  if (pid == 0) {
    close(engine_fd);
    close(pipe_fds[0]);
    CompileChild(compiler, info, rows, stop, special, kind, reasoning, spec, pipe_fds[1]);
  }
  close(pipe_fds[1]);
  // The child's frame: status, length, payload. Read the 12-byte header first, then stream the payload directly
  // into `payload` so the helper never holds both a geometric-growth frame buffer and a duplicate copy.
  char header[12];
  size_t header_len = 0;
  uint32_t child_status = uint32_t(HelperStatus::kCrash);
  uint64_t declared_bytes = 0;
  bool timed_out = false, too_big = false;
  char buffer[1 << 16];
  for (;;) {
    if (!WaitFd(pipe_fds[0], POLLIN, deadline)) { timed_out = true; break; }
    const ssize_t got = read(pipe_fds[0], buffer, sizeof(buffer));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
    size_t offset = 0;
    const size_t n = size_t(got);
    if (header_len < sizeof(header)) {
      const size_t take = std::min(sizeof(header) - header_len, n);
      std::memcpy(header + header_len, buffer, take);
      header_len += take;
      offset = take;
      if (header_len == sizeof(header)) {
        std::memcpy(&child_status, header, 4);
        std::memcpy(&declared_bytes, header + 4, 8);
        if (declared_bytes > kMaxGrammarBytes) { too_big = true; break; }
        if (child_status == uint32_t(HelperStatus::kOk) && declared_bytes > 0)
          payload.reserve(size_t(declared_bytes));
      }
    }
    if (offset < n) {
      const size_t rem = n - offset;
      if (rem > kMaxGrammarBytes - payload.size()) { too_big = true; break; }
      payload.append(buffer + offset, rem);
    }
  }
  close(pipe_fds[0]);
  if (timed_out || too_big) kill(pid, SIGKILL);
  int wait_status = 0;
  rusage usage{};
  while (wait4(pid, &wait_status, 0, &usage) < 0 && errno == EINTR) {}
  reply.wall_ms = uint32_t(std::chrono::duration_cast<std::chrono::milliseconds>(HelperClock::now() - start).count());
  reply.max_rss_kb = uint64_t(usage.ru_maxrss);
  HelperStatus status = HelperStatus::kCrash;
  if (timed_out) status = HelperStatus::kTime;
  else if (too_big) status = HelperStatus::kTooBig;
  else if (WIFSIGNALED(wait_status))
    status = WTERMSIG(wait_status) == SIGXCPU || WTERMSIG(wait_status) == SIGKILL ? HelperStatus::kTime
                                                                                 : HelperStatus::kCrash;
  else if (WIFEXITED(wait_status) && WEXITSTATUS(wait_status) == kExitMemory) status = HelperStatus::kMemory;
  else if (WIFEXITED(wait_status) && WEXITSTATUS(wait_status) == 0 && header_len == sizeof(header)) {
    if (declared_bytes == payload.size() && child_status <= uint32_t(HelperStatus::kLoad)) {
      status = HelperStatus(child_status);
    }
  }
  if (status != HelperStatus::kOk) std::string().swap(payload);
  if (status == HelperStatus::kCrash && usage.ru_maxrss > 0 &&
      uint64_t(usage.ru_maxrss) * 1024 > kHelperMemoryBytes - (kHelperMemoryBytes >> 4))
    status = HelperStatus::kMemory;  // an allocation failure on a worker thread ends in abort
  reply.status = uint32_t(status);
  reply.bytes = payload.size();
  return reply;
}

// ---- The engine side of the helper ----
int HelperImageFd() {
  // Share only a complete image. A failed creation must not disable all future helper starts.
  static std::mutex mutex;
  static int fd = -1;
  std::lock_guard lock(mutex);
  if (fd >= 0) return fd;
  const auto image = ConstraintHelperImage();
  if (image.empty()) return -1;
  const int memfd = memfd_create("crucible-grammar-helper", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  if (memfd < 0) return -1;
  if (!WriteAll(memfd, image.data(), image.size()) ||
      fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL) != 0) {
    close(memfd);
    return -1;
  }
  fd = memfd;
  return fd;
}

class HelperClient {
 public:
  explicit HelperClient(std::string init) : init_(std::move(init)) {}
  ~HelperClient() { Stop(); }
  HelperClient(const HelperClient&) = delete;
  HelperClient& operator=(const HelperClient&) = delete;

  // One compile. Returns the reply (status kHelper when the helper does not start or answer).
  ReplyHeader Compile(uint32_t kind, bool reasoning, const std::string& spec, std::string& payload) {
    std::lock_guard lock(mutex_);
    payload.clear();
    ReplyHeader failed;
    failed.status = uint32_t(HelperStatus::kHelper);
    if (fd_ < 0 && !Start()) return failed;
    const auto deadline = HelperClock::now() + std::chrono::milliseconds(kHelperDeadlineMs + 5000);
    const uint32_t head[3] = {kRequestMagic, kind, uint32_t(reasoning)};
    const uint64_t bytes = spec.size();
    ReplyHeader reply;
    if (!SendAll(fd_, head, sizeof(head), deadline) || !SendAll(fd_, &bytes, sizeof(bytes), deadline) ||
        !SendAll(fd_, spec.data(), spec.size(), deadline) || !RecvAll(fd_, &reply, sizeof(reply), deadline) ||
        reply.magic != kReplyMagic || reply.bytes > kMaxGrammarBytes ||
        (reply.bytes && reply.status != uint32_t(HelperStatus::kOk))) {
      Stop();
      return failed;
    }
    payload.resize(size_t(reply.bytes));
    if (!RecvAll(fd_, payload.data(), payload.size(), deadline)) {
      Stop();
      payload.clear();
      return failed;
    }
    return reply;
  }

 private:
  bool Start() {
    const int image = HelperImageFd();
    if (image < 0) return false;
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) != 0) return false;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attr;
    posix_spawn_file_actions_init(&actions);
    posix_spawnattr_init(&attr);
    // fd 0: the socket; 1 and 2: /dev/null (library text never reaches a log); 3: the image; nothing else.
    posix_spawn_file_actions_adddup2(&actions, pair[1], 0);
    posix_spawn_file_actions_addopen(&actions, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, image, 3);
    posix_spawn_file_actions_addclosefrom_np(&actions, 4);
    sigset_t none, all;
    sigemptyset(&none);
    sigfillset(&all);
    posix_spawnattr_setsigmask(&attr, &none);
    posix_spawnattr_setsigdefault(&attr, &all);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
    char name[] = "crucible-grammar-helper";
    char* argv[] = {name, nullptr};
    char* envp[] = {nullptr};
    pid_t pid = -1;
    const int rc = posix_spawn(&pid, "/proc/self/fd/3", &actions, &attr, argv, envp);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attr);
    close(pair[1]);
    if (rc != 0) {
      close(pair[0]);
      return false;
    }
    fd_ = pair[0];
    pid_ = pid;
    const auto deadline = HelperClock::now() + std::chrono::milliseconds(kHelperStartMs);
    uint32_t ready[2] = {0, 1};
    if (!SendAll(fd_, init_.data(), init_.size(), deadline) || !RecvAll(fd_, ready, sizeof(ready), deadline) ||
        ready[0] != kReadyMagic || ready[1] != 0) {
      Stop();
      return false;
    }
    return true;
  }
  void Stop() {
    if (fd_ >= 0) close(fd_);
    fd_ = -1;
    if (pid_ > 0) {
      kill(pid_, SIGKILL);
      while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
    }
    pid_ = -1;
  }

  std::mutex mutex_;
  std::string init_;
  int fd_ = -1;
  pid_t pid_ = -1;
};

// The helper's start message: the vocabulary as the helper builds it (the same TokenizerInfo arguments).
std::string InitMessage(const std::vector<std::string>& tokens, bool byte_level, int rows, int stop) {
  std::string out;
  PutValue(out, kInitMagic);
  PutValue<uint32_t>(out, byte_level ? 1 : 0);
  PutValue<int32_t>(out, rows);
  PutValue<int32_t>(out, stop);
  PutValue<uint64_t>(out, tokens.size());
  for (const auto& token : tokens) {
    PutValue<uint64_t>(out, token.size());
    out += token;
  }
  return out;
}
}  // namespace

// ---- The helper's main loop ----
namespace {
// The token masks of the rules that compiled grammars share. A child gets a copy at its fork, so a request never
// changes the masks of a later one.
constexpr int64_t kRuleMaskBytes = int64_t(96) << 20;

// The compiler that each child uses. A Tekken vocabulary (raw bytes) serves a grammar for every request with tools
// (structured/implicit.rs), so the first process compiles the fixed "any JSON object" grammar once: the masks of its
// rules take most of the time of a tool grammar. The other vocabularies compile without a cache.
xgrammar::GrammarCompiler HelperCompiler(const xgrammar::TokenizerInfo& info, bool byte_level) {
  if (byte_level) return xgrammar::GrammarCompiler(info, 8, false);
  xgrammar::GrammarCompiler compiler(info, 8, true, kRuleMaskBytes);
  try {
    Compile(compiler, info, KindCode("json_object"), "", false);
  } catch (const std::exception&) {
    // The shared masks only save time: without them each child computes its own.
    return xgrammar::GrammarCompiler(info, 8, false);
  }
  return compiler;
}
}  // namespace

int ConstraintHelperMain(int fd) {
  prctl(PR_SET_PDEATHSIG, SIGKILL);
  signal(SIGPIPE, SIG_IGN);
  close(3);  // the image
  CapHelperArenas();
  uint32_t magic = 0, byte_level = 0;
  int32_t rows = 0, stop = 0;
  uint64_t count = 0;
  if (!ReadValue(fd, magic) || magic != kInitMagic || !ReadValue(fd, byte_level) || !ReadValue(fd, rows) ||
      !ReadValue(fd, stop) || !ReadValue(fd, count) || count > kMaxInitTokens || rows < int64_t(count) || stop < 0 ||
      stop >= rows)
    return 1;
  std::vector<std::string> tokens(static_cast<size_t>(count));
  for (auto& token : tokens) {
    uint64_t bytes = 0;
    if (!ReadValue(fd, bytes) || bytes > kMaxTokenBytes) return 1;
    token.resize(size_t(bytes));
    if (!ReadAll(fd, token.data(), token.size())) return 1;
  }
  std::optional<xgrammar::TokenizerInfo> info;
  uint32_t ready[2] = {kReadyMagic, 0};
  try {
    info.emplace(tokens, byte_level ? xgrammar::VocabType::BYTE_LEVEL : xgrammar::VocabType::RAW, rows,
                 std::vector<int32_t>{stop}, false);
  } catch (const std::exception&) {
    ready[1] = 1;
  }
  if (!WriteAll(fd, ready, sizeof(ready)) || ready[1] != 0) return 1;
  const auto special = SpecialRows(tokens, rows, stop);
  tokens.clear();
  tokens.shrink_to_fit();
  xgrammar::GrammarCompiler compiler = HelperCompiler(*info, byte_level != 0);
  TrimHeap();
  std::string spec, payload;
  for (;;) {
    uint32_t head[3];
    uint64_t bytes = 0;
    if (!ReadAll(fd, head, sizeof(head)) || head[0] != kRequestMagic || !ReadValue(fd, bytes) || bytes > kMaxSpecBytes)
      return 0;
    spec.resize(size_t(bytes));
    if (!ReadAll(fd, spec.data(), spec.size())) return 0;
    const ReplyHeader reply = RunChild(compiler, *info, rows, stop, special, fd, head[1], head[2] != 0, spec, payload);
    const bool sent = WriteAll(fd, &reply, sizeof(reply)) && WriteAll(fd, payload.data(), payload.size());
    std::string().swap(spec);
    std::string().swap(payload);
    TrimHeap();
    if (!sent) return 0;
  }
}

// ---- The vocabulary, its cache and MakeConstraint ----
struct ConstraintVocab {
  ConstraintVocab(xgrammar::TokenizerInfo info, int rows, int stop, std::vector<uint8_t> special, std::string init,
                  int think_min_token = 0)
      : info(std::move(info)), rows(rows), stop(stop), think_min_token(think_min_token),
        special(std::make_shared<const std::vector<uint8_t>>(std::move(special))),
        text_mask(std::make_shared<const std::vector<uint32_t>>(TextMask(*this->special, stop, think_min_token))),
        helper(std::move(init)) {}
  xgrammar::TokenizerInfo info;
  int rows, stop, think_min_token;
  int call_start = -1;  // the control token that starts a call (Tekken), for Constraint::OnlyCalls
  // Tokens the grammar never takes (empty texts: added tokens and pad rows), except the stop token.
  std::shared_ptr<const std::vector<uint8_t>> special;
  std::shared_ptr<const std::vector<uint32_t>> text_mask;
  HelperClient helper;
  mutable std::mutex mutex;  // the cache and the last run
  // The caches keep a digest in place of the spec text, which a client can make 1 MiB long for each entry.
  using Digest = std::array<uint8_t, 32>;
  struct CompileJob {
    Digest digest{};
    std::string kind;
    std::string spec;
    bool prefix = false;
    bool polled = false;  // a caller asked again after the call that queued the job
  };
  // Each text follows its length, so a byte cannot move from one field to the next.
  static Digest GrammarDigest(std::string_view kind, std::string_view spec, bool prefix) {
    constexpr std::string_view kDomain = "crucible-constraint-key-v1";
    Sha256 sha;
    for (const std::string_view text : {kDomain, kind, spec}) {
      std::array<uint8_t, 8> length;
      for (size_t i = 0; i < length.size(); ++i) length[i] = uint8_t(uint64_t(text.size()) >> (8 * i));
      sha.Update(length.data(), length.size());
      if (!text.empty()) sha.Update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    }
    const uint8_t flag = prefix;
    sha.Update(&flag, 1);
    return sha.Digest();
  }
  // A suffix starts with any_text, so the whitespace prefix would duplicate matcher paths.
  // Cache by the compiled prefix, not the phase in which each request opens.
  static bool CompilePrefix(const ConstraintSpec& spec) { return spec.reasoning && !spec.require_answer; }
  static Digest GrammarDigest(const ConstraintSpec& spec) {
    return GrammarDigest(spec.kind, spec.spec, CompilePrefix(spec));
  }
  struct Entry {
    Digest digest;
    xgrammar::CompiledGrammar grammar;
    size_t bytes;
  };
  std::list<Entry> lru;
  std::map<Digest, std::list<Entry>::iterator> index;
  size_t cache_bytes = 0;
  HelperRun last;

  std::optional<xgrammar::CompiledGrammar> Find(const Digest& digest) {
    std::lock_guard lock(mutex);
    const auto found = index.find(digest);
    if (found == index.end()) return std::nullopt;
    lru.splice(lru.begin(), lru, found->second);
    return found->second->grammar;
  }
  // Keeps at most kGrammarCacheEntries grammars and kGrammarCacheBytes bytes (the newest always stays).
  void Insert(const Digest& digest, const xgrammar::CompiledGrammar& grammar) {
    std::lock_guard lock(mutex);
    if (index.contains(digest)) return;
    const size_t bytes = grammar.MemorySizeBytes();
    lru.push_front(Entry{digest, grammar, bytes});
    index[digest] = lru.begin();
    cache_bytes += bytes;
    while (lru.size() > 1 && (lru.size() > kGrammarCacheEntries || cache_bytes > kGrammarCacheBytes)) {
      cache_bytes -= lru.back().bytes;
      index.erase(lru.back().digest);
      lru.pop_back();
    }
  }
  // Compiles the spec in the helper and caches the grammar. Throws ConstraintError.
  xgrammar::CompiledGrammar CompileAndCache(const Digest& digest, const std::string& name, const std::string& spec,
                                            bool prefix) {
    if (spec.size() > kMaxSpecBytes) throw ConstraintError(kSpecTooLargeMessage);
    const uint32_t kind = KindCode(name);
    if (kind == 3) Refuse(HelperStatus::kKind);
    std::string payload;
    const ReplyHeader reply = helper.Compile(kind, prefix, spec, payload);
    HelperStatus status = HelperStatus(reply.status);
    std::optional<xgrammar::CompiledGrammar> grammar;
    if (status == HelperStatus::kOk) {
      try {
        grammar = DecodeGrammar(payload, info);
      } catch (const std::exception&) {
        status = HelperStatus::kLoad;
      }
    }
    std::string().swap(payload);
    {
      std::lock_guard lock(mutex);
      last = HelperRun{status, double(reply.wall_ms), reply.max_rss_kb};
    }
    if (status != HelperStatus::kOk) {
      // DecodeGrammar may have allocated a transient picojson DOM before failing; return freed pages.
      TrimHeap();
      Refuse(status);
    }
    Insert(digest, *grammar);
    // Return transient DecodeGrammar picojson DOM and any LRU-evicted grammar pages in one trim pass.
    TrimHeap();
    return *grammar;
  }
  std::shared_ptr<Constraint> Open(const xgrammar::CompiledGrammar& grammar, const ConstraintSpec& spec, int think_end,
                                   int think_start = -1) {
    if (spec.require_answer && spec.reasoning && (think_end == stop || think_start == stop))
      throw ConstraintError("constraint_stop: a constrained request must stop on the grammar's stop token");
    const auto start = [grammar, rows = rows, special = special]() -> std::unique_ptr<GrammarState> {
      return std::make_unique<XgrammarState>(grammar, rows, special);
    };
    std::unique_ptr<GrammarState> state;
    try {
      state = start();
    } catch (const std::exception&) {
      Refuse(HelperStatus::kMatcher);
    }
    auto constraint = std::make_shared<Constraint>(std::move(state), rows, stop, spec.reasoning, think_end, think_start,
                                                   think_min_token, spec.require_answer ? text_mask : nullptr);
    if (spec.implicit && call_start >= 0) constraint->OnlyCalls(call_start, start);
    return constraint;
  }
};

namespace {
std::shared_ptr<ConstraintVocab> Build(const std::vector<std::string>& tokens, int rows, int stop, bool byte_level,
                                       int think_min_token = 0) {
  if (rows < int(tokens.size()) || stop < 0 || stop >= rows) throw ConstraintError("constraint_vocab: bad vocabulary size or stop token");
  try {
    xgrammar::TokenizerInfo info(tokens, byte_level ? xgrammar::VocabType::BYTE_LEVEL : xgrammar::VocabType::RAW,
                                 rows, std::vector<int32_t>{stop}, false);
    return std::make_shared<ConstraintVocab>(std::move(info), rows, stop, SpecialRows(tokens, rows, stop),
                                             InitMessage(tokens, byte_level, rows, stop), think_min_token);
  } catch (const ConstraintError&) {
    throw;
  } catch (const std::exception&) {
    throw ConstraintError("constraint_vocab: the library refused the vocabulary");
  }
}
}  // namespace

std::shared_ptr<ConstraintVocab> LoadConstraintVocab(const std::string& path, int rows, int stop) {
  return LoadConstraintVocab(path, ConstraintFamily{rows, stop, kConstraintThinkEnd, {kCallOpen, kCallClose}});
}

std::shared_ptr<ConstraintVocab> LoadConstraintVocab(const std::string& path, const ConstraintFamily& family) {
  const int rows = family.rows, stop = family.stop;
  std::vector<std::string> tokens(static_cast<size_t>(rows));
  {
    const std::string text = ReadFile(path);
    picojson::value root;
    const std::string error = picojson::parse(root, text);
    if (!error.empty() || !root.is<picojson::object>()) throw ConstraintError("constraint_vocab: the tokenizer file is not JSON");
    const auto& object = root.get<picojson::object>();
    const auto model = object.find("model");
    if (model == object.end() || !model->second.is<picojson::object>()) throw ConstraintError("constraint_vocab: no model vocabulary");
    const auto& fields = model->second.get<picojson::object>();
    const auto vocab = fields.find("vocab");
    if (vocab == fields.end() || !vocab->second.is<picojson::object>()) throw ConstraintError("constraint_vocab: no model vocabulary");
    for (const auto& [token, id] : vocab->second.get<picojson::object>()) {
      if (!id.is<int64_t>() || id.get<int64_t>() < 0 || id.get<int64_t>() >= rows) throw ConstraintError("constraint_vocab: a token ID is out of range");
      tokens[size_t(id.get<int64_t>())] = token;
    }
    // Added tokens: only the family's text tokens (the call tags) are text; the stop token keeps its content (the
    // library marks it a stop).
    if (const auto added = object.find("added_tokens"); added != object.end() && added->second.is<picojson::array>())
      for (const auto& entry : added->second.get<picojson::array>()) {
        if (!entry.is<picojson::object>()) continue;
        const auto& fields = entry.get<picojson::object>();
        const auto id = fields.find("id"), content = fields.find("content");
        if (id == fields.end() || content == fields.end() || !id->second.is<int64_t>() || !content->second.is<std::string>()) continue;
        const int64_t value = id->second.get<int64_t>();
        if (value < 0 || value >= rows) throw ConstraintError("constraint_vocab: an added token ID is out of range");
        const bool text_token = std::find(family.text_tokens.begin(), family.text_tokens.end(), value) !=
                                family.text_tokens.end();
        tokens[size_t(value)] = text_token || value == stop ? content->second.get<std::string>() : "";
      }
  }
  auto built = Build(tokens, rows, stop, true);
  tokens.clear();
  tokens.shrink_to_fit();
  TrimHeap();
  return built;
}

namespace {
std::string DecodeBase64Strict(const std::string& input) {
  static constexpr int8_t kTable[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63, 52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14, 15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40, 41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  if (input.size() % 4 != 0) throw ConstraintError("constraint_vocab: the library refused the vocabulary");
  std::string out;
  out.reserve((input.size() / 4) * 3);
  for (size_t i = 0; i < input.size(); i += 4) {
    const int8_t a = kTable[static_cast<unsigned char>(input[i])];
    const int8_t b = kTable[static_cast<unsigned char>(input[i + 1])];
    const int8_t c = kTable[static_cast<unsigned char>(input[i + 2])];
    const int8_t d = kTable[static_cast<unsigned char>(input[i + 3])];
    if (a < 0 || b < 0 || c == -1 || d == -1) throw ConstraintError("constraint_vocab: the library refused the vocabulary");
    if (c == -2 && (d != -2 || i + 4 != input.size()))
      throw ConstraintError("constraint_vocab: the library refused the vocabulary");
    if (d == -2 && i + 4 != input.size())
      throw ConstraintError("constraint_vocab: the library refused the vocabulary");
    out.push_back(static_cast<char>((a << 2) | (b >> 4)));
    if (c >= 0) out.push_back(static_cast<char>(((b & 15) << 4) | (c >> 2)));
    if (d >= 0) out.push_back(static_cast<char>(((c & 3) << 6) | d));
  }
  return out;
}
}  // namespace

std::shared_ptr<ConstraintVocab> LoadTekkenConstraintVocab(const std::string& path, int rows, int stop,
                                                           const std::vector<int>& control_tokens) {
  if (rows <= 0 || stop < 0 || stop >= rows)
    throw ConstraintError("constraint_vocab: bad vocabulary size or stop token");
  std::vector<std::string> tokens(static_cast<size_t>(rows));
  int64_t specials = 0;
  {
    const std::string text = ReadFile(path);
    picojson::value root;
    const std::string error = picojson::parse(root, text);
    if (!error.empty() || !root.is<picojson::object>())
      throw ConstraintError("constraint_vocab: the tokenizer file is not JSON");
    const auto& object = root.get<picojson::object>();
    const auto cfg_it = object.find("config");
    if (cfg_it == object.end() || !cfg_it->second.is<picojson::object>())
      throw ConstraintError("constraint_vocab: no model vocabulary");
    const auto& cfg = cfg_it->second.get<picojson::object>();
    const auto spec_cnt_it = cfg.find("default_num_special_tokens");
    if (spec_cnt_it == cfg.end() || !spec_cnt_it->second.is<int64_t>())
      throw ConstraintError("constraint_vocab: no model vocabulary");
    specials = spec_cnt_it->second.get<int64_t>();
    if (specials <= 0 || specials >= rows)
      throw ConstraintError("constraint_vocab: bad vocabulary size or stop token");

    const auto specials_it = object.find("special_tokens");
    if (specials_it == object.end() || !specials_it->second.is<picojson::array>())
      throw ConstraintError("constraint_vocab: no model vocabulary");
    for (const auto& entry : specials_it->second.get<picojson::array>()) {
      if (!entry.is<picojson::object>()) continue;
      const auto& f = entry.get<picojson::object>();
      const auto rank_it = f.find("rank"), str_it = f.find("token_str");
      if (rank_it == f.end() || str_it == f.end() || !rank_it->second.is<int64_t>() ||
          !str_it->second.is<std::string>())
        continue;
      const int64_t rank = rank_it->second.get<int64_t>();
      if (rank < 0 || rank >= specials)
        throw ConstraintError("constraint_vocab: an added token ID is out of range");
      if (rank == stop) {
        tokens[size_t(rank)] = str_it->second.get<std::string>();
      }
    }
    if (tokens[size_t(stop)].empty())
      throw ConstraintError("constraint_vocab: bad vocabulary size or stop token");
    // Assign non-UTF-8 byte sentinels (0xFE 0xFF + id) to explicit grammar control tokens
    // so they are never special-rejected by xgrammar yet never match UTF-8 JSON or text rules.
    for (const int id : control_tokens) {
      if (id < 0 || id >= specials || id == stop || id > 0xffff)
        throw ConstraintError("constraint_vocab: an added token ID is out of range");
      std::string sentinel(4, '\0');
      sentinel[0] = static_cast<char>(0xfe);
      sentinel[1] = static_cast<char>(0xff);
      sentinel[2] = static_cast<char>(id & 0xff);
      sentinel[3] = static_cast<char>((id >> 8) & 0xff);
      tokens[size_t(id)] = std::move(sentinel);
    }

    const auto vocab_it = object.find("vocab");
    if (vocab_it == object.end() || !vocab_it->second.is<picojson::array>())
      throw ConstraintError("constraint_vocab: no model vocabulary");
    for (const auto& entry : vocab_it->second.get<picojson::array>()) {
      if (!entry.is<picojson::object>())
        throw ConstraintError("constraint_vocab: no model vocabulary");
      const auto& f = entry.get<picojson::object>();
      const auto rank_it = f.find("rank"), bytes_it = f.find("token_bytes");
      if (rank_it == f.end() || bytes_it == f.end() || !rank_it->second.is<int64_t>() ||
          !bytes_it->second.is<std::string>())
        throw ConstraintError("constraint_vocab: no model vocabulary");
      const int64_t rank = rank_it->second.get<int64_t>();
      if (rank < 0 || rank >= rows - specials)
        throw ConstraintError("constraint_vocab: a token ID is out of range");
      const int64_t id = specials + rank;
      std::string decoded = DecodeBase64Strict(bytes_it->second.get<std::string>());
      if (decoded.empty()) throw ConstraintError("constraint_vocab: the library refused the vocabulary");
      tokens[size_t(id)] = std::move(decoded);
    }
  }
  auto built = Build(tokens, rows, stop, false, static_cast<int>(specials));
  if (!control_tokens.empty()) built->call_start = control_tokens.front();
  tokens.clear();
  tokens.shrink_to_fit();
  TrimHeap();
  return built;
}

std::shared_ptr<ConstraintVocab> MakeConstraintVocab(const std::vector<std::string>& tokens, int stop) {
  return Build(tokens, int(tokens.size()), stop, false);
}

int ConstraintVocabRows(const ConstraintVocab& vocab) { return vocab.rows; }

HelperRun LastHelperRun(const ConstraintVocab& vocab) {
  std::lock_guard lock(vocab.mutex);
  return vocab.last;
}
size_t ConstraintCacheBytes(const ConstraintVocab& vocab) {
  std::lock_guard lock(vocab.mutex);
  return vocab.cache_bytes;
}
size_t ConstraintCacheEntries(const ConstraintVocab& vocab) {
  std::lock_guard lock(vocab.mutex);
  return vocab.lru.size();
}

std::shared_ptr<Constraint> MakeConstraint(ConstraintVocab& vocab, const ConstraintSpec& spec, int think_end,
                                           int think_start) {
  const auto start = HelperClock::now();
  if (spec.spec.size() > kMaxSpecBytes) throw ConstraintError(kSpecTooLargeMessage);
  const auto digest = ConstraintVocab::GrammarDigest(spec);
  int hit = 1;
  auto grammar = vocab.Find(digest);
  if (!grammar) {
    hit = 0;
    grammar = vocab.CompileAndCache(digest, spec.kind, spec.spec, ConstraintVocab::CompilePrefix(spec));
  }
  auto constraint = vocab.Open(*grammar, spec, think_end, think_start);
  constraint->counts.cache_hit = hit;
  constraint->counts.compile_us = std::chrono::duration<double, std::micro>(HelperClock::now() - start).count();
  return constraint;
}

// ---- The serve path: compiles on a worker thread ----
class ConstraintService {
 public:
  explicit ConstraintService(std::function<std::shared_ptr<ConstraintVocab>()> load) : load_(std::move(load)) {}
  ~ConstraintService() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  CompileStatus Compile(const ConstraintSpec& spec) {
    if (spec.spec.size() > kMaxSpecBytes) return {CompileState::kRefused, kSpecTooLargeMessage};
    return Compile(spec, ConstraintVocab::GrammarDigest(spec));
  }

  std::shared_ptr<Constraint> Open(const ConstraintSpec& spec, int think_end, int think_start = -1) {
    if (spec.spec.size() > kMaxSpecBytes) throw ConstraintError(kSpecTooLargeMessage);
    return Open(spec, ConstraintVocab::GrammarDigest(spec), think_end, think_start);
  }

  // Compile, then Open, with one hash of the spec text, which can be 1 MiB long.
  std::shared_ptr<Constraint> CompileAndOpen(const ConstraintSpec& spec, int think_end, int think_start) {
    if (spec.spec.size() > kMaxSpecBytes) throw ConstraintError(kSpecTooLargeMessage);
    const auto digest = ConstraintVocab::GrammarDigest(spec);
    const auto status = Compile(spec, digest);
    if (status.state == CompileState::kRefused) throw ConstraintError(status.message);
    if (status.state == CompileState::kCompiling) throw ConstraintError(kPendingMessage);
    // Ready now; an eviction between the two calls is pending again (the next open compiles it again).
    return Open(spec, digest, think_end, think_start);
  }

 private:
  using Digest = ConstraintVocab::Digest;

  // digest: GrammarDigest(spec), of a spec within kMaxSpecBytes.
  CompileStatus Compile(const ConstraintSpec& spec, const Digest& digest) {
    std::lock_guard lock(mutex_);
    auto [grammar, refusal] = Lookup(digest);
    if (grammar) return {CompileState::kReady, ""};
    if (!refusal.empty()) return {CompileState::kRefused, std::move(refusal)};
    if (running_ == digest) {
      running_polled_ = true;
      return {CompileState::kCompiling, ""};
    }
    const auto queued = std::ranges::find(queue_, digest, &ConstraintVocab::CompileJob::digest);
    if (queued != queue_.end()) {
      queued->polled = true;
      return {CompileState::kCompiling, ""};
    }
    // A request with an implicit constraint opens without it, so half of the queue stays for the others.
    // Kept failures do not count here: clients that never poll must not stop new compiles (RecordFailureLocked).
    if (queue_.size() >= (spec.implicit ? kCompileQueue / 2 : kCompileQueue))
      return {CompileState::kRefused, kBusyMessage};
    // Do not leave a job pending if the worker cannot start.
    if (!worker_.joinable()) {
      try {
        worker_ = std::thread([this] { Work(); });
      } catch (const std::system_error&) {
        return {CompileState::kRefused, HelperMessage(HelperStatus::kHelper)};
      }
    }
    queue_.push_back({digest, spec.kind, spec.spec, ConstraintVocab::CompilePrefix(spec)});
    wake_.notify_all();
    return {CompileState::kCompiling, ""};
  }

  std::shared_ptr<Constraint> Open(const ConstraintSpec& spec, const Digest& digest, int think_end, int think_start) {
    std::unique_lock lock(mutex_);
    auto [grammar, refusal] = Lookup(digest);
    if (!grammar) throw ConstraintError(refusal.empty() ? kPendingMessage : refusal);
    auto vocab = vocab_;
    lock.unlock();
    auto constraint = vocab->Open(*grammar, spec, think_end, think_start);
    constraint->counts.cache_hit = 1;
    return constraint;
  }

  struct Failure {
    Digest digest;
    std::string message;
    HelperClock::time_point completed;
    bool polled;
  };

  struct Result {
    std::optional<xgrammar::CompiledGrammar> grammar;
    std::string refusal;
  };

  // Canceled jobs stop polling. Reclaim their slots after the server's COMPILE_WAIT_SECONDS.
  void PruneExpiredFailuresLocked(HelperClock::time_point now) {
    const auto cutoff = now - std::chrono::seconds(120);
    while (!failures_.empty() && failures_.front().completed < cutoff) failures_.pop_front();
  }

  // Keeps the last kCompileCompletions failures, in the order of completion. A full list drops the oldest one that no
  // caller polled, so a flood of abandoned specs does not take the result of a caller that waits.
  void RecordFailureLocked(const Digest& digest, std::string message, bool polled) {
    const auto now = HelperClock::now();
    PruneExpiredFailuresLocked(now);
    while (failures_.size() >= kCompileCompletions) {
      const auto unpolled = std::ranges::find(failures_, false, &Failure::polled);
      failures_.erase(unpolled == failures_.end() ? failures_.begin() : unpolled);
    }
    failures_.push_back({digest, std::move(message), now, polled});
  }

  // Report a failed attempt once. Without this handoff, each poll would queue a new compile
  // instead of returning the error. A later load can supply a ready grammar before the poll.
  Result Lookup(const Digest& digest) {
    auto grammar = vocab_ ? vocab_->Find(digest) : std::nullopt;
    PruneExpiredFailuresLocked(HelperClock::now());
    const auto it = std::ranges::find(failures_, digest, &Failure::digest);
    if (it != failures_.end()) {
      auto message = std::move(it->message);
      failures_.erase(it);
      if (!grammar) return {std::nullopt, std::move(message)};
    }
    if (grammar) return {std::move(grammar), {}};
    if (const auto found = refused_index_.find(digest); found != refused_index_.end()) {
      refused_.splice(refused_.begin(), refused_, found->second);
      return {std::nullopt, found->second->second};
    }
    return {};
  }

  void Work() {
    for (;;) {
      ConstraintVocab::CompileJob job;
      std::shared_ptr<ConstraintVocab> vocab;
      {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_) return;
        job = std::move(queue_.front());
        queue_.pop_front();
        running_ = job.digest;
        running_polled_ = job.polled;
        vocab = vocab_;
      }
      std::string refusal;
      bool invalid = false;
      try {
        if (!vocab) vocab = load_();  // the first compile loads the vocabulary here, off the serve loop
        vocab->CompileAndCache(job.digest, job.kind, job.spec, job.prefix);
      } catch (const HelperRefusal& error) {
        // A loader can compile a different grammar. Its error says nothing about this job.
        refusal = vocab ? error.what() : HelperMessage(HelperStatus::kHelper);
        invalid = vocab && error.InvalidGrammar();
      } catch (const ConstraintError& error) {
        refusal = error.what();
      } catch (const std::exception&) {
        refusal = HelperMessage(HelperStatus::kHelper);
      }
      // Free the spec text before a caller can see the result.
      std::string().swap(job.spec);
      std::string().swap(job.kind);
      std::lock_guard lock(mutex_);
      if (vocab && !vocab_) vocab_ = vocab;
      running_.reset();
      if (refusal.empty()) continue;
      if (!invalid) {
        RecordFailureLocked(job.digest, std::move(refusal), running_polled_);
      } else if (!refused_index_.contains(job.digest)) {
        refused_.emplace_front(job.digest, std::move(refusal));
        refused_index_[job.digest] = refused_.begin();
        if (refused_.size() > kRefusalCacheEntries) {
          refused_index_.erase(refused_.back().first);
          refused_.pop_back();
        }
      }
    }
  }

  std::function<std::shared_ptr<ConstraintVocab>()> load_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stopping_ = false;
  std::shared_ptr<ConstraintVocab> vocab_;
  std::deque<ConstraintVocab::CompileJob> queue_;
  std::optional<Digest> running_;
  bool running_polled_ = false;
  std::deque<Failure> failures_;
  std::list<std::pair<Digest, std::string>> refused_;
  std::map<Digest, std::list<std::pair<Digest, std::string>>::iterator> refused_index_;
  std::thread worker_;
};

std::shared_ptr<ConstraintService> StartConstraintService(std::function<std::shared_ptr<ConstraintVocab>()> load) {
  return std::make_shared<ConstraintService>(std::move(load));
}
CompileStatus CompileConstraint(ConstraintService& service, const ConstraintSpec& spec) { return service.Compile(spec); }
std::shared_ptr<Constraint> OpenCompiledConstraint(ConstraintService& service, const ConstraintSpec& spec,
                                                   int think_end, int think_start) {
  return service.Open(spec, think_end, think_start);
}
ConstraintFactory ServeConstraintFactory(std::shared_ptr<ConstraintService> service, int think_end, int think_start) {
  return [service = std::move(service), think_end, think_start](const ConstraintSpec& spec) {
    return service->CompileAndOpen(spec, think_end, think_start);
  };
}

std::string ConstraintLibraryVersion() { return "xgrammar 0.2.9 crucible-1"; }
}  // namespace crucible
