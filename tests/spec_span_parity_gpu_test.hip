// Full-logit parity of the single-session verify span (runtime/spec_span.h) on a real checkpoint.
//
// One greedy run at one row a pass gives the reference: the target tokens and every logit row. Then each span of
// 2..kSpecSpanMax rows verifies the same tokens with a cycle of acceptance counts. A rejected draft is a wrong token,
// so each pass also tests the rollback of the PLE, GDN and QSA side rows. Every kept row must equal the reference
// row bit for bit. In default mode the arithmetic may depend on the row count (WMMA paths), so the test also compares
// spans 9..16 with span 8 and reports KL and argmax against the reference.
//
// Usage: spec_span_parity CKPT IDS_FILE [tokens=192] [timing=0]
#define ENGINE_LIBRARY
#include "../engine/engine.hip"

#include <cmath>
#include <cstring>

namespace {
struct Difference {
  long rows = 0, unequal = 0, top1 = 0;
  double max_abs = 0, max_kl = 0, sum_kl = 0;
};
double Kl(const float* p, const float* q) {
  const auto log_sum = [](const float* x) {
    const double peak = *std::max_element(x, x + kVocab);
    double sum = 0;
    for (int i = 0; i < kVocab; ++i) sum += std::exp(double(x[i]) - peak);
    return peak + std::log(sum);
  };
  const double zp = log_sum(p), zq = log_sum(q);
  double kl = 0;
  for (int i = 0; i < kVocab; ++i) kl += std::exp(p[i] - zp) * ((p[i] - zp) - (q[i] - zq));
  return kl;
}
void Compare(Difference& d, const float* reference, const float* got) {
  ++d.rows;
  if (!std::memcmp(reference, got, sizeof(float) * kVocab)) return;
  ++d.unequal;
  for (int i = 0; i < kVocab; ++i) d.max_abs = std::max(d.max_abs, std::fabs(double(reference[i]) - got[i]));
  const double kl = Kl(reference, got);
  d.max_kl = std::max(d.max_kl, kl);
  d.sum_kl += kl;
  d.top1 += std::max_element(reference, reference + kVocab) - reference != std::max_element(got, got + kVocab) - got;
}
void Print(const char* name, const Difference& d) {
  std::printf(" %s rows=%ld unequal=%ld top1=%ld max_abs=%.3g max_kl=%.3g mean_kl=%.3g", name, d.rows, d.unequal, d.top1,
              d.max_abs, d.max_kl, d.rows ? d.sum_kl / double(d.rows) : 0.0);
}
// Two builds with the same hash gave the same bits.
void PrintHash(const char* name, const std::vector<float>& values, size_t count) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits;
    std::memcpy(&bits, &values[i], sizeof(bits));
    h = (h ^ bits) * 1099511628211ull;
  }
  std::printf("hash %s=%016llx\n", name, static_cast<unsigned long long>(h));
}
void Feed(Engine& e, const std::vector<int>& prompt) {
  e.Reset();
  for (size_t i = 0; i < prompt.size(); i += size_t(e.PrefillRows())) {
    const int rows = int(std::min(size_t(e.PrefillRows()), prompt.size() - i));
    e.Prefill(prompt.data() + i, rows, "", i + size_t(rows) == prompt.size());
  }
}
}  // namespace

int main(int argc, char** argv) {
  setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0);
  if (argc < 3) {
    std::fprintf(stderr, "usage: spec_span_parity CKPT IDS_FILE [tokens] [timing]\n");
    return 2;
  }
  const int tokens = argc > 3 ? std::atoi(argv[3]) : 192, repeats = argc > 4 ? std::atoi(argv[4]) : 0;
  std::ifstream file(argv[2]);
  std::stringstream text;
  text << file.rdbuf();
  const std::vector<int> prompt = ParseIds(text.str());
  Engine e(argv[1], 8192, kPrefillAuto);
  const int span_max = e.SpanRows();
  std::printf("span_max=%d exact=%d prompt=%zu tokens=%d\n", span_max, int(NumericsExact()), prompt.size(), tokens);
  crucible::ScopedHeadScreenHint every_logit(e, crucible::HeadScreenHint::kExact);
  const size_t rows_total = size_t(tokens + kSpecSpanMax);
  std::vector<int> truth;
  std::vector<float> serial(rows_total * kVocab), eight(rows_total * kVocab);
  std::vector<char> have_eight(rows_total, 0);
  // truth[k] is the token at position prompt + k. Row k reads truth[k] and gives truth[k + 1].
  Feed(e, prompt);
  {
    const auto last = e.CopyLogits(1, 0);
    truth.push_back(int(std::max_element(last.begin(), last.end()) - last.begin()));
  }
  for (size_t k = 0; k < rows_total; ++k) {
    truth.push_back(e.Forward(&truth[k], 1, 0, 1)[0]);
    const auto row = e.CopyLogits(1, 0);
    std::copy(row.begin(), row.end(), serial.begin() + ptrdiff_t(k * kVocab));
  }
  int failures = 0;
  // The request's MTP stacks: a snapshot stores them, and this test drives the target alone.
  float* const stacks = Zeros<float>(size_t(kSpecSpanPendRows + 1) * kWide);
  float* const carry = Zeros<float>(kWide);
  std::vector<double> cost(size_t(kSpecSpanMax) + 1, 0);
  // cut: one wide pass, a save of the conversation state, another request, a restore, then the rest.
  const auto run = [&](int span, int pattern, size_t cut) {
    const std::array<int, 7> kept{span - 1, 0, span - 1, 3, std::max(span - 3, 0), 8, 12};
    Difference to_serial, to_eight;
    int replay = 0, step = 0;
    bool restored = false;
    Feed(e, prompt);
    for (size_t k = 0; k + size_t(span) <= rows_total && k < size_t(tokens); ++step) {
      const int accept = pattern == 0 ? span - 1 : std::min(kept[size_t(step + pattern) % kept.size()], span - 1);
      std::vector<int> input(truth.begin() + ptrdiff_t(k), truth.begin() + ptrdiff_t(k) + span);
      for (int r = accept + 1; r < span; ++r) input[size_t(r)] = (input[size_t(r)] + 977 * r) % 200000;
      const size_t base = e.Length();
      const auto greedy = e.Forward(input.data(), span, replay, 1);
      const auto logits = e.CopyLogits(span, 0);
      for (int r = 0; r <= accept; ++r) {
        const float* got = logits.data() + size_t(r) * kVocab;
        const size_t at = k + size_t(r);
        Compare(to_serial, serial.data() + at * kVocab, got);
        if (greedy[size_t(r)] != int(std::max_element(got, got + kVocab) - got)) ++failures;
        if (span == kMaxRows && pattern == 0) {
          std::copy(got, got + kVocab, eight.begin() + ptrdiff_t(at * kVocab));
          have_eight[at] = 1;
        } else if (have_eight[at]) {
          Compare(to_eight, eight.data() + at * kVocab, got);
        }
      }
      e.Truncate(base + size_t(accept) + 1);
      replay = accept;
      k += size_t(accept) + 1;
      if (cut && !restored && k >= cut && accept == span - 1) {
        crucible::ConversationResume state;
        state.length = e.Length();
        state.replay = replay;
        const auto saved = ConversationStateIO::Save(e, e.ActiveSequence(), state, stacks, carry);
        Feed(e, std::vector<int>(prompt.rbegin(), prompt.rend()));
        e.Forward(truth.data(), std::min(span, kMaxRows), 0, 1);
        replay = ConversationStateIO::Restore(e, e.ActiveSequence(), *saved, stacks, carry).replay;
        if (replay != accept || e.Length() != state.length) ++failures;
        restored = true;
      }
    }
    std::printf("span=%d pattern=%d restore=%d", span, pattern, int(restored));
    Print("serial", to_serial);
    Print("eight", to_eight);
    std::printf("\n");
    std::fflush(stdout);
    if (NumericsExact() && (to_serial.unequal || to_eight.unequal)) ++failures;
    if (to_serial.top1 || (cut && !restored)) ++failures;
  };
  run(kMaxRows, 0, 0);
  for (int span = 2; span <= span_max; ++span) {
    if (span != kMaxRows) run(span, 0, 0);
    run(span, 1, 0);
    if (span >= kMaxRows) run(span, 4, 0);
    if (span >= kMaxRows) run(span, 0, 48);
  }
  PrintHash("serial", serial, serial.size());
  PrintHash("eight", eight, size_t(tokens) * kVocab);
  for (int rep = 0; rep < repeats; ++rep)
    for (int span = 1; span <= span_max; ++span) {
      Feed(e, prompt);
      int replay = 0;
      std::vector<double> times;
      for (size_t k = 0; k + size_t(span) <= rows_total; k += size_t(span)) {
        const size_t base = e.Length();
        const auto start = std::chrono::steady_clock::now();
        e.Forward(truth.data() + k, span, replay, 1);
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        e.Truncate(base + size_t(span));
        replay = span - 1;
      }
      std::sort(times.begin(), times.end());
      cost[size_t(span)] += times[times.size() / 2] / repeats;
    }
  if (repeats)
    for (int span = 1; span <= span_max; ++span) std::printf("cost rows=%d ms=%.3f\n", span, cost[size_t(span)]);
  std::printf("%s: %d failures\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
