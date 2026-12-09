// The CPU fake engine behind the C ABI (Pillar 2 M0): deterministic, no GPU, for the Rust and HTTP tests.
// Checkpoint words: "fake" plus optional ":"-separated options:
//   load_error      the load fails (CRUCIBLE_E_ENGINE)
//   fail_op=N       the Nth device command (prefill, step, verify_step, spec_step) fails and poisons the session
//   error_token=T   a request whose prompt holds token T ends with an ERROR event at its first prefill
//   hip_fail_op=N   the Nth device command reports a HIP failure through crucible::HipFailed (the HIP_OK path)
//   hip_fail_load   the load reports a HIP failure after its switch checks
//   hip_fail_free   the engine's destructor reports a HIP failure
//   hip_fail_cleanup_op=N  a cleanup object of the Nth device command reports a HIP failure from its destructor at a
//                   normal scope exit (the HIP_OK_CLEANUP path of the engine's destructors)
//   hip_fail_unwind_op=N   the Nth device command fails (an exception), and its cleanup object reports a HIP failure
//                   while the stack unwinds
//   hip_fail_logits copy_logits reports a HIP failure
//   hip_fail_session      session_create reports a HIP failure
//   hip_fail_session_free the session's destructor reports a HIP failure
//   hip_count_session     session_create makes the session, and a cleanup object in it reports a HIP failure
//   hip_count_load        the load makes the engine, and a cleanup object in it reports a HIP failure
//   hip_switch_op=N       the Nth device command fails with a switch error, and its cleanup object reports a HIP
//                         failure while the stack unwinds
// The load runs the real engine's start switch checks (runtime/engine_start_switches.h).
// A request's tokens depend only on the request (NextToken), so batching and speculation never change them,
// as the real engine's exactness contract says.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace crucible::ffi::fake {

constexpr int kVocab = 1000;
constexpr int kEos = 2;
constexpr int kEndOfTurn = 3;
constexpr int kLayers = 4;
constexpr int kHidden = 8;
constexpr int kPrefillChunk = 4;  // prompt tokens per prefill command
constexpr int kLogitRows = 16;
constexpr int kMaxSlots = 16;

// FNV-1a over the prompt IDs.
inline uint64_t PromptHash(const std::vector<int>& ids) {
  uint64_t hash = 1469598103934665603ull;
  for (const int id : ids) {
    hash ^= uint64_t(uint32_t(id));
    hash *= 1099511628211ull;
  }
  return hash;
}

// Output token number `count` (0: the first token, after the prompt) given the token before it.
inline int NextToken(uint64_t prompt_hash, int last, size_t count, uint64_t seed, bool sampled) {
  uint64_t x = prompt_hash + 31ull * count + 7ull * uint64_t(uint32_t(last)) + (sampled ? seed * 2654435761ull : 0);
  x ^= x >> 29;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 32;
  return int(x % uint64_t(kVocab));
}

// The logit of token `v` in a row whose greedy token was `token`.
inline float Logit(int token, int v) {
  return float((uint32_t(token) * 131u + uint32_t(v) * 7u) % 97u) / 97.0f - 0.5f;
}

}  // namespace crucible::ffi::fake
