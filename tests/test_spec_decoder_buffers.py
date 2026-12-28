"""Security review M-4: BatchSpecDecoderT frees the pair buffers of every slot (stk_, carry_), when it ends and when its
constructor throws. Its header compiles only with the HIP compiler (sampling_shortlist.h launches a kernel), so this test
takes the allocation loop and the members from the source and runs them with a counted device memory. The CPU test of
the other owner, BatchPrefixCacheT, is tests/batch_prefix_cache_test.cpp."""
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "engine/serve/batch_spec_decoder.h").read_text(encoding="utf-8")

HARNESS = r'''
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <stdexcept>
std::set<void*> live;
int allocated = 0, freed = 0, fail_at = 0;
int hipFree(void* pointer) {
  assert(live.erase(pointer) == 1);  // allocated, and not free already
  ++freed;
  std::free(pointer);
  return 0;
}
#define HIP_OK_CLEANUP(x) do { if ((x) != 0) std::abort(); } while (0)
template <class T> T* Zeros(size_t count) {
  if (++allocated == fail_at) throw std::runtime_error("no device memory");
  T* pointer = static_cast<T*>(std::calloc(count, sizeof(T)));
  live.insert(pointer);
  return pointer;
}
constexpr int kMaxStreams = 4;
constexpr size_t kWide = 8;
struct Decoder {
  explicit Decoder(bool refuse) {
@LOOP@
    if (refuse) throw std::runtime_error("the draft head");
    for (int slot = 0; slot < kMaxStreams; ++slot) stk_[slot][0] = carry_[slot][0] = 1;
  }
  static constexpr size_t kCarryFloats = kWide;
  const int stk_rows_ = 3;
@MEMBERS@
};
int main() {
  constexpr int kBuffers = 2 * kMaxStreams;
  { Decoder decoder(false); assert(int(live.size()) == kBuffers); }
  std::printf("end: %zu live\n", live.size());
  assert(live.empty() && freed == kBuffers);
  // Each allocation fails once; the last pass allocates all of them, and the constructor throws after the loop.
  for (int at = 1; at <= kBuffers + 1; ++at) {
    allocated = freed = 0, fail_at = at;
    bool thrown = false;
    try { Decoder decoder(true); } catch (const std::runtime_error&) { thrown = true; }
    assert(thrown && live.empty() && freed == at - 1);
  }
}
'''


def between(start, end):
    """The source text from the line of `start` up to the line of `end`."""
    begin = SOURCE.rindex("\n", 0, SOURCE.index(start)) + 1
    return SOURCE[begin:SOURCE.rindex("\n", 0, SOURCE.index(end, begin)) + 1]


class SpecDecoderBuffersTest(unittest.TestCase):
    def test_every_buffer_is_freed(self):
        loop = between("for (int slot = 0; slot < kMaxStreams; ++slot) {", "if (crucible::SpecSpanOn())")
        rows = "  const int stk_rows_ = pend_cap_ + 1;\n"
        members = between(rows, "  // For each slot: the MTP history that its MTP cache and carry hold").replace(rows, "")
        self.assertIn("Zeros<float>(size_t(stk_rows_) * kWide)", loop)
        self.assertIn("stk_{}, carry_{};", members)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "test.cpp"
            source.write_text(HARNESS.replace("@LOOP@", loop).replace("@MEMBERS@", members), encoding="utf-8")
            built = subprocess.run([*shlex.split(os.environ.get("CXX", "g++")), "-std=c++20", "-O1", "-g",
                                    "-fsanitize=address,undefined", str(source), "-o", str(Path(folder) / "test")],
                                   capture_output=True, text=True, check=False)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(Path(folder) / "test")], capture_output=True, text=True, check=False)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)


if __name__ == "__main__":
    unittest.main()
