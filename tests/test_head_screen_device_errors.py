"""A device failure of the lm_head screen must not look like a screen that this machine cannot hold.

HeadScreenWeights, HeadScreenWorkspace::Init and Engine::InitHeadScreen compile only with the HIP compiler. So this test
takes them from the source and runs them against a counted device memory with one injected failure. Inside a C ABI call
a device failure must reach the caller as FatalError, which poisons the session. The CLI starts without the screen, and
a screen that gets no memory is off in both."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = r"""
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2, hipErrorUnknown = 999 };
enum hipMemcpyKind { hipMemcpyDeviceToHost = 2 };
enum hipStreamCaptureMode { hipStreamCaptureModeThreadLocal };
struct ihipStream_t;
struct ihipGraph;
using hipStream_t = ihipStream_t*;
using hipGraph_t = ihipGraph*;
using __half = uint16_t;
struct uint4 { uint32_t x, y, z, w; };
struct DeepConfRow;

std::string fault;
std::set<void*> live;
hipError_t last = hipSuccess;  // A failed call leaves its error for the next read, as HIP does.
hipError_t Status(const char* site) { return fault == site ? hipErrorUnknown : hipSuccess; }
const char* hipGetErrorString(hipError_t e) { return e == hipErrorOutOfMemory ? "out of memory" : "unknown error"; }
template <class T>
hipError_t hipMalloc(T** out, size_t) {
  if (fault == "no-memory" && live.size() == 2) return last = hipErrorOutOfMemory;
  if (fault == "malloc" && live.size() == 2) return last = hipErrorUnknown;
  *out = static_cast<T*>(std::malloc(64));
  live.insert(*out);
  return hipSuccess;
}
hipError_t hipFree(void* p) {
  assert(live.erase(p) == 1);
  std::free(p);
  return hipSuccess;
}
hipError_t hipMemset(void*, int, size_t) { return Status("memset"); }
hipError_t hipMemcpy(void* out, const void*, size_t bytes, hipMemcpyKind) {
  std::memset(out, 0, bytes);
  return Status("scales");
}
hipError_t hipGetLastError() {
  const auto error = std::exchange(last, hipSuccess);
  return error ? error : Status("launch");
}
hipError_t hipDeviceSynchronize() { return Status("sync"); }
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode) { return hipSuccess; }
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t*) { return hipSuccess; }
hipError_t hipGraphDestroy(hipGraph_t) { return hipSuccess; }
hipError_t hipMemGetInfo(size_t* free, size_t* total) {
  *free = *total = size_t(1) << 40;
  return hipSuccess;
}
#define HIP_OK(x)                                                                              \
  do {                                                                                         \
    hipError_t e_ = (x);                                                                       \
    if (e_ != hipSuccess) crucible::HipFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#define HIP_OK_CLEANUP(x)                                                                             \
  do {                                                                                                \
    hipError_t e_ = (x);                                                                              \
    if (e_ != hipSuccess) crucible::HipCleanupFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)

#include "@ROOT@/engine/gfx1151/hip_checks.h"
#include "@ROOT@/engine/exl3/head_screen_policy.h"

namespace crucible {
constexpr bool HeadScreenSupportsEngineOrder(int, int, int) { return false; }
void LaunchBuildHeadScreenQ2(int, const uint32_t*, const __half*, int, int, int, uint4*, __half*, hipStream_t,
                             float*) {}
bool HeadScreenFromEnv() { return true; }
std::optional<uint64_t> AvailableHostMemoryForStart() { return uint64_t(1) << 40; }

@WORKSPACE@
@WEIGHTS@
}  // namespace crucible
using namespace crucible;

struct Head {
  static constexpr int I = kHeadScreenDimQwen4, O = 248320, K = 6, front_s = 1;
  const uint32_t* tiles = reinterpret_cast<const uint32_t*>(64);
  const __half* suh = reinterpret_cast<const __half*>(64);
  const __half* svh = reinterpret_cast<const __half*>(64);
  bool IsBf16() const { return false; }
};
struct Engine {
  struct { Head head; } m_;
  const void* confidence_ = nullptr;
  std::unique_ptr<crucible::HeadScreenWeights> head_screen_;
  crucible::HeadScreenWorkspace head_screen_ws_;
@INIT@
};

int main(int argc, char** argv) {
  assert(argc == 3);
  fault = argv[2];
  const FatalScope scope(std::string(argv[1]) == "ffi" ? FatalMode::kThrow : FatalMode::kExit);
  const char* end = "none";
  {
    Engine engine;
    try {
      engine.InitHeadScreen();
      end = engine.head_screen_ ? "on" : "off";
    } catch (const FatalError& e) {
      end = e.Kind() == FatalKind::kDevice ? "device" : "fatal";
    } catch (const std::exception&) {
      end = "exception";
    }
  }
  std::printf("%s live=%zu recorded=%lu last=%d\n", end, live.size(), RecordedDeviceFailures(), int(last));
}
"""


def block(text, start, end):
    first = text.index(start)
    return text[first:text.index(end, first)]


class HeadScreenDeviceErrorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        screen = (ROOT / "engine/exl3/head_screen.h").read_text(encoding="utf-8")
        engine = (ROOT / "engine/engine.hip").read_text(encoding="utf-8")
        workspace = block(screen, "// Only a lack of memory lets the caller", "// Shared read-only 2-bit front-ordered")
        score = block(screen, "  void Score(const float* x,", "  int I() const { return I_; }")
        weights = block(screen, "class HeadScreenWeights {", "}  // namespace crucible").replace(score, "")
        init = block(engine, "  void InitHeadScreen() {", "  void MaterializeFullTargetLogits() {")
        program = (PROGRAM.replace("@ROOT@", str(ROOT)).replace("@WORKSPACE@", workspace)
                   .replace("@WEIGHTS@", weights).replace("@INIT@", init))
        (root / "screen.cpp").write_text(program, encoding="utf-8")
        cls.binary = root / "screen"
        built = subprocess.run([*shlex.split(os.environ.get("CXX", "g++")), "-std=c++20", "-O1", "-g",
                                "-fsanitize=address,undefined", str(root / "screen.cpp"), "-o", str(cls.binary)],
                               capture_output=True, text=True, check=False)
        if built.returncode:
            raise AssertionError(built.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def start(self, mode, fault, code=0):
        ran = subprocess.run([str(self.binary), mode, fault], capture_output=True, text=True, check=False)
        self.assertEqual(ran.returncode, code, ran.stdout + ran.stderr)
        return ran.stdout.strip(), ran.stderr

    def test_a_device_failure_reaches_the_c_abi_caller(self):
        for fault, operation in {"launch": "launch", "sync": "hipDeviceSynchronize", "memset": "hipMemset",
                                 "malloc": "hipMalloc", "scales": "hipMemcpy"}.items():
            with self.subTest(fault=fault):
                end, log = self.start("ffi", fault)
                self.assertRegex(end, "^device live=0 recorded=0 ")
                self.assertIn(operation, log)
                self.assertIn("unknown error", log)
                self.assertNotIn("auto-disabled", log)

    def test_the_cli_starts_without_the_screen(self):
        for fault, operation in {"launch": "launch", "sync": "hipDeviceSynchronize", "memset": "hipMemset",
                                 "malloc": "hipMalloc"}.items():
            with self.subTest(fault=fault):
                end, log = self.start("cli", fault)
                self.assertRegex(end, "^off live=0 recorded=0 ")
                self.assertRegex(log, rf"auto-disabled \(.*{operation}.*unknown error")

    def test_a_failed_scale_read_ends_the_cli(self):
        self.start("cli", "scales", code=1)

    def test_no_memory_turns_the_screen_off(self):
        # last=0: the next launch check must not find the error of this allocation.
        for mode in ("cli", "ffi"):
            with self.subTest(mode=mode):
                end, log = self.start(mode, "no-memory")
                self.assertEqual(end, "off live=0 recorded=0 last=0")
                self.assertIn("auto-disabled", log)

    def test_the_screen_is_on_without_a_failure(self):
        for mode in ("cli", "ffi"):
            with self.subTest(mode=mode):
                self.assertEqual(self.start(mode, "none")[0], "on live=0 recorded=0 last=0")


if __name__ == "__main__":
    unittest.main()
