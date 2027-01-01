"""InstantiateGraph (engine/gfx1151/graph.h) returns the first error. A failed destroy of the graph must still count, so
that the C ABI call returns CRUCIBLE_E_DEVICE. The header runs here against a small HIP runtime with injected errors."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

HIP_RUNTIME = r"""
#pragma once
#include <cassert>
#include <cstdio>
enum hipError_t {
  hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorNotReady = 600, hipErrorLaunchFailure = 719, hipErrorUnknown = 999
};
enum hipStreamCaptureMode { hipStreamCaptureModeThreadLocal };
struct ihipStream_t;
struct ihipGraph;
struct hipGraphExec;
struct hipGraphInstantiateParams;
using hipStream_t = ihipStream_t*;
using hipGraph_t = ihipGraph*;
using hipGraphExec_t = hipGraphExec*;
inline hipError_t query = hipSuccess, last = hipSuccess, destroy = hipSuccess;
inline int instantiated = 0, destroyed = 0;
inline const char* hipGetErrorString(hipError_t e) { return e == hipErrorUnknown ? "unknown error" : "other error"; }
inline hipError_t hipGraphInstantiate(hipGraphExec_t* out, hipGraph_t, hipGraph_t*, char*, unsigned long long) {
  *out = reinterpret_cast<hipGraphExec_t>(64);
  ++instantiated;
  return hipSuccess;
}
inline hipError_t hipGraphExecDestroy(hipGraphExec_t) { return ++destroyed, destroy; }
inline hipError_t hipStreamQuery(hipStream_t) { return query; }
inline hipError_t hipGetLastError() { return last; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode) { return hipSuccess; }
inline hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t*) { return hipSuccess; }
inline hipError_t hipGraphDestroy(hipGraph_t) { return hipSuccess; }
"""

PROGRAM = r"""
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <string>
#include "@ROOT@/engine/runtime/fatal.h"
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
#include "@ROOT@/engine/gfx1151/graph.h"

int main(int argc, char** argv) {
  assert(argc == 5);
  const auto error = [](const char* text) { return static_cast<hipError_t>(std::atoi(text)); };
  const crucible::FatalScope scope(std::string(argv[1]) == "ffi" ? crucible::FatalMode::kThrow
                                                                 : crucible::FatalMode::kExit);
  query = error(argv[2]), last = error(argv[3]), destroy = error(argv[4]);
  hipGraphExec_t exec = nullptr;
  const auto status = crucible::InstantiateGraph(&exec, nullptr);
  std::printf("status=%d exec=%d destroyed=%d recorded=%lu\n", int(status), exec != nullptr, destroyed,
              crucible::RecordedDeviceFailures());
}
"""

OK, NOT_READY, LAUNCH, UNKNOWN = "0", "600", "719", "999"


class GraphInstantiateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        (root / "hip").mkdir()
        (root / "hip/hip_runtime.h").write_text(HIP_RUNTIME, encoding="utf-8")
        (root / "graph.cpp").write_text(PROGRAM.replace("@ROOT@", str(ROOT)), encoding="utf-8")
        cls.binary = root / "graph"
        built = subprocess.run([*shlex.split(os.environ.get("CXX", "g++")), "-std=c++20", "-O1", "-g", f"-I{root}",
                                "-fsanitize=address,undefined", str(root / "graph.cpp"), "-o", str(cls.binary)],
                               capture_output=True, text=True, check=False)
        if built.returncode:
            raise AssertionError(built.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_graph(self, *arguments, code=0):
        ran = subprocess.run([str(self.binary), *arguments], capture_output=True, text=True, check=False)
        self.assertEqual(ran.returncode, code, ran.stdout + ran.stderr)
        return ran.stdout.strip(), ran.stderr

    def test_a_failed_destroy_counts_and_keeps_the_query_error(self):
        out, log = self.run_graph("ffi", LAUNCH, OK, UNKNOWN)
        self.assertEqual(out, "status=719 exec=0 destroyed=1 recorded=1")
        self.assertIn("hipGraphExecDestroy", log)

    def test_a_failed_destroy_ends_the_cli(self):
        _, log = self.run_graph("cli", UNKNOWN, OK, UNKNOWN, code=1)
        self.assertIn("hipGraphExecDestroy", log)

    def test_a_query_error_alone_goes_to_the_caller(self):
        for mode in ("cli", "ffi"):
            with self.subTest(mode=mode):
                self.assertEqual(self.run_graph(mode, UNKNOWN, OK, OK)[0], "status=999 exec=0 destroyed=1 recorded=0")

    def test_a_busy_stream_is_not_an_error(self):
        self.assertEqual(self.run_graph("ffi", NOT_READY, NOT_READY, OK)[0], "status=0 exec=1 destroyed=0 recorded=0")


if __name__ == "__main__":
    unittest.main()
