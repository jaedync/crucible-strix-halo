"""dlclose unmaps a plugin on its owner thread after the plugin counted device failures (engine/runtime/fatal.h).

A thread_local with a destructor keeps the library mapped until the thread ends. The plugin here runs the snapshot pool
with a disk worker whose free fails, so the owner binds a background counter and reads it, as a C ABI call does."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

PLUGIN = r"""
#include <cstdlib>
#include <cstring>
#include <thread>
#include "@ROOT@/engine/runtime/fatal.h"
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
template <class T> int hipHostMalloc(T** out, size_t bytes) { return !(*out = static_cast<T*>(std::malloc(bytes))); }
int hipHostFree(void* p) { std::free(p); return 1; }
int hipMemcpy(void* out, const void* in, size_t bytes, int) { std::memcpy(out, in, bytes); return 0; }
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(x) do { if (x) crucible::HipFailed("mock", __FILE__, __LINE__, #x); } while (0)
#define HIP_OK_CLEANUP(x) do { if (x) crucible::HipCleanupFailed("mock", __FILE__, __LINE__, #x); } while (0)
#include "@ROOT@/engine/runtime/snapshot_bytes.h"

// One engine lifetime: the disk worker frees its chunk after StopReserve. Returns the failures that the owner sees.
extern "C" __attribute__((visibility("default"))) unsigned long run_engine() {
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  const auto before = crucible::RecordedDeviceFailures();
  crucible::SnapshotChunkPool pool;
  pool.SetPinnedLimit(0);
  const auto chunk = pool.Take();
  pool.StopReserve();
  std::thread([&] { pool.Give(chunk); }).join();
  return crucible::RecordedDeviceFailures() - before;
}
"""

HOST = r"""
#include <dlfcn.h>
#include <cstdio>
#include <thread>

int main(int, char** argv) {
  int failures = 0;
  std::thread([&] {
    for (int load = 0; load < 3; ++load) {
      void* const library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
      if (!library) { std::fprintf(stderr, "%s\n", dlerror()); ++failures; return; }
      const auto run = reinterpret_cast<unsigned long (*)()>(dlsym(library, "run_engine"));
      const unsigned long first = run(), second = run();
      const int closed = dlclose(library);
      const bool mapped = dlopen(argv[1], RTLD_NOW | RTLD_NOLOAD) != nullptr;
      std::printf("load=%d first=%lu second=%lu closed=%d mapped=%d\n", load, first, second, closed, mapped);
    }
  }).join();
  return failures;
}
"""


class FatalPluginUnloadTest(unittest.TestCase):
    def test_the_owner_thread_unmaps_the_plugin_after_background_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "plugin.cpp").write_text(PLUGIN.replace("@ROOT@", str(ROOT)), encoding="utf-8")
            (root / "host.cpp").write_text(HOST, encoding="utf-8")
            # Like the release plugins (engine/ffi/plugin_v1.map), export only the entry point. glibc also pins a library
            # that exports an STB_GNU_UNIQUE symbol, such as the tag of std::make_shared.
            (root / "plugin.map").write_text("{ global: run_engine; local: *; };", encoding="utf-8")
            for source, output, flags in (("plugin.cpp", "plugin.so", ["-shared", "-fPIC", "-fvisibility=hidden",
                                                                       f"-Wl,--version-script={root / 'plugin.map'}"]),
                                          ("host.cpp", "host", ["-ldl"])):
                built = subprocess.run([*shlex.split(os.environ.get("CXX", "g++")), "-std=c++20", "-O1", "-g", "-pthread",
                                        "-fsanitize=address,undefined", str(root / source), *flags, "-o",
                                        str(root / output)], capture_output=True, text=True, check=False)
                self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(root / "host"), str(root / "plugin.so")], capture_output=True, text=True, check=False)
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        self.assertEqual(ran.stdout.splitlines(),
                         [f"load={load} first=1 second=1 closed=0 mapped=0" for load in range(3)], ran.stderr)


if __name__ == "__main__":
    unittest.main()
