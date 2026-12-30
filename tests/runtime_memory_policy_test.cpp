#include "../engine/gfx1151/runtime_memory_policy.h"
#include <cassert>
#include <cerrno>
#include <cstring>
#include <initializer_list>
#include <latch>
#include <thread>

int main() {
  for (const char* name : {"HSA_SVM_FOR_PAGED_MEM", "HSA_USERPTR_FOR_PAGED_MEM", "HSA_USE_SVM",
                           "GPU_PINNED_MIN_XFER_SIZE",
                           "HSA_DISABLE_FRAGMENT_ALLOCATOR"})
    assert(unsetenv(name) == 0);
  // Single-threaded: unset variables get defaults; explicit values stay.
  assert(crucible::SetRuntimeMemoryDefaults());
  assert(std::strcmp(std::getenv("HSA_USERPTR_FOR_PAGED_MEM"), "0") == 0);
  assert(std::getenv("HSA_SVM_FOR_PAGED_MEM"));
  assert(std::strcmp(std::getenv("HSA_SVM_FOR_PAGED_MEM"), "0") == 0);
  assert(std::strcmp(std::getenv("HSA_USE_SVM"), "0") == 0);
  assert(std::strcmp(std::getenv("GPU_PINNED_MIN_XFER_SIZE"), "65536") == 0);
  assert(setenv("HSA_SVM_FOR_PAGED_MEM", "1", 1) == 0);
  assert(setenv("HSA_USE_SVM", "1", 1) == 0);
  assert(setenv("GPU_PINNED_MIN_XFER_SIZE", "1", 1) == 0);
  assert(setenv("HSA_USERPTR_FOR_PAGED_MEM", "1", 1) == 0);
  assert(crucible::SetRuntimeMemoryDefaults());
  assert(std::strcmp(std::getenv("HSA_SVM_FOR_PAGED_MEM"), "1") == 0);
  assert(std::strcmp(std::getenv("HSA_USE_SVM"), "1") == 0);
  assert(std::strcmp(std::getenv("GPU_PINNED_MIN_XFER_SIZE"), "1") == 0);
  assert(std::strcmp(std::getenv("HSA_USERPTR_FOR_PAGED_MEM"), "1") == 0);

  assert(crucible::DisableFragmentAllocator());
  assert(std::strcmp(std::getenv("HSA_DISABLE_FRAGMENT_ALLOCATOR"), "1") == 0);
  assert(setenv("HSA_DISABLE_FRAGMENT_ALLOCATOR", "0", 1) == 0);
  assert(crucible::DisableFragmentAllocator());
  assert(std::strcmp(std::getenv("HSA_DISABLE_FRAGMENT_ALLOCATOR"), "0") == 0);
  assert(unsetenv("HSA_DISABLE_FRAGMENT_ALLOCATOR") == 0);

  // Multi-threaded: pre-set defaults succeed without calling setenv.
  std::latch started(1);
  std::latch finish(1);
  std::thread helper([&] {
    started.count_down();
    finish.wait();
  });
  started.wait();

  assert(crucible::SetRuntimeMemoryDefaults());

  // Multi-threaded with any default unset must fail closed with EPERM and never call setenv.
  finish.count_down();
  helper.join();

  // Wait is unnecessary when we spawn a fresh thread after mutating the environment while single-threaded.
  for (const char* missing : {"HSA_SVM_FOR_PAGED_MEM", "HSA_USERPTR_FOR_PAGED_MEM", "HSA_USE_SVM",
                              "GPU_PINNED_MIN_XFER_SIZE"}) {
    assert(setenv("HSA_SVM_FOR_PAGED_MEM", "0", 1) == 0);
    assert(setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 1) == 0);
    assert(setenv("HSA_USE_SVM", "0", 1) == 0);
    assert(setenv("GPU_PINNED_MIN_XFER_SIZE", "65536", 1) == 0);
    assert(unsetenv(missing) == 0);
    std::latch ready(1);
    std::latch stop(1);
    std::thread bg([&] {
      ready.count_down();
      stop.wait();
    });
    ready.wait();

    errno = 0;
    assert(!crucible::SetRuntimeMemoryDefaults());
    assert(errno == EPERM);
    assert(std::getenv(missing) == nullptr);

    errno = 0;
    assert(!crucible::DisableFragmentAllocator());
    assert(errno == EPERM);
    assert(std::getenv("HSA_DISABLE_FRAGMENT_ALLOCATOR") == nullptr);

    stop.count_down();
    bg.join();
  }
}
