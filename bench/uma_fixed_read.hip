// Synthetic records only. Run on a local SSD with an idle GPU. The cold
// arms discard this file's clean pages only, never the system page cache.
#include "../engine/gfx1151/fixed_read.h"
#include "../engine/gfx1151/registered_arena.h"
#include "../engine/gfx1151/runtime_memory_policy.h"
#include "../engine/runtime/sha256.h"
#include "../engine/runtime/state_private_dir.h"
#include "uma_probe_io.h"

#include <latch>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>
#if __has_include(<libdrm/amdgpu_drm.h>)
#include <libdrm/amdgpu_drm.h>
#include <sys/ioctl.h>
#endif

namespace {
using namespace crucible::uma;
using Clock = std::chrono::steady_clock;
constexpr size_t kRecord = 4u << 20, kRecords = 16, kBytes = kRecords * kRecord;
constexpr int kPairs = 6;
using Records = std::array<ReadRange, kRecords>;

void Check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string(what) + ": " + std::strerror(errno));
}
void Hip(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
double Ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
long Sample(const std::filesystem::path& path) {
  long value = -1;
  std::ifstream(path) >> value;
  return value;
}
void Result(const char* arm, int pair, double ms, size_t cached) {
  static const auto hwmon = [] {
    for (const auto& card : std::filesystem::directory_iterator("/sys/class/drm")) {
      auto dir = card.path() / "device/hwmon";
      if (!card.path().filename().string().starts_with("card") || !std::filesystem::is_directory(dir)) continue;
      for (const auto& hw : std::filesystem::directory_iterator(dir))
        if (std::filesystem::exists(hw.path() / "power1_average")) return hw.path();
    }
    return std::filesystem::path{};
  }();
  std::printf("arm=%s pair=%d ms=%.4f cached_pages=%zu ppt_uW=%ld sclk_Hz=%ld\n", arm, pair, ms, cached,
              Sample(hwmon / "power1_average"), Sample(hwmon / "freq1_input"));
}

void Memory(const char* phase, const void* ptr) {
  std::string line;
  std::ifstream status("/proc/self/status"), smaps("/proc/self/smaps");
  std::printf("phase=%s\n", phase);
  while (std::getline(status, line))
    if (line.starts_with("VmLck:") || line.starts_with("VmPin:")) std::puts(line.c_str());
  bool inside = false;
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  while (std::getline(smaps, line)) {
    unsigned long first, last;
    if (std::sscanf(line.c_str(), "%lx-%lx", &first, &last) == 2) inside = addr >= first && addr < last;
    if (inside && (line.starts_with("AnonHugePages:") || line.starts_with("FilePmdMapped:") ||
                   line.starts_with("Anonymous:") || line.starts_with("Locked:") || line.starts_with("VmFlags:")))
      std::puts(line.c_str());
  }
}

__global__ void CopyWords(const uint32_t* in, uint32_t* out, size_t n) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i];
}
std::string Digest(const void* ptr, size_t bytes) {
  crucible::Sha256 sha;
  sha.Update(static_cast<const uint8_t*>(ptr), bytes);
  return sha.HexDigest();
}
struct Verify {
  std::vector<uint8_t> reference, result;
  uint32_t* device = nullptr;
  explicit Verify(int fd) : reference(kBytes), result(kBytes) {
    if (int error = uma_probe::Read(fd, reference.data(), kBytes, 0))
      throw std::system_error(error, std::generic_category(), "reference pread");
    Hip(hipMalloc(&device, kBytes));
    std::printf("reference bytes=%zu sha256=%s\n", kBytes, Digest(reference.data(), kBytes).c_str());
  }
  ~Verify() { if (device) (void)hipFree(device); }
  void GPU(const void* src) {
    // Do not accept a host-side copy as proof that the GPU can see these pages.
    Hip(hipMemset(device, 0, kBytes));
    CopyWords<<<kBytes / 1024, 256>>>(static_cast<const uint32_t*>(src), device, kBytes / 4);
    Hip(hipGetLastError());
    Hip(hipMemcpy(result.data(), device, kBytes, hipMemcpyDeviceToHost));
    if (result != reference) throw std::runtime_error("GPU bytes differ");
  }
  void RecordsMatch(const uint8_t* data) const {
    for (size_t off = 0; off < kBytes; off += kRecord) {
      if (Digest(reference.data() + off, kRecord) != Digest(data + off, kRecord))
        throw std::runtime_error("record digest differs");
    }
  }
};

size_t Cold(int fd) {
  Check(::fdatasync(fd) == 0, "flush file before cold read");
  Check(::posix_fadvise(fd, 0, kBytes, POSIX_FADV_DONTNEED) == 0, "file cache reset");
  void* map = ::mmap(nullptr, kBytes, PROT_READ, MAP_PRIVATE, fd, 0);
  Check(map != MAP_FAILED, "mincore map");
  std::vector<unsigned char> pages(kBytes / kBlock);
  Check(::mincore(map, kBytes, pages.data()) == 0, "mincore");
  Check(::munmap(map, kBytes) == 0, "mincore unmap");
  return std::count_if(pages.begin(), pages.end(), [](auto x) { return x & 1; });
}

// DEV_INFO reports the driver's PTE fragment setting, not a walk of the
// live GPU page table. Collect it separately from CPU mapping statistics.
void FragmentSize() {
#if __has_include(<libdrm/amdgpu_drm.h>)
  for (const auto& node : std::filesystem::directory_iterator("/dev/dri")) {
    if (!node.path().filename().string().starts_with("renderD")) continue;
    const int fd = ::open(node.path().c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) continue;
    drm_amdgpu_info_device device{};
    drm_amdgpu_info request{};
    request.query = AMDGPU_INFO_DEV_INFO;
    request.return_pointer = reinterpret_cast<uintptr_t>(&device);
    request.return_size = sizeof(device);
    if (::ioctl(fd, DRM_IOCTL_AMDGPU_INFO, &request) == 0)
      std::printf("device=%x pte_fragment_bytes=%u gart_page_bytes=%u va_align=%u\n", device.device_id,
                  device.pte_fragment_size, device.gart_page_size, device.virtual_address_alignment);
    else std::printf("device_info_errno=%d\n", errno);
    ::close(fd);
  }
#endif
}

void Pressure(RegisteredArena& arena, Verify& verify) {
  FragmentSize();
  Memory("fixed", arena.Data());
  std::printf("host_mod=%zu gpu_mod=%zu fragment_setting=%ld debugfs=%d tracing=%d\n",
              reinterpret_cast<uintptr_t>(arena.Data()) % kHugePage, reinterpret_cast<uintptr_t>(arena.Device()) % kHugePage,
              Sample("/sys/module/amdgpu/parameters/vm_fragment_size"), ::access("/sys/kernel/debug/dri", R_OK),
              ::access("/sys/kernel/tracing/events/amdgpu", R_OK));
  for (int i = 0; i < 4; ++i) {
    errno = 0;
    const int rc = ::madvise(arena.Data(), kBytes, MADV_PAGEOUT);
    const int err = errno;
    auto start = Clock::now();
    verify.GPU(arena.Device());
    std::printf("pageout=%d errno=%d gpu_copy_check_ms=%.3f\n", rc, err, Ms(start));
  }
  Memory("pageout", arena.Data());
}

void BufferedRead(int fd, uint8_t* data, const Records& ranges, int pair, size_t cached) {
  constexpr size_t workers = 8;
  std::atomic<int> error{};
  std::latch ready(workers), go(1), done(workers);
  std::array<std::jthread, workers> readers;
  // Release any started threads before jthread joins them if creation fails.
  struct StartGuard {
    std::latch& go;
    bool armed = true;
    ~StartGuard() { if (armed) go.count_down(); }
  } guard{go};
  // Exclude thread creation and join time, as in the persistent pool.
  for (size_t w = 0; w < readers.size(); ++w) readers[w] = std::jthread([&, w] {
    ready.count_down();
    go.wait();
    for (size_t i = w; i < kRecords; i += readers.size()) {
      const auto& r = ranges[i];
      if (int err = uma_probe::Read(fd, data + r.dest, r.bytes, r.offset)) error = err;
      (void)::posix_fadvise(fd, r.offset, r.bytes, POSIX_FADV_DONTNEED);
    }
    done.count_down();
  });
  ready.wait();
  const auto start = Clock::now();
  go.count_down();
  guard.armed = false;
  done.wait();
  Result("pread", pair, Ms(start), cached);
  if (error) throw std::runtime_error(std::strerror(error));
}

void Streams(int fd, Verify& verify) {
  const crucible::StateFd direct(OpenDirect(fd));
  Check(direct.Valid(), "O_DIRECT");
  uint8_t* raw = nullptr;
  Hip(hipHostMalloc(&raw, kBytes));
  const auto release = [](uint8_t* ptr) {
    const auto status = hipHostFree(ptr);
    if (status != hipSuccess) std::fprintf(stderr, "hipHostFree: %s\n", hipGetErrorString(status));
  };
  const std::unique_ptr<uint8_t, decltype(release)> buffered(raw, release);
  RegisteredArena arena;
  FixedReadRing ring;
  auto start = Clock::now();
  Check(arena.Allocate(kBytes), "UMA mapping");
  Check(ring.Register(arena.Data(), kBytes), "fixed registration");
  std::printf("map_and_register_ms=%.3f\n", Ms(start));
  Check(::posix_fadvise(fd, 0, kBytes, POSIX_FADV_RANDOM) == 0, "random advice");
  std::mt19937 gen(1234);
  Records ranges{};
  for (size_t i = 0; i < kRecords; ++i) ranges[i] = {i * kRecord, i * kRecord, kRecord};
  constexpr size_t depth = 8;
  for (int pair = 1; pair <= kPairs; ++pair) {
    std::shuffle(ranges.begin(), ranges.end(), gen);
    auto cached = Cold(fd);
    std::memset(buffered.get(), 0, kBytes);
    BufferedRead(fd, buffered.get(), ranges, pair, cached);
    verify.RecordsMatch(buffered.get());
    cached = Cold(fd);
    std::memset(arena.Data(), 0, kBytes);
    start = Clock::now();
    for (size_t off = 0; off < kRecords; off += depth) {
      const int err = ring.Read(direct.Get(), std::span(ranges).subspan(off, depth));
      if (err) throw std::runtime_error(std::string("READ_FIXED: ") + std::strerror(err));
    }
    Result("fixed", pair, Ms(start), cached);
    verify.RecordsMatch(arena.Data());
    verify.GPU(arena.Device());
  }
  std::printf("fixed_records=%zu errors=0 sha256=%s\n", kRecords * kPairs, Digest(arena.Data(), kBytes).c_str());
  Pressure(arena, verify);
}

void FixedCold(int fd, int pair, Verify& verify) {
  const auto cached = Cold(fd);
  const auto start = Clock::now();
  const crucible::StateFd direct(OpenDirect(fd));
  Check(direct.Valid(), "cold O_DIRECT");
  RegisteredArena arena;
  FixedReadRing ring;
  Check(arena.Allocate(kBytes) && ring.Register(arena.Data(), kBytes), "cold registration");
  Records ranges{};
  for (size_t i = 0; i < kRecords; ++i) ranges[i] = {i * kRecord, i * kRecord, kRecord};
  const int error = ring.Read(direct.Get(), ranges);
  if (error) throw std::runtime_error(std::strerror(error));
  Result("fixed_load", pair, Ms(start), cached);
  verify.GPU(arena.Device());
}

void Weights(int fd, Verify& verify) {
  Check(::posix_fadvise(fd, 0, kBytes, POSIX_FADV_SEQUENTIAL) == 0, "sequential advice");
  // Some CLR versions expose the read-only flag but reject it. Also measure
  // a writable shared mapping on this disposable file, not on a checkpoint.
  void* ro = ::mmap(nullptr, kBytes, PROT_READ, MAP_PRIVATE, fd, 0);
  Check(ro != MAP_FAILED && ::mlock(ro, kBytes) == 0, "read-only mapping");
  const auto status = hipHostRegister(ro, kBytes, hipHostRegisterReadOnly);
  std::printf("read_only_registration=%s\n", hipGetErrorString(status));
  if (status == hipSuccess) Hip(hipHostUnregister(ro));
  else (void)hipGetLastError();
  Check(::munmap(ro, kBytes) == 0, "read-only unmap");
  bool supported = true;
  for (int pair = 1; pair <= kPairs; ++pair) {
    for (bool mapped : {false, true}) {
      if (mapped && !supported) break;
      const auto cached = Cold(fd);
      const auto start = Clock::now();
      void* file = ::mmap(nullptr, kBytes, mapped ? PROT_READ | PROT_WRITE : PROT_READ,
                          mapped ? MAP_SHARED : MAP_PRIVATE, fd, 0);
      Check(file != MAP_FAILED, "weights map");
      Check(::madvise(file, kBytes, MADV_POPULATE_READ) == 0, "prefault");
      void* device = nullptr;
      if (mapped) {
        Check(::mlock(file, kBytes) == 0, "weights lock");
        const auto rc = hipHostRegister(file, kBytes, hipHostRegisterDefault);
        if (rc != hipSuccess) {
          std::printf("shared_weight_registration=%s\n", hipGetErrorString(rc));
          (void)hipGetLastError();
          Check(::munmap(file, kBytes) == 0, "weights unmap");
          supported = false;
          break;
        }
        Hip(hipHostGetDevicePointer(&device, file, 0));
      } else {
        Hip(hipMalloc(&device, kBytes));
        Hip(hipMemcpy(device, file, kBytes, hipMemcpyHostToDevice));
      }
      Result(mapped ? "file_register" : "file_upload", pair, Ms(start), cached);
      verify.GPU(device);
      if (mapped && pair == 1) Memory("weights", file);
      Hip(mapped ? hipHostUnregister(file) : hipFree(device));
      Check(::munmap(file, kBytes) == 0, "weights unmap");
    }
    FixedCold(fd, pair, verify);
  }
}
}  // namespace

int main() try {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Check(crucible::SetRuntimeMemoryDefaults(), "memory defaults");
  Hip(hipSetDevice(0));
  Memory("initial", nullptr);
  {
    LockedArena control;
    Check(control.Allocate(kBytes), "collapse control");
    std::memset(control.Data(), 1, kBytes);
    const auto start = Clock::now();
    errno = 0;
    const int rc = ::madvise(control.Data(), kBytes, MADV_COLLAPSE);
    const int err = errno;
    std::printf("collapse=%d errno=%d ms=%.3f\n", rc, err, Ms(start));
    Memory("collapse_control", control.Data());
    Check(::munlock(control.Data(), kBytes) == 0, "unlock control");
    std::printf("unlocked_pageout=%d\n", ::madvise(control.Data(), kBytes, MADV_PAGEOUT));
  }
  const crucible::StateFd file(::open(".", O_TMPFILE | O_RDWR | O_CLOEXEC, 0600));
  const int fd = file.Get();
  Check(fd >= 0, "temporary SSD file");
  std::mt19937 gen(19);
  std::vector<uint32_t> record(kRecord / 4);
  for (size_t i = 0; i < kRecords; ++i) {
    for (auto& word : record) word = gen();
    const auto* data = reinterpret_cast<const uint8_t*>(record.data());
    if (int error = uma_probe::Transfer(kRecord, [&](size_t pos, size_t n) { return ::write(fd, data + pos, n); }))
      throw std::system_error(error, std::generic_category(), "write record");
  }
  Check(::fsync(fd) == 0, "fsync");
  Verify verify(fd);
  Streams(fd, verify);
  Memory("released", nullptr);
  Weights(fd, verify);
  std::puts("PASS");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "probe failed: %s\n", e.what());
  return 1;
}
