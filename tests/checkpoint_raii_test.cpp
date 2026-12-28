// Mapping ownership is independent of HIP and can be checked by the host kernel.
#ifndef SAFETENSORS_HEADER
#define SAFETENSORS_HEADER "../engine/exl3/safetensors.h"
#endif
#include SAFETENSORS_HEADER
#include <atomic>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <thread>
#include <type_traits>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

static_assert(!std::is_copy_constructible_v<st::Checkpoint>);
static_assert(!std::is_copy_assignable_v<st::Checkpoint>);
static_assert(!std::is_move_constructible_v<st::Checkpoint>);
static_assert(!std::is_move_assignable_v<st::Checkpoint>);

static void Shard(const std::filesystem::path& path, const char* tensor, char fill = 0) {
  const std::string header = std::string("{\"") + tensor +
      "\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
  std::ofstream file(path, std::ios::binary);
  assert(file);
  const uint64_t size = header.size();
  uint8_t prefix[8];
  for (int i = 0; i < 8; ++i) prefix[i] = uint8_t(size >> (8 * i));
  file.write(reinterpret_cast<const char*>(prefix), sizeof(prefix));
  file.write(header.data(), header.size());
  const char payload[8] = {fill, fill, fill, fill, fill, fill, fill, fill};
  file.write(payload, sizeof(payload));
  file.close();
  assert(file);
}

static bool Mapped(uintptr_t address, [[maybe_unused]] size_t page_size) {
#ifdef __APPLE__
  // mincore success alone does not prove a Darwin region exists. Query its map.
  mach_vm_address_t region = address;
  mach_vm_size_t size = 0;
  vm_region_basic_info_data_64_t info{};
  mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
  mach_port_t object = MACH_PORT_NULL;
  const kern_return_t result = mach_vm_region(mach_task_self(), &region, &size,
      VM_REGION_BASIC_INFO_64, reinterpret_cast<vm_region_info_t>(&info), &count, &object);
  if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
  assert(result == KERN_SUCCESS || result == KERN_INVALID_ADDRESS);
  return result == KERN_SUCCESS && region <= address && size > address - region;
#else
  unsigned char residency;
  errno = 0;
  const int result = mincore(reinterpret_cast<char*>(address), page_size, &residency);
  if (result == 0) return true;
  assert(errno == ENOMEM);
  return false;
#endif
}

#ifdef __linux__
static_assert(!std::is_copy_constructible_v<st::FdGuard> && std::is_nothrow_move_constructible_v<st::FdGuard>);
static_assert(!std::is_copy_constructible_v<st::MappedShard> && std::is_nothrow_move_constructible_v<st::MappedShard>);

static size_t OpenFds() {
  size_t count = 0;
  for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) ++count;
  return count;
}

template <class F>
static bool Fails(F fn) {
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  try {
    fn();
  } catch (const crucible::FatalError&) {
    return true;
  }
  return false;
}

// Every descriptor closes: after a load, after a refused shard, and after the release of all shards.
static void DescriptorsClose(const std::filesystem::path& root) {
  const size_t before = OpenFds();
  {
    st::Checkpoint checkpoint(root.string());
    checkpoint.Data("a");
    checkpoint.Data("b");
    assert(OpenFds() == before + 2);  // one descriptor for the small reads of each shard
    checkpoint.EvictAndReleaseAll();
    assert(OpenFds() == before);
  }
  std::ofstream(root / "short.safetensors", std::ios::binary) << "1234567890";
  st::Checkpoint checkpoint(root.string());
  assert(Fails([&] { checkpoint.AddFile("short.safetensors"); }));
  assert(OpenFds() == before && checkpoint.MappedShardCount() == 0);
}

// The shared descriptor names the file that the header check read, also after another file takes its path.
static void SharedDescriptorKeepsTheFile(const std::filesystem::path& root) {
  Shard(root / "one.safetensors", "a", 1);
  Shard(root / "next.safetensors", "a", 2);
  const size_t before = OpenFds();
  {
    st::Checkpoint checkpoint(root.string());
    const uint64_t at = checkpoint.Info("a").begin;
    std::filesystem::rename(root / "next.safetensors", root / "one.safetensors");
    st::FdGuard file(checkpoint.DupShardFd("one.safetensors"));
    assert(file.Get() >= 0 && (fcntl(file.Get(), F_GETFD) & FD_CLOEXEC));
    char value = 0;
    assert(pread(file.Get(), &value, 1, off_t(at)) == 1 && value == 1);
    st::FdGuard moved = std::move(file);
    assert(file.Get() == -1 && moved.Get() >= 0);
    checkpoint.EvictAndReleaseAll();
    assert(OpenFds() == before + 1);  // the shared descriptor has its own owner
    assert(Fails([&] { checkpoint.DupShardFd("one.safetensors"); }));
  }
  assert(OpenFds() == before);
}

// A writer swaps two shards at one path all the time. The mapping and the small reads must name one file in every load.
static void OneLoadReadsOneFile(const std::filesystem::path& root) {
  Shard(root / "x.safetensors", "a", 1);
  Shard(root / "y.safetensors", "a", 2);
  std::filesystem::create_hard_link(root / "x.safetensors", root / "swap");
  std::filesystem::rename(root / "swap", root / "one.safetensors");
  std::atomic<bool> stop{false};
  std::thread writer([&] {
    for (int i = 0; !stop; ++i) {
      std::filesystem::create_hard_link(root / (i % 2 ? "x.safetensors" : "y.safetensors"), root / "swap");
      std::filesystem::rename(root / "swap", root / "one.safetensors");
      std::filesystem::remove(root / "swap");  // a rename of two links to one file leaves both names
    }
  });
  int mixed = 0;
  for (int i = 0; i < 2000; ++i) {
    st::Checkpoint checkpoint(root.string());
    char small = 0;
    checkpoint.ReadBytes("a", &small, 1);
    mixed += char(checkpoint.Data("a")[0]) != small;
  }
  stop = true;
  writer.join();
  assert(mixed == 0);
}
#endif

// The alarm ends an open that waits for the writer of a FIFO.
static void FifoDoesNotBlockTheShardOpen(const std::filesystem::path& root) {
  assert(mkfifo((root / "fifo.safetensors").c_str(), 0600) == 0);
  st::Checkpoint checkpoint(root.string());
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  std::string fault;
  alarm(10);
  try {
    checkpoint.AddFile("fifo.safetensors");
  } catch (const crucible::FatalError& error) {
    fault = error.what();
  }
  alarm(0);
  assert(fault.find("not a regular file") != std::string::npos);
}

int main() {
  char path[] = "/tmp/crucible-checkpoint-raii-XXXXXX";
  assert(mkdtemp(path));
  const std::filesystem::path root(path);
  Shard(root / "one.safetensors", "a");
  Shard(root / "two.safetensors", "b");
  {
    std::ofstream index(root / "model.safetensors.index.json");
    index << "{\"weight_map\":{\"a\":\"one.safetensors\",\"b\":\"two.safetensors\"}}";
    assert(index);
  }
  const long system_page = sysconf(_SC_PAGESIZE);
  assert(system_page > 0);
  const size_t page_size = size_t(system_page);
  uintptr_t first, second;
  {
    st::Checkpoint checkpoint(root.string());
    const uintptr_t a = reinterpret_cast<uintptr_t>(checkpoint.Data("a"));
    const uintptr_t b = reinterpret_cast<uintptr_t>(checkpoint.Data("b"));
    first = (a / page_size) * page_size;
    second = (b / page_size) * page_size;
    assert(first != second);
    assert(Mapped(first, page_size));
    assert(Mapped(second, page_size));
  }
  assert(!Mapped(first, page_size));
  assert(!Mapped(second, page_size));
#ifdef __linux__
  DescriptorsClose(root);
  SharedDescriptorKeepsTheFile(root);
  OneLoadReadsOneFile(root);
#endif
  FifoDoesNotBlockTheShardOpen(root);
  std::filesystem::remove_all(root);
  std::puts("PASS: both shard mappings are released at checkpoint destruction");
}
