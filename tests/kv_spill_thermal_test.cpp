// Synthetic Linux storage topology. No host NVMe or mount privileges required.
#include "../engine/runtime/kv_spill_io.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace {
namespace fs = std::filesystem;
using crucible::nemochonk::NvmeThermalReader;
using crucible::SpillDecision;

void Write(const fs::path& path, const std::string& value) {
  fs::create_directories(path.parent_path());
  std::ofstream file(path);
  file << value << '\n';
  file.close();
  assert(file);
}

struct Host {
  fs::path root, sys, proc, state;
  unsigned synth_major = 900;

  Host() {
    std::string pattern = (fs::temp_directory_path() / "kv-thermal-XXXXXX").string();
    const char* dir = ::mkdtemp(pattern.data());
    assert(dir);
    root = fs::canonical(dir);
    sys = root / "sys";
    proc = root / "proc";
    state = root / "state";
    fs::create_directories(state);
    struct stat st{};
    assert(::stat(root.c_str(), &st) == 0);
    if (major(st.st_dev) == synth_major) synth_major = 901;
  }
  ~Host() { fs::remove_all(root); }

  // Synthetic major:minor guaranteed not to match the real /tmp st_dev (e.g. NVMe 259:1, dm 253:0, tmpfs 0:XX).
  std::string Dev(int minor) const { return std::to_string(synth_major) + ":" + std::to_string(minor); }

  fs::path Block(const std::string& name, const std::string& number = {}) {
    const auto path = sys / "class/block" / name;
    fs::create_directories(path);
    if (!number.empty()) {
      fs::create_directories(sys / "dev/block");
      fs::create_directory_symlink(path, sys / "dev/block" / number);
    }
    return path;
  }

  fs::path Sensor(const std::string& ctrl, int index, int milli_c) {
    const auto hw = sys / "class/hwmon" / ("hwmon" + std::to_string(index));
    const auto device = sys / "class/nvme" / ctrl;
    fs::create_directories(device);
    Write(hw / "name", "nvme");
    fs::create_directory_symlink(device, hw / "device");
    Write(hw / "temp1_input", "32000");
    Write(hw / "temp3_label", "Sensor 2");
    Write(hw / "temp3_input", std::to_string(milli_c));
    return hw;
  }
};

SpillDecision Spill(double celsius) {
  crucible::SpillTicket ticket;
  crucible::SpillBudgetConfig cfg;
  cfg.thermal_gate_enabled = true;
  cfg.max_nvme_temp_c = 75;
  return crucible::SpillBudget(cfg).TryEnqueue(8192, 1, 1, celsius, ticket);
}

void TestDestination() {
  crucible::SpillBudget budget;
  assert(!budget.Config().thermal_gate_enabled && budget.Config().max_nvme_temp_c == 0);
  assert(budget.Config().daily_write_cap_bytes == (300ULL << 30));
  crucible::SpillTicket ticket;
  assert(budget.TryEnqueue(8192, 1, 1, INFINITY, ticket) == SpillDecision::Enqueue);
  assert(Spill(74.9) == SpillDecision::Enqueue && Spill(75) == SpillDecision::DropThermal);
  Host h;
  h.Block("nvme0n1p2", h.Dev(2));
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(2) + " / / rw - ext4 /dev/nvme0n1p2 rw");
  h.Sensor("nvme0", 7, 42000);
  h.Sensor("nvme1", 0, 85800);
  NvmeThermalReader reader;
  reader.Configure(h.state, h.sys, h.proc);
  const double measured = reader.RefreshNow();
  std::fprintf(stderr, "backing=42.0 unrelated=85.8 measured=%.1f decision=%s\n", measured,
               crucible::SpillDecisionName(Spill(measured)));
  assert(Spill(measured) == SpillDecision::Enqueue);
  assert(measured == 42.0);
}

void TestBackingSensors() {
  Host h;
  h.Block("nvme0n1p2", h.Dev(2));
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(2) + " / / rw - ext4 /dev/root rw");
  auto target = h.Sensor("nvme0", 4, 78000);
  auto other = h.Sensor("nvme10", 5, 40000);
  NvmeThermalReader reader;
  reader.Configure(h.state, h.sys, h.proc);
  reader.StartSampler();
  assert(reader.SamplerRunningForTest());
  assert(reader.CachedCelsius() == 78 && Spill(reader.CachedCelsius()) == SpillDecision::DropThermal);
  reader.StopSampler();
  Write(other / "temp3_input", "unreadable");
  Write(target / "temp3_input", "40000");
  assert(reader.RefreshNow() == 40);
  Write(target / "temp3_label", "Sensor 1");
  assert(reader.RefreshNow() == INFINITY);
  assert(reader.RefreshNow() == INFINITY);  // Stays fail-closed after re-resolve (no Composite fail-open).
  Write(target / "temp3_label", "Sensor 2");
  assert(reader.RefreshNow() == 40);
  Write(target / "temp3_input", "unreadable");
  assert(reader.RefreshNow() == INFINITY);
  Write(target / "temp3_input", "42000");
  Write(target / "temp1_input", "85000");
  assert(reader.RefreshNow() == 42);  // Sensor 2 takes precedence over Composite.
  Write(target / "temp1_input", "32000");
  fs::remove(target / "temp3_label");
  assert(reader.RefreshNow() == INFINITY);  // Cached Sensor 2 label disappearance fails closed.
  assert(reader.RefreshNow() == INFINITY);  // Re-resolve keeps latched Sensor 2 controller fail-closed.
  Write(target / "temp3_input", "unreadable");
  assert(reader.RefreshNow() == INFINITY);  // Missing label + unreadable input never falls back to Composite.
  Write(target / "temp3_input", "42000");
  Write(target / "temp3_label", "Sensor 2");
  assert(reader.RefreshNow() == 42);
  fs::remove(target / "temp3_input");
  assert(reader.RefreshNow() == INFINITY);
  fs::remove_all(target);
  assert(reader.RefreshNow() == INFINITY);
  h.Sensor("nvme0", 1, 44000);
  assert(reader.RefreshNow() == 44);
  const auto reused = h.sys / "class/hwmon/hwmon1/device";
  fs::remove(reused);
  fs::create_directory_symlink(h.sys / "class/nvme/nvme10", reused);
  assert(reader.RefreshNow() == INFINITY);
}

void Slave(const fs::path& parent, const fs::path& child) {
  fs::create_directories(parent / "slaves");
  fs::create_directory_symlink(child, parent / "slaves" / child.filename());
}

void TestStack() {
  Host h;
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(10) + " / / rw - xfs /dev/mapper/data rw");
  auto dm = h.Block("dm-0", h.Dev(10));
  auto md = h.Block("md0");
  Slave(dm, md);
  const auto disk = h.Block("nvme0n1");
  Slave(dm, disk);
  Slave(md, disk);  // shared leaf, not a cycle
  Slave(md, h.Block("sda1"));
  Slave(md, h.Block("nvme2n1p1"));
  h.Sensor("nvme0", 7, 42000);
  h.Sensor("nvme1", 1, 90000);
  auto hotter = h.Sensor("nvme2", 9, 76000);
  NvmeThermalReader reader;
  reader.Configure(h.state, h.sys, h.proc);
  assert(reader.RefreshNow() == 76);
  fs::remove_all(hotter);
  h.Sensor("nvme3", 3, 35000);  // same device count cannot replace a missing controller
  assert(reader.RefreshNow() == INFINITY);
  h.Sensor("nvme2", 5, 38000);
  assert(reader.RefreshNow() == 42);
  Slave(md, dm);
  reader.Configure(h.state, h.sys, h.proc);
  assert(Spill(reader.RefreshNow()) == SpillDecision::DropThermal);
}

void CheckUngated(Host& h) {
  NvmeThermalReader reader;
  reader.Configure(h.state, h.sys, h.proc);
  const auto probes = reader.SysfsProbesOnThisThread();
  reader.StartSampler();
  assert(!reader.SamplerRunningForTest());
  reader.SetMaxReadingAgeForTest(std::chrono::milliseconds(-1));
  assert(reader.RefreshNow() == 40.0 && reader.CachedCelsius() == 40.0);
  assert(reader.SysfsProbesOnThisThread() == probes);
  assert(Spill(reader.CachedCelsius()) == SpillDecision::Enqueue);
  reader.SetOverride(78);
  assert(Spill(reader.CachedCelsius()) == SpillDecision::DropThermal);
  reader.SetOverride(std::nullopt);
  assert(reader.CachedCelsius() == 40.0);
  // Standalone hwmon fixtures must work even when the host test directory is on tmpfs.
  reader.SetHwmonRootForTest(h.sys / "class/hwmon");
  assert(reader.SamplerRunningForTest() && reader.RefreshNow() == 85.8);
}

void TestNonNvme() {
  Host h;
  h.Sensor("nvme1", 1, 85800);
  auto dm = h.Block("dm-0", h.Dev(10));
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(10) + " / / rw - xfs /dev/mapper/data rw");
  for (auto name : {"nbd0", "sda1", "vda", "rbd1", "xvda2"}) {
    Slave(dm, h.Block(name));
    CheckUngated(h);
  }
  for (std::string type : {"nfs", "nfs4", "cifs", "smb3", "tmpfs", "ramfs", "9p", "virtiofs", "ceph",
                           "glusterfs", "lustre", "sshfs", "fuse.sshfs", "fuse.rclone"}) {
    Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(42) + " / / rw - " + type + " server:/dir rw");
    CheckUngated(h);
  }
}

void TestMounts() {
  Host h;
  h.Block("nvme0n1", h.Dev(0));
  h.Block("nvme1n1", h.Dev(1));
  h.Sensor("nvme0", 8, 42000);
  h.Sensor("nvme1", 2, 85800);
  auto escaped = h.root / "mnt2" / "dir \t\n\\";
  fs::create_directories(escaped);
  fs::create_directory_symlink(escaped, h.root / "alias");
  Write(h.proc / "self/mountinfo",
        "3 1 " + h.Dev(0) + " /bind " + h.root.string() + "/mnt2/dir\\040\\011\\012\\134 rw shared:2 - ext4 /dev/root rw\n"
        "2 1 " + h.Dev(0) + " / " + h.root.string() + "/mnt rw - ext4 /dev/root rw\n"
        "1 0 " + h.Dev(1) + " / / rw - xfs /dev/root rw");
  NvmeThermalReader reader;
  reader.Configure(h.root / "alias/not/created", h.sys, h.proc);
  assert(reader.RefreshNow() == 42);
  reader.Configure(h.root / "mnt2", h.sys, h.proc);
  assert(reader.RefreshNow() == 85.8);
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(35) + " / / rw - overlay overlay rw,lowerdir=/,upperdir=" +
        h.state.string() + ",workdir=/work\n2 1 " + h.Dev(0) + " / " + h.state.string() + " rw - ext4 /dev/root rw");
  reader.Configure(h.root, h.sys, h.proc);
  assert(reader.RefreshNow() == 42);

  // Mounting a device over a parent can hide a longer child mount in mountinfo.
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(1) + " / / rw - xfs /dev/root rw\n2 1 " + h.Dev(42) + " / " +
        h.state.string() + " rw - tmpfs tmpfs rw");
  const auto visible = crucible::spill_storage::FindMount(h.proc / "self/mountinfo", h.state.string(), h.Dev(1));
  assert(visible.type == "xfs");
}

void TestMultipathAndMountFallback() {
  Host h;
  h.Sensor("nvme0", 0, 42000);
  h.Sensor("nvme1", 1, 88000);
  h.Sensor("nvme2", 2, 76000);
  h.Block("nvme0c2n1", h.Dev(7));
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(7) + " / / rw - ext4 /dev/root rw");
  NvmeThermalReader reader;
  reader.Configure(h.state, h.sys, h.proc);
  assert(reader.RefreshNow() == 76);
  const auto head = h.Block("nvme0n1", h.Dev(8));
  const auto subsystem = h.sys / "class/nvme-subsystem/nvme-subsys0";
  fs::create_directories(subsystem);
  fs::create_directory_symlink(subsystem, head / "device");
  for (auto name : {"nvme0", "nvme2"}) fs::create_directory_symlink(h.sys / "class/nvme" / name, subsystem / name);
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(8) + " / / rw - ext4 /dev/root rw");
  reader.Configure(h.state, h.sys, h.proc);
  assert(reader.RefreshNow() == 76);
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(77) + " / / rw - fuse.gocryptfs data rw");
  reader.Configure(h.state, h.sys, h.proc);
  assert(reader.RefreshNow() == 88);
}

void TestNestedMount() {
  Host h;
  h.Sensor("nvme0", 0, 78000);
  h.Block("nvme0n1", h.Dev(0));
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(42) + " / / rw - tmpfs tmpfs rw\n2 1 " + h.Dev(0) + " / " +
         h.state.string() + "/kv_pages_v1 rw - ext4 /dev/root rw");
  crucible::nemochonk::SpillStoreConfig config;
  config.state_dir = h.state.string();
  crucible::nemochonk::KvPageSpillStore store(config);
  NvmeThermalReader reader;
  reader.Configure(store.PageDirectory(), h.sys, h.proc);
  assert(reader.RefreshNow() == 78);
}

void TestBtrfs() {
  Host h;
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(27) + " /@ / rw - btrfs /dev/nvme0n1p2 rw,subvol=/@");
  h.Sensor("nvme0", 7, 42000);
  h.Sensor("nvme1", 1, 90000);
  h.Sensor("nvme2", 2, 76000);
  NvmeThermalReader reader;
  auto one = [](const fs::path&) -> uint64_t { return 1; };
  auto two = [](const fs::path&) -> uint64_t { return 2; };
  reader.Configure(h.state, h.sys, h.proc, one);
  assert(reader.RefreshNow() == 42);
  auto members = h.sys / "fs/btrfs/fsid/devices";
  fs::create_directories(members);
  for (auto name : {"nvme0n1p2", "nvme2n1p3"}) fs::create_directory_symlink(h.Block(name), members / name);
  reader.Configure(h.state, h.sys, h.proc, two);
  assert(reader.RefreshNow() == 76);
  using namespace crucible::spill_storage;
  fs::remove(members / "nvme2n1p3");
  assert(!Resolver(h.sys, h.proc, ListZpool, two).Resolve(h.state));
  auto unknown = [](const fs::path&) -> uint64_t { return 0; };
  assert(!Resolver(h.sys, h.proc, ListZpool, unknown).Resolve(h.state));
}

void TestZfs() {
  Host h;
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(61) + " / / rw - zfs tank/states rw");
  h.Block("nvme0n1p1");
  auto dm = h.Block("dm-0");
  Slave(dm, h.Block("nvme2n1"));
  auto list = [](const std::string& pool) {
    assert(pool == "tank");
    return crucible::spill_storage::ParseZpool("tank\n\tmirror-0\n\t/dev/nvme0n1p1\n\t/dev/dm-0\n");
  };
  using namespace crucible::spill_storage;
  assert(Resolver(h.sys, h.proc, list).Resolve(h.state) == Controllers({"nvme0", "nvme2"}));
  assert(ParseZpool("tank\n\t/dev/sda\n\t/mnt/file\n").empty());
  assert(ParseZpool("tank\n\t/dev/sda\n\tunknown-vdev\n").empty());
  assert(ParseZpool("tank\n\traidz2-0\n\t/dev/sda\n\tlogs\n\t/dev/nvme0n1\n") ==
         std::vector<std::string>({"/dev/sda", "/dev/nvme0n1"}));
  assert(RunZpool("tank", "/proc/self/exe") == std::vector<std::string>{"/dev/sda"});
  assert(RunZpool("failed", "/proc/self/exe").empty());
  assert(RunZpool("stalled", "/proc/self/exe", std::chrono::milliseconds(100)).empty());
  assert(RunZpool("tank", "/missing/zpool").empty());
  assert(ParseZpool("tank\n\t/dev/sda\ncache\n\t/dev/nvme1n1\nspare\n\t/dev/nvme2n1\n") ==
         std::vector<std::string>{"/dev/sda"});
}

void TestSensorChanges() {
  Host h;
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(0) + " / / rw - ext4 /dev/nvme0n1 rw");
  auto target = h.Sensor("nvme0", 7, 42000);
  auto other = h.Sensor("nvme1", 1, 90000);
  NvmeThermalReader reader;
  reader.Configure(h.state, h.sys, h.proc);
  std::mt19937 rng(221);
  crucible::SpillBudgetConfig cfg;
  cfg.thermal_gate_enabled = true;
  cfg.max_nvme_temp_c = 73.0;
  cfg.daily_write_cap_bytes = 32;
  cfg.max_rate_bytes_per_sec = 4;
  cfg.burst_bytes = 8;
  crucible::SpillBudget budget(cfg);
  uint64_t tokens = cfg.burst_bytes, written = 0;
  double now = 0;
  for (int step = 0; step < 2048; ++step) {
    const int temperature = 30 + rng() % 65;
    const bool readable = rng() % 3 != 0;
    Write(target / "temp3_input", readable ? std::to_string(1000 * temperature) : "bad");
    Write(other / "temp3_input", std::to_string(rng() % 100000));
    const double measured = reader.RefreshNow();
    assert(measured == (readable ? temperature : INFINITY));
    assert(reader.CachedCelsius() == measured);
    // Quarter-second ticks add one byte of credit. Midnight resets wear but not rate.
    const uint64_t ticks = step ? rng() % 5 : 0;
    now += ticks / 4.;
    tokens = std::min(cfg.burst_bytes, tokens + ticks);
    if (step % 64 == 0) written = 0;
    const uint64_t bytes = 1 + rng() % 8;
    const auto expected = measured >= cfg.max_nvme_temp_c ? SpillDecision::DropThermal :
        written + bytes > cfg.daily_write_cap_bytes ? SpillDecision::DropWriteCap :
        bytes > tokens ? SpillDecision::DropRateLimited : SpillDecision::Enqueue;
    crucible::SpillTicket ticket;
    assert(budget.TryEnqueue(bytes, now, 1 + step / 64, measured, ticket) == expected);
    if (expected == SpillDecision::Enqueue) {
      const bool success = rng() % 4 != 0;
      tokens -= bytes;
      if (success) written += bytes;
      assert(budget.Complete(ticket, success));
    }
    assert(budget.AvailableTokens() == tokens && budget.DayWrittenBytes() == written);
    assert(!ticket.active && budget.PendingBytes() == 0);
  }
  const auto& stats = budget.Stats();
  assert(stats.completed && stats.failed && stats.drop_thermal && stats.drop_write_cap && stats.drop_rate_limited);
}

void TestSingleSensorBackingDrive() {
  Host h;
  h.Block("nvme0n1p1", h.Dev(1));
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(1) + " / / rw - ext4 /dev/nvme0n1p1 rw");
  const auto hw = h.sys / "class/hwmon/hwmon3";
  const auto dev = h.sys / "class/nvme/nvme0";
  fs::create_directories(dev);
  Write(hw / "name", "nvme");
  fs::create_directory_symlink(dev, hw / "device");
  Write(hw / "temp1_label", "Composite");
  Write(hw / "temp1_input", "47000");
  h.Sensor("nvme1", 0, 88000);
  NvmeThermalReader reader;
  reader.Configure(h.state, h.sys, h.proc);
  assert(reader.RefreshNow() == 47.0);
  Write(hw / "temp1_input", "unreadable");
  assert(reader.RefreshNow() == INFINITY);
}

void TestFallback() {
  Host h;
  h.Sensor("nvme0", 4, 42000);
  h.Sensor("nvme1", 5, 85800);
  NvmeThermalReader reader;
  reader.SetHwmonRootForTest(h.sys / "class/hwmon");
  assert(reader.RefreshNow() == 85.8);
  Write(h.proc / "self/mountinfo", "1 0 " + h.Dev(19) + " / / rw - ext4 /dev/mapper/hidden rw");
  reader.Configure(h.state, h.sys, h.proc);
  assert(reader.RefreshNow() == 85.8);
  fs::remove(h.proc / "self/mountinfo");
  struct stat st{};
  assert(::stat(h.state.c_str(), &st) == 0);
  auto device = h.Block("namespace", std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev)));
  fs::create_directory_symlink(h.sys / "class/nvme/nvme0", device / "device");
  reader.Configure(h.state, h.sys, h.proc);
  assert(reader.RefreshNow() == 42);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 6 && std::string_view(argv[1]) == "list") {
    // Exercise exit status and timeout handling without requiring ZFS or root.
    std::printf("%s\n\t/dev/sda\n", argv[5]);
    std::fclose(stdout);
    if (std::string_view(argv[5]) == "stalled") ::pause();
    return std::string_view(argv[5]) == "tank" ? 0 : 1;
  }
  TestDestination();
  TestBackingSensors();
  TestStack();
  TestNonNvme();
  TestMounts();
  TestMultipathAndMountFallback();
  TestNestedMount();
  TestBtrfs();
  TestSingleSensorBackingDrive();
  TestFallback();
  TestZfs();
  TestSensorChanges();
  std::puts("PASS kv_spill_thermal_test");
}
