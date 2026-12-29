// The one-line "active config" at engine start: the CRUCIBLE_* switches that are set (registry names only) and the
// MTP sidecar as size plus sha256 prefix. A path names the user, so a path value never appears in the line.
#include "../engine/model/flashnext/active_config.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

int main() {
  using namespace crucible;
  assert(ConfigValue("1") == "1" && ConfigValue("8192+128") == "8192+128");
  assert(ConfigValue("~/dir/file.bin") == "(path)" && ConfigValue("rel/dir/f") == "(path)");
  assert(ConfigValue("") == "(empty)");
  assert(ConfigValue(std::string(200, 'x')).size() <= 48);  // a long value is cut, never the whole text

  assert(ActiveConfigLine({}) == "active config: none");
  assert(ActiveConfigLine({{"CRUCIBLE_EXACT_RESUME", "1"}, {"CRUCIBLE_PF_LAUNCH_ROWS", "8192+128"}}) ==
         "active config: CRUCIBLE_EXACT_RESUME=1 CRUCIBLE_PF_LAUNCH_ROWS=8192+128");

  char dir[] = "/tmp/crucible-active-config-XXXXXX";
  assert(mkdtemp(dir));
  const std::string side = std::string(dir) + "/side.safetensors";
  std::ofstream(side, std::ios::binary) << "abc";
  // sha256("abc") = ba7816bf...
  assert(SidecarId(side) == "3B-sha256:ba7816bf");
  assert(SidecarId(std::string(dir) + "/none") == "unreadable");
  // The identity is of the named file: no link, no FIFO (its open would wait for a writer), no folder, at most 4 GiB.
  const std::string link = std::string(dir) + "/link", fifo = std::string(dir) + "/fifo", large = std::string(dir) + "/large";
  assert(symlink(side.c_str(), link.c_str()) == 0 && SidecarId(link) == "unreadable");
  assert(SidecarId(dir) == "unreadable");
  assert(mkfifo(fifo.c_str(), 0600) == 0);
  alarm(10);
  assert(SidecarId(fifo) == "unreadable");
  std::ofstream(large, std::ios::binary) << "x";
  std::filesystem::resize_file(large, (uintmax_t(4) << 30) + 1);  // sparse
  assert(SidecarId(large) == "unreadable");
  alarm(0);

  unsetenv("CRUCIBLE_EXACT_RESUME");
  setenv("CRUCIBLE_EXACT_RESUME", "1", 1);
  setenv("CRUCIBLE_MTP_SIDECAR", side.c_str(), 1);
  setenv("CRUCIBLE_NOT_A_SWITCH", "1", 1);  // not in the registry: not listed
  const std::string line = ActiveConfig();
  assert(line == "active config: CRUCIBLE_EXACT_RESUME=1 CRUCIBLE_MTP_SIDECAR=3B-sha256:ba7816bf");
  assert(line.find(dir) == std::string::npos && line.find('/') == std::string::npos);

  // SidecarIdFd uses pread without moving file offset, enforces kMaxSidecarIdBytes, and matches SidecarId.
  const int side_fd = open(side.c_str(), O_RDONLY | O_CLOEXEC);
  assert(side_fd >= 0);
  assert(lseek(side_fd, 2, SEEK_SET) == 2);
  std::optional<uint64_t> out_bytes;
  const std::string fd_id = SidecarIdFd(side_fd, &out_bytes);
  assert(fd_id == "3B-sha256:ba7816bf" && out_bytes && *out_bytes == 3);
  assert(lseek(side_fd, 0, SEEK_CUR) == 2);  // pread left file offset untouched
  close(side_fd);
  assert(SidecarIdFd(-1, &out_bytes) == "unreadable" && !out_bytes.has_value());
  const int large_fd = open(large.c_str(), O_RDONLY | O_CLOEXEC);
  assert(large_fd >= 0 && SidecarIdFd(large_fd, &out_bytes) == "unreadable" && !out_bytes.has_value());
  close(large_fd);

  // ActiveConfig(side_id) emits the bound FD identity with zero path reopen even after path unlink or FIFO swap.
  std::filesystem::remove(side);
  assert(ActiveConfig() == "active config: CRUCIBLE_EXACT_RESUME=1 CRUCIBLE_MTP_SIDECAR=unreadable");
  assert(ActiveConfig(fd_id) == "active config: CRUCIBLE_EXACT_RESUME=1 CRUCIBLE_MTP_SIDECAR=3B-sha256:ba7816bf");
  assert(mkfifo(side.c_str(), 0600) == 0);
  alarm(10);
  assert(ActiveConfig(fd_id) == "active config: CRUCIBLE_EXACT_RESUME=1 CRUCIBLE_MTP_SIDECAR=3B-sha256:ba7816bf");
  alarm(0);

  unsetenv("CRUCIBLE_EXACT_RESUME");
  unsetenv("CRUCIBLE_MTP_SIDECAR");
  assert(ActiveConfig() == "active config: none");
  std::filesystem::remove_all(dir);
  std::puts("PASS: active config line names switches and the sidecar by size and sha, never a path");
}
