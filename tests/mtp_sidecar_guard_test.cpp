// The engine start guard for CRUCIBLE_MTP_SIDECAR: a sidecar that replaces fewer tensors than the model needs, or
// that cannot be read, stops the start (exit 2). With exact verify a broken drafter passes every token gate and
// only the speed shows it, so the check is at the start.
#include "../engine/model/flashnext/mtp_sidecar.h"
#include <cassert>
#include <cstdio>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <type_traits>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

int main() {
  using namespace crucible;
  // The names that training/mtp_tune/export.py writes: 6 norms and gates, and 4 hyper-connection tensors
  // for each of 3 modules (the mixer has no block_inject).
  const auto& names = MtpSidecarTensorNames();
  assert(names.size() == 17);
  assert(std::set<std::string>(names.begin(), names.end()).size() == names.size());
  for (const auto& n : names) assert(n.rfind("mtp.", 0) == 0 && n.size() > 11 && n.ends_with(".weight"));

  // The expected count is the number of those names that the checkpoint holds.
  std::set<std::string> held(names.begin(), names.end());
  held.insert("mtp.fc_hidden.trellis");  // quantized tensors do not count
  const auto has = [&](const std::string& n) { return held.count(n) != 0; };
  assert(MtpSidecarExpected(has) == 17);
  held.erase(names[0]);
  assert(MtpSidecarExpected(has) == 16);
  assert(MtpSidecarExpected([](const std::string&) { return false; }) == 0);

  // The guard: ok when the sidecar replaces at least the expected count, a fault line otherwise.
  assert(MtpSidecarFault(17, 17, "side.safetensors (42 bytes)").empty());
  assert(MtpSidecarFault(18, 17, "side.safetensors (42 bytes)").empty());
  const std::string zero = MtpSidecarFault(0, 17, "side.safetensors (42 bytes)");
  assert(!zero.empty() && zero.find('\n') == std::string::npos);
  assert(zero.find("0 tensors") != std::string::npos && zero.find("17") != std::string::npos);
  const std::string few = MtpSidecarFault(5, 17, "side.safetensors (42 bytes)");
  assert(few.find("5 tensors") != std::string::npos && few.find("17") != std::string::npos);
  assert(!MtpSidecarFault(1, 17, "x").empty() && MtpSidecarFault(1, 1, "x").empty());
  // An expected count of 0 (a checkpoint with no MTP tensors) still stops an empty sidecar.
  assert(!MtpSidecarFault(0, 0, "x").empty());

  // The guard on the names: 17 replaced tensors are not enough when one of them is not a head tensor.
  const std::string label = "side.safetensors (42 bytes)";
  const std::set<std::string> all(names.begin(), names.end());
  const auto has_all = [&](const std::string& n) { return all.count(n) != 0; };
  assert(MtpSidecarFault(names, has_all, label).empty());
  std::vector<std::string> more = names;
  more.push_back("mtp.fc_hidden.trellis");
  assert(MtpSidecarFault(more, has_all, label).empty());
  for (const std::string& gone : names) {
    std::vector<std::string> swapped;
    for (const auto& n : names) swapped.push_back(n == gone ? "mtp.fc_hidden.trellis" : n);
    assert(swapped.size() == 17);
    const std::string fault = MtpSidecarFault(swapped, has_all, label);
    assert(fault.rfind("mtp sidecar error: ", 0) == 0 && fault.find('\n') == std::string::npos);
    assert(fault.find("16 of 17") != std::string::npos && fault.find(gone) != std::string::npos);
    // The checkpoint does not hold the tensor, so the sidecar need not bring it.
    assert(MtpSidecarFault(swapped, [&](const std::string& n) { return n != gone && has_all(n); }, label).empty());
  }
  assert(!MtpSidecarFault(std::vector<std::string>{}, has_all, label).empty());
  // A checkpoint with none of the head tensors still stops a sidecar that replaces nothing or something else.
  const auto has_none = [](const std::string&) { return false; };
  assert(!MtpSidecarFault(std::vector<std::string>{}, has_none, label).empty());
  assert(!MtpSidecarFault({"mtp.fc_hidden.trellis"}, has_none, label).empty());

  // The success line keeps the text that tools/gates.py SIDECAR_LINE reads; no fault line may match it.
  assert(MtpSidecarLine(17, "side.safetensors (42 bytes)") == "mtp sidecar: 17 tensors from side.safetensors (42 bytes)");
  assert(zero.rfind("mtp sidecar: ", 0) != 0 && few.rfind("mtp sidecar: ", 0) != 0);

  // A sidecar that is missing or cannot be read.
  char dir[] = "/tmp/crucible-sidecar-guard-XXXXXX";
  assert(mkdtemp(dir));
  const std::string ok = std::string(dir) + "/ok.safetensors";
  std::ofstream(ok, std::ios::binary) << "x";
  assert(MtpSidecarUnreadable(ok).empty());
  const std::string gone = std::string(dir) + "/gone.safetensors";
  const std::string missing = MtpSidecarUnreadable(gone);
  assert(!missing.empty() && missing.find('\n') == std::string::npos);
  assert(missing.find(dir) == std::string::npos);  // a path names the user
  assert(!MtpSidecarUnreadable(dir).empty());      // a directory is not a file
  assert(MtpSidecarLabel(ok) == "ok.safetensors (1 bytes)" && MtpSidecarLabel(gone) == "gone.safetensors (size unknown)");
  // st::Checkpoint::Override opens no link, so the start check refuses one with the reason.
  const std::string link = std::string(dir) + "/link.safetensors";
  assert(symlink(ok.c_str(), link.c_str()) == 0);
  const std::string linked = MtpSidecarUnreadable(link);
  assert(linked.find("link.safetensors") != std::string::npos && linked.find("symbolic link") != std::string::npos);
  assert(linked.find(dir) == std::string::npos && MtpSidecarLabel(link) == "link.safetensors (size unknown)");
  const std::string fifo = std::string(dir) + "/fifo.safetensors";
  assert(mkfifo(fifo.c_str(), 0600) == 0);
  alarm(10);  // an open that waits for a writer ends the test
  assert(!MtpSidecarUnreadable(fifo).empty() && MtpSidecarLabel(fifo) == "fifo.safetensors (size unknown)");
  alarm(0);

  // Single-open RAII helpers: OpenMtpSidecar, MtpSidecarFd, LabelFromBytes, UnreadableFromReason.
  static_assert(!std::is_copy_constructible_v<MtpSidecarFd> && !std::is_copy_assignable_v<MtpSidecarFd>);
  static_assert(std::is_nothrow_move_constructible_v<MtpSidecarFd> && std::is_nothrow_move_assignable_v<MtpSidecarFd>);
  auto open_fds = [] {
    int count = 0;
    DIR* d = opendir("/proc/self/fd");
    assert(d);
    while (readdir(d)) ++count;
    closedir(d);
    return count;
  };
  const int fds_before = open_fds();
  {
    std::string reason;
    MtpSidecarFd fd = OpenMtpSidecar(ok, &reason);
    assert(fd.Get() >= 0 && fd.Bytes() == 1);
    MtpSidecarFd moved(std::move(fd));
    assert(fd.Get() == -1 && moved.Get() >= 0 && moved.Bytes() == 1);
    assert(MtpSidecarLabelFromBytes(ok, moved.Bytes()) == "ok.safetensors (1 bytes)");
    assert(MtpSidecarLabelFromBytes(ok, std::nullopt) == "ok.safetensors (size unknown)");

    MtpSidecarFd bad_link = OpenMtpSidecar(link, &reason);
    assert(bad_link.Get() == -1 && reason.find("symbolic link") != std::string::npos);
    const std::string link_err = MtpSidecarUnreadableFromReason(link, reason);
    assert(link_err.find("link.safetensors") != std::string::npos && link_err.find(dir) == std::string::npos);

    MtpSidecarFd bad_dir = OpenMtpSidecar(dir, &reason);
    assert(bad_dir.Get() == -1 && reason == "not a regular file");

    alarm(10);
    MtpSidecarFd bad_fifo = OpenMtpSidecar(fifo, &reason);
    alarm(0);
    assert(bad_fifo.Get() == -1 && reason == "not a regular file");

    MtpSidecarFd bad_gone = OpenMtpSidecar(gone, &reason);
    assert(bad_gone.Get() == -1 && !reason.empty());

    const std::string oversize_err = MtpSidecarUnreadableFromReason(ok, "exceeds size limit or failed read");
    assert(oversize_err.rfind("mtp sidecar error: ", 0) == 0);
    assert(oversize_err.find("ok.safetensors") != std::string::npos);
    assert(oversize_err.find("exceeds size limit") != std::string::npos);
    assert(oversize_err.find(dir) == std::string::npos);
  }
  assert(open_fds() == fds_before);

  std::filesystem::remove_all(dir);
  std::puts("PASS: sidecar start guard stops on a short, empty or unreadable sidecar");
}
