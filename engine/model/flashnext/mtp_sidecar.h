// Text and start checks for the opt-in MTP draft sidecar (CRUCIBLE_MTP_SIDECAR). The full path names the user's home
// directory, so logs and captured gate evidence carry only the file name and its size.
//
// A broken drafter fails silently: verify is exact, so every token gate passes and only the speed shows the fault.
// The start therefore stops (exit 2) when the sidecar cannot be read or replaces fewer tensors than the model needs.
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible {
// Owns one validated sidecar descriptor and its byte size at open time.
class MtpSidecarFd {
 public:
  MtpSidecarFd() noexcept = default;
  MtpSidecarFd(int fd, uint64_t bytes) noexcept : fd_(fd), bytes_(bytes) {}
  ~MtpSidecarFd() { if (fd_ >= 0) close(fd_); }
  MtpSidecarFd(const MtpSidecarFd&) = delete;
  MtpSidecarFd& operator=(const MtpSidecarFd&) = delete;
  MtpSidecarFd(MtpSidecarFd&& other) noexcept
      : fd_(std::exchange(other.fd_, -1)), bytes_(std::exchange(other.bytes_, 0)) {}
  MtpSidecarFd& operator=(MtpSidecarFd&& other) noexcept {
    if (this != &other) {
      if (fd_ >= 0) close(fd_);
      fd_ = std::exchange(other.fd_, -1);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }
  int Get() const noexcept { return fd_; }
  int Release() noexcept { return std::exchange(fd_, -1); }
  uint64_t Bytes() const noexcept { return bytes_; }

 private:
  int fd_ = -1;
  uint64_t bytes_ = 0;
};

// Opens the sidecar once without following links or blocking on FIFOs, verifying it is a regular file.
inline MtpSidecarFd OpenMtpSidecar(const std::string& path, std::string* reason = nullptr) {
  const auto fail = [&](const char* why) -> MtpSidecarFd {
    if (reason) *reason = why;
    return {};
  };
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
  if (fd < 0) {
    const int err = errno;
    return fail(err == ELOOP ? "a symbolic link; name the file itself" : std::strerror(err));
  }
  struct stat info{};
  if (fstat(fd, &info) != 0) {
    const int err = errno;
    close(fd);
    return fail(std::strerror(err));
  }
  if (!S_ISREG(info.st_mode) || info.st_size < 0) {
    close(fd);
    return fail("not a regular file");
  }
  return MtpSidecarFd(fd, uint64_t(info.st_size));
}

// The size of the sidecar, or nullopt with the cause in *reason. It opens the file as st::Checkpoint::Override does: no
// link is followed, and the open of a FIFO does not wait for a writer.
inline std::optional<uint64_t> MtpSidecarBytes(const std::string& path, std::string* reason = nullptr) {
  const MtpSidecarFd file = OpenMtpSidecar(path, reason);
  if (file.Get() < 0) return std::nullopt;
  return file.Bytes();
}

inline std::string MtpSidecarLabelFromBytes(const std::string& path, std::optional<uint64_t> bytes) {
  const std::string name = std::filesystem::path(path).filename().string();
  return name + (bytes ? " (" + std::to_string(*bytes) + " bytes)" : " (size unknown)");
}

inline std::string MtpSidecarLabel(const std::string& path) {
  return MtpSidecarLabelFromBytes(path, MtpSidecarBytes(path));
}

// The plain (not EXL3) MTP tensors that a tuned head replaces: the table of training/mtp_tune/export.py (NAMES), which
// is the only writer of sidecars. The checkpoint holds many more mtp.* tensors (the quantized experts), but a sidecar
// never carries them, so a count of all mtp.* names would be wrong. The mixer has no block_inject tensor.
inline const std::vector<std::string>& MtpSidecarTensorNames() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> out = {"mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
                                    "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
                                    "mtp.layers.0.mlp.gate.weight", "mtp.layers.0.mlp.shared_expert_gate.weight"};
    for (const char* module : {"mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection.",
                               "mtp.hyper_connection_mixer."}) {
      for (const char* part : {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"})
        out.push_back(std::string(module) + part);
      if (std::string_view(module).find("layers") != std::string_view::npos)
        out.push_back(std::string(module) + "block_inject_weight.weight");
    }
    return out;
  }();
  return names;
}

// How many sidecar tensors the model needs: the names of the table that the checkpoint holds. has(name) asks the checkpoint.
template <class Has>
inline size_t MtpSidecarExpected(Has has) {
  size_t n = 0;
  for (const auto& name : MtpSidecarTensorNames()) n += has(name) ? 1 : 0;
  return n;
}

// The success line; tools/gates.py SIDECAR_LINE reads it.
inline std::string MtpSidecarLine(size_t replaced, const std::string& label) {
  return "mtp sidecar: " + std::to_string(replaced) + " tensors from " + label;
}

// Empty when the sidecar replaced enough tensors, else the one stderr line that explains the stop. It starts with
// "mtp sidecar error" so that no gate takes it for the success line.
inline std::string MtpSidecarFault(size_t replaced, size_t expected, const std::string& label) {
  if (replaced > 0 && replaced >= expected) return "";
  return "mtp sidecar error: " + std::to_string(replaced) + " tensors from " + label + ", expected " +
         std::to_string(expected) + " or more; the draft head would run on the wrong weights; start stopped";
}

// The same check on the names that the sidecar replaced: a count can hide a missing head tensor behind another mtp.*
// tensor. Each name of the table that the checkpoint holds must be in replaced_names.
template <class Has>
inline std::string MtpSidecarFault(const std::vector<std::string>& replaced_names, Has has, const std::string& label) {
  size_t expected = 0, replaced = 0;
  std::string missing;
  for (const auto& name : MtpSidecarTensorNames()) {
    if (!has(name)) continue;
    ++expected;
    if (std::find(replaced_names.begin(), replaced_names.end(), name) != replaced_names.end()) ++replaced;
    else if (missing.empty()) missing = name;
  }
  if (replaced > 0 && replaced == expected) return "";
  return "mtp sidecar error: " + std::to_string(replaced) + " of " + std::to_string(expected) + " head tensors from " + label +
         (missing.empty() ? "" : ", " + missing + " is missing") +
         "; the draft head would run on the wrong weights; start stopped";
}

inline std::string MtpSidecarUnreadableFromReason(const std::string& path, std::string_view reason) {
  return "mtp sidecar error: " + std::filesystem::path(path).filename().string() + " is not a readable file (" +
         std::string(reason) + "); start stopped";
}

// Empty when the file opens for reading, else the one stderr line that explains the stop (file name only).
inline std::string MtpSidecarUnreadable(const std::string& path) {
  std::string reason;
  if (MtpSidecarBytes(path, &reason)) return "";
  return MtpSidecarUnreadableFromReason(path, reason);
}
}  // namespace crucible
