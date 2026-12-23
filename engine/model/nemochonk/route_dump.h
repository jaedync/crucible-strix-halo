// Self-describing binary diagnostic route dump (CRUCIBLE_ROUTE_DUMP=FILE) for NemoChonk.
// Records per-layer, per-row selected expert IDs and routing metadata with magic header and version
// so offline tools never misread mixed top_k (e.g., 10 vs 14) or multi-slot passes.
#pragma once

#include "schema.h"
#include "../../switches.h"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::nemochonk {

inline constexpr char kRouteDumpMagic[4] = {'C', 'R', 'T', 'D'};
inline constexpr uint32_t kRouteDumpVersion = 1u;
inline constexpr uint32_t kRouteDumpRecordMagic = 0x52434431u;  // "1DCR"

// Pass-level bit flags stored in RouteDumpRecordHeader::pass_flags.
inline constexpr uint32_t kRoutePassPrefill = 1u << 0;
inline constexpr uint32_t kRoutePassExact = 1u << 1;
inline constexpr uint32_t kRoutePassBatched = 1u << 2;
inline constexpr uint32_t kRoutePassBiasLoaded = 1u << 3;

// Row-level bit flags stored in RouteDumpRowMeta::flags.
inline constexpr uint8_t kRouteRowRouted = 1u << 0;
inline constexpr uint8_t kRouteRowAlphaNorm = 1u << 1;
inline constexpr uint8_t kRouteRowBiasApplied = 1u << 2;
inline constexpr uint8_t kRouteRowThinking = 1u << 3;

struct RouteDumpFileHeader {
  char magic[4] = {'C', 'R', 'T', 'D'};
  uint32_t version = kRouteDumpVersion;
  uint32_t num_layers = kMoe;
  uint32_t num_experts = kExperts;
};
static_assert(sizeof(RouteDumpFileHeader) == 16);

struct RouteDumpRecordHeader {
  uint32_t record_magic = kRouteDumpRecordMagic;
  uint16_t moe_layer = 0;
  uint16_t rows = 0;
  uint32_t pass_flags = 0;
  uint32_t total_slots = 0;
};
static_assert(sizeof(RouteDumpRecordHeader) == 16);

struct RouteDumpRowMeta {
  uint8_t top_k = kTop;
  uint8_t flags = 0;
  uint16_t slot_id = 0;
  int32_t token_id = -1;
};
static_assert(sizeof(RouteDumpRowMeta) == 8);

struct RouteDumpRecord {
  uint16_t moe_layer = 0;
  uint32_t pass_flags = 0;
  std::vector<RouteDumpRowMeta> rows;
  std::vector<int32_t> ids;
};

class RouteDumpWriter {
 public:
  RouteDumpWriter() = default;
  explicit RouteDumpWriter(const std::string& path) { Open(path); }
  RouteDumpWriter(const RouteDumpWriter&) = delete;
  RouteDumpWriter& operator=(const RouteDumpWriter&) = delete;
  ~RouteDumpWriter() { Close(); }

  void OpenFromEnv() {
    const char* path = SwitchText("CRUCIBLE_ROUTE_DUMP");
    if (!path || !*path) return;
    Open(path);
  }

  void Open(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_);
    CloseLocked();
    // Open read/write if it already exists so we can validate an existing CRTD header before appending.
    FILE* f = std::fopen(path.c_str(), "r+b");
    if (!f) {
      f = std::fopen(path.c_str(), "w+b");
      if (!f) {
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: cannot open " + path + ": " + std::strerror(errno));
      }
    }
    if (std::fseek(f, 0, SEEK_END) != 0) {
      std::fclose(f);
      throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: seek failed on " + path);
    }
    const long size = std::ftell(f);
    if (size < 0) {
      std::fclose(f);
      throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: ftell failed on " + path);
    }
    if (size == 0) {
      const RouteDumpFileHeader hdr{};
      if (std::fwrite(&hdr, sizeof(hdr), 1, f) != 1 || std::fflush(f) != 0) {
        std::fclose(f);
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: failed to write header to " + path);
      }
    } else {
      if (size < long(sizeof(RouteDumpFileHeader)) || std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: existing file has truncated header: " + path);
      }
      RouteDumpFileHeader hdr{};
      if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
          std::memcmp(hdr.magic, kRouteDumpMagic, sizeof(kRouteDumpMagic)) != 0 ||
          hdr.version != kRouteDumpVersion || hdr.num_layers != uint32_t(kMoe) ||
          hdr.num_experts != uint32_t(kExperts)) {
        std::fclose(f);
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: existing file header mismatch: " + path);
      }
      if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: seek-to-end failed on " + path);
      }
    }
    file_ = f;
    path_ = path;
    enabled_.store(true, std::memory_order_release);
  }

  bool Enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }

  void WriteRecord(uint16_t moe_layer, uint32_t pass_flags, std::span<const RouteDumpRowMeta> meta,
                   std::span<const int32_t> ids) {
    if (!Enabled()) return;
    if (moe_layer >= uint16_t(kMoe) || meta.empty() || meta.size() > 65535u) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid record header");
    }
    uint32_t total_slots = 0;
    for (const RouteDumpRowMeta& r : meta) {
      if (r.top_k < 1 || r.top_k > kMaxRouteK) {
        throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid row top_k");
      }
      total_slots += r.top_k;
    }
    if (total_slots != ids.size()) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: slot count mismatch");
    }
    RouteDumpRecordHeader hdr{};
    hdr.moe_layer = moe_layer;
    hdr.rows = uint16_t(meta.size());
    hdr.pass_flags = pass_flags;
    hdr.total_slots = total_slots;

    const size_t meta_bytes = meta.size() * sizeof(RouteDumpRowMeta);
    const size_t ids_bytes = ids.size() * sizeof(int32_t);
    std::lock_guard<std::mutex> lock(mu_);
    if (!file_) return;
    staging_.resize(sizeof(hdr) + meta_bytes + ids_bytes);
    std::memcpy(staging_.data(), &hdr, sizeof(hdr));
    std::memcpy(staging_.data() + sizeof(hdr), meta.data(), meta_bytes);
    std::memcpy(staging_.data() + sizeof(hdr) + meta_bytes, ids.data(), ids_bytes);
    if (std::fwrite(staging_.data(), 1, staging_.size(), file_) != staging_.size() || std::fflush(file_) != 0) {
      throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: write failed on " + path_);
    }
  }

  void Close() {
    std::lock_guard<std::mutex> lock(mu_);
    CloseLocked();
  }

 private:
  void CloseLocked() {
    enabled_.store(false, std::memory_order_release);
    if (!file_) return;
    std::fflush(file_);
    std::fclose(file_);
    file_ = nullptr;
  }

  std::mutex mu_;
  std::atomic<bool> enabled_{false};
  FILE* file_ = nullptr;
  std::string path_;
  std::vector<uint8_t> staging_;
};

// Selects only committed row indices (in caller order) from a buffered record,
// preserving per-row variable top_k and metadata while discarding rejected drafts and off-path siblings.
inline RouteDumpRecord FilterRouteDumpRecord(const RouteDumpRecord& rec, std::span<const int> keep_rows) {
  std::vector<size_t> offsets(rec.rows.size(), 0);
  size_t off = 0;
  for (size_t r = 0; r < rec.rows.size(); ++r) {
    offsets[r] = off;
    off += size_t(rec.rows[r].top_k);
  }
  RouteDumpRecord out;
  out.moe_layer = rec.moe_layer;
  out.pass_flags = rec.pass_flags;
  out.rows.reserve(keep_rows.size());
  for (int idx : keep_rows) {
    if (idx < 0 || size_t(idx) >= rec.rows.size()) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: committed row index out of range");
    }
    const RouteDumpRowMeta& meta = rec.rows[size_t(idx)];
    const size_t start = offsets[size_t(idx)];
    if (start + size_t(meta.top_k) > rec.ids.size()) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: buffered slot count mismatch");
    }
    out.rows.push_back(meta);
    out.ids.insert(out.ids.end(), rec.ids.begin() + ptrdiff_t(start),
                   rec.ids.begin() + ptrdiff_t(start + size_t(meta.top_k)));
  }
  return out;
}

// Reads and strictly validates all records from a CRTD v1 dump file.
inline std::vector<RouteDumpRecord> ReadRouteDump(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: cannot open " + path);
  RouteDumpFileHeader fhdr{};
  if (std::fread(&fhdr, sizeof(fhdr), 1, f) != 1 ||
      std::memcmp(fhdr.magic, kRouteDumpMagic, sizeof(kRouteDumpMagic)) != 0 ||
      fhdr.version != kRouteDumpVersion || fhdr.num_layers != uint32_t(kMoe) ||
      fhdr.num_experts != uint32_t(kExperts)) {
    std::fclose(f);
    throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid file header");
  }
  std::vector<RouteDumpRecord> out;
  for (;;) {
    RouteDumpRecordHeader rhdr{};
    const size_t got = std::fread(&rhdr, 1, sizeof(rhdr), f);
    if (got == 0) {
      if (std::ferror(f)) {
        std::fclose(f);
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: read error on " + path);
      }
      break;
    }
    if (got != sizeof(rhdr) || rhdr.record_magic != kRouteDumpRecordMagic ||
        rhdr.moe_layer >= uint16_t(kMoe) || rhdr.rows == 0) {
      std::fclose(f);
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: corrupt or truncated record header");
    }
    RouteDumpRecord rec;
    rec.moe_layer = rhdr.moe_layer;
    rec.pass_flags = rhdr.pass_flags;
    rec.rows.resize(rhdr.rows);
    if (std::fread(rec.rows.data(), sizeof(RouteDumpRowMeta), rec.rows.size(), f) != rec.rows.size()) {
      std::fclose(f);
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: truncated row metadata");
    }
    uint32_t expected_slots = 0;
    for (const RouteDumpRowMeta& m : rec.rows) {
      if (m.top_k < 1 || m.top_k > kMaxRouteK) {
        std::fclose(f);
        throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid row top_k in record");
      }
      expected_slots += m.top_k;
    }
    if (expected_slots != rhdr.total_slots) {
      std::fclose(f);
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: total_slots mismatch");
    }
    rec.ids.resize(rhdr.total_slots);
    if (std::fread(rec.ids.data(), sizeof(int32_t), rec.ids.size(), f) != rec.ids.size()) {
      std::fclose(f);
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: truncated expert IDs");
    }
    for (int32_t id : rec.ids) {
      if (id < 0 || id >= kExperts) {
        std::fclose(f);
        throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: expert ID out of range");
      }
    }
    out.push_back(std::move(rec));
  }
  std::fclose(f);
  return out;
}

}  // namespace crucible::nemochonk
