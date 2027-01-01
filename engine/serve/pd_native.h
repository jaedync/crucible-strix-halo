// Private batch-v1 PD transport. The listener may allocate pinned host chunks, never touch a live sequence.
#pragma once
#include "pd_handoff.h"
#include "pd_wire.h"
#include "../runtime/prefix_links.h"
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <map>
#include <optional>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace crucible::pd {
// At most one export, or one immutable delta base plus one import. The pinned
// bytes and non-pinned metadata both come from the admitted cache budget.
struct Reserve {
  size_t rows = 0, pinned = 0, bytes = 0;
  bool receiver = false;
  static size_t Round(size_t n) {
    constexpr size_t chunk = SnapshotChunkPool::kChunkBytes;
    return ((n + chunk - 1) / chunk) * chunk;
  }
  static Reserve For(const SequenceState& seq, size_t budget, bool receiver, const Options& options) {
    const size_t rows = std::min(size_t(options.max_rows), size_t(seq.capacity));
    const size_t copies = receiver ? 2 : 1;
    const size_t pinned = Round(ConversationStateIO::SaveBytes(seq, rows, options.mtp));
    // History, logits, authenticated headers and working vectors for the block plan.
    const size_t overhead = Round(4 * sizeof(int) * rows + sizeof(float) * kVocab + (1 << 20));
    const size_t bytes = copies * (pinned + overhead);
    if (bytes >= budget)
      throw std::invalid_argument("conversation cache too small for PD; reduce --pd-max-rows or increase cache budget");
    return {rows, copies * pinned, bytes, receiver};
  }
};

struct Config : wire::Config {
  std::string identity;
  bool mtp = false;
  bool numerics_exact = NumericsExact();
  bool gdn_state_bf16 = PdDefaultGdnStateBf16();
  std::string lora_sha256;
};

inline Config LoadConfig(const Options& options) {
  Config c{};
  if (options.usb4 && !options.streams)
    throw std::invalid_argument("USB4 descriptors require startup validation");
  c.streams = options.streams;
  c.bind = options.bind;
  c.peer = options.peer;
  c.port = options.port;
  c.identity = options.identity;
  c.mtp = options.mtp;
  struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() {
      if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
  };
  if (options.key_file.empty() || options.key_file.find('\0') != std::string::npos)
    throw std::invalid_argument("--pd-key-file must be a private regular file");
  int raw_fd = -1;
  do {
    raw_fd = ::open(options.key_file.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  } while (raw_fd < 0 && errno == EINTR);
  if (raw_fd < 0) {
    if (errno == ELOOP)
      throw std::invalid_argument("--pd-key-file must be a regular file, not a symbolic link");
    throw std::invalid_argument("--pd-key-file cannot be opened as a regular file");
  }
  ScopedFd file{raw_fd};
  struct stat st{};
  if (::fstat(file.fd, &st) != 0)
    throw std::invalid_argument("--pd-key-file cannot be inspected");
  if (!S_ISREG(st.st_mode))
    throw std::invalid_argument("--pd-key-file must be a regular file");
  if (st.st_uid != ::geteuid())
    throw std::invalid_argument("--pd-key-file must be owned by the current user");
  if ((st.st_mode & (S_IRWXG | S_IRWXO | S_ISUID | S_ISGID | S_ISVTX)) != 0)
    throw std::invalid_argument("--pd-key-file must not be accessible by group or others; use chmod 600");
  if (st.st_size != static_cast<off_t>(c.key.size()))
    throw std::invalid_argument("--pd-key-file must contain exactly 32 bytes of nonzero key material");
  std::array<uint8_t, sizeof(c.key) + 1> buf{};
  size_t total = 0;
  while (total < buf.size()) {
    const ssize_t n = ::read(file.fd, buf.data() + total, buf.size() - total);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::invalid_argument("--pd-key-file read failed");
    }
    if (n == 0) break;
    total += static_cast<size_t>(n);
  }
  if (total != c.key.size())
    throw std::invalid_argument("--pd-key-file must contain exactly 32 bytes of nonzero key material");
  std::memcpy(c.key.data(), buf.data(), c.key.size());
  if (c.key == wire::Hash{})
    throw std::invalid_argument("--pd-key-file must contain exactly 32 bytes of nonzero key material");
  return c;
}

// Publish and its fence must be installed together. Aliasing retains the
// shared group while the session reads its atomic health flag.
inline void InstallExport(BatchCacheHooks& hooks, const Config& cfg, decltype(BatchCacheHooks::pd_export) publish) {
  hooks.pd_export = std::move(publish);
  if (cfg.streams) hooks.pd_fenced = std::shared_ptr<const std::atomic<bool>>(cfg.streams, &cfg.streams->poisoned);
}

inline wire::Snapshot Views(const ConversationSnapshot& s, uint64_t head, const std::vector<float>& logits) {
  auto plan = Plan(s, head);
  wire::Snapshot out;
  out.rest.emplace_back(reinterpret_cast<char*>(const_cast<float*>(logits.data())), logits.size()*sizeof(float));
  Pieces(s, plan.rest, [&](char* p, size_t n) { out.rest.emplace_back(p,n); });
  for (auto& block : plan.blocks) {
    auto& b = out.blocks.emplace_back();
    Pieces(s, block.ranges, [&](char* p, size_t n) { b.emplace_back(p,n); });
  }
  return out;
}

inline wire::Snapshot BlockViews(const ConversationSnapshot& s, uint64_t head) {
  auto plan = Plan(s, head);
  wire::Snapshot out;
  for (auto& block : plan.blocks) {
    auto& b = out.blocks.emplace_back();
    Pieces(s, block.ranges, [&](char* p, size_t n) { b.emplace_back(p,n); });
  }
  return out;
}

inline std::vector<wire::Hash> HashBlocks(const std::vector<wire::WireBytes>& blocks) {
  // Matches pd::wire::detail::WireLayout: 1 MiB SHA-256 leaves rolled into one root per block.
  struct Leaf {
    std::vector<std::span<char>> parts;
    wire::Hash hash{};
  };
  std::vector<Leaf> leaves;
  std::vector<size_t> bounds{0};
  for (const auto& block : blocks) {
    size_t left = 0;
    for (auto p : block) {
      while (!p.empty()) {
        if (!left) {
          leaves.emplace_back();
          left = 1u << 20;
        }
        const size_t n = std::min(left, p.size());
        leaves.back().parts.push_back(p.first(n));
        left -= n;
        p = p.subspan(n);
      }
    }
    bounds.push_back(leaves.size());
  }
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (;;) {
      const size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= leaves.size()) return;
      Sha256 sha;
      for (auto p : leaves[i].parts)
        sha.Update(reinterpret_cast<const uint8_t*>(p.data()), p.size());
      leaves[i].hash = sha.Digest();
    }
  };
  {
    std::vector<std::jthread> team;
    for (size_t i = 1; i < std::min<size_t>(8, leaves.size()); ++i)
      team.emplace_back(work);
    work();
  }
  std::vector<wire::Hash> hashes;
  hashes.reserve(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    Sha256 sha;
    for (size_t j = bounds[i]; j < bounds[i + 1]; ++j)
      sha.Update(leaves[j].hash.data(), 32);
    hashes.push_back(sha.Digest());
  }
  return hashes;
}

inline wire::Stats Publish(const Config& cfg, const ServeRequest& r, const ConversationSnapshot& s,
                           uint64_t head, int prefill, int greedy, const std::vector<float>& logits) {
  Check(r, cfg.mtp);
  const int layer = std::any_of(s.qsa_layout.begin(), s.qsa_layout.end(),
                                [](auto layout){ return layout.first == kLayers; });
  CheckPairs(r.spec, r.mtp_prefix, s.hist.size(), s.resume.mpos, s.resume.have_carry, layer, cfg.mtp);
  if (s.hist != r.ids || s.resume.length != s.hist.size() || !s.resume.prompt_only ||
      s.resume.replay || !s.resume.pending_tokens.empty() || logits.size()!=kVocab)
    throw std::runtime_error("PD export requires a settled text prompt");
  auto v = Views(s, head, logits);
  const auto prefix = Prefix(r,s,prefill,cfg.identity,cfg.numerics_exact,cfg.gdn_state_bf16,cfg.lora_sha256);
  const auto retained = s.retained.Fields();
  auto append = [&](const void* p, size_t n) {
    const char* bytes = static_cast<const char*>(p);
    v.header.insert(v.header.end(),bytes,bytes+n);
  };
  const uint64_t rows=r.ids.size();
  append(&rows,sizeof(rows));
  append(retained.data(),sizeof(retained));
  append(&greedy,sizeof(greedy));
  const std::array<int,5> pairs{r.spec, r.spec ? r.mtp_prefix : 0, s.resume.mpos, int(s.resume.have_carry), layer};
  append(pairs.data(),sizeof(pairs));
  append(prefix.data(),prefix.size());
  const auto stats = wire::Send(cfg,r.pd_ticket,v);
  std::fprintf(stderr,"pd_send rows=%zu bytes=%llu wire=%llu reused=%llu wire_ms=%.3f elapsed_ms=%.3f\n",
               r.ids.size(), (unsigned long long)stats.bytes, (unsigned long long)stats.wire_bytes,
               (unsigned long long)stats.reused_blocks, stats.wire_ms,stats.elapsed_ms);
  return stats;
}

struct Ready {
  std::shared_ptr<ConversationSnapshot> snapshot = std::make_shared<ConversationSnapshot>();
  std::shared_ptr<std::vector<float>> logits;
  int greedy = -1, spec = 0, window = 0;
  StateTenant tenant{};
  std::vector<wire::Hash> hashes;
  std::chrono::steady_clock::time_point expiry;
  bool grace = false;
  bool Matches(const ServeRequest& r) const {
    return tenant == r.tenant && spec == r.spec && (!r.spec || (r.max_tokens > 1 && window == r.mtp_prefix)) &&
           snapshot->hist == r.ids;
  }
  // Give the head of the queue one second to go from Stage to Open. This
  // never revives an expired ticket or extends a live one more than once.
  bool AtAdmission(std::chrono::steady_clock::time_point now, bool front) {
    if (expiry <= now) return false;
    if (front && !grace && expiry - now < std::chrono::seconds(1)) {
      expiry = now + std::chrono::seconds(1);
      grace = true;
    }
    return true;
  }
  static size_t Charge(size_t bytes, size_t rows) {
    // Per-import metadata covers history, extent tables, block hashes and queue bookkeeping.
    return Reserve::Round(bytes) + sizeof(float)*kVocab + rows*sizeof(int) + (64u << 10);
  }
  size_t Charge() const { return Charge(snapshot->bytes.size(), snapshot->hist.size()); }
};

// Only the first complete block can start a reusable causal prefix. If it
// differs, stream all bytes while the producer hashes, without a delta barrier.
// A positive hint still requires the usual per-block digest and final checks.
//
// The number of whole blocks that `prior` and `incoming` share from the start.
inline size_t SharedBlocks(std::span<const int> prior, std::span<const int> incoming) {
  const size_t blocks = std::min(prior.size(), incoming.size()) / kStateBlockRows;
  size_t shared = 0;
  while (shared < blocks && !std::memcmp(prior.data() + shared * kStateBlockRows,
                                         incoming.data() + shared * kStateBlockRows, kStateBlockRows * sizeof(int)))
    ++shared;
  return shared;
}

// A cached snapshot that can be a delta base. `blocks`: the whole blocks that it shares with the looked-up prompt, when
// the look-up counted them.
struct BaseMatch {
  std::shared_ptr<const ConversationSnapshot> snapshot;
  std::optional<size_t> blocks;
  BaseMatch() = default;
  BaseMatch(std::shared_ptr<const ConversationSnapshot> snapshot, std::optional<size_t> blocks = {})
      : snapshot(std::move(snapshot)), blocks(blocks) {}
};

class Receiver {
 public:
  using BaseLookup = std::function<BaseMatch(std::span<const int> ids, const StateTenant& tenant)>;

 private:
  using Clock = std::chrono::steady_clock;
  const std::shared_ptr<wire::HostStreams> streams_;
  const std::string identity_;
  const bool mtp_;
  const bool numerics_exact_;
  const bool gdn_state_bf16_;
  const std::string lora_sha256_;
  const int capacity_, prefill_, mtp_capacity_, mtp_slots_;
  const uint64_t head_;
  const std::vector<std::pair<int,int>> layout_;
  const bool pool_;
  const int kv_;
  const size_t budget_;
  const BaseLookup base_lookup_;
  std::map<std::weak_ptr<const ConversationSnapshot>, std::vector<wire::Hash>,
           std::owner_less<std::weak_ptr<const ConversationSnapshot>>> block_hashes_;
  std::atomic<bool> cancelled_{false};
  std::mutex mutex_;
  std::condition_variable wake_;
  std::map<std::string,std::shared_ptr<Ready>> staged_;
  std::shared_ptr<Ready> base_;
  // Keep one charge per allocation even when the prior base, transfer
  // verifier and device worker all hold the same immutable state.
  struct Credit {
    std::weak_ptr<ConversationSnapshot> snapshot;
    std::weak_ptr<std::vector<float>> logits;
    size_t charge;
  };
  struct Promise { size_t charge; Clock::time_point expiry; uint64_t generation; };
  std::map<std::string, Promise> promised_;
  uint64_t generation_ = 0;
  std::vector<Credit> credits_;
  size_t peak_ = 0;
  static constexpr auto lifetime = std::chrono::minutes(10);

  size_t Used() {
    size_t held = 0;
    std::erase_if(credits_, [](const Credit& c) { return c.snapshot.expired() && c.logits.expired(); });
    for (const auto& c : credits_)
      held += c.snapshot.expired() ? sizeof(float)*kVocab : c.charge;
    for (const auto& entry : promised_) held += entry.second.charge;
    return held;
  }
  std::map<std::string,Clock::time_point> seen_;
  std::unique_ptr<wire::Listener> listener_;
  std::jthread worker_, expiry_;

  // The caller holds mutex_. A cancellation or expiry can make the ticket available for a new reservation.
  bool ErasePromise(const std::string& ticket, uint64_t generation) {
    auto it = promised_.find(ticket);
    if (it == promised_.end() || it->second.generation != generation) return false;
    promised_.erase(it);
    return true;
  }
  std::shared_ptr<Ready> Prepare(const std::vector<char>& h, const std::string& ticket, Promise& promise) {
    // Bind even a malformed transfer to the reservation that its error cleanup may release.
    {
      std::lock_guard lock(mutex_);
      auto it = promised_.find(ticket);
      if (it == promised_.end()) throw std::runtime_error("PD missing or insufficient credit");
      promise = it->second;
    }
    const char* p=h.data();
    size_t left=h.size();
    auto read=[&](void* dst,size_t n) {
      if (n>left) throw std::runtime_error("truncated PD metadata");
      std::memcpy(dst,p,n); p+=n; left-=n;
    };
    auto item=std::make_shared<Ready>();
    auto& s=*item->snapshot;
    uint64_t n;
    std::array<size_t,4> retained{};
    read(&n,sizeof(n)); read(retained.data(),sizeof(retained)); read(&item->greedy,sizeof(item->greedy));
    if (!n || n>size_t(capacity_) || item->greedy<0 || item->greedy>=kVocab ||
        retained[0]!=n || retained[1]!=n || retained[3] || !RetainedPrefix::FromFields(retained,s.retained))
      throw std::runtime_error("invalid PD metadata");
    std::array<int,5> pairs{};
    read(pairs.data(),sizeof(pairs));
    const auto [spec,window,mpos,carry,layer] = pairs;
    if ((layer != 0 && layer != 1) || (carry != 0 && carry != 1) || mpos > mtp_capacity_ ||
        (!spec && window)) throw std::runtime_error("invalid PD pair metadata");
    CheckPairs(spec,window,n,mpos,carry,layer,mtp_);
    item->spec = spec;
    item->window = window;
    s.resume.mpos = mpos;
    s.resume.have_carry = carry;
    s.resume.length=n;
    s.resume.prompt_only=true;
    s.qsa_layout=layout_;
    if (layer) {
      s.qsa_layout.emplace_back(kLayers,mtp_slots_);
      std::sort(s.qsa_layout.begin(),s.qsa_layout.end());
    }
    s.qsa_pool_bf16=pool_;
    s.kv_layout=kv_;
    uint64_t total=head_+ConversationStateIO::kTailBytes;
    for (auto [index,slots]:s.qsa_layout)
      for (auto span:QsaSnapshotSpans(kv_,slots,index==kLayers?size_t(mpos):n,pool_)) total+=span.bytes;
    if (total>budget_ || left<sizeof(int)*n+8+item->tenant.size()) throw std::runtime_error("invalid PD length");
    const auto need = Ready::Charge(total, n);
    if (promise.expiry <= Clock::now() || need > promise.charge)
      throw std::runtime_error("PD missing or insufficient credit");
    // Never initialize the logits buffer under the device worker's lock.
    item->logits = std::make_shared<std::vector<float>>(kVocab);
    {
      std::lock_guard lock(mutex_);
      auto it = promised_.find(ticket);
      if (it == promised_.end() || it->second.generation != promise.generation)
        throw std::runtime_error("PD credit cancelled");
      // Preserve the zero-byte promise as a cancellation token through commit.
      credits_.push_back({item->snapshot, item->logits, need});
      it->second.charge = 0;
    }
    s.hist.resize(n);
    std::memcpy(s.hist.data(),p+left-sizeof(int)*n,sizeof(int)*n);
    std::memcpy(item->tenant.data(),p+left-sizeof(int)*n-8-item->tenant.size(),item->tenant.size());
    s.bytes=SnapshotBytes(total);
    // The history is a copy of the last n words, so only the bytes before them can differ from the expected metadata.
    if (PrefixHead(item->tenant,n,s,prefill_,identity_,numerics_exact_,gdn_state_bf16_,lora_sha256_)!=
        std::string_view(p,left-sizeof(int)*n)) throw std::runtime_error("PD metadata mismatch");
    return item;
  }
  std::vector<wire::Hash> CachedHashes(const std::shared_ptr<const ConversationSnapshot>& snap,
                                       const std::vector<wire::WireBytes>& blocks) {
    std::erase_if(block_hashes_, [](const auto& kv) { return kv.first.expired(); });
    if (auto it = block_hashes_.find(snap); it != block_hashes_.end() && it->second.size() == blocks.size())
      return it->second;
    auto hashes = HashBlocks(blocks);
    block_hashes_.emplace(snap, hashes);
    return hashes;
  }
  void Loop() {
    while (!cancelled_) {
      std::shared_ptr<Ready> next,held;
      std::shared_ptr<const ConversationSnapshot> cached_base;
      std::string ticket;
      size_t received_rows = 0;
      Promise promise{};
      wire::Snapshot base;
      try {
        const auto stats=listener_->Receive([&](const std::string& id,const std::vector<char>& h) {
          if (!ParseTenantHex(id)) throw std::runtime_error("invalid PD ticket");
          ticket=id;
          next=Prepare(h, ticket, promise);
          {
            std::lock_guard lock(mutex_);
            held=base_;
          }
          const size_t held_blocks = (held && held->tenant == next->tenant)
                                         ? SharedBlocks(held->snapshot->hist, next->snapshot->hist)
                                         : 0;
          size_t cached_blocks = 0;
          if (base_lookup_) {
            auto match = base_lookup_(next->snapshot->hist, next->tenant);
            cached_base = std::move(match.snapshot);
            if (cached_base && cached_base->kv_layout == kv_ && cached_base->qsa_pool_bf16 == pool_)
              cached_blocks = match.blocks ? *match.blocks : SharedBlocks(cached_base->hist, next->snapshot->hist);
          }
          if (cached_blocks > held_blocks) {
            try {
              base = BlockViews(*cached_base, head_);
              if (!base.blocks.empty()) {
                base.hashes = CachedHashes(cached_base, base.blocks);
                base.predicted_blocks = std::min(cached_blocks, base.blocks.size());
              }
            } catch (const std::exception&) {
              base = {};
            }
          }
          if (base.blocks.empty()) {
            cached_base.reset();
            if (held_blocks > 0) {
              base=Views(*held->snapshot,head_,*held->logits);
              base.hashes=held->hashes;
              base.predicted_blocks = held_blocks;
            }
          }
          return Views(*next->snapshot,head_,*next->logits);
        },&base,[&](const wire::Stats& received) {
          // Transfer has verified the payload and no longer reads base; drop loop-local
          // references before the commit ACK so immediate Claim + ReserveTicket sees exact ownership.
          base = {};
          held.reset();
          cached_base.reset();
          next->hashes=received.hashes;
          next->expiry = Clock::now() + lifetime;
          received_rows = next->snapshot->hist.size();
          std::lock_guard lock(mutex_);
          if (!ErasePromise(ticket, promise.generation)) throw std::runtime_error("PD credit cancelled");
          // Claim reads seen_ as "already taken". A failed allocation must not leave a ticket there that no
          // request can claim, so the staged state goes in first and comes out again when seen_ cannot grow.
          const auto staged = staged_.emplace(ticket, next).first;
          try {
            seen_.emplace(ticket, next->expiry);
          } catch (...) {
            staged_.erase(staged);
            throw;
          }
          base_ = std::move(next);
        });
        std::fprintf(stderr,"pd_received rows=%zu wire_ms=%.3f elapsed_ms=%.3f\n",
                     received_rows,stats.wire_ms,stats.elapsed_ms);
      } catch (const std::exception& ex) {
        if (cancelled_) break;
        if (!ticket.empty()) {
          std::lock_guard lock(mutex_);
          ErasePromise(ticket, promise.generation);
        }
        std::fprintf(stderr,"pd_receive refused: %s\n",ex.what());
        // Back off on persistent accept failures, such as exhausted file descriptors.
        if (ticket.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
  }
  void Sweep(Clock::time_point now) {
    std::erase_if(promised_, [&](const auto& x) { return x.second.expiry <= now; });
    std::erase_if(staged_, [&](const auto& x) { return x.second->expiry <= now; });
    std::erase_if(seen_, [&](const auto& x) { return x.second <= now; });
    if (base_ && base_->expiry <= now) base_.reset();
  }
 public:
  Receiver(Config cfg, const SequenceState& seq,int prefill,size_t budget, size_t rows = SIZE_MAX,
           BaseLookup base_lookup = {})
      : streams_(cfg.streams), identity_(cfg.identity), mtp_(cfg.mtp),
        numerics_exact_(cfg.numerics_exact), gdn_state_bf16_(cfg.gdn_state_bf16), lora_sha256_(cfg.lora_sha256),
        capacity_(int(std::min(size_t(seq.capacity), rows))),prefill_(prefill),
        mtp_capacity_(seq.mtp_capacity),mtp_slots_(seq.compact_state ? kQsaRawSlots : 0),head_(ConversationStateIO::HeadBytes(seq)),
        layout_(ConversationStateIO::Layout(seq,false)),pool_(ConversationStateIO::StatePoolBf16(seq)),
        kv_(ConversationStateIO::StateKvLayout(seq)),budget_(budget),base_lookup_(std::move(base_lookup)) {
    cfg.cancel=&cancelled_;
    listener_=std::make_unique<wire::Listener>(cfg);
    expiry_=std::jthread([this](std::stop_token stop){
      std::unique_lock lock(mutex_);
      while (!stop.stop_requested() && !cancelled_) {
        wake_.wait_for(lock,std::chrono::seconds(1));
        Sweep(Clock::now());
      }
    });
    worker_=std::jthread([this]{Loop();});
  }
  ~Receiver() { cancelled_=true; wake_.notify_all(); }
  void Expire(Clock::time_point now) {
    std::lock_guard lock(mutex_);
    Sweep(now);
  }
  size_t HeldBytes() {
    std::lock_guard lock(mutex_);
    return Used();
  }
  size_t TicketCost(size_t rows, bool mtp) const {
    size_t total = head_ + ConversationStateIO::kTailBytes;
    const auto add = [&](int slots, size_t count) {
      for (auto span : QsaSnapshotSpans(kv_, slots, count, pool_)) total += span.bytes;
    };
    for (auto [index, slots] : layout_) {
      if (index != kLayers) add(slots, rows);
    }
    if (mtp && rows > 1) add(mtp_slots_, std::min(rows - 1, size_t(mtp_capacity_)));
    return Ready::Charge(total, rows);
  }
  // Returns the byte deficit remaining even after dropping Receiver::base_ (if droppable),
  // 0 if the reservation fits within budget_, or SIZE_MAX if it exceeds receiver limits.
  size_t ReserveDeficit(size_t rows, bool mtp) {
    if (!rows || rows > size_t(capacity_) || (mtp && !mtp_)) return std::numeric_limits<size_t>::max();
    const size_t cost = TicketCost(rows, mtp);
    std::lock_guard lock(mutex_);
    if (cost > budget_) return std::numeric_limits<size_t>::max();
    const size_t held = Used();
    size_t avail = budget_ > held ? budget_ - held : 0;
    if (cost <= avail) return 0;
    if (base_ && base_.use_count() == 1 && base_->snapshot.use_count() == 1) {
      size_t freed = base_->Charge();
      if (base_->logits.use_count() != 1) freed -= sizeof(float) * kVocab;
      avail += freed;
    }
    return cost > avail ? cost - avail : 0;
  }
  // Called by the decoder command worker before any producer work.
  // The configured MTP capacity is an upper bound on the actual warm rows.
  bool ReserveTicket(const std::string& ticket, size_t rows, bool mtp, Clock::time_point now = Clock::now()) {
    // The producer may not know of this fence, for example after its own restart.
    if (streams_ && streams_->poisoned) throw std::invalid_argument("USB4 group fenced");
    if (!rows || rows > size_t(capacity_) || (mtp && !mtp_) || !ParseTenantHex(ticket))
      throw std::invalid_argument("PD reservation exceeds receiver limits");
    const size_t cost = TicketCost(rows, mtp);
    std::lock_guard lock(mutex_);
    if (cost > budget_ || seen_.contains(ticket) || promised_.contains(ticket))
      throw std::invalid_argument("PD reservation exceeds receiver limits");
    auto held = Used();
    if (cost > budget_ - held) {
      // Preserve the delta base if dropping it would still leave us short.
      if (!base_ || base_.use_count() != 1 || base_->snapshot.use_count() != 1) return false;
      size_t freed = base_->Charge();
      if (base_->logits.use_count() != 1) freed -= sizeof(float) * kVocab;
      if (cost > budget_ - held + freed) return false;
      base_.reset();
      held = Used();
      if (cost > budget_ - held) return false;
    }
    promised_.emplace(ticket, Promise{cost, now + lifetime, ++generation_});
    peak_ = std::max(peak_, held + cost);
    std::fprintf(stderr, "pd_credit rows=%zu bytes=%zu held=%zu peak=%zu budget=%zu\n",
                 rows, cost, held + cost, peak_, budget_);
    return true;
  }
  void Cancel(const std::string& ticket) {
    std::lock_guard lock(mutex_);
    promised_.erase(ticket);
    auto it = staged_.find(ticket);
    if (it == staged_.end()) return;
    if (base_ == it->second) base_.reset();
    staged_.erase(it);
    seen_.erase(ticket);
  }
  // Stage must not consume a valid claim, or disclose a local cache hit
  // for a mismatched or previously claimed ticket. Open validates it again.
  bool SkipStage(const ServeRequest& r, bool front, Clock::time_point now = Clock::now()) {
    std::lock_guard lock(mutex_);
    auto prior = seen_.find(r.pd_ticket);
    if (prior == seen_.end() || prior->second <= now) return false;
    auto it = staged_.find(r.pd_ticket);
    if (it == staged_.end()) return true;
    auto& item = *it->second;
    if (!item.AtAdmission(now, front && item.Matches(r))) return false;
    prior->second = item.expiry;
    return true;
  }
  std::shared_ptr<Ready> Claim(const ServeRequest& r, Clock::time_point now = Clock::now()) {
    std::lock_guard lock(mutex_);
    auto it=staged_.find(r.pd_ticket);
    // A queued job may outlive both the snapshot and the expiry index.
    // On a miss the caller restores the original local cache policy.
    if (it == staged_.end()) {
      auto prior = seen_.find(r.pd_ticket);
      if (prior != seen_.end() && prior->second > now)
        throw RecoverableOpenError("PD ticket already consumed");
      return {};
    }
    if (it->second->expiry <= now) {
      if (base_ == it->second) base_.reset();
      staged_.erase(it);
      return {};
    }
    if (!it->second->Matches(r))
      throw RecoverableOpenError("PD ticket missing or wrong prompt");
    auto item=std::move(it->second);
    staged_.erase(it);
    // A consumed base is useful for deltas but must not be pinned for
    // the whole waiting lifetime. The replay guard retains its deadline.
    item->expiry = std::min(item->expiry, now + std::chrono::seconds(60));
    return item;
  }
};

// Thread-safe, tenant-isolated LRU cache of immutable ConversationSnapshots used as a
// pd::Receiver::BaseLookup source when use_paged_kv is active. Updated on the engine loop
// after RestorePaged and read on pd::Receiver's background thread without touching KvPagePool or HIP.
class BaseCache {
 public:
  explicit BaseCache(size_t max_bytes = 0) : max_bytes_(max_bytes) {}

  static size_t EntryCharge(const ConversationSnapshot& snapshot) {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    constexpr size_t kChunk = SnapshotChunkPool::kChunkBytes;
    constexpr size_t kOverhead = sizeof(float) * kVocab + (64u << 10);
    const size_t raw = snapshot.bytes.size();
    const size_t rows = snapshot.hist.size();
    if (raw > kMax - (kChunk - 1)) return kMax;
    if (rows > kMax / sizeof(int)) return kMax;
    const size_t rounded = Reserve::Round(raw);
    const size_t hist_bytes = rows * sizeof(int);
    if (rounded > kMax - kOverhead) return kMax;
    if (rounded + kOverhead > kMax - hist_bytes) return kMax;
    return Ready::Charge(raw, rows);
  }

  void Insert(const StateTenant& tenant, std::shared_ptr<const ConversationSnapshot> snapshot) {
    if (!snapshot || max_bytes_ == 0 || snapshot->hist.size() < kStateBlockRows) return;
    const size_t bytes = EntryCharge(*snapshot);
    if (bytes == std::numeric_limits<size_t>::max() || bytes > max_bytes_) return;
    // The one allocation comes before the lock. The list nodes then move between lists, so no step can throw and leave
    // entries_ and total_bytes_ apart.
    std::list<Entry> added;
    added.push_back(Entry{tenant, std::move(snapshot), bytes});
    const auto& entry = added.front();
    // Destroy replaced/evicted snapshots outside mutex_ so ~PinnedChunk / hipHostFree never runs under lock.
    std::list<Entry> garbage;
    {
      std::lock_guard lock(mutex_);
      const auto same = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) {
        return e.tenant == tenant && (e.snapshot == entry.snapshot || (e.snapshot->hist.size() == entry.snapshot->hist.size() &&
                                                                       IsTokenPrefix(e.snapshot->hist, entry.snapshot->hist)));
      });
      if (same != entries_.end()) RemoveLocked(same, garbage);
      while (total_bytes_ > max_bytes_ - bytes && !entries_.empty()) RemoveLocked(entries_.begin(), garbage);
      entries_.splice(entries_.end(), added);
      total_bytes_ += bytes;
    }
  }

  // The entry of `tenant` that shares the most whole blocks with `ids` (the newest on a tie), and that number of blocks.
  BaseMatch FindLongestPrefix(std::span<const int> ids, const StateTenant& tenant, size_t min_prefix = kStateBlockRows) {
    if (ids.size() < min_prefix) return {};
    const size_t whole = ids.size() / kStateBlockRows;
    std::lock_guard lock(mutex_);
    auto best = entries_.end();
    size_t blocks = 0;
    // Newest first, so an older entry wins only with one more block. The last token of that block rejects most entries
    // before a compare of the whole prefix.
    for (auto it = entries_.end(); it != entries_.begin() && blocks < whole;) {
      --it;
      const std::span<const int> hist = it->snapshot->hist;
      const size_t next = (blocks + 1) * kStateBlockRows;
      if (it->tenant != tenant || hist.size() < next || hist[next - 1] != ids[next - 1]) continue;
      const size_t shared = SharedBlocks(hist, ids);
      if (shared > blocks && shared * kStateBlockRows >= min_prefix) best = it, blocks = shared;
    }
    if (best == entries_.end()) return {};
    entries_.splice(entries_.end(), entries_, best);
    return {best->snapshot, blocks};
  }

  bool EvictOldest() {
    std::list<Entry> evicted;
    {
      std::lock_guard lock(mutex_);
      if (entries_.empty()) return false;
      RemoveLocked(entries_.begin(), evicted);
    }
    return true;
  }

  void Clear() {
    std::list<Entry> garbage;
    {
      std::lock_guard lock(mutex_);
      garbage.swap(entries_);
      total_bytes_ = 0;
    }
  }

  size_t Size() const {
    std::lock_guard lock(mutex_);
    return entries_.size();
  }

  size_t Bytes() const {
    std::lock_guard lock(mutex_);
    return total_bytes_;
  }

 private:
  struct Entry {
    StateTenant tenant;
    std::shared_ptr<const ConversationSnapshot> snapshot;
    size_t bytes = 0;
  };

  void RemoveLocked(std::list<Entry>::iterator entry, std::list<Entry>& garbage) noexcept {
    total_bytes_ -= entry->bytes;
    garbage.splice(garbage.end(), entries_, entry);
  }

  const size_t max_bytes_;
  mutable std::mutex mutex_;
  std::list<Entry> entries_;  // in the order of last use, the oldest first
  size_t total_bytes_ = 0;
};
}  // namespace crucible::pd
