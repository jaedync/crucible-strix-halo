// Private batch-v1 PD transport. The listener may allocate pinned host chunks, never touch a live sequence.
#pragma once
#include "pd_handoff.h"
#include "pd_wire.h"
#include <charconv>
#include <chrono>
#include <thread>
#include <fstream>
#include <map>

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
};

inline Config LoadConfig(const Options& options) {
  Config c{};
  c.bind = options.bind;
  c.peer = options.peer;
  c.port = options.port;
  c.identity = options.identity;
  c.mtp = options.mtp;
  std::ifstream key(options.key_file, std::ios::binary);
  if (!key.read(reinterpret_cast<char*>(c.key.data()), c.key.size()) || key.get() != EOF || c.key == wire::Hash{})
    throw std::invalid_argument("--pd-key-file must contain exactly 32 bytes of nonzero key material");
  return c;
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

inline void Publish(const Config& cfg, const ServeRequest& r, const ConversationSnapshot& s,
                    uint64_t head, int prefill, int greedy, const std::vector<float>& logits) {
  Check(r, cfg.mtp);
  const int layer = std::any_of(s.qsa_layout.begin(), s.qsa_layout.end(),
                                [](auto layout){ return layout.first == kLayers; });
  CheckPairs(r.spec, r.mtp_prefix, s.hist.size(), s.resume.mpos, s.resume.have_carry, layer, cfg.mtp);
  if (s.hist != r.ids || s.resume.length != s.hist.size() || !s.resume.prompt_only ||
      s.resume.replay || !s.resume.pending_tokens.empty() || logits.size()!=kVocab)
    throw std::runtime_error("PD export requires a settled text prompt");
  auto v = Views(s, head, logits);
  const auto prefix = Prefix(r,s,prefill,cfg.identity);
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
}

struct Ready {
  std::shared_ptr<ConversationSnapshot> snapshot = std::make_shared<ConversationSnapshot>();
  std::shared_ptr<std::vector<float>> logits = std::make_shared<std::vector<float>>(kVocab);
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
  size_t Charge() const {
    const size_t chunk = SnapshotChunkPool::kChunkBytes;
    return ((snapshot->bytes.size()+chunk-1)/chunk)*chunk + logits->size()*sizeof(float)
           + snapshot->hist.size()*sizeof(int);
  }
};

// Only the first complete block can start a reusable causal prefix. If it
// differs, stream all bytes while the producer hashes, without a delta barrier.
// A positive hint still requires the usual per-block digest and final checks.
inline bool MayReuse(std::span<const int> prior, std::span<const int> incoming) {
  return prior.size() >= kStateBlockRows && incoming.size() >= kStateBlockRows &&
         std::equal(prior.begin(), prior.begin() + kStateBlockRows, incoming.begin());
}

class Receiver {
  using Clock = std::chrono::steady_clock;
  const std::string identity_;
  const bool mtp_;
  const int capacity_, prefill_, mtp_capacity_, mtp_slots_;
  const uint64_t head_;
  const std::vector<std::pair<int,int>> layout_;
  const bool pool_;
  const int kv_;
  const size_t budget_;
  std::atomic<bool> cancelled_{false};
  std::mutex mutex_;
  std::condition_variable wake_;
  std::map<std::string,std::shared_ptr<Ready>> staged_;
  std::shared_ptr<Ready> base_;
  std::weak_ptr<Ready> restoring_;  // claimed by the one device worker, no longer in staged_
  std::map<std::string,Clock::time_point> seen_;
  std::unique_ptr<wire::Listener> listener_;
  std::jthread worker_, expiry_;

  std::shared_ptr<Ready> Prepare(const std::vector<char>& h) {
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
    s.hist.resize(n);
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
    std::memcpy(s.hist.data(),p+left-sizeof(int)*n,sizeof(int)*n);
    std::memcpy(item->tenant.data(),p+left-sizeof(int)*n-8-item->tenant.size(),item->tenant.size());
    ServeRequest req;
    req.ids=s.hist;
    req.tenant=item->tenant;
    {
      std::lock_guard lock(mutex_);
      size_t held=base_?base_->Charge():0;
      for (const auto& [k,v]:staged_) if (v!=base_) held+=v->Charge();
      if (auto restoring=restoring_.lock(); restoring && restoring!=base_) held+=restoring->Charge();
      if (held+Reserve::Round(total)+sizeof(float)*kVocab+n*sizeof(int)>budget_)
        throw std::runtime_error("PD staging full");
    }
    s.bytes=SnapshotBytes(total);
    if (Prefix(req,s,prefill_,identity_)!=std::string_view(p,left)) throw std::runtime_error("PD metadata mismatch");
    return item;
  }
  void Loop() {
    while (!cancelled_) {
      std::shared_ptr<Ready> next,held;
      std::string ticket;
      wire::Snapshot base;
      try {
        const auto stats=listener_->Receive([&](const std::string& id,const std::vector<char>& h) {
          if (!ParseTenantHex(id)) throw std::runtime_error("invalid PD ticket");
          ticket=id;
          next=Prepare(h);
          {
            std::lock_guard lock(mutex_);
            if (seen_.contains(ticket)) throw std::runtime_error("duplicate PD ticket");
            held=base_;
          }
          if (held && held->tenant == next->tenant &&
              MayReuse(held->snapshot->hist, next->snapshot->hist)) {
            base=Views(*held->snapshot,head_,*held->logits);
            base.hashes=held->hashes;
            const auto& a = held->snapshot->hist;
            const auto& b = next->snapshot->hist;
            const auto common = std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin();
            base.predicted_blocks = size_t(common) / kStateBlockRows;
          }
          return Views(*next->snapshot,head_,*next->logits);
        },&base,[&](const wire::Stats& received) {
          next->hashes=received.hashes;
          next->expiry=Clock::now()+std::chrono::seconds(60);
          std::lock_guard lock(mutex_);
          seen_.emplace(ticket,next->expiry);
          staged_.emplace(ticket,next);
          base_=next;
        });
        std::fprintf(stderr,"pd_received rows=%zu wire_ms=%.3f elapsed_ms=%.3f\n",
                     next->snapshot->hist.size(),stats.wire_ms,stats.elapsed_ms);
      } catch (const std::exception& ex) {
        if (cancelled_) break;
        std::fprintf(stderr,"pd_receive refused: %s\n",ex.what());
        // Back off on persistent accept failures, such as exhausted file descriptors.
        if (ticket.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
  }
 public:
  Receiver(Config cfg, const SequenceState& seq,int prefill,size_t budget, size_t rows = SIZE_MAX)
      : identity_(cfg.identity), mtp_(cfg.mtp), capacity_(int(std::min(size_t(seq.capacity), rows))),prefill_(prefill),
        mtp_capacity_(seq.mtp_capacity),mtp_slots_(seq.compact_state ? kQsaRawSlots : 0),head_(ConversationStateIO::HeadBytes(seq)),
        layout_(ConversationStateIO::Layout(seq,false)),pool_(ConversationStateIO::StatePoolBf16(seq)),
        kv_(ConversationStateIO::StateKvLayout(seq)),budget_(budget) {
    cfg.cancel=&cancelled_;
    listener_=std::make_unique<wire::Listener>(cfg);
    expiry_=std::jthread([this](std::stop_token stop){
      std::unique_lock lock(mutex_);
      while (!stop.stop_requested() && !cancelled_) {
        wake_.wait_for(lock,std::chrono::seconds(1));
        auto now=Clock::now();
        std::erase_if(staged_,[&](const auto& x){ return x.second->expiry<=now; });
        std::erase_if(seen_,[&](const auto& x){ return x.second<=now; });
        if (base_ && base_->expiry<=now) base_.reset();
      }
    });
    worker_=std::jthread([this]{Loop();});
  }
  ~Receiver() { cancelled_=true; wake_.notify_all(); }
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
      staged_.erase(it);
      return {};
    }
    if (!it->second->Matches(r))
      throw RecoverableOpenError("PD ticket missing or wrong prompt");
    auto item=std::move(it->second);
    staged_.erase(it);
    restoring_=item;
    return item;
  }
};
}  // namespace crucible::pd
