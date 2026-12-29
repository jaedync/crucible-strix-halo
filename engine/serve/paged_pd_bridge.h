// Native PD on the unified paged KV pool: PagedPdBridgeT, and its hooks for BatchSession.
#pragma once
#include "../runtime/qwen4_kv_pool.h"
#include "batch_mtp_history.h"
#include "batch_mtp_slots.h"
#include "batch_session_hooks.h"
#include "pd_native.h"
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// Bridges native PD (--pd-native send/recv) onto the unified dynamic paged KV pool when use_paged_kv is active.
// Invariants:
// - pd::Receiver's background thread never touches QsaUnifiedKvController, KvPagePool, or HIP.
// - All 64-token page scatter/gather runs single-threaded on the engine loop (default HIP stream).
// - Host staging budget (pd_reserve_.bytes) is coordinated with QsaUnifiedKvController::reserve_bytes
//   and SnapshotChunkPool::SetPinnedLimit.
template <class E>
class PagedPdBridgeT {
 public:
  PagedPdBridgeT(E& engine, crucible::QsaUnifiedKvController& kv_pool, size_t budget,
                const crucible::pd::Options& pd)
      : engine_(engine),
        kv_pool_(kv_pool),
        pd_(pd),
        pd_reserve_(crucible::pd::Reserve::For(engine.ActiveSequence(), budget, pd.role == "recv", pd)),
        rows_(engine.PrefillRows() > 0 ? engine.PrefillRows() : kMaxRows),
        stk_(Zeros<float>(size_t(kMaxRows + 1) * kWide)),
        carry_(Zeros<float>(kWide)),
        base_cache_(pd.role == "recv" ? pd_reserve_.bytes / 2 : 0) {
    crucible::SnapshotChunkPool::Instance().SetPinnedLimit(pd_reserve_.pinned);
    if (pd_reserve_.bytes) {
      std::fprintf(stderr, "pd_reserve rows=%zu budget=%zu pinned=%zu cache=0\n",
                   pd_reserve_.rows, pd_reserve_.bytes, pd_reserve_.pinned);
    }
  }
  ~PagedPdBridgeT() {
    crucible::SnapshotChunkPool::Instance().StopReserve();
    receiver_.reset();
    base_cache_.Clear();
  }
  PagedPdBridgeT(const PagedPdBridgeT&) = delete;
  PagedPdBridgeT& operator=(const PagedPdBridgeT&) = delete;

  void SetMtp(BatchMtpSlots* mtp) { mtp_ = mtp; }
  const crucible::pd::Reserve& Reserve() const noexcept { return pd_reserve_; }

  crucible::BatchCacheHooks Hooks() {
    crucible::BatchCacheHooks hooks;
    auto load_pd_cfg = [&] {
      auto cfg = crucible::pd::LoadConfig(pd_);
      if constexpr (requires { engine_.PeftLoraSha256(); }) cfg.lora_sha256 = engine_.PeftLoraSha256();
      return cfg;
    };
    if (pd_.role == "recv") {
      // Receiver's background thread reads only base_cache_ (immutable ConversationSnapshots
      // recorded on the engine loop after RestorePaged) and never touches KvPagePool or HIP.
      receiver_ = std::make_unique<crucible::pd::Receiver>(
          load_pd_cfg(), engine_.ActiveSequence(), rows_, pd_reserve_.bytes, pd_reserve_.rows,
          [this](std::span<const int> ids, const crucible::StateTenant& tenant) {
            return base_cache_.FindLongestPrefix(ids, tenant, crucible::kStateBlockRows);
          });
      hooks.pd_reserve = [this](const std::string& ticket, size_t rows, bool mtp) {
        if (receiver_->ReserveTicket(ticket, rows, mtp)) return true;
        while (true) {
          const size_t deficit = receiver_->ReserveDeficit(rows, mtp);
          if (deficit == 0) return receiver_->ReserveTicket(ticket, rows, mtp);
          if (base_cache_.Bytes() < deficit) return false;
          if (!base_cache_.EvictOldest()) return false;
          if (receiver_->ReserveTicket(ticket, rows, mtp)) return true;
        }
      };
      hooks.pd_cancel = [this](const std::string& ticket) { receiver_->Cancel(ticket); };
    } else if (pd_.role == "send") {
      sender_ = load_pd_cfg();
    }
    hooks.pd_claim = [this](const crucible::ServeRequest& r) -> crucible::BatchCacheHooks::PdRestore {
      if (receiver_ && r.pd_ticket.empty()) return {};
      if (r.ids.size() > pd_reserve_.rows)
        throw crucible::RecoverableOpenError("PD prompt exceeds reserved capacity");
      if (r.pd_ticket.empty() || (receiver_ && r.cache_control != "refresh"))
        throw crucible::RecoverableOpenError("PD requires a ticket and receiver refresh");
      try {
        crucible::pd::Check(r, pd_.mtp, pd_.sampled);
      } catch (const std::exception& ex) {
        throw crucible::RecoverableOpenError(ex.what());
      }
      if (r.spec) {
        if (!mtp_) throw crucible::RecoverableOpenError("PD speculation requires native MTP");
        if (!crucible::PdMtpWarmupFits(r, engine_.StreamMtpRows(0)) || !mtp_->CanPairPd(0, r))
          throw crucible::RecoverableOpenError("PD prompt MTP warmup exceeds slot MTP capacity");
      }
      if (receiver_) {
        auto item = receiver_->Claim(r);
        if (!item) return {};
        if (r.spec && !crucible::PdPromptHistory(r, item->snapshot->resume))
          throw crucible::RecoverableOpenError("PD prompt has incompatible MTP history");
        return [this, item = std::move(item)](const crucible::ServeRequest& request) {
          return Restore(request, item);
        };
      }
      return {};
    };
    if (sender_) {
      crucible::pd::InstallExport(hooks, *sender_, [this](uint64_t id, const crucible::ServeRequest& r,
                                                          int greedy, std::vector<float> logits) {
        auto& seq = engine_.ActiveSequence();
        const int slot = Slot();
        crucible::ConversationResume resume;
        resume.length = r.ids.size();
        resume.prompt_only = true;
        float* carry = carry_.get();
        if (r.spec) {
          const auto paired = mtp_->Paired(id, slot, resume.length);
          resume.have_carry = true;
          resume.mpos = paired.Mpos();
          carry = mtp_->Carry(slot);
        }
        const double start = crucible::GenerationNow();
        const auto snapshot = ConversationStateIO::SavePaged(engine_, seq, kv_pool_, slot, resume, stk_.get(), carry);
        const double saved = crucible::GenerationNow();
        std::fprintf(stderr, "pd_export rows=%zu save_ms=%.3f\n", r.ids.size(), (saved - start) * 1000);
        return [cfg = *sender_, r, snapshot, head = ConversationStateIO::HeadBytes(seq), rows = rows_,
                greedy, logits = std::move(logits)] {
          crucible::pd::Publish(cfg, r, *snapshot, head, rows, greedy, logits);
        };
      });
    }
    return hooks;
  }

 private:
  int Slot() const { return engine_.ActiveStream(); }

  crucible::BatchRestore Restore(const crucible::ServeRequest& r, const std::shared_ptr<crucible::pd::Ready>& item) {
    const int slot = Slot();
    if (mtp_) mtp_->Restored(slot, std::nullopt);
    crucible::BatchRestore hit{r.ids.size()};
    hit.tier = crucible::BatchCacheTier::Host;
    hit.pd_outputs = std::make_shared<const crucible::PromptOutputs>(
        crucible::PromptOutputs{item->greedy, item->logits, r.spec > 0});
    const double start = crucible::GenerationNow();
    if (r.spec) {
      const auto held = crucible::PdPromptHistory(r, item->snapshot->resume);
      ConversationStateIO::RestorePaged(engine_, engine_.ActiveSequence(), kv_pool_, slot, *item->snapshot,
                                        mtp_->Stacks(slot), mtp_->Carry(slot));
      mtp_->Restored(slot, held);
    } else {
      ConversationStateIO::RestorePaged(engine_, engine_.ActiveSequence(), kv_pool_, slot, *item->snapshot,
                                        stk_.get(), carry_.get());
    }
    base_cache_.Insert(r.tenant, item->snapshot);
    std::fprintf(stderr, "PD restore rows=%zu ms=%.6f\n", r.ids.size(),
                 (crucible::GenerationNow() - start) * 1000);
    return hit;
  }

  E& engine_;
  crucible::QsaUnifiedKvController& kv_pool_;
  crucible::pd::Options pd_;
  crucible::pd::Reserve pd_reserve_;
  int rows_ = 0;
  BatchMtpSlots* mtp_ = nullptr;
  struct FreeDevice {
    void operator()(float* buffer) const noexcept { HIP_OK_CLEANUP(hipFree(buffer)); }
  };
  std::unique_ptr<float, FreeDevice> stk_;
  std::unique_ptr<float, FreeDevice> carry_;
  crucible::pd::BaseCache base_cache_;
  std::unique_ptr<crucible::pd::Receiver> receiver_;
  std::optional<crucible::pd::Config> sender_;
};
