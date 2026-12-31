// Included inside Engine. Independent rows share projections, never temporal state.
 public:
  void ConfigureServeStreams(int count, uint64_t unused_cache_budget = 0, int short_count = 0, int short_ctx = 0) {
    CheckServeStreams(count, short_count, short_ctx);
    if (paged_kv_) {
      while (int(sequences_.size()) < count) AddSequence(ctx_);
      return;
    }
    const AdmissionMemory memory = ServeAdmission(count, unused_cache_budget, short_count, short_ctx);
    const auto try_setting = ServeTrial(short_count, short_ctx);
    const auto error = BatchAdmissionError(memory, try_setting);
    if (!error.empty()) throw crucible::AdmissionRefused(serve_fit_note_ + error);
    // Existing slots keep the full context; short slots are always new, so they come last.
    if (short_count && int(sequences_.size()) > count - short_count)
      throw std::logic_error("short slots must be allocated after the full-context slots");
    ConfigureStreams(count - short_count);
    std::vector<DeviceSpan> spans;
    while (int(sequences_.size()) < count) {
      AddSequence(SlotContext(int(sequences_.size()), count, short_count, short_ctx));
      const auto added_spans = sequences_.back()->Spans();
      spans.insert(spans.end(), added_spans.begin(), added_spans.end());
    }
    const auto pool_spans = EnsureLoopBankPool();
    spans.insert(spans.end(), pool_spans.begin(), pool_spans.end());
    const char* warmup = crucible::SwitchText("CRUCIBLE_WARMUP");
    if (!spans.empty() && (!warmup || std::string(warmup) != "0")) WarmDeviceBuffers(spans);
  }

  // The native RoPE positions. A --ctx above it is a YaRN layout (the server sets the YaRN word from --ctx), so the fit
  // keeps --ctx above it: a lower --ctx would turn YaRN off without a word.
  static constexpr int kFitPlainContext = kNativeCtx;

  // Memory stage 2 (batch_admission.h FitServeLayout): the layout that fits the free memory now. It runs once, after
  // the weights and slot 0 exist and before ConfigureServeStreams, which then checks the fitted layout again. A
  // layout that cannot be fitted is the refusal of the requested one, with the reason of the fit.
  crucible::FitLayout FitServeLayout(int count, uint64_t cache_budget, int short_count, int short_ctx) {
    CheckServeStreams(count, short_count, short_ctx);
    if (sequences_.size() != 1) throw std::logic_error("the memory fit runs before the serve slots exist");
    const AdmissionMemory memory = ServeAdmission(count, cache_budget, short_count, short_ctx);
    const auto try_setting = ServeTrial(short_count, short_ctx);
    crucible::FitLimits limits;
    limits.min_streams = short_count + 1;
    limits.floor_context = ctx_ > kFitPlainContext ? kFitPlainContext : 0;
    crucible::FitLayout layout = crucible::FitServeLayout(memory, try_setting, limits);
    if (layout.step == crucible::FitStep::kRefused)
      throw crucible::AdmissionRefused(BatchAdmissionError(memory, try_setting) + "\n" + layout.reason);
    return layout;
  }

  // The fit's step 3: slot 0 again at a lower --ctx, as the constructor allocates it for that --ctx. The new slot 0 is
  // all zeros, as a slot that no request has used (slots 1 to N-1 of a fresh start). It is not the slot that the
  // warm-up left (SequenceState::Reset keeps its KV rows), which has no token effect under the batching invariance.
  // State that keeps the old --ctx, with no token effect: the QSA score scratch (its row stride follows ctx_ at each
  // call, QArgs), the prefill QSA selection scratch (used only above kQsaCandidates blocks) and the stderr lines of the
  // constructor. A new allocation of them would take memory exactly when memory is short.
  void FitContext(int context, int mtp_rows) {
    if (sequences_.size() != 1 || sequence_ != sequences_[0].get() || !sequence_->hist.empty() || context < 1 ||
        context >= ctx_)
      throw std::logic_error("the memory fit lowers --ctx only before the serve slots exist");
    CheckRopeContext(context, rope_, "context");
    const auto old_spans = sequence_->Spans();
    std::erase_if(buffers_, [&](const DeviceSpan& span) {
      return std::any_of(old_spans.begin(), old_spans.end(),
                         [&](const DeviceSpan& old) { return old.pointer == span.pointer; });
    });
    sequence_ = nullptr;
    gdn_deferred_.clear();
    sequences_.clear();
    ctx_ = context;
    mtp_rows_ = mtp_rows;
    AddSequence();
    sequence_ = sequences_[0].get();
    const char* warmup = crucible::SwitchText("CRUCIBLE_WARMUP");
    if (!warmup || std::string(warmup) != "0") WarmDeviceBuffers(sequence_->Spans());
  }

  // After FitContext: the fit's free memory for the --ctx step was a formula. Measure again and give the cache budget
  // what the measure holds, with kFitMargin kept free (batch_admission.h FitCacheAgain). nullopt: the measure cannot
  // hold the fitted layout; the caller keeps the fitted budget and the check decides.
  std::optional<uint64_t> FitCacheAfterContext(int count, uint64_t requested_cache, uint64_t fitted_cache,
                                               int short_count, int short_ctx) {
    const AdmissionMemory memory = ServeAdmission(count, fitted_cache, short_count, short_ctx);
    return crucible::FitCacheAgain(std::min(memory.host_free, memory.device_free), memory.new_states_bytes,
                                   requested_cache);
  }
  // The first line of a refusal in ConfigureServeStreams after a fit (FitRefusalNote); empty without a fit.
  void SetServeFitNote(std::string note) { serve_fit_note_ = std::move(note); }

  // Batch serve allocates every compact MTP cache at startup, inside the admitted budget.
  // A lazy promotion at the first speculative request could fail on memory, so that
  // request's result would depend on load. Probes that test lazy promotion skip this call.
  // caller: kSerialServe or kBatchedServe, for the refusal text (each names only its own options).
  void EnsureServeMtpCaches(crucible::MtpCacheCaller caller) {
    for (auto& state : sequences_) EnsureMtpCache(*state, 0, caller);
  }

  int StreamCapacity(int stream) const { return sequences_.at(size_t(stream))->capacity; }
  // Positions of a slot's MTP cache: the bound of every MTP position that a draft step writes.
  int StreamMtpRows(int stream) const { return sequences_.at(size_t(stream))->mtp_capacity; }

  int SlotContext(int slot, int count, int short_count, int short_ctx) const {
    // Short slots keep kMaxRows of headroom: a speculative window may verify rows past the admitted context,
    // and serial generation bounds those rows only by the full context.
    return slot < count - short_count ? ctx_ : short_ctx + kMaxRows;
  }

  void ConfigureStreams(int count) {
    if (count < 1 || count > kMaxStreams) {
      std::fprintf(stderr, "stream count must be in [1, %d]\n", kMaxStreams);
      std::exit(2);
    }
    const size_t extra = count > (int)sequences_.size() ? count - sequences_.size() : 0;
    size_t free, total;
    HIP_OK(hipMemGetInfo(&free, &total));
    // The measured R=1..8 plan sweep adds about 437 MB after engine construction.
    constexpr size_t kPlanReserveBytes = 512ull << 20;
    if (extra && (free <= kPlanReserveBytes || extra > (free - kPlanReserveBytes) / SequenceState::ServeBytes(ctx_, compact_state_, mtp_rows_, SlotLoopExtraGdn(), SlotLoopExtraQsa(), qsa_pool_bf16_, qsa_kv_layout_))) {
      std::fprintf(stderr, "not enough device memory for stream state; reduce --streams or --ctx\n");
      std::exit(2);
    }
    std::vector<DeviceSpan> added;
    while ((int)sequences_.size() < count) {
      AddSequence();
      const auto spans = sequences_.back()->Spans();
      added.insert(added.end(), spans.begin(), spans.end());
    }
    const char* warmup = crucible::SwitchText("CRUCIBLE_WARMUP");
    if (!added.empty() && (!warmup || std::string(warmup) != "0")) WarmDeviceBuffers(added);
  }

  // The stream of the last SelectStream (batched serve keeps the MTP pair buffers for each stream).
  int ActiveStream() const {
    for (size_t stream = 0; stream < sequences_.size(); ++stream)
      if (sequences_[stream].get() == sequence_) return int(stream);
    return -1;
  }

  void SelectStream(int stream) {
    if (stream < 0 || size_t(stream) >= sequences_.size()) {
      std::fprintf(stderr, "stream ID is out of range\n");
      std::exit(2);
    }
    sequence_ = sequences_[stream].get();
  }

  std::vector<int> ForwardBatch(const std::vector<int>& tokens, const std::vector<int>& streams,
                                const std::string& dump = "") {
    InPrefillScope decode_scope(in_prefill_, false);
    pass_wait_.Begin(false);
    if (loop_request_ && streams.size() > 1) {
      CheckBatch(tokens, streams);
      const int mode0 = StreamLoop(streams[0]);
      bool mixed = false;
      for (size_t i = 1; i < streams.size(); ++i)
        if (StreamLoop(streams[i]) != mode0) { mixed = true; break; }
      if (mixed) {
        EnsureLoopMixStaging();
        std::vector<int> out(tokens.size(), -1);
        std::vector<DeepConfReadout::SavedRow> scores(confidence_ ? tokens.size() : 0);
        std::map<int, std::vector<size_t>> groups;
        for (size_t i = 0; i < streams.size(); ++i) groups[StreamLoop(streams[i])].push_back(i);
        for (const auto& [mode, idxs] : groups) {
          std::vector<int> sub_t, sub_s;
          sub_t.reserve(idxs.size()); sub_s.reserve(idxs.size());
          for (size_t idx : idxs) { sub_t.push_back(tokens[idx]); sub_s.push_back(streams[idx]); }
          const auto sub_out = ForwardBatch(sub_t, sub_s, dump);
          EnsureFullTargetLogits();
          for (size_t k = 0; k < idxs.size(); ++k) {
            const size_t dst = idxs[k];
            out[dst] = sub_out[k];
            if (confidence_) confidence_->Save(scores, k, dst, 1);
            HIP_OK(hipMemcpyAsync(loop_mix_h_ + dst * kWide, H_ + k * kWide,
                                  sizeof(float) * kWide, hipMemcpyDeviceToDevice, 0));
            HIP_OK(hipMemcpyAsync(loop_mix_logits_ + dst * kVocab, logits_ + k * kVocab,
                                  sizeof(float) * kVocab, hipMemcpyDeviceToDevice, 0));
          }
        }
        HIP_OK(hipMemcpyAsync(H_, loop_mix_h_, sizeof(float) * tokens.size() * kWide, hipMemcpyDeviceToDevice, 0));
        HIP_OK(hipMemcpyAsync(logits_, loop_mix_logits_, sizeof(float) * tokens.size() * kVocab, hipMemcpyDeviceToDevice, 0));
        HIP_OK(hipStreamSynchronize(0));
        if (confidence_) confidence_->Restore(scores);
        return out;
      }
    }
    CheckBatch(tokens, streams);
    for (const int stream : streams) CheckRopeRows(sequences_[stream]->hist.size(), 1, sequences_[stream]->rope_mode);
    SettlePleSide();
    for (const int stream : streams) MaterializeGdn(*sequences_[stream]);
    const int R = (int)tokens.size();
    const Plans& P = PlansFor(R);
    // Host inputs must live through Head's blocking copy, including a future pinned upload path.
    const BatchHostInputs inputs(tokens, PrepareBatch(tokens, streams));
    // Serial and batched decode run here. Head stops the lookahead; it was never started on this path, so R = 1 HC
    // reads were cold. The prefetch only reads: tokens do not change.
    lookahead_.Start(P.policy);
    host_tokens_.CopyTo(tok_, inputs.tokens().data(), inputs.tokens().size());
    host_rows_.CopyTo(rows_, inputs.rows().data(), inputs.rows().size());
    PleRowsUploaded(host_rows_.data(), (int)inputs.rows().size());
    batch_streams_ = streams;
    profile_scope_ = "batch:";
    Mark("start");
    EmbedKernel<<<dim3(kHidden / 256, R), 256>>>(m_.embed, tok_, H_);
    Mark("embed");
    Dump(dump, 0, R);
    LoopPassScope loop_scope(loop_active_passes_, loop_pass_, streams.empty() ? 0 : StreamLoop(streams[0]));
    RunActiveTrunk(R, H_, kWide,
                   [&](int) { Ple(R, 0); Mark("ple"); },
                   [&](int l) { Block(l, m_.L[l], P.L[l], R, 0, 0, R); },
                   [&](int l) {
                     Dump(dump, l + 1, R);
                   });
#ifdef QWEN4_MODEL_TARGET
    if (dflash2_) {
      for (int r = 0; r < R; ++r)
        dflash2_->CommitContext(streams[r], int(sequences_[streams[r]]->hist.size()) - 1, 1, r);
    }
#endif
    auto out = Head(m_.final_hc, P, R);
    batch_streams_.clear();
    return out;
  }

 private:
  std::string serve_fit_note_;
  void CheckServeStreams(int count, int short_count, int short_ctx) const {
    if (count < 1 || count > kMaxStreams) throw std::invalid_argument("batch streams must be in [1,16]");
    if (short_count < 0 || short_count >= count || (short_count && (short_ctx < 1 || short_ctx >= ctx_)))
      throw std::invalid_argument("short streams need 1..streams-1 slots and a short context below --ctx");
  }
  // The admission inputs of a setting, measured now: free host and device memory, and the state of each slot.
  AdmissionMemory ServeAdmission(int count, uint64_t unused_cache_budget, int short_count, int short_ctx) {
    const auto host_available = AvailableHostMemoryForStart();
    if (!host_available) throw std::runtime_error("cannot read available host memory; batch admission is disabled");
    size_t device_free, device_total;
    HIP_OK(hipMemGetInfo(&device_free, &device_total));
    uint64_t added = 0, slots_state = 0, allocated = 0, first_slot = 0;
    std::vector<int> contexts;
    for (int slot = 0; slot < count; ++slot) contexts.push_back(SlotContext(slot, count, short_count, short_ctx));
    for (int slot = 0; slot < count; ++slot) {
      const uint64_t bytes = SequenceState::ServeBytes(contexts[size_t(slot)], compact_state_, mtp_rows_, SlotLoopExtraGdn(), SlotLoopExtraQsa(), qsa_pool_bf16_, qsa_kv_layout_);
      slots_state += bytes;
      if (slot < int(sequences_.size())) {
        // An existing compact slot may still lack its MTP cache, so it holds less than its whole state.
        const auto& state = *sequences_[size_t(slot)];
        const uint64_t missing =
            MissingMtpCacheBytes(state.mtp_capacity, state.compact_state, state.qc.contains(kLayers), qsa_pool_bf16_, qsa_kv_layout_);
        allocated += bytes - missing;
        first_slot = bytes - missing;  // every existing slot is slot 0 here: ConfigureServeStreams runs once
        added += missing;
      } else {
        added += bytes;
      }
    }
    const uint64_t loop_pool_bytes = LoopPoolBytes(ctx_);
    slots_state += loop_pool_bytes;
    if (loop_banks_.empty()) added += loop_pool_bytes;
    else allocated += loop_pool_bytes;
    added += VisionReserveBytes(contexts);  // zero without --vision
    AdmissionMemory memory;
    memory.host_free = *host_available;
    memory.device_free = device_free;
    memory.states_bytes = slots_state;
    memory.allocated_bytes = allocated;
    memory.first_slot_bytes = first_slot;
    memory.new_states_bytes = added;
    memory.cache_budget = unused_cache_budget;
    memory.streams = count;
    memory.context = ctx_;
    return memory;
  }
  // A fresh start at a suggested setting, charged by the same code: slot 0 before the check, the other slots, the
  // vision reserve and slot 0's missing MTP cache after it. The user keeps every other option, so a candidate must
  // satisfy the server's rule for short streams (0 < --short-ctx < --ctx and --short-streams below --streams); a
  // short slot keeps kMaxRows rows above --short-ctx, which can be more than the candidate's full context.
  AdmissionTry ServeTrial(int short_count, int short_ctx) {
    return [this, short_count, short_ctx](int streams, int context) -> AdmissionCharge {
      AdmissionCharge charge;
      if (streams < 1 || (short_count > 0 && (short_count >= streams || short_ctx < 1 || short_ctx >= context))) {
        charge.allowed = false;
        return charge;
      }
      std::vector<int> slot_contexts;
      for (int slot = 0; slot < streams; ++slot)
        slot_contexts.push_back(slot < streams - short_count ? context : short_ctx + kMaxRows);
      for (const int slot_context : slot_contexts)
        charge.states_bytes += SequenceState::ServeBytes(slot_context, compact_state_, mtp_rows_, SlotLoopExtraGdn(), SlotLoopExtraQsa(), qsa_pool_bf16_, qsa_kv_layout_);
      charge.first_slot_bytes = SequenceState::ServeBytes(slot_contexts[0], compact_state_, mtp_rows_, SlotLoopExtraGdn(), SlotLoopExtraQsa(), qsa_pool_bf16_, qsa_kv_layout_) -
          MissingMtpCacheBytes(SequenceState::MtpCapacity(slot_contexts[0], mtp_rows_), compact_state_, false, qsa_pool_bf16_, qsa_kv_layout_);
      for (size_t slot = 1; slot < slot_contexts.size(); ++slot)
        charge.new_states_bytes += SequenceState::ServeBytes(slot_contexts[slot], compact_state_, mtp_rows_, SlotLoopExtraGdn(), SlotLoopExtraQsa(), qsa_pool_bf16_, qsa_kv_layout_);
      const uint64_t loop_pool_bytes = LoopPoolBytes(context);
      charge.states_bytes += loop_pool_bytes;
      charge.new_states_bytes += loop_pool_bytes;
      charge.new_states_bytes += MissingMtpCacheBytes(
          SequenceState::MtpCapacity(slot_contexts[0], mtp_rows_), compact_state_, false, qsa_pool_bf16_, qsa_kv_layout_);
      charge.new_states_bytes += VisionReserveBytes(slot_contexts);
      return charge;
    };
  }
  void CheckBatch(const std::vector<int>& tokens, const std::vector<int>& streams) const {
    std::vector<size_t> lengths;
    std::vector<int> capacities;
    for (size_t s = 0; s < sequences_.size(); ++s) {
      lengths.push_back(sequences_[s]->hist.size());
      capacities.push_back(sequences_[s]->EffectiveCapacity(StreamLoop(int(s))));
    }
    const std::string error = BatchError(streams, tokens, lengths, capacities, kMaxStreams, kVocab);
    if (!error.empty()) {
      std::fprintf(stderr, "%s\n", error.c_str());
      std::exit(2);
    }
    // Validate every prefix on a copy first. A bad stream cannot partially advance its peers.
    for (int s : streams) {
      auto prefix = sequences_[s]->retained;
      const std::string state_error = prefix.Forward(1, 0, 1);
      if (!state_error.empty()) {
        std::fprintf(stderr, "batch requires committed stream state: %s\n", state_error.c_str());
        std::exit(2);
      }
    }
  }

  std::vector<int64_t> PrepareBatch(const std::vector<int>& tokens, const std::vector<int>& streams) {
    SequenceState* saved = sequence_;
    std::vector<int64_t> rows;
    for (size_t r = 0; r < tokens.size(); ++r) {
      sequence_ = sequences_[streams[r]].get();
      const int pos = (int)sequence_->hist.size();
      sequence_->retained.Forward(1, 0, 1);
      sequence_->hist.push_back(tokens[r]);
      const auto one = PleRows(pos, 1);
      rows.insert(rows.end(), one.begin(), one.end());
    }
    sequence_ = saved;
    return rows;
  }

  GdnArgs GdnRow(int li, const Layer& L, const LayerGroups& G, int R, int pos0,
                 int replay, int commit, SequenceState& state, int row) {
    const int sli = StateLayer(li);
    GdnArgs a{qkv_ + (size_t)row * kGdnQkvWidth, z_ + (size_t)row * kGdnValueWidth, x_ + (size_t)row * kHidden,
              L.gdn.ab, L.gdn.conv, L.gdn.A_log, L.gdn.dt_bias, L.gdn.gamma,
              state.ghist.at(sli), state.gstate.at(sli), L.gdn.out.suh,
              G.a_out.jobs[0].xh + (size_t)row * kGdnValueWidth, state.gpend.at(sli), pos0, R, replay, commit};
    if (gdn_ab_delta_) a.ab_delta = gdn_ab_delta_ + (size_t)row * (2 * kGdnHeads);
    return a;
  }

  void BatchAttentionCore(int li, const Layer& L, const LayerGroups& G, int R) {
    // Independent states use temporal R=1, one launch per request.
    for (int row = 0; row < R; ++row) {
      SequenceState& state = *sequences_[batch_streams_[row]];
      AttentionCore(li, L, G, 1, (int)state.hist.size() - 1, 0, 1, state, row);
    }
  }

  QsaArgs QsaRow(int li, const Layer& L, const LayerGroups& G, int R, int pos0, SequenceState& state, int row) {
    const int sli = StateLayer(li);
    QsaArgs a = QArgs(L.qsa, state.qc.at(sli), G.a_out.jobs[0].xh + (size_t)row * kQsaOutWidth, R, pos0, state);
    a.q += (size_t)row * kQsaQWidth;
    a.k += (size_t)row * kQsaKvWidth;
    a.v += (size_t)row * kQsaKvWidth;
    a.idx += (size_t)row * kQsaIdxWidth;
    a.scores += (size_t)row * a.sstride;
    a.sel += row * kSelBlocks;
    a.nsel += row;
    return a;
  }

  void QsaCoreOneRow(int li, const QsaArgs& a) {
#ifdef CRUCIBLE_QSA_TRACE
    QsaTrace(li, 0);
#endif
    const int kvl = a.c.kv_layout;
    if (kvl == kQsaKvLayoutQ8Q4_1) {
      if (a.c.pool_bf16) QsaPrepKernel<QsaArgs, 0, true, true, true, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, 1), 256>>>(a);
      else QsaPrepKernel<QsaArgs, 0, true, true, false, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, 1), 256>>>(a);
    } else if (kvl == kQsaKvLayoutQ8) {
      if (a.c.pool_bf16) QsaPrepKernel<QsaArgs, 0, true, true, true, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, 1), 256>>>(a);
      else QsaPrepKernel<QsaArgs, 0, true, true, false, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, 1), 256>>>(a);
    } else {
      if (a.c.pool_bf16) QsaPrepKernel<QsaArgs, 0, true, true, true, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, 1), 256>>>(a);
      else QsaPrepKernel<QsaArgs, 0, true, true, false, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, 1), 256>>>(a);
    }
    LaunchQsaRetainRaw(a);
#ifdef CRUCIBLE_QSA_TRACE
    QsaTrace(li, 1);
#endif
    if ((a.pos0 + 1) / 4 > kSelBlocks) LaunchQsaSelect(a, qsa_scratch_);
#ifdef CRUCIBLE_QSA_TRACE
    QsaTrace(li, 2);
#endif
    if (kvl == kQsaKvLayoutQ8Q4_1)
      QsaAttnTailKernel<kQsaKvLayoutQ8Q4_1><<<dim3(kKvHeads, 1, kQsaSplits), kQsaGqa * 32>>>(a, qsa_scratch_, qsa_sync_);
    else if (kvl == kQsaKvLayoutQ8)
      QsaAttnTailKernel<kQsaKvLayoutQ8><<<dim3(kKvHeads, 1, kQsaSplits), kQsaGqa * 32>>>(a, qsa_scratch_, qsa_sync_);
    else
      QsaAttnTailKernel<kQsaKvLayoutFp16><<<dim3(kKvHeads, 1, kQsaSplits), kQsaGqa * 32>>>(a, qsa_scratch_, qsa_sync_);
#ifdef CRUCIBLE_QSA_TRACE
    QsaTrace(li, 3);
#endif
    if (!warming_) CaptureQsa(a, li);
  }

  void AttentionCore(int li, const Layer& L, const LayerGroups& G, int R, int pos0,
                     int replay, int commit, SequenceState& state, int row) {
    if (L.attn) {
      const QsaArgs a = QsaRow(li, L, G, R, pos0, state, row);
      if (R == 1) {
        QsaCoreOneRow(li, a);
        return;
      }
#ifdef CRUCIBLE_QSA_TRACE
      QsaTrace(li, 0);
#endif
      if (a.c.kv_layout == kQsaKvLayoutQ8Q4_1)
        QsaPrepKernel<QsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, R), 256>>>(a);
      else if (a.c.kv_layout == kQsaKvLayoutQ8)
        QsaPrepKernel<QsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, R), 256>>>(a);
      else
        QsaPrepKernel<QsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, R), 256>>>(a);
      if (a.c.pool_bf16) QsaPoolKernel<QsaArgs, true><<<1, 256>>>(a);
      else QsaPoolKernel<QsaArgs, false><<<1, 256>>>(a);
      if (!in_prefill_ && batch_streams_.empty() && R > kQsaRawRingSafeRows && a.c.raw_slots > 0) {
        const size_t slot = side_qsa_sli_.size();
        const size_t layer_stride = size_t(kQsaRawSideRows) * kIdxDim;
        EnsureQsaRawSide(slot + 1);
        side_qsa_sli_.push_back(StateLayer(li));
        LaunchQsaRetainRawSpan(a, qsa_raw_side_ + slot * layer_stride);
      } else {
        LaunchQsaRetainRaw(a);
      }
#ifdef CRUCIBLE_QSA_TRACE
      QsaTrace(li, 1);
#endif
      LaunchQsaSelect(a, qsa_scratch_);
#ifdef CRUCIBLE_QSA_TRACE
      QsaTrace(li, 2);
#endif
      LaunchQsaAttn(a, qsa_scratch_);
#ifdef CRUCIBLE_QSA_TRACE
      QsaTrace(li, 3);
#endif
      if (!warming_) CaptureQsa(a, li);
    } else {
      GdnArgs ga = GdnRow(li, L, G, R, pos0, replay, commit, state, row);
      if (!in_prefill_ && batch_streams_.empty() && R > kGdnRingSafeRows) {
        const size_t slot = side_gdn_sli_.size();
        const size_t layer_stride = size_t(kGdnSideRows) * kGdnQkvWidth;
        EnsureGdnSide(slot + 1);
        ga.hist_side = gdn_side_ + slot * layer_stride;
        side_gdn_sli_.push_back(StateLayer(li));
      }
      // Single-row decode and 48-head Flash-Next spans keep the unsplit core to avoid
      // cross-block reduction and LDS wave-cap overflow; 32-head Qwen4 spans split verify.
      if (!NumericsExact() && !ga.ab_delta && PreferSplitGdnVerify(1, ga.R, ga.replay + ga.R)) {
        GdnSplitScratch sc = gdn_split_;
        sc.xh_base = ga.xh_out;
        if (WidePend(ga.R, ga.replay))
          LaunchGdnVerifySplit(GdnSpanArgs{ga}, 1, ga.R, ga.replay + ga.R, G.state_cache, sc, 0, gdn_state_bf16_);
        else
          LaunchGdnVerifySplit(ga, 1, ga.R, ga.replay + ga.R, G.state_cache, sc, 0, gdn_state_bf16_);
        return;
      }
      LaunchGdnCore(ga, G.state_cache, 0, gdn_state_bf16_);
    }
  }

 public:
  void LoadPeftLora(const crucible::PeftLoraHost& host) {
    if (host.Valid()) {
      const crucible::PeftLoraGeometry expected = crucible::PeftLoraGeometry::FromCompileTarget();
      if (!(host.geom == expected)) {
        throw std::invalid_argument("peft lora: adapter geometry does not match compiled engine target");
      }
      if (host.trunk.size() != static_cast<size_t>(kLayers) * crucible::kPeftLoraTrunkTargetCount) {
        throw std::invalid_argument("peft lora: trunk slot count does not match compiled engine layer count");
      }
    }
    const bool had_exl3_sh_fallback = peft_any_exl3_sh_fallback_;
    if (HasPeftGpuResources() || HasPeftSharedFallbackPlans()) HIP_OK(hipDeviceSynchronize());
    ClearPeftSharedFallbackPlans();
    peft_lora_.Free();
    FreePeftScratch();
    if (had_exl3_sh_fallback) FreePrefillPlans(false);
#ifdef QWEN4_MODEL_TARGET
    draft_graph_.Clear();
#endif
    if (!host.Valid()) return;
    const int max_pf_rows = std::max(kPackedRows, pf_room_rows_);
    // pf_prompt_stacks_ (prefill_rows_ * kWide floats) is dead during Prefill/PrefillBatch trunk execution
    // and only written via CopyPrefillStacks after trunk return; reuse it for bulk prefill mid scratch while
    // keeping kPackedRows (32) inside the PEFT arena for decode, verify, lm_head, and interleaved decode.
    const size_t pf_stack_floats = pf_prompt_stacks_ ? (static_cast<size_t>(prefill_rows_) * kWide) : 0u;
    const size_t need_pf_mid = static_cast<size_t>(max_pf_rows) * static_cast<size_t>(host.cfg.r);
    const int max_mid_rows =
        (pf_prompt_stacks_ != nullptr && need_pf_mid <= pf_stack_floats) ? kPackedRows : max_pf_rows;
    std::vector<std::vector<float>> rotated_trunk_a(host.trunk.size());
    std::vector<uint8_t> sh_fast(static_cast<size_t>(host.geom.num_layers), 0u);
    std::vector<int> sh_fallback_layers;
    bool any_rotated = false, any_gdn_ab = false, any_gdn_layer = false, any_exl3_sh_fallback = false;
    for (size_t i = 0; i < host.trunk.size(); ++i) {
      const auto& mod = host.trunk[i];
      if (!mod.Active()) continue;
      const int li = mod.layer;
      if (li < 0 || li >= kLayers) {
        throw std::invalid_argument("peft lora: trunk module layer index out of range");
      }
      if (host.HasGdnLayer(li)) any_gdn_layer = true;
      const Layer& L = m_.L[li];
      const __half* suh_dev = nullptr;
      if (mod.target == crucible::PeftLoraTarget::kGdnA || mod.target == crucible::PeftLoraTarget::kGdnB) {
        any_gdn_ab = true;
      } else if (mod.target == crucible::PeftLoraTarget::kGdnOut && !L.gdn.out.IsBf16() && L.gdn.out.suh) {
        suh_dev = L.gdn.out.suh;
      } else if (mod.target == crucible::PeftLoraTarget::kQsaO && !L.qsa.o.IsBf16() && L.qsa.o.suh) {
        suh_dev = L.qsa.o.suh;
      } else if (mod.target == crucible::PeftLoraTarget::kShDown && !L.moe.is_fp8 && !L.moe.sd.IsBf16() &&
                 L.moe.sd.suh && !host.HasSharedGateUp(li) && !loop_loaded_) {
        suh_dev = L.moe.sd.suh;
        sh_fast[static_cast<size_t>(li)] = 1u;
      }
      if (suh_dev != nullptr) {
        std::vector<uint16_t> suh_bits(static_cast<size_t>(mod.in_dim));
        HIP_OK(hipMemcpy(suh_bits.data(), suh_dev, sizeof(uint16_t) * suh_bits.size(), hipMemcpyDeviceToHost));
        rotated_trunk_a[i] = crucible::RotatePeftLoraAForExl3F16Scale(mod, suh_bits.data());
        any_rotated = true;
      }
    }
    for (int li = 0; li < host.geom.num_layers; ++li) {
      if (m_.L[li].moe.is_fp8) continue;
      if (host.HasSharedGateUp(li) || (host.HasSharedDown(li) && !sh_fast[static_cast<size_t>(li)])) {
        any_exl3_sh_fallback = true;
        sh_fallback_layers.push_back(li);
      }
    }
    try {
      peft_lora_.Load(host, max_mid_rows, any_rotated ? &rotated_trunk_a : nullptr, nullptr,
                      crucible::PeftLoraHipAllocOps::Default(), !NumericsExact());
      if (any_gdn_ab) peft_ab_delta_ = crucible::Zeros<float>(static_cast<size_t>(kPackedRows) * (2 * kGdnHeads));
      if (any_exl3_sh_fallback && !loop_loaded_) {
        peft_sh_x_ = crucible::Zeros<float>(static_cast<size_t>(kPackedRows) * kHidden);
        peft_sh_g_ = crucible::Zeros<float>(static_cast<size_t>(kPackedRows) * kMoeInter);
        peft_sh_u_ = crucible::Zeros<float>(static_cast<size_t>(kPackedRows) * kMoeInter);
        peft_sh_mid_ = crucible::Zeros<float>(static_cast<size_t>(kPackedRows) * kMoeInter);
        peft_sh_y_ = crucible::Zeros<float>(static_cast<size_t>(kPackedRows) * kHidden);
        peft_sh_w_ = crucible::Zeros<float>(static_cast<size_t>(max_pf_rows));
      }
      if (any_exl3_sh_fallback) {
        for (auto& [r, plan] : plans_) {
          const int N = StaticRows(r);
          for (int li : sh_fallback_layers) {
            if (!loop_loaded_ || plan->L[li].sh_gu.jobs.empty()) {
              BuildSharedFallbackGroups(plan->L[li], m_.L[li], N);
            }
          }
        }
      }
    } catch (...) {
      ClearPeftSharedFallbackPlans();
      peft_lora_.Free();
      FreePeftScratch();
      throw;
    }
    peft_sh_fast_layer_ = std::move(sh_fast);
    peft_sh_fallback_layers_ = std::move(sh_fallback_layers);
    peft_any_exl3_sh_fallback_ = any_exl3_sh_fallback;
    peft_has_gdn_ = any_gdn_layer;
    if (peft_any_exl3_sh_fallback_) FreePrefillPlans(false);
    std::fprintf(stderr, "peft lora: r=%d alpha=%.6g scale=%.6g registered=%d active=%d skipped_zero=%d sha256=%.16s\n",
                 host.cfg.r, host.cfg.lora_alpha, host.cfg.scale, host.registered_modules, host.active_modules,
                 host.skipped_zero_modules, host.sha256.c_str());
  }
  void LoadPeftLora(const std::string& dir) { LoadPeftLora(crucible::LoadPeftLora(dir)); }
  bool HasPeftLora() const noexcept { return !peft_lora_.Sha256().empty(); }
  bool HasPeftTrunkLora() const noexcept { return peft_lora_.HasTrunkTargets(); }
  bool HasPeftLmHeadLora() const noexcept { return peft_lora_.HasLmHead(); }
  const std::string& PeftLoraSha256() const noexcept { return peft_lora_.Sha256(); }
  int PeftLoraRank() const noexcept { return peft_lora_.Rank(); }
  int PeftLoraRegisteredModules() const noexcept { return peft_lora_.RegisteredModules(); }
  int PeftLoraActiveModules() const noexcept { return peft_lora_.ActiveModules(); }

 private:
  bool HasPeftGpuResources() const noexcept {
    return peft_lora_.HasGpuAllocations() || peft_ab_delta_ != nullptr || peft_sh_x_ != nullptr ||
           peft_sh_g_ != nullptr || peft_sh_u_ != nullptr || peft_sh_mid_ != nullptr ||
           peft_sh_y_ != nullptr || peft_sh_w_ != nullptr;
  }
  void FreePeftScratch() noexcept {
    auto release = [](float*& slot) {
      if (float* p = std::exchange(slot, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    };
    release(peft_ab_delta_);
    release(peft_sh_x_);
    release(peft_sh_g_);
    release(peft_sh_u_);
    release(peft_sh_mid_);
    release(peft_sh_y_);
    release(peft_sh_w_);
    peft_sh_fast_layer_.clear();
    peft_sh_fallback_layers_.clear();
    peft_any_exl3_sh_fallback_ = false;
    peft_has_gdn_ = false;
  }
  bool PeftUsesSharedFastPath(int li) const noexcept {
    return li >= 0 && static_cast<size_t>(li) < peft_sh_fast_layer_.size() && peft_sh_fast_layer_[li] != 0u;
  }
  bool NeedsPeftSharedFallback(int li) const noexcept {
    if (li < 0 || li >= kLayers || m_.L[li].moe.is_fp8) return false;
    return peft_lora_.HasSharedGateUp(li) || (peft_lora_.HasSharedDown(li) && !PeftUsesSharedFastPath(li));
  }
  float* SharedFallbackX() const noexcept { return loop_sh_x_ ? loop_sh_x_ : peft_sh_x_; }
  float* SharedFallbackG() const noexcept { return loop_sh_g_ ? loop_sh_g_ : peft_sh_g_; }
  float* SharedFallbackU() const noexcept { return loop_sh_u_ ? loop_sh_u_ : peft_sh_u_; }
  float* SharedFallbackMid() const noexcept { return loop_sh_mid_ ? loop_sh_mid_ : peft_sh_mid_; }
  float* SharedFallbackY() const noexcept { return loop_sh_y_ ? loop_sh_y_ : peft_sh_y_; }
  float* SharedFallbackW() const noexcept { return loop_sh_w_ ? loop_sh_w_ : peft_sh_w_; }

  bool HasPeftSharedFallbackPlans() const noexcept {
    if (loop_loaded_) return false;
    for (const auto& [r, plan] : plans_) {
      if (!plan) continue;
      for (const auto& layer : plan->L) {
        if (layer.sh_gu.d_jobs != nullptr || layer.sh_dn.d_jobs != nullptr) return true;
      }
    }
    return false;
  }
  void ReleaseSharedFallbackPlans() noexcept {
    for (auto& [r, plan] : plans_) {
      if (!plan) continue;
      for (auto& layer : plan->L) {
        FreeGroupBuffers(layer.sh_gu);
        FreeGroupBuffers(layer.sh_dn);
      }
    }
  }
  void ClearPeftSharedFallbackPlans() noexcept {
    if (!loop_loaded_) ReleaseSharedFallbackPlans();
  }
  void BuildSharedFallbackGroups(LayerGroups& G, const Layer& L, int N) {
    // Untracked so LoadPeftLora reloads free old sh_gu/sh_dn cleanly without accumulating in owned_allocs_.
    Build(G.sh_gu,
          {Job(L.moe.sg, SharedFallbackX(), kHidden, SharedFallbackG(), kMoeInter, kEpiStore, nullptr, N),
           Job(L.moe.su, SharedFallbackX(), kHidden, SharedFallbackU(), kMoeInter, kEpiStore, nullptr, N)},
          N, true, 0, {}, 8, -1, 0, false, nullptr, 0, 0, /*tracked=*/false);
    Build(G.sh_dn, {Job(L.moe.sd, SharedFallbackMid(), kMoeInter, SharedFallbackY(), kHidden, kEpiStore, nullptr, N)},
          N, true, 0, {}, 8, -1, 0, false, nullptr, 0, 0, /*tracked=*/false);
  }
  float* PeftMidBuf(int R) const {
    if (R <= peft_lora_.MidCapacityRows()) return peft_lora_.Mid();
    const size_t need = static_cast<size_t>(R) * static_cast<size_t>(peft_lora_.Rank());
    const size_t cap = static_cast<size_t>(prefill_rows_) * kWide;
    if (pf_prompt_stacks_ == nullptr || need > cap) {
      crucible::Fatal(crucible::FatalKind::kDevice, 1,
                      "peft lora: prefill mid scratch exceeds pf_prompt_stacks_ capacity");
    }
    return pf_prompt_stacks_;
  }
  void PeftAddF32If(int li, crucible::PeftLoraTarget target, const float* x, int x_ld, float* y, int y_ld, int R) {
    if (const auto* dev = peft_lora_.Find(li, target)) {
      crucible::LaunchPeftLoraAddF32(*dev, x, x_ld, y, y_ld, PeftMidBuf(R), R,
                                     crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0, NumericsExact());
    }
  }
  void PeftAddF16If(int li, crucible::PeftLoraTarget target, const __half* x, int x_ld, float* y, int y_ld, int R) {
    if (const auto* dev = peft_lora_.Find(li, target)) {
      crucible::LaunchPeftLoraAddF16(*dev, x, x_ld, y, y_ld, PeftMidBuf(R), R,
                                     crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0, NumericsExact());
    }
  }
  void PeftApplyDecodeAttnIn(int li, bool is_qsa, int R) {
    if (li >= kLayers) return;
    if (is_qsa) {
      if (!peft_lora_.HasQsaLayer(li)) return;
      PeftAddF32If(li, crucible::PeftLoraTarget::kQsaQ, x_, kHidden, q_, kQsaQWidth, R);
      PeftAddF32If(li, crucible::PeftLoraTarget::kQsaK, x_, kHidden, k_, kQsaKvWidth, R);
      PeftAddF32If(li, crucible::PeftLoraTarget::kQsaV, x_, kHidden, v_, kQsaKvWidth, R);
      return;
    }
    if (!peft_lora_.HasGdnLayer(li)) return;
    PeftAddF32If(li, crucible::PeftLoraTarget::kGdnQkv, x_, kHidden, qkv_, kGdnQkvWidth, R);
    PeftAddF32If(li, crucible::PeftLoraTarget::kGdnZ, x_, kHidden, z_, kGdnValueWidth, R);
    if (peft_lora_.HasTarget(li, crucible::PeftLoraTarget::kGdnA) ||
        peft_lora_.HasTarget(li, crucible::PeftLoraTarget::kGdnB)) {
      float* dst = gdn_ab_delta_;
      if (!dst) {
        dst = peft_ab_delta_;
        HIP_OK(hipMemsetAsync(dst, 0, sizeof(float) * static_cast<size_t>(R) * (2 * kGdnHeads), 0));
        gdn_ab_delta_ = dst;
      }
      PeftAddF32If(li, crucible::PeftLoraTarget::kGdnA, x_, kHidden, dst, 2 * kGdnHeads, R);
      PeftAddF32If(li, crucible::PeftLoraTarget::kGdnB, x_, kHidden, dst + kGdnHeads, 2 * kGdnHeads, R);
    }
  }
  void PeftApplyDecodeAttnOut(int li, bool is_qsa, const __half* xh, bool ablated, int R) {
    if (li >= kLayers) return;
    const auto out_t = is_qsa ? crucible::PeftLoraTarget::kQsaO : crucible::PeftLoraTarget::kGdnOut;
    const auto* dev = peft_lora_.Find(li, out_t);
    if (!dev) return;
    const int out_in = is_qsa ? kQsaOutWidth : kGdnValueWidth;
    if (ablated) {
      crucible::LaunchPeftLoraAddF16(*dev, xh, out_in, abl_y_, kHidden, PeftMidBuf(R), R,
                                     crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0, NumericsExact());
    } else {
      crucible::LaunchPeftLoraAddF16(*dev, xh, out_in, H_, kWide, PeftMidBuf(R), R,
                                     crucible::PeftLoraEpilogue::kHcResidualF32, post_, nullptr, 1, 0, 0,
                                     NumericsExact());
    }
  }
  void PeftApplyPrefillAttnIn(int li, bool is_qsa, bool half_x, bool cache_only, int R) {
    if (li >= kLayers) return;
    auto add = [&](crucible::PeftLoraTarget t, float* dst, int ld) {
      if (half_x) PeftAddF16If(li, t, pf_x_, kHidden, dst, ld, R);
      else PeftAddF32If(li, t, x_, kHidden, dst, ld, R);
    };
    if (is_qsa) {
      if (!peft_lora_.HasQsaLayer(li)) return;
      if (!cache_only) add(crucible::PeftLoraTarget::kQsaQ, q_, kQsaQWidth);
      add(crucible::PeftLoraTarget::kQsaK, k_, kQsaKvWidth);
      add(crucible::PeftLoraTarget::kQsaV, v_, kQsaKvWidth);
    } else if (peft_lora_.HasGdnLayer(li)) {
      add(crucible::PeftLoraTarget::kGdnQkv, qkv_, kGdnQkvWidth);
      add(crucible::PeftLoraTarget::kGdnZ, z_, kGdnValueWidth);
    }
  }
  void PeftApplyPrefillGdnAb(int li, bool half_x, int R) {
    if (li >= kLayers || !peft_lora_.HasGdnLayer(li)) return;
    if (half_x) {
      PeftAddF16If(li, crucible::PeftLoraTarget::kGdnA, pf_x_, kHidden, pf_ab_, 2 * kGdnHeads, R);
      PeftAddF16If(li, crucible::PeftLoraTarget::kGdnB, pf_x_, kHidden, pf_ab_ + kGdnHeads, 2 * kGdnHeads, R);
    } else {
      PeftAddF32If(li, crucible::PeftLoraTarget::kGdnA, x_, kHidden, pf_ab_, 2 * kGdnHeads, R);
      PeftAddF32If(li, crucible::PeftLoraTarget::kGdnB, x_, kHidden, pf_ab_ + kGdnHeads, 2 * kGdnHeads, R);
    }
  }
  void ApplyPrefillLoopAttnIn(int li, bool is_qsa, bool half_x, int R) {
    if (loop_active_passes_ <= 0 || li >= kLayers) return;
    auto add_in = [&](float* dst, int dst_ld, LoopTarget t) {
      if (half_x) LoopLoraAddF16(pf_x_, kHidden, dst, dst_ld, loop_pass_, li, t, R);
      else LoopLoraAddF32(x_, kHidden, dst, dst_ld, loop_pass_, li, t, R);
    };
    if (is_qsa) {
      add_in(q_, kQsaQWidth, LoopTarget::kQsaQ);
      add_in(k_, kQsaKvWidth, LoopTarget::kQsaK);
      add_in(v_, kQsaKvWidth, LoopTarget::kQsaV);
    } else {
      add_in(qkv_, kGdnQkvWidth, LoopTarget::kGdnQkv);
      add_in(z_, kGdnValueWidth, LoopTarget::kGdnZ);
    }
  }
  const crucible::PeftLoraDev* PeftPrefillAttnOutFusedDev(int li, bool is_qsa, bool bf16_attn, bool ablated,
                                                          bool loop_out_lora, int first,
                                                          const PrefillLinear& out_plan) const noexcept {
    if (li >= kLayers || bf16_attn || ablated || loop_out_lora || first != 0 || NumericsExact() ||
        !out_plan.CanFuseHalfLora()) {
      return nullptr;
    }
    return peft_lora_.Find(li, is_qsa ? crucible::PeftLoraTarget::kQsaO : crucible::PeftLoraTarget::kGdnOut);
  }
  void PeftLaunchPrefillAttnOutProjA(const crucible::PeftLoraDev& dev, const __half* out, int out_in, bool direct,
                                     int R, int row_off, int rows) {
    if (rows <= 0) return;
    const __half* src = direct ? out : (out + static_cast<size_t>(row_off) * out_in);
    crucible::LaunchPeftLoraProjAF16(dev, src, out_in, PeftMidBuf(R) + static_cast<size_t>(row_off) * dev.rank,
                                     rows, 0, false, direct ? R : 0, direct ? row_off : 0);
  }
  template <class Mark>
  void PeftRunPrefillAttnOutFused(const crucible::PeftLoraDev& dev, const PrefillLinear& out_plan, const __half* out,
                                  int out_in, bool direct, int R, bool proj_a_done, Mark lin) {
    if (!proj_a_done) PeftLaunchPrefillAttnOutProjA(dev, out, out_in, direct, R, 0, R);
    const void* b_ptr = dev.b_bf16_t ? static_cast<const void*>(dev.b_bf16_t) : static_cast<const void*>(dev.b_f32_t);
    out_plan.RunWithLora(lin, direct, PeftMidBuf(R), b_ptr, dev.rank, dev.b_bf16_t != nullptr);
  }
  const crucible::PeftLoraDev* PeftPrefillShDownFusedDev(int li, bool sh_lora, bool peft_sh_fast,
                                                         int R) const noexcept {
    if (li >= kLayers || sh_lora || !peft_sh_fast || NumericsExact() || R <= crucible::kPeftLoraDecodeMaxRows) {
      return nullptr;
    }
    return peft_lora_.Find(li, crucible::PeftLoraTarget::kShDown);
  }
  void LaunchPrefillMoeCombineLoraStep(bool half_pd, bool ablated, bool h_fp16, int R, const PrefillMoe& a, float* H,
                                       int ldh, const crucible::PeftLoraDev& dev) {
    float* const mid = PeftMidBuf(R);
    const __half* sh_xd = a.xd + static_cast<size_t>(R) * static_cast<size_t>(moe_top_k_) * kMoeInter;
    crucible::LaunchPeftLoraProjAF16(dev, sh_xd, kMoeInter, mid, R, 0, false, a.packed ? R : 0, 0);
    const void* b_ptr = dev.b_bf16_t ? static_cast<const void*>(dev.b_bf16_t) : static_cast<const void*>(dev.b_f32_t);
    const bool b_bf16 = dev.b_bf16_t != nullptr;
#ifdef MODULAR_BUILD
    LaunchPrefillMoeCombineLoraModular(half_pd, ablated, R, a, wts_, ablated ? nullptr : post_, ablated ? abl_y_ : H,
                                       ablated ? kHidden : ldh, ablated ? false : h_fp16, mid, b_ptr, dev.rank,
                                       b_bf16);
#else
    crucible::DispatchPrefillMoeCombineLora(half_pd, ablated, R, a, wts_, ablated ? nullptr : post_,
                                            ablated ? abl_y_ : H, ablated ? kHidden : ldh, ablated ? false : h_fp16,
                                            mid, b_ptr, dev.rank, b_bf16);
#endif
  }
  void PeftApplyPrefillAttnOut(int li, bool is_qsa, const __half* out, bool direct, bool ablated, bool h_fp16, int R,
                               int first = 0) {
    if (li >= kLayers) return;
    const auto out_t = is_qsa ? crucible::PeftLoraTarget::kQsaO : crucible::PeftLoraTarget::kGdnOut;
    const auto* dev = peft_lora_.Find(li, out_t);
    if (!dev || first >= R) return;
    const int out_in = is_qsa ? kQsaOutWidth : kGdnValueWidth;
    const int nr = R - first;
    const __half* src = direct ? out : (out + static_cast<size_t>(first) * out_in);
    const int pk_rows = direct ? R : 0;
    const int pk_off = direct ? first : 0;
    float* const mid = PeftMidBuf(nr);
    if (ablated) {
      crucible::LaunchPeftLoraAddF16(*dev, src, out_in, abl_y_ + static_cast<size_t>(first) * kHidden, kHidden, mid,
                                     nr, crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0,
                                     NumericsExact(), pk_rows, pk_off);
    } else {
      const auto epi = h_fp16 ? crucible::PeftLoraEpilogue::kHcResidualF16 : crucible::PeftLoraEpilogue::kHcResidualF32;
      crucible::LaunchPeftLoraAddF16(*dev, src, out_in, PrefillHAt(R, first), PrefillHStride(R), mid, nr, epi,
                                     post_ + static_cast<size_t>(first) * kStreams, nullptr, 1, 0, 0, NumericsExact(),
                                     pk_rows, pk_off);
    }
  }
  void PeftApplyFp8SharedGu(int li, const float* x, float* sh_g, float* sh_u, int R) {
    PeftAddF32If(li, crucible::PeftLoraTarget::kShGate, x, kHidden, sh_g, kMoeInter, R);
    PeftAddF32If(li, crucible::PeftLoraTarget::kShUp, x, kHidden, sh_u, kMoeInter, R);
  }
  void PeftApplyFp8SharedDownDecode(int li, const float* sh_g, bool ablated, bool abl_ext, int R) {
    const auto* dev = peft_lora_.Find(li, crucible::PeftLoraTarget::kShDown);
    if (!dev) return;
    const int w_stride = moe_top_k_ + 1, w_off = moe_top_k_;
    crucible::LaunchPeftLoraProjAF32(*dev, sh_g, kMoeInter, peft_lora_.Mid(), R, 0, NumericsExact());
    if (ablated) {
      crucible::LaunchPeftLoraProjBAdd(*dev, peft_lora_.Mid(), abl_y_, kHidden, R,
                                       crucible::PeftLoraEpilogue::kWeightedAddF32, nullptr, wts_, w_stride, w_off, 0,
                                       NumericsExact());
      if (abl_ext) {
        crucible::LaunchPeftLoraProjBAdd(*dev, peft_lora_.Mid(), abl_ys_, kHidden, R,
                                         crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0,
                                         NumericsExact());
      }
    } else {
      crucible::LaunchPeftLoraProjBAdd(*dev, peft_lora_.Mid(), H_, kWide, R,
                                       crucible::PeftLoraEpilogue::kHcResidualF32, post_, wts_, w_stride, w_off, 0,
                                       NumericsExact());
    }
  }
  void PeftApplySharedDownFastDecode(int li, const LayerGroups& G, int R, bool xh_materialized, bool ablated,
                                     bool abl_ext) {
    const auto* dev = peft_lora_.Find(li, crucible::PeftLoraTarget::kShDown);
    if (!dev) return;
    const int chunks = MoeSharedChunks(R);
    // Device G.gu.d_jobs / G.dn.d_jobs are shifted by MoeJobWindowFor(R, moe_top_k_, moe_capacity_).first;
    // host G.dn.jobs keeps the full capacity layout, so shared chunks start at R * moe_capacity_.
    const int dev_first_u = crucible::MoeSharedDeviceJobOffset(R, moe_top_k_);
    const int host_first_u = crucible::MoeSharedHostJobOffset(R, moe_capacity_);
    if (!xh_materialized) {
      constexpr int kMidBlocks = kMoeInter / 128;
      PeftMaterializeSharedXhKernel<<<(chunks * kMidBlocks + 7) / 8, 256>>>(G.gu.d_jobs, G.dn.d_jobs, dev_first_u,
                                                                            chunks);
    }
    const int w_stride = moe_top_k_ + 1, w_off = moe_top_k_;
    for (int c = 0; c < chunks; ++c) {
      const int r0 = c * kMaxRows;
      const int nr = std::min(kMaxRows, R - r0);
      const __half* sh_xh = G.dn.jobs[static_cast<size_t>(host_first_u + c)].xh;
      crucible::LaunchPeftLoraProjAF16(*dev, sh_xh, kMoeInter, peft_lora_.Mid(), nr, 0, NumericsExact());
      if (ablated) {
        crucible::LaunchPeftLoraProjBAdd(*dev, peft_lora_.Mid(), abl_y_ + static_cast<size_t>(r0) * kHidden, kHidden,
                                         nr, crucible::PeftLoraEpilogue::kWeightedAddF32, nullptr,
                                         wts_ + static_cast<size_t>(r0) * w_stride, w_stride, w_off, 0,
                                         NumericsExact());
        if (abl_ext) {
          crucible::LaunchPeftLoraProjBAdd(*dev, peft_lora_.Mid(), abl_ys_ + static_cast<size_t>(r0) * kHidden, kHidden,
                                           nr, crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0,
                                           NumericsExact());
        }
      } else {
        crucible::LaunchPeftLoraProjBAdd(*dev, peft_lora_.Mid(), H_ + static_cast<size_t>(r0) * kWide, kWide, nr,
                                         crucible::PeftLoraEpilogue::kHcResidualF32,
                                         post_ + static_cast<size_t>(r0) * kStreams,
                                         wts_ + static_cast<size_t>(r0) * w_stride, w_stride, w_off, 0,
                                         NumericsExact());
      }
    }
  }
  void PeftApplySharedDownFastPrefill(int li, const PrefillMoe& a, float* H, int ldh, bool h_fp16, bool ablated,
                                      bool abl_ext, int R) {
    const auto* dev = peft_lora_.Find(li, crucible::PeftLoraTarget::kShDown);
    if (!dev) return;
    const __half* sh_xd = a.xd + static_cast<size_t>(R) * static_cast<size_t>(moe_top_k_) * kMoeInter;
    const int w_stride = moe_top_k_ + 1, w_off = moe_top_k_;
    float* const mid = PeftMidBuf(R);
    crucible::LaunchPeftLoraProjAF16(*dev, sh_xd, kMoeInter, mid, R, 0, NumericsExact(), a.packed ? R : 0, 0);
    if (ablated) {
      crucible::LaunchPeftLoraProjBAdd(*dev, mid, abl_y_, kHidden, R, crucible::PeftLoraEpilogue::kWeightedAddF32,
                                       nullptr, wts_, w_stride, w_off, 0, NumericsExact());
      if (abl_ext) {
        crucible::LaunchPeftLoraProjBAdd(*dev, mid, abl_ys_, kHidden, R, crucible::PeftLoraEpilogue::kAddF32, nullptr,
                                         nullptr, 1, 0, 0, NumericsExact());
      }
    } else {
      const auto epi = h_fp16 ? crucible::PeftLoraEpilogue::kHcResidualF16 : crucible::PeftLoraEpilogue::kHcResidualF32;
      crucible::LaunchPeftLoraProjBAdd(*dev, mid, H, ldh, R, epi, post_, wts_, w_stride, w_off, 0, NumericsExact());
    }
  }
  void RunSharedExpertFallbackDecode(int li, const LayerGroups& G, int R, float* dst, int ldd, bool to_hc,
                                     float* abl_ys_dst = nullptr) {
    const bool loop_on = loop_active_passes_ > 0 && li < kLayers;
    float *sh_x = SharedFallbackX(), *sh_g = SharedFallbackG(), *sh_u = SharedFallbackU();
    float *sh_mid = SharedFallbackMid(), *sh_y = SharedFallbackY(), *sh_w = SharedFallbackW();
    HIP_OK(hipMemcpyAsync(sh_x, x_, sizeof(float) * static_cast<size_t>(R) * kHidden, hipMemcpyDeviceToDevice, 0));
    RunGroup(G.sh_gu, true, true);
    if (loop_on) {
      LoopLoraAddF32(sh_x, kHidden, sh_g, kMoeInter, loop_pass_, li, LoopTarget::kShGate, R);
      LoopLoraAddF32(sh_x, kHidden, sh_u, kMoeInter, loop_pass_, li, LoopTarget::kShUp, R);
    }
    PeftAddF32If(li, crucible::PeftLoraTarget::kShGate, sh_x, kHidden, sh_g, kMoeInter, R);
    PeftAddF32If(li, crucible::PeftLoraTarget::kShUp, sh_x, kHidden, sh_u, kMoeInter, R);
    LoopSharedSiluMulKernel<<<(R * kMoeInter + 255) / 256, 256>>>(sh_g, sh_u, sh_mid, R * kMoeInter);
    RunGroup(G.sh_dn, true, true);
    if (loop_on) LoopLoraAddF32(sh_mid, kMoeInter, sh_y, kHidden, loop_pass_, li, LoopTarget::kShDown, R);
    PeftAddF32If(li, crucible::PeftLoraTarget::kShDown, sh_mid, kMoeInter, sh_y, kHidden, R);
    if (abl_ys_dst != nullptr) {
      HIP_OK(hipMemcpyAsync(abl_ys_dst, sh_y, sizeof(float) * static_cast<size_t>(R) * kHidden,
                            hipMemcpyDeviceToDevice, 0));
      PeftRestoreSharedWeightKernel<<<(R + 255) / 256, 256>>>(wts_, sh_w, R, moe_top_k_);
    }
    LoopSharedWriteKernel<<<dim3((kHidden + 255) / 256, static_cast<unsigned>(R)), 256>>>(sh_y, sh_w, post_, dst, ldd,
                                                                                          to_hc);
  }
  void RunSharedExpertFallbackPrefill(int li, const PrefillLayer& P, int R, float* dst, int ldd, bool to_hc,
                                      bool bulk_ok, float* abl_ys_dst = nullptr) {
    const bool loop_on = loop_active_passes_ > 0 && li < kLayers;
    float* const sh_w = SharedFallbackW();
    if (bulk_ok && P.sh_gu.count > 0 && P.sh_dn.count > 0) {
      const auto lin = [&](const char* n) { Mark(n); };
      P.sh_gu.Run(true, true, lin);
      if (loop_on) {
        LoopLoraAddF32(x_, kHidden, qkv_, kMoeInter, loop_pass_, li, LoopTarget::kShGate, R);
        LoopLoraAddF32(x_, kHidden, z_, kMoeInter, loop_pass_, li, LoopTarget::kShUp, R);
      }
      PeftAddF32If(li, crucible::PeftLoraTarget::kShGate, x_, kHidden, qkv_, kMoeInter, R);
      PeftAddF32If(li, crucible::PeftLoraTarget::kShUp, x_, kHidden, z_, kMoeInter, R);
      LoopSharedSiluMulKernel<<<(R * kMoeInter + 255) / 256, 256>>>(qkv_, z_, kv_, R * kMoeInter);
      P.sh_dn.Run(true, true, lin);
      if (loop_on) LoopLoraAddF32(kv_, kMoeInter, qkv_, kHidden, loop_pass_, li, LoopTarget::kShDown, R);
      PeftAddF32If(li, crucible::PeftLoraTarget::kShDown, kv_, kMoeInter, qkv_, kHidden, R);
      if (abl_ys_dst != nullptr) {
        HIP_OK(hipMemcpyAsync(abl_ys_dst, qkv_, sizeof(float) * static_cast<size_t>(R) * kHidden,
                              hipMemcpyDeviceToDevice, 0));
        PeftRestoreSharedWeightKernel<<<(R + 255) / 256, 256>>>(wts_, sh_w, R, moe_top_k_);
      }
      LoopSharedWriteKernel<<<dim3((kHidden + 255) / 256, static_cast<unsigned>(R)), 256>>>(qkv_, sh_w, post_, dst, ldd,
                                                                                            to_hc);
      return;
    }
    float *sh_x = SharedFallbackX(), *sh_g = SharedFallbackG(), *sh_u = SharedFallbackU();
    float *sh_mid = SharedFallbackMid(), *sh_y = SharedFallbackY();
    for (int r0 = 0; r0 < R; r0 += kMaxRows) {
      const int nr = std::min(kMaxRows, R - r0);
      const LayerGroups& G = PlansFor(nr).L[li];
      HIP_OK(hipMemcpyAsync(sh_x, x_ + static_cast<size_t>(r0) * kHidden, sizeof(float) * static_cast<size_t>(nr) * kHidden,
                            hipMemcpyDeviceToDevice, 0));
      RunGroup(G.sh_gu, true, true);
      if (loop_on) {
        LoopLoraAddF32(sh_x, kHidden, sh_g, kMoeInter, loop_pass_, li, LoopTarget::kShGate, nr);
        LoopLoraAddF32(sh_x, kHidden, sh_u, kMoeInter, loop_pass_, li, LoopTarget::kShUp, nr);
      }
      PeftAddF32If(li, crucible::PeftLoraTarget::kShGate, sh_x, kHidden, sh_g, kMoeInter, nr);
      PeftAddF32If(li, crucible::PeftLoraTarget::kShUp, sh_x, kHidden, sh_u, kMoeInter, nr);
      LoopSharedSiluMulKernel<<<(nr * kMoeInter + 255) / 256, 256>>>(sh_g, sh_u, sh_mid, nr * kMoeInter);
      RunGroup(G.sh_dn, true, true);
      if (loop_on) LoopLoraAddF32(sh_mid, kMoeInter, sh_y, kHidden, loop_pass_, li, LoopTarget::kShDown, nr);
      PeftAddF32If(li, crucible::PeftLoraTarget::kShDown, sh_mid, kMoeInter, sh_y, kHidden, nr);
      if (abl_ys_dst != nullptr) {
        HIP_OK(hipMemcpyAsync(abl_ys_dst + static_cast<size_t>(r0) * kHidden, sh_y,
                              sizeof(float) * static_cast<size_t>(nr) * kHidden, hipMemcpyDeviceToDevice, 0));
      }
      LoopSharedWriteKernel<<<dim3((kHidden + 255) / 256, static_cast<unsigned>(nr)), 256>>>(
          sh_y, sh_w + r0, post_ + static_cast<size_t>(r0) * kStreams, dst + static_cast<size_t>(r0) * ldd, ldd, to_hc);
    }
    if (abl_ys_dst != nullptr) PeftRestoreSharedWeightKernel<<<(R + 255) / 256, 256>>>(wts_, sh_w, R, moe_top_k_);
  }

  crucible::PeftLoraGpuStorage peft_lora_;
  std::vector<uint8_t> peft_sh_fast_layer_;
  std::vector<int> peft_sh_fallback_layers_;
  bool peft_any_exl3_sh_fallback_ = false;
  bool peft_has_gdn_ = false;
  float* gdn_ab_delta_ = nullptr;
  float *peft_ab_delta_ = nullptr, *peft_sh_x_ = nullptr, *peft_sh_g_ = nullptr, *peft_sh_u_ = nullptr;
  float *peft_sh_mid_ = nullptr, *peft_sh_y_ = nullptr, *peft_sh_w_ = nullptr;
