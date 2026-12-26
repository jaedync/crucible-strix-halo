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
    if (loop_ab_delta_active_) a.ab_delta = loop_ab_delta_ + (size_t)row * (2 * kGdnHeads);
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
#ifdef QWEN4_MODEL_TARGET
      // Gate GdnVerifySplit to R >= 2: at R == 1 (Solo AR), 32-block GdnVerifyKernel leaves 8 CUs
      // open for concurrent Lookahead MALL prefetching; at R >= 2, 128-block split cuts GDN ~31%.
      if (!NumericsExact() && !ga.ab_delta && ga.R >= 2 && ga.R <= kSpecSpanMax && (ga.replay + ga.R) <= 31) {
        GdnSplitScratch sc = gdn_split_;
        sc.xh_base = ga.xh_out;
        if (WidePend(ga.R, ga.replay))
          LaunchGdnVerifySplit(GdnSpanArgs{ga}, 1, ga.R, ga.replay + ga.R, G.state_cache, sc, 0, gdn_state_bf16_);
        else
          LaunchGdnVerifySplit(ga, 1, ga.R, ga.replay + ga.R, G.state_cache, sc, 0, gdn_state_bf16_);
        return;
      }
#endif
      LaunchGdnCore(ga, G.state_cache, 0, gdn_state_bf16_);
    }
  }
