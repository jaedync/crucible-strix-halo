// SPDX-License-Identifier: Apache-2.0
// Bit parity of the decode attention stages with a scalar reference: lane moves, query and value projections,
// and the DSA selection of a batch of rows. Uses the helpers of test_glm5next_decode_rows_gpu.hip.
#pragma once

// Lanes outside mask do not take part. Writes __shfl_xor to ref and LaneXor to got.
__global__ void __launch_bounds__(32) LaneXorKernel(const float* in, uint32_t mask, float* ref, float* got) {
  const int lane = int(threadIdx.x);
  const float v = in[lane];
  if (!(mask >> lane & 1u)) return;
  ref[lane] = __shfl_xor(v, 1);
  ref[32 + lane] = __shfl_xor(v, 2);
  ref[64 + lane] = __shfl_xor(v, 4);
  ref[96 + lane] = __shfl_xor(v, 8);
  ref[128 + lane] = __shfl_xor(v, 16);
  got[lane] = LaneXor<1>(v);
  got[32 + lane] = LaneXor<2>(v);
  got[64 + lane] = LaneXor<4>(v);
  got[96 + lane] = LaneXor<8>(v);
  got[128 + lane] = LaneXor<16>(v);
}

__global__ void __launch_bounds__(32) LaneSumKernel(const float* in, float* ref, float* got) {
  const int lane = int(threadIdx.x);
  float v = in[lane];
  got[lane] = LaneSum(v);
  got[32 + lane] = LaneValue<8>(v);
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  ref[lane] = v;
  ref[32 + lane] = __shfl(in[lane], 8);
}

void CheckLaneMoves() {
  for (int i = 0; i < 64; ++i) {
    const uint32_t mask = i < 4 ? ~0u >> (i * 9) : uint32_t(rng());
    Device<float> in(Floats(32)), ref(160), got(160), sum_ref(64), sum_got(64);
    LaneXorKernel<<<1, 32>>>(in.p, mask, ref.p, got.p);
    LaneSumKernel<<<1, 32>>>(in.p, sum_ref.p, sum_got.p);
    HIP_OK(hipGetLastError());
    Same(ref, got, "lane xor mask " + std::to_string(mask));
    Same(sum_ref, sum_got, "lane sum");
  }
}

template <int Cap>
void CheckLatentProjections(int rows, int dim) {
  constexpr int kHeads = 3, kRank = 512;
  const size_t weights = size_t(kHeads) * dim * kRank;
  const std::string what = " cap " + std::to_string(Cap) + " rows " + std::to_string(rows) + " dim " + std::to_string(dim);
  const auto q = Floats(size_t(rows) * kHeads * dim);
  const auto w = Halves(weights), o = Halves(size_t(rows) * kHeads * kRank);
  Device<float> dq(q), v_got(size_t(rows) * kHeads * dim), v_ref(v_got.n);
  Device<__half> dw(w), d_o(o);
  Device<uint16_t> got(size_t(rows) * kHeads * kRank), ref(got.n);
  hipLaunchKernelGGL(Glm5NextMlaAbsorbQDecodeBf16Kernel<Cap>, dim3(kHeads, 2), dim3(kGlm5AbsorbQThreads<Cap>), 0,
                     nullptr, dq.p, dw.p, rows, kHeads, dim, got.p);
  hipLaunchKernelGGL(Glm5NextMlaUnabsorbVDecodeF16Kernel<Cap>, dim3(kHeads, 2), dim3(256), 0, nullptr, d_o.p, dw.p,
                     rows, kHeads, dim, v_got.p);
  HIP_OK(hipGetLastError());

  std::vector<uint16_t> latent(got.n);
  std::vector<float> value(v_got.n);
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < kHeads; ++h) {
      const float* row = q.data() + (size_t(r) * kHeads + h) * dim;
      const __half* wh = w.data() + size_t(h) * dim * kRank;
      const __half* oh = o.data() + (size_t(r) * kHeads + h) * kRank;
      for (int c = 0; c < kRank; ++c) {
        float acc = 0.0f;
        for (int d = 0; d < dim; ++d) acc = std::fma(row[d], __half2float(wh[size_t(d) * kRank + c]), acc);
        latent[(size_t(r) * kHeads + h) * kRank + c] = crucible::glm5next::detail::HostF32ToBf16Bits(acc);
      }
      for (int d = 0; d < dim; ++d) {
        // A lane adds the halves 3..0 and 7..4 of two groups of eight. Then the lanes add at distance 16, 8, 4, 2, 1.
        float lane[32] = {};
        for (int l = 0; l < 32; ++l) {
          for (int pass = 0; pass < 2; ++pass) {
            for (const int i : {3, 2, 1, 0, 7, 6, 5, 4}) {
              const int c = (pass * 32 + l) * 8 + i;
              lane[l] = std::fma(__half2float(oh[c]), __half2float(wh[size_t(d) * kRank + c]), lane[l]);
            }
          }
        }
        for (int half = 16; half > 0; half >>= 1) {
          for (int l = 0; l < half; ++l) lane[l] += lane[l + half];
        }
        value[(size_t(r) * kHeads + h) * dim + d] = lane[0];
      }
    }
  }
  HIP_OK(hipMemcpy(ref.p, latent.data(), latent.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(v_ref.p, value.data(), value.size() * sizeof(float), hipMemcpyHostToDevice));
  Same(ref, got, "query projection" + what);
  Same(v_ref, v_got, "value projection" + what);
}

// One key has the weight 1, so each value is the stored KV value. A head size that is not a power of 4 gives a rounded
// scale, and any use of the exact product in place of the rounded score shows as a weight other than 1.
void CheckOneKeyWeight() {
  constexpr int kHeads = 24, kRank = 512, kDim = 192, kValues = 64, kSlots = 8;
  auto q = Floats(size_t(kSlots) * kHeads * kDim);
  for (float& v : q) v *= 64.0f;
  std::vector<__half> uv(size_t(kHeads) * kValues * kRank, __float2half(0.0f));
  auto rank_of = [](int h, int d) { return (d * 8 + h * 5) % kRank; };
  for (int h = 0; h < kHeads; ++h) {
    for (int d = 0; d < kValues; ++d) uv[(size_t(h) * kValues + d) * kRank + rank_of(h, d)] = __float2half(1.0f);
  }
  Device<float> d_q(q), d_scale(std::vector<float>{0.37f}), scratch(size_t(kHeads) * 8 * kRank);
  Device<__half> d_uk(Halves(size_t(kHeads) * kDim * kRank)), d_uv(uv);
  Device<uint8_t> kv(Make<uint8_t>(kRank, [] { return uint8_t(rng() % 0x7f); }));
  Glm5NextMlaDecodeBatchArgs args{};
  for (int b = 0; b < kSlots; ++b) {
    args.kv_fp8[b] = kv.p;
    args.kv_scale[b] = d_scale.p;
    args.fixed_n_sel[b] = 1;
  }
  const auto bytes = kv.All();
  auto check = [&](int slots, const char* what, auto launch) {
    std::vector<float> want(size_t(slots) * kHeads * kValues);
    for (size_t i = 0; i < want.size(); ++i) {
      want[i] = E4m3FnToF32(bytes[kGuard + rank_of(int(i / kValues % kHeads), int(i % kValues))]) * 0.37f;
    }
    Device<float> ref(want), got(want.size());
    launch(got.p);
    HIP_OK(hipGetLastError());
    Same(ref, got, what);
  };
  check(1, "one key weight, one slot", [&](float* out) {
    Glm5NextMlaAbsorbedDecodeFastKernel<1><<<kHeads, 256>>>(d_q.p, d_uk.p, d_uv.p, args, kHeads, kDim, kValues, out);
  });
  check(4, "one key weight, four slots", [&](float* out) {
    Glm5NextMlaAbsorbedDecodeFastKernel<4><<<kHeads, 256>>>(d_q.p, d_uk.p, d_uv.p, args, kHeads, kDim, kValues, out);
  });
  check(kSlots, "one key weight, eight slots", [&](float* out) {
    Glm5NextMlaAbsorbedDecodeFastBatchKernel<8><<<kHeads, 256>>>(d_q.p, d_uk.p, d_uv.p, args, kSlots, kHeads, kDim,
                                                              kValues, scratch.p, out);
  });
}

// Rows of one launch at unrelated positions, with ties, infinities, idle rows and both position sources.
void CheckSelectRows() {
  constexpr int kPool = 4, kTopK = 2048, kStride = DsaSelectionStride(kTopK, kPool), kRows = 13;
  const int lens[kRows] = {2049, 0, 2052, 2303, 2048, 4097, 16383, 16384, 16388, 17409, 7, 20001, 3001};
  constexpr size_t kPitch = 5008;
  std::vector<float> scores(kRows * kPitch);
  Glm5NextDsaRowLens host{}, on_device{};
  std::vector<int> pos(kRows);
  for (int r = 0; r < kRows; ++r) {
    for (size_t b = 0; b < kPitch; ++b) scores[r * kPitch + b] = glm5next_test::DsaTestScore(rng, r % 6);
    host.seq_len[r] = lens[r];
    on_device.seq_len[r] = lens[r] > 0;
    pos[r] = lens[r] - 1;
  }
  Device<float> d_scores(scores);
  Device<int> d_pos(pos), sel(size_t(kRows) * kStride), count(kRows), sel_dev(sel.n), count_dev(kRows);
  auto launch = [&](const Glm5NextDsaRowLens& l, int* s, int* n, const int* p) {
    hipLaunchKernelGGL(Glm5NextDsaTopKSelectRowsKernel, dim3(kRows), dim3(256), 0, nullptr, d_scores.p, kPitch, l, kPool,
                       kTopK, 1, kStride, s, n, p);
    HIP_OK(hipGetLastError());
  };
  launch(host, sel.p, count.p, nullptr);
  launch(on_device, sel_dev.p, count_dev.p, d_pos.p);
  Same(sel, sel_dev, "row selection, device positions");
  Same(count, count_dev, "row selection count, device positions");
  const auto got = sel.All(), n = count.All();
  for (int r = 0; r < kRows; ++r) {
    const int* row = got.data() + kGuard + size_t(r) * kStride;
    if (lens[r] == 0) {
      if (n[kGuard + r] != int(0xa5a5a5a5u) || row[0] != int(0xa5a5a5a5u)) Fail("idle selection row was written");
      continue;
    }
    const auto want = glm5next_test::DsaOracle(scores.data() + r * kPitch, lens[r], kPool, kTopK, true);
    if (n[kGuard + r] != int(want.size()) || !std::equal(want.begin(), want.end(), row)) {
      Fail("row selection, row " + std::to_string(r));
    }
  }
}

// A verify chunk of three slots against one selection for each row.
void CheckRowRuns() {
  constexpr int kCtx = 17408, kRows = 18;
  Glm5NextConfig cfg{};
  cfg.geom = kGlm5NextTiny;
  cfg.geom.index_n_heads = 32;
  cfg.geom.index_head_dim = 128;
  cfg.geom.index_kpool = 4;
  cfg.geom.index_topk = 2048;
  cfg.geom.max_position_embeddings = kCtx;
  cfg.layer_types = cfg.geom.DefaultLayerTypes();
  cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
  Glm5NextDeviceWorkspace ws(cfg, kRows, kCtx, 32, 1);
  const auto& g = cfg.geom;
  auto fill = [](float* dst, size_t n) {
    const auto v = Floats(n);
    HIP_OK(hipMemcpy(dst, v.data(), n * sizeof(float), hipMemcpyHostToDevice));
  };
  fill(ws.dsa_q_idx, size_t(kRows) * g.IndexerQWidth());
  fill(ws.dsa_weights, size_t(kRows) * g.index_n_heads);
  std::deque<Device<uint16_t>> pools;
  Glm5NextMlaSlotState slot[3];
  for (auto& s : slot) {
    pools.emplace_back(Make<uint16_t>(size_t(kCtx / 4) * 128, [] { return uint16_t(0x3c00u + rng() % 0x300u + (rng() % 2 << 15)); }));
    s.idx_kpool_bf16 = pools.back().p;
  }
  constexpr int kFirstQuery = 2;
  // Runs of up to 8 rows and longer runs use different score kernels. Row 6 is idle.
  const std::vector<detail::DsaRowRun> runs{{&slot[0], 0, 2, 2048}, {&slot[1], 2, 4, 5001}, {&slot[2], 7, 9, 16001}};
  const size_t cells = size_t(kGlm5NextDsaSelectRows) * ws.dsa_sel_stride;
  Device<int> ref(cells), got(cells), ref_n(kGlm5NextDsaSelectRows), got_n(kGlm5NextDsaSelectRows);
  auto poison = [&] {
    HIP_OK(hipMemset(ws.dsa_sel_indices_batch, 0xa5, cells * sizeof(int)));
    HIP_OK(hipMemset(ws.dsa_n_sel_batch, 0xa5, kGlm5NextDsaSelectRows * sizeof(int)));
  };
  auto keep = [&](Device<int>& ids, Device<int>& n) {
    HIP_OK(hipMemcpy(ids.p, ws.dsa_sel_indices_batch, cells * sizeof(int), hipMemcpyDeviceToDevice));
    HIP_OK(hipMemcpy(n.p, ws.dsa_n_sel_batch, kGlm5NextDsaSelectRows * sizeof(int), hipMemcpyDeviceToDevice));
  };
  poison();
  for (const auto& run : runs) {
    for (int i = 0; i < run.rows; ++i) {
      const int row = run.first + i, len = run.pos0 + i + 1;
      detail::SelectDsaDecodeRow(g, *run.idx, len, len, kFirstQuery + row, ws,
                                 ws.dsa_sel_indices_batch + size_t(row) * ws.dsa_sel_stride, ws.dsa_n_sel_batch + row,
                                 nullptr);
    }
  }
  keep(ref, ref_n);
  poison();
  if (!detail::SelectDsaRowRuns(g, runs, kFirstQuery, ws, nullptr)) Fail("row runs were not selected");
  keep(got, got_n);
  Same(ref, got, "row runs");
  Same(ref_n, got_n, "row runs count");
  if (detail::SelectDsaRowRuns(g, {}, 0, ws, nullptr)) Fail("no rows");
  if (detail::SelectDsaRowRuns(g, {{&slot[0], 0, 1, kDsaSampleMinBlocks * 4}}, 0, ws, nullptr)) Fail("sampled row");
}

void CheckDecodeAttention() {
  CheckLaneMoves();
  CheckLatentProjections<1>(1, 192);
  CheckLatentProjections<4>(3, 256);
  CheckLatentProjections<4>(4, 131);
  CheckLatentProjections<8>(7, 192);
  CheckLatentProjections<16>(16, 61);
  CheckOneKeyWeight();
  CheckSelectRows();
  CheckRowRuns();
}
