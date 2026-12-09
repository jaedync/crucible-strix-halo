// The LDS budget of the QSA union flash. One part's block mask and its fixed tables must fit in 64 KiB;
// a part that does not fit runs the per-row flash instead. The choice depends only on the part's end (pos0 + R), so a
// Pre cut piece must end on the same side of the budget as the whole part (PrefillPreCutValid).
#pragma once

namespace crucible::prefill {
constexpr int kUnionStaticLds = (16 * 256 + 2 * 16) * (int)sizeof(int), kUnionMaxLds = 65536;
// True when a part of `R` rows from `pos0` runs the union flash; false runs the per-row flash.
inline bool QsaUnionFits(int pos0, int R) {
  return (pos0 + R - 1) / 4 + 1 + kUnionStaticLds <= kUnionMaxLds;
}

// 8-wave work partition for QsaUnionStageKernel:
//   - Flash-Next (kQsaGqa == 12, m_tiles == 3): 6 QK/Softmax waves + 2 K/V loader waves (128 dims/wave, 16 b128).
//   - Qwen4      (kQsaGqa == 8,  m_tiles == 2): 4 QK/Softmax waves + 4 K/V loader waves (64 dims/wave, 8 b128).
// Assigning the remaining waves to K/V loading keeps all 8 waves active in QK+Load and Softmax+Load,
// halves per-loader V transpose LDS stores and VMEM issue count, and preserves bit-exact QK/PV order.
constexpr int kQsaStageWaves = 8;

#ifdef __HIPCC__
#define QSA_STAGE_HD __host__ __device__ constexpr
#else
#define QSA_STAGE_HD constexpr
#endif

QSA_STAGE_HD int QsaStageLoadersForMTiles(int m_tiles) { return kQsaStageWaves - 2 * m_tiles; }
QSA_STAGE_HD int QsaStageLoaderDims(int loaders) { return 256 / loaders; }
QSA_STAGE_HD int QsaStageLoaderVecs(int loaders) { return QsaStageLoaderDims(loaders) / 8; }

QSA_STAGE_HD int QsaStageKeyOf(int map, int lane, int i, int vecs) {
  const int lo = lane & 15;
  const int half_vecs = vecs >> 1;
  return map == 0 ? lane : lo + 16 * (i / half_vecs);
}

QSA_STAGE_HD int QsaStageChunkOf(int map, int lane, int i, int vecs) {
  const int hi = lane >> 4;
  const int half_vecs = vecs >> 1;
  return map == 0 ? i : 2 * (i & (half_vecs - 1)) + hi;
}

QSA_STAGE_HD int QsaStageLoadByteOffset(int map, int g, int slice, int loaders, int hi, int i, int vecs) {
  const int half_vecs = vecs >> 1;
  const int slice_bytes = QsaStageLoaderDims(loaders) * 2;
  const int base = g * 512 + slice * slice_bytes + (map == 1 ? hi * 16 : 0);
  const int soff = map == 0 ? i * 16 : (i & (half_vecs - 1)) * 32;
  return base + soff;
}

#undef QSA_STAGE_HD
}  // namespace crucible::prefill
