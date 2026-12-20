// Both builders use the same key order. Only the byte mask scales with context.
#pragma once

namespace crucible::prefill {
constexpr int kUnionStaticLds = (16 * 256 + 2 * 16) * (int)sizeof(int), kUnionMaxLds = 65536;
constexpr int QsaUnionBitmapBytes(int end) { return (end - 1) / 4 + 1; }
constexpr bool QsaUnionUseBitmap(int end) {
  return QsaUnionBitmapBytes(end) + kUnionStaticLds <= kUnionMaxLds;
}

// Exact numerics keeps the baseline's 64-key per-row reduction above the
// bitmap limit. Exact checkpoint resumes use the four-row grid even when
// exact numerics is off: a cut may split an eight-row sparse mask bucket.
enum class QsaUnionMode { PerRow, FourRows, AllowEight };
constexpr QsaUnionMode QsaUnionModeFor(int end, bool exact, bool split, bool exact_resume) {
  if (exact && !QsaUnionUseBitmap(end)) return QsaUnionMode::PerRow;
  return exact || split || exact_resume ? QsaUnionMode::FourRows : QsaUnionMode::AllowEight;
}

// 8-wave work partition for QsaUnionStageKernel (4-row tile) and QsaUnionStage8Kernel (Qwen4 8-row tile):
//   - Flash-Next 4-row (kQsaGqa == 12, m_tiles == 3): 6 QK/Softmax waves + 2 K/V loader waves (128 dims/wave, 16 b128).
//   - Qwen4      4-row (kQsaGqa == 8,  m_tiles == 2): 4 QK/Softmax waves + 4 K/V loader waves (64 dims/wave, 8 b128).
//   - Qwen4      8-row (kQsaGqa == 8,  m_tiles == 4): 4 QK/Softmax waves (1 M-tile x 2 key-tiles/wave, reusing qf[16])
//                                                   + 4 K/V loader waves (64 dims/wave = full 128B L0/L2 line/loader).
// Assigning the remaining waves to K/V loading keeps all 8 waves active in QK+Load and Softmax+Load,
// avoids cross-CU 128B cache-line splitting, and preserves exact QK/PV reduction order within each step.
constexpr int kQsaStageWaves = 8;

#ifdef __HIPCC__
#define QSA_STAGE_HD __host__ __device__ constexpr
#else
#define QSA_STAGE_HD constexpr
#endif

QSA_STAGE_HD int QsaStageLoadersForMTiles(int m_tiles) { return kQsaStageWaves - 2 * m_tiles; }
QSA_STAGE_HD int QsaStage8LoadersForMTiles(int m_tiles) { return kQsaStageWaves - m_tiles; }
QSA_STAGE_HD int QsaStageLoaderDims(int loaders) { return 256 / loaders; }
QSA_STAGE_HD int QsaStageLoaderVecs(int loaders) { return QsaStageLoaderDims(loaders) / 8; }

// Collapse an 8-bit row mask (rows 0..7) into a 4-bit M-tile mask for Qwen4 (2 rows per 16-row WMMA tile).
QSA_STAGE_HD int QsaUnion8TileMaskOf(unsigned char row_mask) {
  const int m = static_cast<int>(row_mask);
  const int m2 = m | (m >> 1);
  return (m2 & 1) | ((m2 >> 1) & 2) | ((m2 >> 2) & 4) | ((m2 >> 3) & 8);
}

// Conflict-free packed ds_store_b32 mapping for Map == 1 staging of vt[256][40] (20 dwords/row).
// Even lanes write rows d0 + {0..3} and odd lanes write rows d0 + {4..7}; hi == 1 flips key halves
// (0..15 <-> 16..31) against hi == 0. Because 4*20 = 80 == 16 (mod 32) and 8*20 = 160 == 0 (mod 32),
// the four 8-lane groups (hi, odd) hit distinct 8-bank blocks {0..7, 8..15, 16..23, 24..31}.
QSA_STAGE_HD int QsaStageVPackedRow(int slice, int loader_dims, int j, int hi, int odd, int q) {
  return slice * loader_dims + j * 16 + hi * 8 + (odd << 2) + q;
}
QSA_STAGE_HD int QsaStageVPackedCol32(int hi, int lo, int pass) {
  const int key_half = (pass == 0) ? hi : (1 - hi);
  return (key_half << 3) | (lo >> 1);
}
QSA_STAGE_HD int QsaStageVPackedBank(int row, int col32, int pad_halves) {
  return (row * (pad_halves >> 1) + col32) & 31;
}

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
