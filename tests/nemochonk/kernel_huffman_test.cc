// clang++ -std=c++20 -O2 -I. tests/nemochonk/kernel_huffman_test.cc -o test-huffman
// Optional: test-huffman --full | --encode | PATH OFFSET_BYTES ROWS
#include "../../bench/nemochonk_kernels/huffman_input.h"
#include "../../engine/model/nemochonk/kernels/huffman_wave.h"

#include "huffman_fixture.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace h = crucible::nemochonk::kernels::huffman;

namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// Exercise the device reader against the original bits. The independent host
// reader below uses absolute bit positions instead of this sliding window.
template<class Pair>
void VisitWave(const h::Packed& packed, size_t r, Pair visit) {
  const auto& row = packed.rows[r];
  if (row.Raw()) {
    for (unsigned j=0; j<h::kCols; j+=2) visit(j,packed.words[row.start[0]+j/2]);
    return;
  }
  const auto* low = packed.words.data() + row.start[0] - h::kCols / 4;
  for (unsigned lane = 0; lane < 32; ++lane) {
    uint32_t even = 0, odd = 0;
    for (unsigned j = 0; j < lane; ++j) {
      even += row.lengths[j] & 0x00ff00ff;
      odd += (row.lengths[j] >> 8) & 0x00ff00ff;
    }
    for (unsigned g = 0; g < 4; ++g) {
      const unsigned start = ((g % 2 ? odd : even) >> (g / 2 * 16)) & 0xffff;
      h::Window window;
      std::memcpy(&window, packed.words.data() + row.start[g] + start / 32, sizeof(window));
      window.Advance(start & 31);
      for (unsigned t = 0; t < 3; ++t) {
        const auto* bytes = low + ((t * 2 + g / 2) * 32 + lane) * 4 + g % 2 * 2;
        const auto col = g * 768 + t * 256 + lane * 8;
        for (unsigned j = 0; j < 4; ++j) {
          const auto pair = window.Next(packed.table.data(), packed.escape_bits, bytes[j / 2], j % 2);
          visit(col+2*j,pair);
        }
      }
    }
  }
}

h::Packed RoundTrip(std::span<const uint16_t> input) {
  auto packed = h::Pack(input);
  Check(packed.rows.size() * h::kCols == input.size(), "row count");
  for (size_t r = 0; r < packed.rows.size(); ++r) {
    VisitWave(packed,r,[&](unsigned col,uint32_t pair) {
      const auto* w = input.data()+r*h::kCols+col;
      Check((pair&65535)==w[0] && (pair>>16)==w[1],"lane reader");
    });
    const auto decoded = h::DecodeRow(packed, r);
    Check(std::equal(decoded.begin(), decoded.end(), input.data() + r * h::kCols), "round trip");
  }
  return packed;
}

float Expand(uint16_t w) { return std::bit_cast<float>(uint32_t(w)<<16); }

// Independent scalar model of HeadKernel and DenseKernel in decode.h.
float DenseDot(const uint16_t* w,const float* x,int k) {
  float lanes[32]{};
  for (int lane=0;lane<32;++lane) {
    float sums[4]{};
    for (int base=0;base<k;base+=256) {
      float& acc=sums[k==3072 ? base/768 : 0];
      for (int i=0;i<8;++i) {
        const int j=base+lane*8+i;
        acc=std::fma(Expand(w[j]),x[j],acc);
      }
    }
    lanes[lane]=k==3072 ? (sums[0]+sums[1])+(sums[2]+sums[3]) : sums[0];
  }
  if (k==3072) {
    for (int d=1;d<32;d*=2) for (int i=0;i<32;i+=2*d) lanes[i]+=lanes[i+d];
  } else {
    for (int d=16;d;d/=2) for (int i=0;i<d;++i) lanes[i]+=lanes[i+d];
  }
  return lanes[0];
}

// Decode a group once for the whole batch. Short rows reset at logical
// row boundaries, not at each 768-value stream boundary.
void CompareGroup(const h::Packed& packed,size_t group,const uint16_t* w,int k,std::span<const float> x) {
  const int rows=x.size()/k;
  const int count=h::kCols/k;
  using Lanes=std::array<float,32>;
  std::vector<std::array<Lanes,4>> sums(rows);
  VisitWave(packed,group,[&](unsigned col,uint32_t pair) {
    for (int r=0;r<rows;++r) {
      auto& a=sums[r][k==3072 ? col/768 : col/k][(col/8)%32];
      const auto* src=x.data()+r*k+col%k;
      a=std::fma(Expand(pair>>16),src[1],std::fma(Expand(pair),src[0],a));
    }
  });
  std::vector<float> actual(rows*count),expected(rows*count);
  for (int r=0;r<rows;++r) for (int j=0;j<count;++j) {
    auto lanes=sums[r][j];
    if (k==3072) for (int i=0;i<32;++i) {
      const auto& a=sums[r];
      lanes[i]=(a[0][i]+a[1][i])+(a[2][i]+a[3][i]);
    }
    for (int step=0;step<5;++step) {
      const int d=k==3072 ? 1<<step : 16>>step;
      const auto prev=lanes;
      const int active=k==3072 ? 32 : 32-d;
      for (int i=0;i<active;++i) lanes[i]+=prev[k==3072 ? (i^d) : i+d];
    }
    actual[r*count+j]=lanes[0];
    expected[r*count+j]=DenseDot(w+group*h::kCols+j*k,x.data()+r*k,k);
  }
  Check(!std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float)),"FP32 reduction order");
}

void TestProjections(bool full) {
  size_t outputs=0;
  for (auto s : huffman_fixture::shapes) {
    const auto w=huffman_fixture::Weights(s.n,s.k,true);
    const auto packed=RoundTrip(w);
    Check(packed.RawRows()==1 && packed.rows[1].Raw(),"mixed projection layout");
    for (int r : huffman_fixture::batches) {
      const auto x=huffman_fixture::Inputs(r,s.k);
      for (size_t group=0;group<packed.rows.size();++group) {
        if (!full && group>1 && group+1<packed.rows.size()) continue;
        CompareGroup(packed,group,w.data(),s.k,x);
        outputs+=r*(h::kCols/s.k);
      }
    }
  }
  std::printf("PASS 8 projection shapes, native and compressed FP32 reductions, outputs=%zu\n",outputs);
}

void MeasureEncode() {
  using Clock=std::chrono::steady_clock;
  double total=0;
  for (auto s : huffman_fixture::shapes) {
    const auto w=huffman_fixture::Weights(s.n,s.k,false);
    size_t bytes=0;
    const auto start=Clock::now();
    for (int i=0;i<s.copies;++i) bytes+=h::Pack(w).Bytes();
    const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    std::printf("n=%d k=%d copies=%d bytes=%zu ms=%.3f\n",s.n,s.k,s.copies,bytes,ms);
    total+=ms;
  }
  std::printf("synthetic serial encode ms=%.3f\n",total);
}

void TestWindowLimit() {
  // Lane 0 uses 120 bits. Lane 1 needs the entire next window, including
  // one 18-bit literal. The eight alignment bits belong to lane 0.
  std::vector<h::detail::Code> codes(65536,{0,10});
  std::array<uint16_t,h::kCols> input{};
  const unsigned at = h::detail::Column(0,0,1);
  input[at]=0x0100;
  const unsigned symbol=h::detail::HuffPair(input.data()+at);
  codes[symbol]={1,18};
  std::array<uint32_t,h::kCols/2> words{};
  h::Row row;
  unsigned used;
  Check(h::detail::EncodeRow(input.data(),codes,0,row,words.data(),used),"128-bit window");
  Check((row.lengths[0]&255)==128 && (row.lengths[1]&255)==128,"lane alignment");
  Check(words[row.start[0]+4]==1,"literal position");
  codes[symbol].length=19;
  row={};
  words.fill(0);
  Check(!h::detail::EncodeRow(input.data(),codes,0,row,words.data(),used),"129-bit row fallback");
}

void TestSynthetic() {
  TestWindowLimit();
  std::array<uint16_t,h::kCols> special{0x8000,0x0001,0x8001,0x7f80,0xff80,0x7fc1,0xff81};
  Check(RoundTrip(special).RawRows()==0,"single compressed group with special values");
  std::mt19937 rng(0x345fa106);
  std::vector<uint16_t> weights(48 * h::kCols, 0x8000);
  const auto constant = RoundTrip(weights);
  Check(constant.RawRows() == 0 && constant.Bytes() < weights.size() * 3 / 2, "one-symbol alphabet");

  // Include both signs of zero, subnormals, infinities and every NaN payload.
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<uint16_t>(i);
  RoundTrip(weights);
  for (auto& w : weights) w = static_cast<uint16_t>(rng());
  Check(RoundTrip(weights).RawRows() == 48, "incompressible fallback");

  // The low bytes are arbitrary. Inject an infrequent pair into each row to
  // exercise the literal path, then place raw rows between compressed rows.
  constexpr unsigned high[] = {0x3c, 0xbc, 0x3c, 0xbc, 0x3b, 0xbb, 0x3d, 0xbd};
  for (auto& w : weights) w = static_cast<uint16_t>((high[rng() % 8] << 8) | (rng() & 255));
  for (unsigned r = 0; r < 48; ++r) {
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned index = r * h::kCols + i * 32 + 2 * (r % 4);
      weights[index] = static_cast<uint16_t>(rng());
      weights[index + 1] = static_cast<uint16_t>(rng());
    }
    if (r % 13 == 3) {
      for (unsigned i = 0; i < h::kCols; ++i) weights[r * h::kCols + i] = static_cast<uint16_t>(rng());
    }
  }
  const auto mixed = RoundTrip(weights);
  Check(mixed.RawRows() == 4, "mixed row layout");
  const auto again = h::Pack(weights);
  Check(mixed.words == again.words && mixed.rows == again.rows && mixed.table == again.table &&
            mixed.escape_bits == again.escape_bits,
        "non-deterministic codebook or packing");

  for (size_t n : {size_t(0), size_t(h::kCols - 1), size_t(h::kCols + 1)}) {
    try {
      h::Pack(std::span(weights).first(n));
      throw std::runtime_error("invalid matrix size accepted");
    } catch (const std::invalid_argument&) {
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc==2 && std::string_view(argv[1])=="--encode") { MeasureEncode(); return 0; }
  const bool full=argc==2 && std::string_view(argv[1])=="--full";
  TestSynthetic();
  TestProjections(full);
  std::puts("PASS deterministic Huffman round trip, all BF16 bit patterns and raw fallback");
  if (argc == 4) {
    const auto weights = h::ReadMatrix(argv[1], argv[2], argv[3]);
    const auto packed = RoundTrip(weights);
    std::printf("PASS rows=%zu cols=%u raw_rows=%zu native_bytes=%zu packed_bytes=%zu bits_per_weight=%.6f\n",
                packed.rows.size(), h::kCols, packed.RawRows(), weights.size() * 2, packed.Bytes(),
                8.0 * packed.Bytes() / weights.size());
  } else if (argc != 1 && !full) {
    throw std::invalid_argument("usage: test-huffman [--full | --encode | PATH OFFSET_BYTES ROWS]");
  }
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
