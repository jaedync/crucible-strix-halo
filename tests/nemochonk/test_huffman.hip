// SPDX-License-Identifier: Apache-2.0
#include "huffman_fixture.h"
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/weights.h"
#include <cstring>
#include <stdexcept>

namespace {
namespace k = crucible::nemochonk::kernels;
namespace h = k::huffman;
using fixture::Buffer;

void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Projection {
  crucible::nemochonk::LosslessMatrix matrix;
  std::vector<h::Row> headers;

  explicit Projection(const std::vector<uint16_t>& weights) {
    matrix.Load(weights);
    headers.resize(matrix.view.rows);
    crucible::nemochonk::Buffer::Fetch(headers.data(),matrix.view.index,headers.size()*sizeof(h::Row));
  }
};

void SpecialValues() {
  // Include all BF16 encodings and a compressible group with exceptional
  // operands. Check bits before any floating-point operation can quiet a NaN.
  std::vector<uint16_t> weights(24*h::kCols);
  for (size_t i=0;i<65536;++i) weights[i]=uint16_t(i);
  const uint16_t special[]={0x8000,0x0001,0x8001,0x7f80,0xff80,0x7fc1,0xff81};
  std::copy_n(special,std::size(special),weights.end()-h::kCols);
  const Projection p(weights);
  Check(!p.headers.back().Raw(),"special values need a compressed group");
  const auto view = p.matrix.view;
  Buffer<uint16_t> out(weights.size());
  NK_CHECK(h::ExpandRows(view,0,view.rows,out.ptr,nullptr));
  Check(out.Get()==weights,"special BF16 bits changed");
}

void Compare(int n, int width) {
  const auto weights = huffman_fixture::Weights(n,width,true);
  const Projection p(weights);
  Check(p.headers[1].Raw() && std::count_if(p.headers.begin(),p.headers.end(),[](const auto& r){ return r.Raw(); })==1,
        "expected one native group");
  const auto view = p.matrix.view;
  Buffer<uint16_t> native(weights), scratch(weights.size());
  Buffer<float> x(huffman_fixture::Inputs(64,width)), a(64*n+32), b(a.n);
  NK_CHECK(h::ExpandRows(view,0,view.rows,scratch.ptr,nullptr));
  Check(scratch.Get()==weights,"BF16 expansion");
  auto project = [&](int rows, size_t capacity) {
    return h::ProjectExact(view,x.ptr,b.ptr,rows,n,width,scratch.ptr,capacity,nullptr);
  };
  Check(project(0,scratch.n)==hipErrorInvalidValue,"accepted zero rows");
  Check(project(4097,scratch.n)==hipErrorInvalidValue,"accepted excessive rows");
  Check(project(64,scratch.n-1)==hipErrorInvalidValue,"accepted short scratch");
  Check(h::ExpandRows(view,view.rows,1,scratch.ptr,nullptr)==hipErrorInvalidValue,"accepted past end");
  for (int rows : huffman_fixture::batches) {
    NK_CHECK(hipMemset(a.ptr,0xff,a.n*sizeof(float)));
    NK_CHECK(hipMemset(b.ptr,0x7f,b.n*sizeof(float)));
    NK_CHECK(hipMemset(scratch.ptr,0xff,scratch.n*sizeof(uint16_t)));
    NK_CHECK(k::DenseDecode(native.ptr,x.ptr,a.ptr,rows,n,width,n,nullptr));
    NK_CHECK(project(rows,rows<=8 ? 0 : scratch.n));
    const auto expected = a.Get(), actual = b.Get();
    const size_t count = size_t(rows)*n;
    if (std::memcmp(expected.data(),actual.data(),count*sizeof(float))) {
      for (size_t i=0;i<count;++i) if (std::memcmp(&expected[i],&actual[i],sizeof(float))) {
        std::fprintf(stderr,"n=%d k=%d R=%d i=%zu expected=%a got=%a\n",n,width,rows,i,expected[i],actual[i]);
        throw std::runtime_error("FP32 parity");
      }
    }
    for (size_t i=0;i<count;++i) Check(std::isfinite(actual[i]),"nonfinite output");
    for (size_t i=count;i<b.n;++i) Check(std::bit_cast<uint32_t>(actual[i])==0x7f7f7f7f,"output overrun");
    std::printf("PASS n=%d k=%d R=%d FP32=%zu max_abs=0.000000 ulp=0\n",n,width,rows,count);
  }
}
}  // namespace

int main() try {
  SpecialValues();
  for (auto s : huffman_fixture::shapes) Compare(s.n,s.k);
  // Nine groups leave seven tail waves in the final workgroup.
  for (int width : {768,1536,3072}) Compare(9*3072/width,width);
} catch (const std::exception& e) {
  std::fprintf(stderr,"FAIL: %s\n",e.what());
  return 1;
}
