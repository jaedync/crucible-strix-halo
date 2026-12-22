// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../engine/model/nemochonk/kernels/w2_layout.h"

// Independent host versions of the W2 layout. They move one nibble at a time.
namespace w2_test {
namespace w2=crucible::nemochonk::kernels::w2;
inline unsigned Get(const std::vector<uint8_t>& v,size_t i) { return (v[i/2]>>(4*(i&1)))&15; }

// The dense kernels read the striped layout. Restore the checkpoint order.
template<class Offset> std::vector<uint8_t> RowMajor(const std::vector<uint8_t>& striped,Offset offset) {
  std::vector<uint8_t> out(striped.size());
  for (size_t i=0;i<out.size();++i) out[i]=striped[offset(i)];
  return out;
}
inline std::vector<uint8_t> ColumnMajor(const std::vector<uint8_t>& row_major) {
  std::vector<uint8_t> out(row_major.size());
  for (int at=0;at<w2::kOut;++at) for (int k=0;k<w2::kIn;++k) {
    const size_t dst=size_t(w2::Offset(at/w2::kLineRows,k))*2+at%w2::kLineRows;
    out[dst/2]|=Get(row_major,size_t(w2::Row(at))*w2::kIn+k)<<(4*(dst&1));
  }
  return out;
}
}  // namespace w2_test
