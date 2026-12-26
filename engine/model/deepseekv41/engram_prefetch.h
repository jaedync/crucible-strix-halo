#pragma once

#include "../../layers/engram_prefetch.h"
#include "engram_reader.h"

namespace crucible::deepseekv41 {

inline constexpr char kEngramErrorPrefix[] = "deepseek_v41: ";
template <class Buffer>
using EngramPrefetchPool = engram::EngramPrefetchPool<Buffer, 8, kEngramErrorPrefix>;

}  // namespace crucible::deepseekv41
