#include "../engine/gfx1151/limits.h"
#include "../engine/layers/packed_state.h"
#include "../engine/model/flashnext/geometry.h"
#include <cassert>
#include <cstdint>
#include <type_traits>

struct StateArgs { const int* state; int position; int row; };
// Host size mirrors matching GdnArgs (16 pointers/ints) and QsaArgs (20 pointers/ints) in engine/layers/ops.h.
struct GdnArgsLike { const void* p[14]; int i[8]; };
struct QsaArgsLike { const void* p[16]; int i[10]; };

int main() {
  static_assert(crucible::kMaxStreams == 16);
  static_assert(std::is_trivially_copyable_v<crucible::PackedStateArgs<StateArgs, crucible::kMaxStreams>>);
  static_assert(sizeof(crucible::PackedStateArgs<GdnArgsLike, crucible::kMaxStreams>) <= 4096);
  static_assert(sizeof(crucible::PackedStateArgs<QsaArgsLike, crucible::kMaxStreams>) +
                    sizeof(int[crucible::kMaxStreams]) <= 4096);
  int state[crucible::kMaxStreams];
  int streams[crucible::kMaxStreams];
  for (int i = 0; i < crucible::kMaxStreams; ++i) {
    state[i] = 17 + i * 13;
    streams[i] = (i * 7 + 3) % crucible::kMaxStreams;
  }
  for (int count = 1; count <= crucible::kMaxStreams; ++count) {
    crucible::PackedStateArgs<StateArgs, crucible::kMaxStreams> args{};
    for (int row = 0; row < count; ++row)
      args.rows[row] = {state + streams[row], streams[row] * 11, row};
    const auto copy = args;
    args.rows[0] = {nullptr, -1, -1};
    for (int row = 0; row < count; ++row) {
      assert(copy.rows[row].state == state + streams[row]);
      assert(copy.rows[row].position == streams[row] * 11);
      assert(copy.rows[row].row == row);
    }
    for (int row = count; row < crucible::kMaxStreams; ++row) assert(copy.rows[row].state == nullptr);
  }
}
