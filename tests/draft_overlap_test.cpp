// Pure-host unit tests for AsyncHead GEMV dispatch selection (engine/runtime/draft_overlap.h, FN-01):
// verifies wide (K7/K8), K6, and K5 dispatch with and without front-order tiles across R=1..8 for both
// modular and monolithic build paths.
#include "../engine/runtime/draft_overlap.h"

#include <cassert>
#include <cstdio>

namespace {

struct FakeGroup {
  const void* d_front = nullptr;
  bool has_k6 = false;
  bool wide = false;
};

struct DispatchCall {
  int R = 0;
  int K = 0;
  bool wide = false;
  bool has_k6 = false;
  bool front = false;
};

template <int R>
void CheckMonolithicRow() {
  for (bool wide : {false, true}) {
    for (bool has_k6 : {false, true}) {
      for (bool front : {false, true}) {
        const int dummy = 0;
        const FakeGroup g{front ? &dummy : nullptr, has_k6, wide};
        DispatchCall got{};
        int calls = 0;
        DispatchAsyncHeadGemv<R>(g, [&]<int K, bool Front>() {
          got.R = R;
          got.K = K;
          got.front = Front;
          ++calls;
        });
        assert(calls == 1);
        assert(got.R == R);
        assert(got.front == front);
        const int expected_k = wide ? crucible::kMaxWideDecodeK : (has_k6 ? 6 : 5);
        assert(got.K == expected_k);
      }
    }
  }
}

void CheckModular() {
  for (int R = 1; R <= 8; ++R) {
    for (bool wide : {false, true}) {
      for (bool has_k6 : {false, true}) {
        for (bool front : {false, true}) {
          const int dummy = 0;
          const FakeGroup g{front ? &dummy : nullptr, has_k6, wide};
          DispatchCall got{};
          int calls = 0;
          DispatchAsyncHeadGemvModular(R, g, [&](int r, bool w, bool k6, bool fr) {
            got.R = r;
            got.wide = w;
            got.has_k6 = k6;
            got.front = fr;
            ++calls;
          });
          assert(calls == 1);
          assert(got.R == R && got.wide == wide && got.has_k6 == has_k6 && got.front == front);
        }
      }
    }
  }
}

}  // namespace

int main() {
  static_assert(crucible::kMaxWideDecodeK == 8);
  CheckMonolithicRow<1>();
  CheckMonolithicRow<2>();
  CheckMonolithicRow<3>();
  CheckMonolithicRow<4>();
  CheckMonolithicRow<5>();
  CheckMonolithicRow<6>();
  CheckMonolithicRow<7>();
  CheckMonolithicRow<8>();
  CheckModular();
  std::puts("draft_overlap_test: ok");
  return 0;
}
