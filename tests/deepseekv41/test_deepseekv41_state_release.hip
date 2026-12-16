// Host-only test: hipcc -std=c++20 --offload-host-only --offload-arch=gfx1151
// The empty arena does not require a GPU or a live HIP context.
#include "../../engine/model/deepseekv41/gpu_state.h"

#include <cassert>

int main() {
  crucible::deepseekv41::Dsv41DeviceState state;
  for (int end : {2048, 512}) {
    state.pos = end;
    state.pending_decoder_begin = end - 140;
    state.mtp_pos = end;
    state.Release();
    assert(state.pos == 0);
    assert(state.pending_decoder_begin == 0);
    assert(state.mtp_pos == 0);
  }
}
