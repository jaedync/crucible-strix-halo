// The one trunk layer loop of every forward pass.
// Decode, batch, packed verification and prefill each give three callables: the pre-layer input (PLE
// before the layers where the model config says PleBefore), the layer body, and what runs after the
// layer (dumps, the prefill interleave hook). Do not add another loop over the trunk layers:
// tests/test_layer_loops.py allows exactly one, here.
// Host code only. The callables are inline lambdas, so the launches and their order do not change.
#pragma once

#include "../model/flashnext/geometry.h"

namespace crucible {

template <class Pre, class Body, class After>
inline void RunTrunk(Pre&& pre, Body&& body, After&& after) {
  for (int l = 0; l < kLayers; ++l) {
    if (PleBefore(l)) pre(l);
    body(l);
    after(l);
  }
}

// Recurrent-depth trunk driver when CRUCIBLE_LOOP_ADAPTER is active on a request (passes >= 1).
// passes == 1 runs layers 0..47 once with coda LoRAs enabled on [core_end, core_end + coda);
// passes >= 2 loops core layers [core_start, core_end) `passes` times with WorkspaceEntry and CrossPassMixers.
// Uses explicit segment bounds so test_layer_loops.py keeps its single kLayers-bounded trunk loop.
template <class Pre, class StepBody, class After, class SaveAnchor, class SaveMprev, class WsEntry, class Mixer,
          class PostCore>
inline void RunTrunkLooped(int passes, int core_start, int core_end, int n_layers, Pre&& pre, StepBody&& body,
                           After&& after, SaveAnchor&& save_anchor, SaveMprev&& save_mprev, WsEntry&& ws_entry,
                           Mixer&& mixer, PostCore&& post_core) {
  int logical_idx = 0;
  // 1. Prelude [0, core_start)
  for (int l = 0; l < core_start; ++l) {
    if (PleBefore(l)) pre(l);
    body(l, 0);
    after(logical_idx++);
  }
  if (passes >= 2) save_anchor();
  // 2. Core pass 0 [core_start, core_end)
  for (int l = core_start; l < core_end; ++l) {
    body(l, 0);
    after(logical_idx++);
  }
  if (passes >= 2) {
    save_mprev();
    // 3. Extra core passes p = 1..passes-1
    for (int p = 1; p < passes; ++p) {
      ws_entry(p - 1);
      for (int l = core_start; l < core_end; ++l) {
        mixer(p - 1, l - core_start);
        body(l, p);
        after(logical_idx++);
      }
      if (p + 1 < passes) save_mprev();
    }
    post_core();
  }
  // 4. Coda [core_end, n_layers)
  for (int l = core_end; l < n_layers; ++l) {
    body(l, 0);
    after(logical_idx++);
  }
}

}  // namespace crucible
