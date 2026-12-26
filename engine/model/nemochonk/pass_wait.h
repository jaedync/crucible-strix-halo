// SPDX-License-Identifier: Apache-2.0
// Forwarding alias for crucible::runtime::PassWait and StreamEvent (engine/runtime/pass_wait.h).
// Kept in engine/model/nemochonk/pass_wait.h so active NemoChonk branches stay conflict-free.
#pragma once

#ifdef __HIPCC__
#include "weights.h"
#endif
#include "../../runtime/pass_wait.h"

namespace crucible::nemochonk {

using crucible::runtime::PassWait;
#ifdef __HIPCC__
using crucible::runtime::StreamEvent;
#endif

}  // namespace crucible::nemochonk
