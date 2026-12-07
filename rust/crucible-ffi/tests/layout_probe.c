/* The C layout of the ABI structs, for the Rust layout test (tests/fake_abi.rs). Built into the fake library only. */
#include <stddef.h>

#include "crucible_c_api.h"
#include "crucible_plugin_v1.h"

#define ENTRY(type, field) offsetof(type, field)

const size_t crucible_layout_probe[] = {
    sizeof(crucible_load_cfg_t),
    ENTRY(crucible_load_cfg_t, checkpoint),
    ENTRY(crucible_load_cfg_t, mtp_window),
    ENTRY(crucible_load_cfg_t, reserved),
    sizeof(crucible_engine_info_t),
    ENTRY(crucible_engine_info_t, is_fake),
    sizeof(crucible_session_cfg_t),
    ENTRY(crucible_session_cfg_t, fit),
    sizeof(crucible_session_info_t),
    ENTRY(crucible_session_info_t, pass_rows),
    sizeof(crucible_open_req_t),
    ENTRY(crucible_open_req_t, ids),
    ENTRY(crucible_open_req_t, n_ids),
    ENTRY(crucible_open_req_t, max_tokens),
    ENTRY(crucible_open_req_t, stop_ids),
    ENTRY(crucible_open_req_t, n_stop_ids),
    ENTRY(crucible_open_req_t, temperature),
    ENTRY(crucible_open_req_t, seed),
    ENTRY(crucible_open_req_t, repetition_penalty),
    sizeof(crucible_event_t),
    ENTRY(crucible_event_t, request_id),
    ENTRY(crucible_event_t, token),
    ENTRY(crucible_event_t, prompt_tokens),
    ENTRY(crucible_event_t, slot_context),
    ENTRY(crucible_event_t, prefill_seconds),
    ENTRY(crucible_event_t, has_draft),
    ENTRY(crucible_event_t, draft_steps),
    ENTRY(crucible_event_t, message),
    sizeof(crucible_serve_cfg_t),
    ENTRY(crucible_serve_cfg_t, checkpoint),
    ENTRY(crucible_serve_cfg_t, args),
    ENTRY(crucible_serve_cfg_t, n_args),
    sizeof(crucible_plugin_v1_t),
    ENTRY(crucible_plugin_v1_t, abi_version),
    ENTRY(crucible_plugin_v1_t, family_name),
    ENTRY(crucible_plugin_v1_t, build_info),
    ENTRY(crucible_plugin_v1_t, c_abi_version),
    ENTRY(crucible_plugin_v1_t, last_error),
    ENTRY(crucible_plugin_v1_t, serve_start),
    ENTRY(crucible_plugin_v1_t, serve_command),
    ENTRY(crucible_plugin_v1_t, serve_stop),
    ENTRY(crucible_plugin_v1_t, session_free),
};
const size_t crucible_layout_probe_len = sizeof crucible_layout_probe / sizeof crucible_layout_probe[0];
