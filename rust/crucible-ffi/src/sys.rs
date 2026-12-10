//! Raw declarations of engine/ffi/crucible_c_api.h. Keep in step with the header: tests/fake_abi.rs compares every
//! struct size and the offsets of key fields with the C compiler's layout.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void};

pub const CRUCIBLE_ABI_VERSION: u32 = 1;
pub const CRUCIBLE_PLUGIN_ABI_VERSION: u32 = 1;
pub const CRUCIBLE_PLUGIN_ENTRY_SYMBOL: &str = "crucible_plugin_v1\0";

pub const CRUCIBLE_OK: i32 = 0;
pub const CRUCIBLE_E_INVALID_ARGUMENT: i32 = -1;
pub const CRUCIBLE_E_ABI: i32 = -2;
pub const CRUCIBLE_E_WRONG_THREAD: i32 = -3;
pub const CRUCIBLE_E_REENTRANT: i32 = -4;
pub const CRUCIBLE_E_BUSY: i32 = -5;
pub const CRUCIBLE_E_REFUSED: i32 = -6;
pub const CRUCIBLE_E_POISONED: i32 = -7;
pub const CRUCIBLE_E_OUT_OF_MEMORY: i32 = -8;
pub const CRUCIBLE_E_ENGINE: i32 = -9;
pub const CRUCIBLE_E_UNKNOWN: i32 = -10;
pub const CRUCIBLE_E_DEVICE: i32 = -11;
pub const CRUCIBLE_E_CONFIG: i32 = -12;

pub const CRUCIBLE_STOP_DEFAULT: i32 = 0;
pub const CRUCIBLE_STOP_LIST: i32 = 1;

pub const CRUCIBLE_EVENT_OPENED: i32 = 1;
pub const CRUCIBLE_EVENT_TOKEN: i32 = 2;
pub const CRUCIBLE_EVENT_DONE: i32 = 3;
pub const CRUCIBLE_EVENT_ERROR: i32 = 4;
pub const CRUCIBLE_EVENT_PART_END: i32 = 5;

#[repr(C)]
pub struct crucible_engine_t {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct crucible_session_t {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct crucible_serve_t {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct crucible_serve_cfg_t {
    pub struct_size: u32,
    pub checkpoint: *const c_char,
    pub args: *const *const c_char,
    pub n_args: usize,
}

pub type crucible_line_cb = Option<unsafe extern "C" fn(line: *const c_char, length: usize, user_data: *mut c_void)>;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct crucible_load_cfg_t {
    pub struct_size: u32,
    pub checkpoint: *const c_char,
    pub context: i32,
    pub prefill_rows: i32,
    pub mtp_window: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct crucible_engine_info_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub vocab: i32,
    pub context: i32,
    pub prefill_rows: i32,
    pub eos: i32,
    pub layers: i32,
    pub hidden: i32,
    pub is_fake: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct crucible_session_cfg_t {
    pub struct_size: u32,
    pub slots: i32,
    pub cache_mib: i32,
    pub fit: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct crucible_session_info_t {
    pub struct_size: u32,
    pub slots: i32,
    pub context: i32,
    pub pass_rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct crucible_open_req_t {
    pub struct_size: u32,
    pub ids: *const i32,
    pub n_ids: usize,
    pub max_tokens: i32,
    pub spec: i32,
    pub stop_mode: i32,
    pub stop_ids: *const i32,
    pub n_stop_ids: usize,
    pub temperature: f64,
    pub top_k: i32,
    pub top_p: f64,
    pub min_p: f64,
    pub seed: u64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct crucible_event_t {
    pub struct_size: u32,
    pub kind: i32,
    pub request_id: u64,
    pub slot_generation: u64,
    pub token: i32,
    pub stopped: i32,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub slot_context: i32,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub has_draft: i32,
    pub draft_proposed: i64,
    pub draft_accepted: i64,
    pub draft_steps: i64,
    pub message: *const c_char,
}

pub type crucible_event_cb = Option<unsafe extern "C" fn(event: *const crucible_event_t, user_data: *mut c_void)>;

pub type crucible_abi_version_fn = unsafe extern "C" fn() -> u32;
pub type crucible_last_error_fn = unsafe extern "C" fn(buf: *mut c_char, cap: usize) -> usize;
pub type crucible_serve_start_fn = unsafe extern "C" fn(
    cfg: *const crucible_serve_cfg_t,
    sink: crucible_line_cb,
    user_data: *mut c_void,
    out: *mut *mut crucible_serve_t,
    exit_status: *mut i32,
) -> i32;
pub type crucible_serve_command_fn =
    unsafe extern "C" fn(serve: *mut crucible_serve_t, line: *const c_char, length: usize) -> i32;
pub type crucible_serve_stop_fn = unsafe extern "C" fn(serve: *mut crucible_serve_t, exit_status: *mut i32) -> i32;
pub type crucible_engine_load_fn =
    unsafe extern "C" fn(cfg: *const crucible_load_cfg_t, out: *mut *mut crucible_engine_t) -> i32;
pub type crucible_engine_get_info_fn =
    unsafe extern "C" fn(engine: *const crucible_engine_t, out: *mut crucible_engine_info_t) -> i32;
pub type crucible_engine_free_fn = unsafe extern "C" fn(engine: *mut crucible_engine_t) -> i32;
pub type crucible_session_create_fn = unsafe extern "C" fn(
    engine: *mut crucible_engine_t,
    cfg: *const crucible_session_cfg_t,
    out: *mut *mut crucible_session_t,
) -> i32;
pub type crucible_session_get_info_fn =
    unsafe extern "C" fn(session: *const crucible_session_t, out: *mut crucible_session_info_t) -> i32;
pub type crucible_session_free_fn = unsafe extern "C" fn(session: *mut crucible_session_t) -> i32;

/// engine/ffi/crucible_plugin_v1.h crucible_plugin_v1_t.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct crucible_plugin_v1_t {
    pub struct_size: u32,
    pub abi_version: u32,
    pub family_name: *const c_char,
    pub build_info: *const c_char,
    pub c_abi_version: Option<crucible_abi_version_fn>,
    pub last_error: Option<crucible_last_error_fn>,
    pub serve_start: Option<crucible_serve_start_fn>,
    pub serve_command: Option<crucible_serve_command_fn>,
    pub serve_stop: Option<crucible_serve_stop_fn>,
    pub engine_load: Option<crucible_engine_load_fn>,
    pub engine_get_info: Option<crucible_engine_get_info_fn>,
    pub engine_free: Option<crucible_engine_free_fn>,
    pub session_create: Option<crucible_session_create_fn>,
    pub session_get_info: Option<crucible_session_get_info_fn>,
    pub session_free: Option<crucible_session_free_fn>,
}

impl Default for crucible_plugin_v1_t {
    fn default() -> Self {
        Self {
            struct_size: 0,
            abi_version: 0,
            family_name: std::ptr::null(),
            build_info: std::ptr::null(),
            c_abi_version: None,
            last_error: None,
            serve_start: None,
            serve_command: None,
            serve_stop: None,
            engine_load: None,
            engine_get_info: None,
            engine_free: None,
            session_create: None,
            session_get_info: None,
            session_free: None,
        }
    }
}

pub type crucible_plugin_v1_fn = unsafe extern "C" fn(out: *mut crucible_plugin_v1_t) -> i32;

#[cfg(any(feature = "static-fake", feature = "engine"))]
extern "C" {
    pub fn crucible_abi_version() -> u32;
    pub fn crucible_last_error(buf: *mut c_char, cap: usize) -> usize;
    pub fn crucible_engine_load(cfg: *const crucible_load_cfg_t, out: *mut *mut crucible_engine_t) -> i32;
    pub fn crucible_engine_get_info(engine: *const crucible_engine_t, out: *mut crucible_engine_info_t) -> i32;
    pub fn crucible_engine_free(engine: *mut crucible_engine_t) -> i32;
    pub fn crucible_engine_copy_logits(
        engine: *mut crucible_engine_t,
        first_row: i32,
        rows: i32,
        dst: *mut f32,
        dst_len: usize,
    ) -> i32;
    pub fn crucible_session_create(
        engine: *mut crucible_engine_t,
        cfg: *const crucible_session_cfg_t,
        out: *mut *mut crucible_session_t,
    ) -> i32;
    pub fn crucible_session_get_info(session: *const crucible_session_t, out: *mut crucible_session_info_t) -> i32;
    pub fn crucible_session_free(session: *mut crucible_session_t) -> i32;
    pub fn crucible_session_open(
        session: *mut crucible_session_t,
        request_id: u64,
        req: *const crucible_open_req_t,
        cb: crucible_event_cb,
        user_data: *mut c_void,
    ) -> i32;
    pub fn crucible_session_prefill(
        session: *mut crucible_session_t,
        request_id: u64,
        decoders: *const u64,
        n_decoders: usize,
        every: i32,
        cb: crucible_event_cb,
        user_data: *mut c_void,
    ) -> i32;
    pub fn crucible_session_prefill_batch(
        session: *mut crucible_session_t,
        request_ids: *const u64,
        n: usize,
        cb: crucible_event_cb,
        user_data: *mut c_void,
    ) -> i32;
    pub fn crucible_session_step(
        session: *mut crucible_session_t,
        request_ids: *const u64,
        n: usize,
        cb: crucible_event_cb,
        user_data: *mut c_void,
    ) -> i32;
    pub fn crucible_session_verify_step(
        session: *mut crucible_session_t,
        request_ids: *const u64,
        n: usize,
        cb: crucible_event_cb,
        user_data: *mut c_void,
    ) -> i32;
    pub fn crucible_session_spec_step(
        session: *mut crucible_session_t,
        request_id: u64,
        cb: crucible_event_cb,
        user_data: *mut c_void,
    ) -> i32;
    pub fn crucible_session_settle(session: *mut crucible_session_t) -> i32;
    pub fn crucible_session_close(session: *mut crucible_session_t, request_id: u64) -> i32;
    pub fn crucible_serve_start(
        cfg: *const crucible_serve_cfg_t,
        sink: crucible_line_cb,
        user_data: *mut c_void,
        out: *mut *mut crucible_serve_t,
        exit_status: *mut i32,
    ) -> i32;
    pub fn crucible_serve_command(serve: *mut crucible_serve_t, line: *const c_char, length: usize) -> i32;
    pub fn crucible_serve_stop(serve: *mut crucible_serve_t, exit_status: *mut i32) -> i32;
}
