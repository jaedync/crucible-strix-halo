//! The names of the libc crate that crucible-ffi and plugin_link.rs use (Linux with glibc, x86_64), so that rustc
//! alone builds the probe.
#![allow(non_camel_case_types)]
pub use std::ffi::{c_char, c_int, c_void};

pub const RTLD_LOCAL: c_int = 0;
pub const RTLD_NOW: c_int = 2;
pub const RTLD_NOLOAD: c_int = 0x0004;
pub const RTLD_NODELETE: c_int = 0x1000;

extern "C" {
    pub fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    pub fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    pub fn dlerror() -> *mut c_char;
    pub fn dlclose(handle: *mut c_void) -> c_int;
    pub fn _exit(status: c_int) -> !;
}
