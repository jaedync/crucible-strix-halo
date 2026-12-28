//! The functions of shim.c (built by build.rs). Each wrapper in jpeg.rs, zlib.rs and webp.rs holds the SAFETY
//! argument of its calls.
use std::os::raw::{c_int, c_long, c_uint, c_ulong, c_void};

#[repr(C)]
pub struct PilJpeg {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PilWebp {
    _private: [u8; 0],
}

extern "C" {
    pub fn pil_jpeg_new(out_kind: c_int, xsize: c_int, ysize: c_int, rows: *mut u8, row_bytes: usize) -> *mut PilJpeg;
    pub fn pil_jpeg_decode(context: *mut PilJpeg, buf: *const u8, bytes: usize, errcode: *mut c_int) -> c_long;
    pub fn pil_jpeg_free(context: *mut PilJpeg);

    pub fn pil_inflate_new() -> *mut c_void;
    pub fn pil_inflate(
        handle: *mut c_void,
        input: *const u8,
        in_len: usize,
        out: *mut u8,
        out_len: usize,
        flush: c_int,
        in_used: *mut usize,
        out_made: *mut usize,
    ) -> c_int;
    pub fn pil_inflate_free(handle: *mut c_void);
    pub fn pil_crc32(crc: c_ulong, data: *const u8, len: usize) -> c_ulong;

    pub fn pil_webp_probe(
        bytes: *const u8,
        size: usize,
        width: *mut c_uint,
        height: *mut c_uint,
        rgba: *mut c_int,
    ) -> c_int;
    pub fn pil_webp_new(bytes: *const u8, size: usize, max_pixels: u64) -> *mut PilWebp;
    pub fn pil_webp_next(webp: *mut PilWebp) -> *const u8;
    pub fn pil_webp_free(webp: *mut PilWebp);
}
