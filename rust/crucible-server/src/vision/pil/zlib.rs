//! zlib through shim.c: the inflate stream of Pillow's ZipDecode.c, Python's zlib.decompressobj and zlib.crc32.
#[cfg(target_arch = "x86_64")]
use super::crc32_fold;
use super::ffi;
use std::os::raw::c_int;

pub const Z_OK: c_int = 0;
pub const Z_STREAM_END: c_int = 1;
pub const Z_BUF_ERROR: c_int = -5;
pub const Z_DATA_ERROR: c_int = -3;
pub const Z_MEM_ERROR: c_int = -4;

/// One z_stream after inflateInit. Drop runs inflateEnd.
pub struct Inflater {
    handle: *mut std::os::raw::c_void,
}

impl Inflater {
    pub fn new() -> Option<Inflater> {
        // SAFETY: pil_inflate_new takes no arguments and returns NULL or a z_stream that it owns until pil_inflate_free.
        let handle = unsafe { ffi::pil_inflate_new() };
        (!handle.is_null()).then_some(Inflater { handle })
    }

    /// inflate(): (zlib code, input bytes used, output bytes made).
    pub fn inflate(&mut self, input: &[u8], out: &mut [u8], sync_flush: bool) -> (c_int, usize, usize) {
        let (mut used, mut made) = (0usize, 0usize);
        // SAFETY: the handle is a live z_stream (new() checked it, Drop frees it once). input and out are valid for
        // their lengths during the call; zlib keeps no pointer to them after it returns (the next call sets new ones).
        let err = unsafe {
            ffi::pil_inflate(
                self.handle,
                input.as_ptr(),
                input.len(),
                out.as_mut_ptr(),
                out.len(),
                c_int::from(sync_flush),
                &mut used,
                &mut made,
            )
        };
        (err, used, made)
    }
}

impl Drop for Inflater {
    fn drop(&mut self) {
        // SAFETY: the handle came from pil_inflate_new and is freed only here.
        unsafe { ffi::pil_inflate_free(self.handle) }
    }
}

/// zlib.crc32(data, crc)
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if let Some(crc) = crc32_folded(crc, data) {
        return crc;
    }
    crc32_scalar(crc, data)
}

/// crc32 with carry-less multiplication. None: the text is short, or the CPU does not have the instruction.
#[cfg(target_arch = "x86_64")]
pub(super) fn crc32_folded(crc: u32, data: &[u8]) -> Option<u32> {
    if data.len() < crc32_fold::MIN_BYTES || !is_x86_feature_detected!("pclmulqdq") {
        return None;
    }
    // zlib takes and gives the inverted register.
    // SAFETY: the CPU has PCLMULQDQ, the only feature that fold needs besides SSE2 of every x86-64 CPU.
    let (block, tail) = unsafe { crc32_fold::fold(!crc, data) }?;
    Some(crc32_scalar(crc32_scalar(!0, &block), tail))
}

/// The CRC of zlib itself.
pub(super) fn crc32_scalar(crc: u32, data: &[u8]) -> u32 {
    // SAFETY: data is valid for data.len() bytes; crc32 only reads it.
    (unsafe { ffi::pil_crc32(crc.into(), data.as_ptr(), data.len()) }) as u32
}

/// The outcome of PngImagePlugin._safe_zlib_decompress.
#[derive(Debug, PartialEq, Eq)]
pub enum Bounded {
    /// The decompressed bytes.
    Data(Vec<u8>),
    /// ValueError: the output reached max_length with input left (dobj.unconsumed_tail).
    TooLarge,
    /// zlib.error, with the number of output bytes produced before the error.
    Error(usize),
}

/// zlib.decompressobj().decompress(s, max_length) (CPython Modules/zlibmodule.c), and the unconsumed_tail test.
pub fn decompress_bounded(s: &[u8], max_length: usize) -> Bounded {
    let Some(mut stream) = Inflater::new() else { return Bounded::Error(0) };
    let mut out: Vec<u8> = Vec::new();
    let mut input = s;
    let mut chunk = vec![0u8; 16384];
    loop {
        let room = max_length - out.len();
        if room == 0 {
            // CPython stops at max_length; the input that is left is the unconsumed tail.
            return if input.is_empty() { Bounded::Data(out) } else { Bounded::TooLarge };
        }
        let want = room.min(chunk.len());
        let (err, used, made) = stream.inflate(input, &mut chunk[..want], true);
        out.extend_from_slice(&chunk[..made]);
        input = &input[used..];
        match err {
            Z_OK | Z_BUF_ERROR => {}
            Z_STREAM_END => return Bounded::Data(out),
            _ => return Bounded::Error(out.len()),
        }
        if made < want && (input.is_empty() || used == 0) {
            // zlib has nothing more to give without more input.
            return Bounded::Data(out);
        }
    }
}
