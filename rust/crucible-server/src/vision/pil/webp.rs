//! WebP: WebPImagePlugin.py and _webp.c (WebPAnimDecoder of libwebp) through shim.c.
use super::ffi;
use super::{fail, Im, Loaded, Mode, Res};

/// _accept: RIFF, WEBP and a VP8 chunk type in the first 16 bytes.
pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(b"RIFF")
        && prefix.get(8..12) == Some(b"WEBP".as_slice())
        && matches!(prefix.get(12..16), Some(b"VP8 " | b"VP8X" | b"VP8L"))
}

/// An opened WebP file: the libwebp animation decoder made in _open.
pub struct WebpFile {
    pub width: usize,
    pub height: usize,
    pub mode: Mode,
    decoder: *mut ffi::PilWebp,
}

impl WebpFile {
    pub fn open(raw: &[u8]) -> Res<WebpFile> {
        if !accept(raw) {
            return fail("not a WEBP file");
        }
        // SAFETY: raw is valid for raw.len() bytes during the call; pil_webp_new copies it (WebPDataCopy) before
        // the decoder keeps any pointer, so the decoder does not borrow raw.
        let decoder = unsafe { ffi::pil_webp_new(raw.as_ptr(), raw.len()) };
        if decoder.is_null() {
            return fail("could not create decoder object");
        }
        let (mut width, mut height, mut rgba) = (0u32, 0u32, 0i32);
        // SAFETY: decoder is a live pil_webp (checked above); the out pointers are valid locals.
        unsafe { ffi::pil_webp_info(decoder, &mut width, &mut height, &mut rgba) };
        let mode = if rgba != 0 { Mode::Rgba } else { Mode::Rgb };
        Ok(WebpFile { width: width as usize, height: height as usize, mode, decoder })
    }

    /// load(): the first frame of the animation decoder, read by the raw decoder (RGBX or RGBA rows).
    pub fn load(self) -> Res<Loaded> {
        // SAFETY: the decoder is live until Drop. The returned canvas belongs to the decoder and stays valid until
        // the next call on it; it is copied below before self drops.
        let canvas = unsafe { ffi::pil_webp_next(self.decoder) };
        if canvas.is_null() {
            return fail("failed to read next frame");
        }
        let size = self.width * 4 * self.height;
        // SAFETY: WebPAnimDecoderGetNext returns a canvas of canvas_width * 4 * canvas_height bytes (_webp.c copies
        // the same count), and width and height are those canvas sizes.
        let data = unsafe { std::slice::from_raw_parts(canvas, size) };
        let mut im = Im::new(self.mode, self.width, self.height)?;
        im.data.copy_from_slice(data);
        Ok(Loaded { im, mode: self.mode, transparency: None })
    }
}

impl Drop for WebpFile {
    fn drop(&mut self) {
        // SAFETY: the decoder came from pil_webp_new and is freed only here.
        unsafe { ffi::pil_webp_free(self.decoder) }
    }
}
