//! WebP: WebPImagePlugin.py and _webp.c (WebPAnimDecoder of libwebp) through shim.c.
use super::ffi;
use super::{fail, Im, Loaded, Mode, Res};

/// _accept: RIFF, WEBP and a VP8 chunk type in the first 16 bytes.
pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(b"RIFF")
        && prefix.get(8..12) == Some(b"WEBP".as_slice())
        && matches!(prefix.get(12..16), Some(b"VP8 " | b"VP8X" | b"VP8L"))
}

/// An opened WebP file: dimensions probed via WebPDemux; WebPAnimDecoder creation is deferred to load().
pub struct WebpFile<'a> {
    pub width: usize,
    pub height: usize,
    pub mode: Mode,
    raw: &'a [u8],
    max_pixels: u64,
}

struct WebpDecoder(*mut ffi::PilWebp);

impl Drop for WebpDecoder {
    fn drop(&mut self) {
        // SAFETY: the decoder came from pil_webp_new and is freed only here.
        unsafe { ffi::pil_webp_free(self.0) }
    }
}

impl<'a> WebpFile<'a> {
    pub fn open(raw: &'a [u8], max_image_pixels: u64) -> Res<WebpFile<'a>> {
        if !accept(raw) {
            return fail("not a WEBP file");
        }
        let (mut width, mut height, mut rgba) = (0u32, 0u32, 0i32);
        // SAFETY: raw is valid for raw.len() bytes during the call; the out pointers are valid locals.
        let ok = unsafe { ffi::pil_webp_probe(raw.as_ptr(), raw.len(), &mut width, &mut height, &mut rgba) };
        if ok == 0 {
            return fail("could not create decoder object");
        }
        let mode = if rgba != 0 { Mode::Rgba } else { Mode::Rgb };
        Ok(WebpFile {
            width: width as usize,
            height: height as usize,
            mode,
            raw,
            max_pixels: max_image_pixels.saturating_mul(2),
        })
    }

    /// load(): create the animation decoder after bomb and token checks, then read the first canvas frame.
    pub fn load(self) -> Res<Loaded> {
        let size = self
            .width
            .checked_mul(4)
            .and_then(|n| n.checked_mul(self.height))
            .ok_or_else(|| super::PilError::Fail("image too large".into()))?;
        // SAFETY: raw is valid for raw.len() bytes during the call; pil_webp_new copies it (WebPDataCopy) before
        // WebPAnimDecoder keeps any pointer, and enforces pixels <= max_pixels before canvas allocation.
        let raw_dec = unsafe { ffi::pil_webp_new(self.raw.as_ptr(), self.raw.len(), self.max_pixels) };
        if raw_dec.is_null() {
            return fail("could not create decoder object");
        }
        let decoder = WebpDecoder(raw_dec);
        // SAFETY: decoder.0 is live until Drop. The returned canvas belongs to the decoder and stays valid until
        // decoder drops; it is copied below before Drop runs.
        let canvas = unsafe { ffi::pil_webp_next(decoder.0) };
        if canvas.is_null() {
            return fail("failed to read next frame");
        }
        // SAFETY: WebPAnimDecoderGetNext returns a canvas of canvas_width * 4 * canvas_height bytes, and
        // pil_webp_new verified canvas_width == self.width and canvas_height == self.height.
        let data = unsafe { std::slice::from_raw_parts(canvas, size) };
        let mut im = Im::new(self.mode, self.width, self.height)?;
        im.data.copy_from_slice(data);
        Ok(Loaded { im, mode: self.mode, transparency: None })
    }
}
