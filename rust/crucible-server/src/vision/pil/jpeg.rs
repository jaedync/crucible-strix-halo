//! JPEG: JpegImagePlugin.py (the marker parser of _open) and JpegDecode.c through shim.c (libjpeg-turbo).
use super::ffi;
use super::{byte, fail, i16be, i32be, unpack, Decoder, Im, Loaded, Mode, Reader, Res};

pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(b"\xff\xd8\xff")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Handler {
    Sof,
    Skip,
    Dqt,
    App,
    Com,
    None,
}

/// MARKER: the handler of each marker from 0xFFC0 to 0xFFFE; other values are not markers.
fn handler(marker: u32) -> Option<Handler> {
    Some(match marker {
        0xFFC0 | 0xFFC1 | 0xFFC2 | 0xFFC3 | 0xFFC5 | 0xFFC6 | 0xFFC7 | 0xFFC9 | 0xFFCA | 0xFFCB | 0xFFCD | 0xFFCE
        | 0xFFCF | 0xFFDE => Handler::Sof,
        0xFFC4 | 0xFFCC | 0xFFDA | 0xFFDC | 0xFFDD | 0xFFDF => Handler::Skip,
        0xFFDB => Handler::Dqt,
        0xFFE0..=0xFFEF => Handler::App,
        0xFFFE => Handler::Com,
        0xFFC8 | 0xFFD0..=0xFFD9 | 0xFFF0..=0xFFFD => Handler::None,
        _ => return None,
    })
}

/// An opened JPEG file (JpegImageFile after _open).
pub struct JpegFile<'a> {
    pub width: usize,
    pub height: usize,
    pub mode: Mode,
    raw: &'a [u8],
    rawmode: &'static str,
    pub(super) orientation: super::orientation::Orientation,
}

impl<'a> JpegFile<'a> {
    pub fn open(raw: &'a [u8]) -> Res<JpegFile<'a>> {
        let mut fp = Reader::new(raw);
        if !accept(fp.read(3)) {
            return fail("not a JPEG file");
        }
        let mut s: Vec<u8> = vec![0xff];
        let mut size = (0u32, 0u32);
        let mut mode: Option<Mode> = None;
        let mut icclist: Vec<Vec<u8>> = vec![];
        let mut orientation = None;
        loop {
            let i = u32::from(byte(&s, 0)?);
            let i = if i == 0xff {
                s.extend_from_slice(fp.read(1));
                i16be(&s, 0)?
            } else {
                s = fp.read(1).to_vec();
                continue;
            };
            if let Some(kind) = handler(i) {
                match kind {
                    Handler::Skip | Handler::Com => {
                        let n = i64::from(i16be(fp.read(2), 0)?) - 2;
                        fp.safe_read(n)?;
                    }
                    Handler::App => {
                        let n = i64::from(i16be(fp.read(2), 0)?) - 2;
                        let data = fp.safe_read(n)?;
                        if i == 0xFFE1 && data.starts_with(b"Exif\0\0") && orientation.is_none() {
                            orientation = super::orientation::Orientation::read(data);
                        }
                        app(i, data, &mut icclist)?;
                    }
                    Handler::Dqt => {
                        let n = i64::from(i16be(fp.read(2), 0)?) - 2;
                        let mut data = fp.safe_read(n)?;
                        while !data.is_empty() {
                            let precision = if data[0] / 16 == 0 { 1 } else { 2 };
                            let qt_length = 1 + precision * 64;
                            if data.len() < qt_length {
                                return fail("bad quantization table marker");
                            }
                            data = &data[qt_length..];
                        }
                    }
                    Handler::Sof => {
                        let n = i64::from(i16be(fp.read(2), 0)?) - 2;
                        let data = fp.safe_read(n)?;
                        size = (i16be(data, 3)?, i16be(data, 1)?);
                        if data[0] != 8 {
                            return fail("cannot handle non-8-bit layers");
                        }
                        mode = Some(match byte(data, 5)? {
                            1 => Mode::L,
                            3 => Mode::Rgb,
                            4 => Mode::Cmyk,
                            _ => return fail("cannot handle this number of layers"),
                        });
                        if !icclist.is_empty() {
                            icclist.sort();
                            byte(&icclist[0], 13)?;
                            icclist.clear();
                        }
                        let mut k = 6;
                        while k < data.len() {
                            let t = &data[k..data.len().min(k + 3)];
                            byte(t, 1)?;
                            byte(t, 2)?;
                            k += 3;
                        }
                    }
                    Handler::None => {}
                }
                if i == 0xFFDA {
                    break;
                }
                s = fp.read(1).to_vec();
            } else if i == 0 || i == 0xFFFF {
                s = vec![0xff];
            } else if i == 0xFF00 {
                s = fp.read(1).to_vec();
            } else {
                return fail("no marker found");
            }
        }
        let Some(mode) = mode else { return fail("not identified by this driver") };
        let rawmode = match mode {
            Mode::L => "L",
            Mode::Cmyk => "CMYK;I",
            _ => "RGBX",
        };
        Ok(JpegFile {
            width: size.0 as usize,
            height: size.1 as usize,
            mode,
            raw,
            rawmode,
            orientation: orientation.unwrap_or_default(),
        })
    }

    /// ImageFile.load: the jpeg decoder reads the file from offset 0 in MAXBLOCK pieces.
    pub fn load(self) -> Res<Loaded> {
        let mut im = Im::new(self.mode, self.width, self.height)?;
        let (bits, unpacker) = unpack::find(self.mode, self.rawmode)?;
        let row_bytes = (bits * self.width).div_ceil(8);
        let out_kind = match self.mode {
            Mode::L => 0,
            Mode::Rgb => 1,
            _ => 2,
        };
        let mut decoder = JpegDecoder::new(out_kind, self.width, self.height, row_bytes)?;
        let mut fp = Reader::new(self.raw);
        super::run_decoder(&mut im, &mut decoder, |n| Ok(fp.read(n).to_vec()))?;
        for y in 0..self.height {
            let source = &decoder.rows[y * row_bytes..(y + 1) * row_bytes];
            unpacker(im.row_mut(y), source, self.width);
        }
        Ok(Loaded { im, mode: self.mode, transparency: None })
    }
}

/// APP: the application markers that _open parses (and that can fail it).
fn app(marker: u32, s: &[u8], icclist: &mut Vec<Vec<u8>>) -> Res<()> {
    if marker == 0xFFE0 && s.starts_with(b"JFIF") {
        i16be(s, 5)?;
    } else if marker == 0xFFE2 && s.starts_with(b"ICC_PROFILE\0") {
        icclist.push(s.to_vec());
    } else if marker == 0xFFED && s.starts_with(b"Photoshop 3.0\x00") {
        let mut offset = 14;
        // The loop stops at the first struct.error; an IndexError ends the open.
        while s.get(offset..offset + 4) == Some(b"8BIM".as_slice()) {
            offset += 4;
            let Ok(code) = i16be(s, offset) else { break };
            offset += 2;
            let name_len = usize::from(byte(s, offset)?);
            offset += 1 + name_len;
            offset += offset & 1;
            let Ok(size) = i32be(s, offset) else { break };
            offset += 4;
            let data = &s[offset.min(s.len())..offset.saturating_add(size as usize).min(s.len())];
            if code == 0x03ED && resolution_info(data).is_err() {
                break;
            }
            offset += size as usize;
            offset += offset & 1;
        }
    } else if marker == 0xFFEE && s.starts_with(b"Adobe") {
        i16be(s, 5)?;
    }
    Ok(())
}

fn resolution_info(data: &[u8]) -> Res<()> {
    i32be(data, 0)?;
    i16be(data, 4)?;
    i32be(data, 8)?;
    i16be(data, 12)?;
    Ok(())
}

/// The state of one ImagingJpegDecode run: the C context and the scanlines it wrote.
struct JpegDecoder {
    context: *mut ffi::PilJpeg,
    rows: Vec<u8>,
}

impl JpegDecoder {
    fn new(out_kind: i32, width: usize, height: usize, row_bytes: usize) -> Res<JpegDecoder> {
        let size = height.checked_mul(row_bytes).ok_or_else(|| super::PilError::Fail("image too large".into()))?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(size).map_err(|_| super::PilError::Fail("out of memory".into()))?;
        rows.resize(size, 0);
        let (Ok(xsize), Ok(ysize)) = (i32::try_from(width), i32::try_from(height)) else {
            return fail("image too large");
        };
        // SAFETY: rows holds height * row_bytes bytes and lives in the returned JpegDecoder as long as the context
        // (Drop frees the context first). The Vec is never resized after this point, so the pointer stays valid.
        let context = unsafe { ffi::pil_jpeg_new(out_kind, xsize, ysize, rows.as_mut_ptr(), row_bytes) };
        if context.is_null() {
            return fail("out of memory");
        }
        Ok(JpegDecoder { context, rows })
    }
}

impl Decoder for JpegDecoder {
    fn decode(&mut self, _im: &mut Im, buf: &[u8]) -> (i64, i32) {
        let mut errcode = 0;
        // SAFETY: the context is live (new() checked it; Drop frees it). buf is valid for buf.len() bytes during the
        // call; libjpeg keeps next_input_byte into it only until the call returns, and the next call resets it.
        let consumed = unsafe { ffi::pil_jpeg_decode(self.context, buf.as_ptr(), buf.len(), &mut errcode) };
        (consumed, errcode)
    }
}

impl Drop for JpegDecoder {
    fn drop(&mut self) {
        // SAFETY: the context came from pil_jpeg_new and is freed only here.
        unsafe { ffi::pil_jpeg_free(self.context) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_decoder_rejects_mismatched_dimensions_before_start_decompress() {
        // A valid 2x100 grayscale JPEG header stopping immediately after the SOS header (no entropy data).
        let mut header_only = Vec::new();
        header_only.extend_from_slice(&[0xFF, 0xD8]); // SOI
        header_only.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]); // DQT
        header_only.extend_from_slice(&[1u8; 64]);
        header_only.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 100, 0x00, 2, 0x01, 0x01, 0x11, 0x00]); // SOF0 2x100
        header_only.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00, 1]); // DHT DC
        header_only.extend_from_slice(&[0u8; 15]);
        header_only.push(0x00);
        header_only.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 1]); // DHT AC
        header_only.extend_from_slice(&[0u8; 15]);
        header_only.push(0x00);
        header_only.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]); // SOS header only
        // Allocate a 2x2 decoder and feed the 2x100 header: must reject before jpeg_start_decompress.
        let mut im = Im::new(Mode::L, 2, 2).expect("im");
        let mut decoder = JpegDecoder::new(0, 2, 2, 2).expect("decoder");
        let (consumed, errcode) = decoder.decode(&mut im, &header_only);
        assert_eq!((consumed, errcode), (-1, -2));
    }
}
