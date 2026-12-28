//! PNG: PngImagePlugin.py (open, load_prepare, load_read, load_end, the chunk handlers) and ZipDecode.c.
use super::zlib::{self, Bounded, Inflater};
use super::{bomb_check, fail, i16be, i32be, unpack, Decoder, Im, Loaded, Mode, PilError, Reader, Res, Transparency};
use std::collections::HashMap;

const MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";
const MAX_TEXT_CHUNK: usize = super::SAFEBLOCK;
pub const MAX_TEXT_MEMORY: usize = 64 * MAX_TEXT_CHUNK;

pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(MAGIC)
}

/// _MODES: (bit depth, colour type) -> (mode, rawmode).
fn modes(bits: u8, color: u8) -> Option<(Mode, &'static str)> {
    Some(match (bits, color) {
        (1, 0) => (Mode::One, "1"),
        (2, 0) => (Mode::L, "L;2"),
        (4, 0) => (Mode::L, "L;4"),
        (8, 0) => (Mode::L, "L"),
        (16, 0) => (Mode::I16, "I;16B"),
        (8, 2) => (Mode::Rgb, "RGB"),
        (16, 2) => (Mode::Rgb, "RGB;16B"),
        (1, 3) => (Mode::P, "P;1"),
        (2, 3) => (Mode::P, "P;2"),
        (4, 3) => (Mode::P, "P;4"),
        (8, 3) => (Mode::P, "P"),
        (8, 4) => (Mode::LA, "LA"),
        (16, 4) => (Mode::Rgba, "LA;16B"),
        (8, 6) => (Mode::Rgba, "RGBA"),
        (16, 6) => (Mode::Rgba, "RGBA;16B"),
        _ => return None,
    })
}

/// One value of the image's info dict, as far as the decode reads it.
#[derive(Clone, Debug, PartialEq)]
pub enum InfoValue {
    Int(i64),
    Float(f64),
    Trans(Transparency),
    Bbox(i64, i64, i64, i64),
    /// A text value (tEXt, zTXt, iTXt): its truthiness is a nonempty string.
    Str(bool),
    Bytes(bool),
    Other,
}

impl InfoValue {
    fn truthy(&self) -> bool {
        match self {
            InfoValue::Int(v) => *v != 0,
            InfoValue::Float(v) => *v != 0.0,
            InfoValue::Trans(_) | InfoValue::Bbox(..) | InfoValue::Other => true,
            InfoValue::Str(nonempty) | InfoValue::Bytes(nonempty) => *nonempty,
        }
    }
}

/// The info["transparency"] value of an image, from its info dict.
pub fn transparency_of(info: &HashMap<String, InfoValue>) -> Option<Transparency> {
    info.get("transparency").map(|value| match value {
        InfoValue::Trans(t) => t.clone(),
        InfoValue::Int(v) => Transparency::Int(*v),
        _ => Transparency::Other,
    })
}

#[derive(Clone, Copy, Debug)]
struct Chunk {
    cid: [u8; 4],
    pos: usize,
    length: u32,
}

enum Called<'a> {
    Data(&'a [u8]),
    /// EOFError
    Eof,
    /// AttributeError: no handler for the chunk type.
    Unknown,
}

#[derive(Clone, Debug)]
enum Extents {
    Box(i64, i64, i64, i64),
    /// A tile whose extents are not a 4-tuple of ints (a text chunk named bbox).
    Invalid,
}

#[derive(Clone, Debug)]
struct Tile {
    extents: Extents,
    pos: usize,
    rawmode: &'static str,
}

/// PngStream: the chunk reader and the state that the handlers change.
struct PngStream {
    queue: Vec<Chunk>,
    info: HashMap<String, InfoValue>,
    size: (u32, u32),
    mode: Option<Mode>,
    rawmode: &'static str,
    tile: Option<Tile>,
    palette: Option<Vec<u8>>,
    n_frames: Option<u32>,
    seq_num: Option<u32>,
    text_memory: usize,
    text_limit: usize,
}

fn is_cid(cid: &[u8]) -> bool {
    cid.len() >= 4 && cid[..4].iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

/// _simple_palette: re.compile(b"^\xff*\x00\xff*$").match. "$" also matches before a final newline.
fn simple_palette(s: &[u8]) -> bool {
    let full = |t: &[u8]| t.iter().filter(|&&c| c == 0).count() == 1 && t.iter().all(|&c| c == 0 || c == 0xff);
    full(s) || (s.last() == Some(&b'\n') && full(&s[..s.len() - 1]))
}

/// bytes.split(b"\0", 1): (k, v), or None where Python unpacking raises ValueError.
fn split_null(s: &[u8]) -> Option<(&[u8], &[u8])> {
    let i = s.iter().position(|&c| c == 0)?;
    Some((&s[..i], &s[i + 1..]))
}

fn latin1(s: &[u8]) -> String {
    s.iter().map(|&c| char::from(c)).collect()
}

impl PngStream {
    fn new() -> PngStream {
        Self::with_text_limit(MAX_TEXT_MEMORY)
    }

    fn with_text_limit(text_limit: usize) -> PngStream {
        PngStream {
            queue: vec![],
            info: HashMap::new(),
            size: (0, 0),
            mode: None,
            rawmode: "",
            tile: None,
            palette: None,
            n_frames: None,
            seq_num: None,
            text_memory: 0,
            text_limit,
        }
    }

    /// ChunkStream.read: Err for struct.error (short header) and SyntaxError (a bad chunk type).
    fn read(&mut self, fp: &mut Reader) -> Res<Chunk> {
        if let Some(chunk) = self.queue.pop() {
            fp.seek(chunk.pos);
            return Ok(chunk);
        }
        let s = fp.read(8);
        let length = i32be(s, 0)?;
        let cid = &s[4..];
        let pos = fp.tell();
        if !is_cid(cid) {
            return fail(format!("broken PNG file (chunk {cid:?})"));
        }
        Ok(Chunk { cid: [cid[0], cid[1], cid[2], cid[3]], pos, length })
    }

    /// ChunkStream.crc
    fn crc(&self, fp: &mut Reader, cid: &[u8; 4], data: &[u8]) -> Res<()> {
        let crc1 = zlib::crc32(zlib::crc32(0, cid), data);
        let crc2 = i32be(fp.read(4), 0).map_err(|_| PilError::Fail("broken PNG file (incomplete checksum)".into()))?;
        if crc1 != crc2 {
            return fail("broken PNG file (bad header checksum)");
        }
        Ok(())
    }

    fn check_text_memory(&mut self, chunklen: usize) -> Res<()> {
        self.text_memory = self.text_memory.saturating_add(chunklen);
        if self.text_memory > self.text_limit {
            return fail("Too much memory used in text chunks");
        }
        Ok(())
    }

    // Charge inflation before filtering metadata. Even a discarded value or a bad checksum costs work.
    fn decompress_text(&mut self, data: &[u8]) -> Res<Option<Vec<u8>>> {
        let remaining = self.text_limit.saturating_sub(self.text_memory);
        let cap = MAX_TEXT_CHUNK.min(remaining.saturating_add(1));
        let (bytes, value) = match zlib::decompress_bounded(data, cap) {
            Bounded::TooLarge => {
                self.text_memory = self.text_memory.saturating_add(cap);
                let msg = if cap < MAX_TEXT_CHUNK {
                    "Too much memory used in text chunks"
                } else {
                    "Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK"
                };
                return fail(msg);
            }
            Bounded::Error(bytes) => (bytes, None),
            Bounded::Data(text) => (text.len(), Some(text)),
        };
        self.check_text_memory(bytes)?;
        Ok(value)
    }

    fn set_text(&mut self, key: &[u8], value: InfoValue) {
        self.info.insert(latin1(key), value);
    }

    /// ChunkStream.call: the handler of the chunk type.
    fn call<'a>(&mut self, fp: &mut Reader<'a>, chunk: Chunk) -> Res<Called<'a>> {
        let length = i64::from(chunk.length);
        let s = match &chunk.cid {
            b"IDAT" => return self.chunk_idat(chunk.pos, length),
            b"IEND" => return Ok(Called::Eof),
            b"fdAT" => {
                if length < 4 {
                    return fail("APNG contains truncated fDAT chunk");
                }
                let s = fp.safe_read(4)?;
                let seq = i32be(s, 0)?;
                if self.seq_num.map(i64::from) != Some(i64::from(seq) - 1) {
                    return fail("APNG contains frame sequence errors");
                }
                self.seq_num = Some(seq);
                return self.chunk_idat(chunk.pos + 4, length - 4);
            }
            b"iCCP" | b"IHDR" | b"PLTE" | b"tRNS" | b"gAMA" | b"cHRM" | b"sRGB" | b"pHYs" | b"tEXt" | b"zTXt"
            | b"iTXt" | b"eXIf" | b"acTL" | b"fcTL" => fp.safe_read(length)?,
            _ => return Ok(Called::Unknown),
        };
        match &chunk.cid {
            b"iCCP" => {
                let i = s.iter().position(|&c| c == 0).map(|i| i as i64).unwrap_or(-1);
                let at = |k: i64| -> Res<u8> {
                    let index = if k < 0 { k + s.len() as i64 } else { k };
                    if index < 0 || index >= s.len() as i64 {
                        return fail("IndexError: index out of range");
                    }
                    Ok(s[index as usize])
                };
                let comp_method = at(i + 1)?;
                if comp_method != 0 {
                    return fail("Unknown compression method in iCCP chunk");
                }
                if i > 0 {
                    self.check_text_memory(i as usize)?;
                }
                let start = python_slice_start(i + 2, s.len());
                self.decompress_text(&s[start..])?;
                self.info.insert("icc_profile".into(), InfoValue::Other);
            }
            b"IHDR" => {
                if length < 13 {
                    return fail("Truncated IHDR chunk");
                }
                self.size = (i32be(s, 0)?, i32be(s, 4)?);
                if let Some((mode, rawmode)) = modes(s[8], s[9]) {
                    self.mode = Some(mode);
                    self.rawmode = rawmode;
                }
                if s[12] != 0 {
                    self.info.insert("interlace".into(), InfoValue::Int(1));
                }
                if s[11] != 0 {
                    return fail("unknown filter category");
                }
            }
            b"PLTE" => {
                if self.mode == Some(Mode::P) {
                    self.palette = Some(s.to_vec());
                }
            }
            b"tRNS" => match self.mode {
                Some(Mode::P) => {
                    if simple_palette(s) {
                        if let Some(i) = s.iter().position(|&c| c == 0) {
                            self.info.insert("transparency".into(), InfoValue::Trans(Transparency::Int(i as i64)));
                        }
                    } else {
                        self.info.insert("transparency".into(), InfoValue::Trans(Transparency::Bytes(s.to_vec())));
                    }
                }
                Some(Mode::One) => {
                    let v = if i16be(s, 0)? != 0 { 255 } else { 0 };
                    self.info.insert("transparency".into(), InfoValue::Trans(Transparency::Int(v)));
                }
                Some(Mode::L | Mode::I16) => {
                    let v = i64::from(i16be(s, 0)?);
                    self.info.insert("transparency".into(), InfoValue::Trans(Transparency::Int(v)));
                }
                Some(Mode::Rgb) => {
                    let t =
                        Transparency::Rgb(i64::from(i16be(s, 0)?), i64::from(i16be(s, 2)?), i64::from(i16be(s, 4)?));
                    self.info.insert("transparency".into(), InfoValue::Trans(t));
                }
                _ => {}
            },
            b"gAMA" => {
                let gamma = f64::from(i32be(s, 0)?) / 100000.0;
                self.info.insert("gamma".into(), InfoValue::Float(gamma));
            }
            b"cHRM" => {
                if s.len() % 4 != 0 {
                    return fail("struct.error: unpack requires a buffer of a multiple of 4 bytes");
                }
                self.info.insert("chromaticity".into(), InfoValue::Other);
            }
            b"sRGB" => {
                if length < 1 {
                    return fail("Truncated sRGB chunk");
                }
                self.info.insert("srgb".into(), InfoValue::Int(i64::from(s[0])));
            }
            b"pHYs" => {
                if length < 9 {
                    return fail("Truncated pHYs chunk");
                }
                match s[8] {
                    1 => {
                        self.info.insert("dpi".into(), InfoValue::Other);
                    }
                    0 => {
                        self.info.insert("aspect".into(), InfoValue::Other);
                    }
                    _ => {}
                }
            }
            b"tEXt" => {
                let (k, v) = split_null(s).unwrap_or((s, &[]));
                if !k.is_empty() {
                    let value =
                        if k == b"exif" { InfoValue::Bytes(!v.is_empty()) } else { InfoValue::Str(!v.is_empty()) };
                    self.check_text_memory(k.len().saturating_add(v.len()))?;
                    self.set_text(k, value);
                }
            }
            b"zTXt" => {
                let (k, v) = split_null(s).unwrap_or((s, &[]));
                let comp_method = v.first().copied().unwrap_or(0);
                if comp_method != 0 {
                    return fail("Unknown compression method in zTXt chunk");
                }
                self.check_text_memory(k.len())?;
                let text = self.decompress_text(if v.is_empty() { v } else { &v[1..] })?.unwrap_or_default();
                if !k.is_empty() {
                    self.set_text(k, InfoValue::Str(!text.is_empty()));
                }
            }
            b"iTXt" => self.chunk_itxt(s)?,
            b"eXIf" => {
                self.info.insert("exif".into(), InfoValue::Bytes(true));
            }
            b"acTL" => {
                if length < 8 {
                    return fail("APNG contains truncated acTL chunk");
                }
                if self.n_frames.is_some() {
                    self.n_frames = None;
                } else {
                    let n_frames = i32be(s, 0)?;
                    if n_frames != 0 && n_frames <= 0x8000_0000 {
                        self.n_frames = Some(n_frames);
                        self.info.insert("loop".into(), InfoValue::Int(i64::from(i32be(s, 4)?)));
                    }
                }
            }
            b"fcTL" => {
                if length < 26 {
                    return fail("APNG contains truncated fcTL chunk");
                }
                let seq = i32be(s, 0)?;
                let bad = match self.seq_num {
                    None => seq != 0,
                    Some(previous) => i64::from(previous) != i64::from(seq) - 1,
                };
                if bad {
                    return fail("APNG contains frame sequence errors");
                }
                self.seq_num = Some(seq);
                let (width, height) = (i64::from(i32be(s, 4)?), i64::from(i32be(s, 8)?));
                let (px, py) = (i64::from(i32be(s, 12)?), i64::from(i32be(s, 16)?));
                if px + width > i64::from(self.size.0) || py + height > i64::from(self.size.1) {
                    return fail("APNG contains invalid frames");
                }
                self.info.insert("bbox".into(), InfoValue::Bbox(px, py, px + width, py + height));
                self.info.insert("disposal".into(), InfoValue::Int(i64::from(s[24])));
                self.info.insert("blend".into(), InfoValue::Int(i64::from(s[25])));
            }
            _ => unreachable!("the match above reads only the chunk types handled here"),
        }
        Ok(Called::Data(s))
    }

    /// chunk_IDAT(pos, length). Python keeps length as im_idat; this port takes the IDAT size from the chunk header
    /// where load_prepare needs it, so _length is not used.
    fn chunk_idat<'a>(&mut self, pos: usize, _length: i64) -> Res<Called<'a>> {
        let extents = match self.info.get("bbox") {
            Some(InfoValue::Bbox(x0, y0, x1, y1)) => Extents::Box(*x0, *y0, *x1, *y1),
            Some(_) => Extents::Invalid,
            None => {
                if self.n_frames.is_some() {
                    self.info.insert("default_image".into(), InfoValue::Int(1));
                }
                Extents::Box(0, 0, i64::from(self.size.0), i64::from(self.size.1))
            }
        };
        self.tile = Some(Tile { extents, pos, rawmode: self.rawmode });
        Ok(Called::Eof)
    }

    fn chunk_itxt(&mut self, s: &[u8]) -> Res<()> {
        let Some((k, r)) = split_null(s) else { return Ok(()) };
        if r.len() < 2 {
            return Ok(());
        }
        let (cf, cm, r) = (r[0], r[1], &r[2..]);
        let Some((lang, rest)) = split_null(r) else { return Ok(()) };
        let Some((tk, v)) = split_null(rest) else { return Ok(()) };
        self.check_text_memory(k.len().saturating_add(lang.len()).saturating_add(tk.len()))?;
        let inflated;
        let value = if cf != 0 {
            if cm != 0 {
                return Ok(());
            }
            let Some(text) = self.decompress_text(v)? else { return Ok(()) };
            inflated = text;
            inflated.as_slice()
        } else {
            self.check_text_memory(v.len())?;
            v
        };
        if k == b"XML:com.adobe.xmp" {
            self.info.insert("xmp".into(), InfoValue::Bytes(!value.is_empty()));
        }
        let (Ok(_), Ok(_), Ok(text)) = (std::str::from_utf8(lang), std::str::from_utf8(tk), std::str::from_utf8(value))
        else {
            return Ok(());
        };
        self.set_text(k, InfoValue::Str(!text.is_empty()));
        Ok(())
    }
}

/// The start of s[k:] in Python for a possibly negative k.
fn python_slice_start(k: i64, len: usize) -> usize {
    let len = len as i64;
    let start = if k < 0 { (k + len).max(0) } else { k.min(len) };
    start as usize
}

/// An opened PNG file (PngImageFile after _open).
pub struct PngFile<'a> {
    pub width: usize,
    pub height: usize,
    pub mode: Mode,
    fp: Reader<'a>,
    png: PngStream,
    prepare_idat: i64,
    pub(super) is_animated: bool,
    palette: Option<Vec<u8>>,
}

impl<'a> PngFile<'a> {
    pub(super) fn orientation(&self) -> super::orientation::Orientation {
        // Image.open stops at the first IDAT. eXIf can also follow it. Skip data without decoding
        // so that the caller can enforce the patch budget before allocating a pixel buffer.
        let mut fp = self.fp.clone();
        fp.seek(8);
        let mut chunks = PngStream::new();
        while let Ok(chunk) = chunks.read(&mut fp) {
            if &chunk.cid == b"IEND" {
                break;
            }
            let data = fp.read(chunk.length as usize);
            if &chunk.cid == b"eXIf" {
                return super::orientation::Orientation::read(data).unwrap_or_default();
            }
            fp.read(4); // CRC
        }
        Default::default()
    }

    pub fn open(raw: &'a [u8], max_image_pixels: u64) -> Res<PngFile<'a>> {
        let mut budget = MAX_TEXT_MEMORY;
        Self::open_with_text_budget(raw, max_image_pixels, &mut budget)
    }

    pub fn open_with_text_budget(raw: &'a [u8], max_image_pixels: u64, text_budget: &mut usize) -> Res<PngFile<'a>> {
        let mut fp = Reader::new(raw);
        if !accept(fp.read(8)) {
            return fail("not a PNG file");
        }
        let mut png = PngStream::with_text_limit(*text_budget);
        let res = (|| -> Res<_> {
            let chunk = loop {
                let chunk = png.read(&mut fp)?;
                let s = match png.call(&mut fp, chunk)? {
                    Called::Eof => break chunk,
                    Called::Unknown => fp.safe_read(i64::from(chunk.length))?,
                    Called::Data(s) => s,
                };
                png.crc(&mut fp, &chunk.cid, s)?;
            };
            let Some(mode) = png.mode else { return fail("not identified by this driver") };
            let (width, height) = (png.size.0 as usize, png.size.1 as usize);
            let prepare_idat =
                if &chunk.cid == b"fdAT" { i64::from(chunk.length) - 4 } else { i64::from(chunk.length) };
            let mut n_frames = png.n_frames.unwrap_or(1);
            if png.n_frames.is_some() {
                if png.info.get("default_image").is_some_and(InfoValue::truthy) {
                    n_frames += 1;
                }
                // _seek(0): the disposal of the first frame is prepared (and checked) here.
                let mut dispose_op = png.info.get("disposal").cloned();
                if dispose_op == Some(InfoValue::Int(2)) {
                    dispose_op = Some(InfoValue::Int(1));
                }
                if dispose_op == Some(InfoValue::Int(1)) {
                    match png.info.get("bbox") {
                        Some(InfoValue::Bbox(x0, y0, x1, y1)) => bomb_check(
                            (x1 - x0).unsigned_abs() as usize,
                            (y1 - y0).unsigned_abs() as usize,
                            max_image_pixels,
                        )?,
                        _ => return fail("APNG first frame disposal without a frame box"),
                    }
                }
            }
            let palette = png.palette.clone();
            Ok((width, height, mode, prepare_idat, n_frames > 1, palette))
        })();
        *text_budget = text_budget.saturating_sub(png.text_memory);
        png.text_memory = 0;
        png.text_limit = *text_budget;
        let (width, height, mode, prepare_idat, is_animated, palette) = res?;
        Ok(PngFile { width, height, mode, fp, png, prepare_idat, is_animated, palette })
    }

    /// ImageFile.load with PngImageFile.load_prepare, load_read and load_end.
    pub fn load(self) -> Res<Loaded> {
        let mut budget = self.png.text_limit;
        self.load_with_text_budget(&mut budget)
    }

    pub fn load_with_text_budget(mut self, text_budget: &mut usize) -> Res<Loaded> {
        self.png.text_limit = *text_budget;
        self.png.text_memory = 0;
        let res = self.load_inner();
        *text_budget = text_budget.saturating_sub(self.png.text_memory);
        self.png.text_memory = 0;
        res
    }

    fn load_inner(&mut self) -> Res<Loaded> {
        let Some(tile) = self.png.tile.clone() else { return fail("cannot load this image") };
        let interlaced = self.png.info.get("interlace").is_some_and(InfoValue::truthy);
        let mut idat = self.prepare_idat;
        let mut im = Im::new(self.mode, self.width, self.height)?;
        let mut palette_done = false;
        if self.mode == Mode::P {
            if let Some(data) = &self.palette {
                im.putpalette("RGB", data)?;
                palette_done = true;
            }
        }
        self.fp.seek(tile.pos);
        let (bits, unpacker) = unpack::find(self.mode, tile.rawmode)?;
        let Extents::Box(x0, y0, x1, y1) = tile.extents else { return fail("invalid extents") };
        super::check_extents(&im, x0, y0, x1, y1)?;
        let mut decoder = ZipDecoder::new(
            bits,
            (x1 - x0) as usize,
            (y1 - y0) as usize,
            x0 as usize,
            y0 as usize,
            interlaced,
            unpacker,
            self.mode.pixelsize(),
        );
        let fp = &mut self.fp;
        let png = &mut self.png;
        let result = super::run_decoder_keep(&mut im, &mut decoder, |read_bytes| {
            while idat == 0 {
                fp.read(4);
                let chunk = png.read(fp)?;
                if !matches!(&chunk.cid, b"IDAT" | b"DDAT" | b"fdAT") {
                    png.queue.push(chunk);
                    return Ok(vec![]);
                }
                if &chunk.cid == b"fdAT" {
                    match png.call(fp, chunk)? {
                        Called::Eof | Called::Data(_) | Called::Unknown => {}
                    }
                    idat = i64::from(chunk.length) - 4;
                } else {
                    idat = i64::from(chunk.length);
                }
            }
            let count = (read_bytes as i64).min(idat);
            idat -= count;
            Ok(fp.read(count.max(0) as usize).to_vec())
        });
        let err_code = result?;
        self.load_end(idat)?;
        if err_code < 0 {
            return fail(format!("decoder error {err_code}"));
        }
        if !palette_done {
            if let Some(data) = &self.palette {
                // Image.Image.load realizes the palette of a non-P image: putpalette refuses most modes.
                if self.mode == Mode::L {
                    im.putpalette("RGB", data)?;
                } else {
                    return fail("wrong mode for a palette");
                }
            }
        }
        Ok(Loaded { im, mode: self.mode, transparency: transparency_of(&self.png.info) })
    }

    fn load_end(&mut self, idat: i64) -> Res<()> {
        let fp = &mut self.fp;
        if idat != 0 {
            fp.read(idat.max(0) as usize);
        }
        loop {
            fp.read(4);
            let Ok(chunk) = self.png.read(fp) else { break };
            if &chunk.cid == b"IEND" {
                break;
            }
            if &chunk.cid == b"fcTL" && self.is_animated {
                self.png.queue.push(chunk);
                break;
            }
            match self.png.call(fp, chunk)? {
                Called::Data(_) => {}
                Called::Eof => {
                    let mut length = i64::from(chunk.length);
                    if &chunk.cid == b"fdAT" {
                        length -= 4;
                    }
                    fp.safe_read(length)?;
                }
                Called::Unknown => {
                    fp.safe_read(i64::from(chunk.length))?;
                }
            }
        }
        Ok(())
    }
}

const OFFSET: [usize; 7] = [7, 3, 3, 1, 1, 0, 0];
const STARTING_COL: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
const STARTING_ROW: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
const COL_INCREMENT: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
const ROW_INCREMENT: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];

const CODEC_BROKEN: i32 = -2;
const CODEC_UNKNOWN: i32 = -3;
const CODEC_CONFIG: i32 = -8;
const CODEC_MEMORY: i32 = -9;

/// ImagingZipDecode in ZIP_PNG mode.
pub struct ZipDecoder {
    started: bool,
    bits: usize,
    bytes: usize,
    xsize: usize,
    ysize: usize,
    xoff: usize,
    yoff: usize,
    y: usize,
    interlaced: bool,
    pass: usize,
    buffer: Vec<u8>,
    previous: Vec<u8>,
    last_output: usize,
    stream: Option<Inflater>,
    unpacker: unpack::Unpacker,
    pixelsize: usize,
}

impl ZipDecoder {
    #[allow(clippy::too_many_arguments)] // reason: the fields of Pillow's ImagingCodecState, set in one place
    pub fn new(
        bits: usize,
        xsize: usize,
        ysize: usize,
        xoff: usize,
        yoff: usize,
        interlaced: bool,
        unpacker: unpack::Unpacker,
        pixelsize: usize,
    ) -> ZipDecoder {
        ZipDecoder {
            started: false,
            bits,
            bytes: bits.checked_mul(xsize).map_or(usize::MAX, |n| n.div_ceil(8)),
            xsize,
            ysize,
            xoff,
            yoff,
            y: 0,
            interlaced,
            pass: 0,
            buffer: vec![],
            previous: vec![],
            last_output: 0,
            stream: None,
            unpacker,
            pixelsize,
        }
    }

    fn row_len(&self, pass: usize) -> usize {
        let row_len = (self.xsize + OFFSET[pass]) / COL_INCREMENT[pass];
        (row_len * self.bits).div_ceil(8)
    }

    fn finish(&mut self, errcode: i32) -> (i64, i32) {
        self.stream = None;
        (-1, errcode)
    }
}

impl Decoder for ZipDecoder {
    fn decode(&mut self, im: &mut Im, buf: &[u8]) -> (i64, i32) {
        if !self.started {
            let Some(buf_len) = self.bytes.checked_add(1) else {
                return (-1, CODEC_MEMORY);
            };
            if self.buffer.try_reserve_exact(buf_len).is_err() || self.previous.try_reserve_exact(buf_len).is_err() {
                return (-1, CODEC_MEMORY);
            }
            self.buffer.resize(buf_len, 0);
            self.previous.resize(buf_len, 0);
            self.last_output = 0;
            match Inflater::new() {
                Some(stream) => self.stream = Some(stream),
                None => return (-1, CODEC_CONFIG),
            }
            if self.interlaced {
                self.pass = 0;
                self.y = STARTING_ROW[0];
            }
            self.started = true;
        }
        let Some(mut stream) = self.stream.take() else { return (-1, CODEC_CONFIG) };
        let mut row_len = if self.interlaced { self.row_len(self.pass) } else { self.bytes };
        let mut input = buf;
        while !input.is_empty() {
            let end = row_len + 1;
            let (err, used, made) = stream.inflate(input, &mut self.buffer[self.last_output..end], false);
            input = &input[used..];
            if err < 0 {
                let code = match err {
                    zlib::Z_DATA_ERROR => CODEC_BROKEN,
                    zlib::Z_MEM_ERROR => CODEC_MEMORY,
                    _ => CODEC_CONFIG,
                };
                return self.finish(code);
            }
            let n = self.last_output + made;
            if n < end {
                self.last_output = n;
                break;
            }
            let bpp = self.bits.div_ceil(8);
            let (buffer, previous) = (&mut self.buffer, &self.previous);
            match buffer[0] {
                0 => {}
                1 => {
                    for i in bpp + 1..=row_len {
                        buffer[i] = buffer[i].wrapping_add(buffer[i - bpp]);
                    }
                }
                2 => {
                    for i in 1..=row_len {
                        buffer[i] = buffer[i].wrapping_add(previous[i]);
                    }
                }
                3 => {
                    let mut i = 1;
                    while i <= bpp && i <= row_len {
                        buffer[i] = buffer[i].wrapping_add(previous[i] / 2);
                        i += 1;
                    }
                    for i in bpp + 1..=row_len {
                        let average = (u16::from(buffer[i - bpp]) + u16::from(previous[i])) / 2;
                        buffer[i] = buffer[i].wrapping_add(average as u8);
                    }
                }
                4 => {
                    let mut i = 1;
                    while i <= bpp && i <= row_len {
                        buffer[i] = buffer[i].wrapping_add(previous[i]);
                        i += 1;
                    }
                    for i in bpp + 1..=row_len {
                        let a = i32::from(buffer[i - bpp]);
                        let b = i32::from(previous[i]);
                        let c = i32::from(previous[i - bpp]);
                        let pa = (b - c).abs();
                        let pb = (a - c).abs();
                        let pc = (a + b - 2 * c).abs();
                        let predictor = if pa <= pb && pa <= pc {
                            a
                        } else if pb <= pc {
                            b
                        } else {
                            c
                        };
                        buffer[i] = buffer[i].wrapping_add(predictor as u8);
                    }
                }
                _ => return self.finish(CODEC_UNKNOWN),
            }
            if self.interlaced {
                let mut col = STARTING_COL[self.pass];
                let row_start = (self.y + self.yoff) * im.linesize();
                if self.bits >= 8 {
                    let mut i = 0;
                    while i < row_len {
                        let at = row_start + (self.xoff + col) * self.pixelsize;
                        (self.unpacker)(&mut im.data[at..at + self.pixelsize], &self.buffer[1 + i..], 1);
                        col += COL_INCREMENT[self.pass];
                        i += bpp;
                    }
                } else {
                    let row_bits = ((self.xsize + OFFSET[self.pass]) / COL_INCREMENT[self.pass]) * self.bits;
                    let mut i = 0;
                    while i < row_bits {
                        let byte = self.buffer[1 + i / 8] << (i % 8);
                        let at = row_start + (self.xoff + col) * self.pixelsize;
                        (self.unpacker)(&mut im.data[at..at + self.pixelsize], &[byte], 1);
                        col += COL_INCREMENT[self.pass];
                        i += self.bits;
                    }
                }
                self.y += ROW_INCREMENT[self.pass];
                while self.y >= self.ysize || row_len == 0 {
                    self.pass += 1;
                    if self.pass == 7 {
                        self.y = self.ysize;
                        break;
                    }
                    self.y = STARTING_ROW[self.pass];
                    row_len = self.row_len(self.pass);
                    self.buffer.fill(0);
                }
            } else {
                let at = (self.y + self.yoff) * im.linesize() + self.xoff * self.pixelsize;
                let width = self.xsize * self.pixelsize;
                (self.unpacker)(&mut im.data[at..at + width], &self.buffer[1..], self.xsize);
                self.y += 1;
            }
            self.last_output = 0;
            if self.y >= self.ysize || err == zlib::Z_STREAM_END {
                return self.finish(0);
            }
            std::mem::swap(&mut self.buffer, &mut self.previous);
        }
        self.stream = Some(stream);
        (buf.len() as i64, 0)
    }
}
