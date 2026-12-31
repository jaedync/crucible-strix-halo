//! A port of the parts of Pillow 12.3.0 that server/vision.py runs: Image.open with the formats PNG, JPEG, WEBP, GIF
//! and BMP, load(), convert(), alpha_composite(), resize(BICUBIC) and tobytes().
//!
//! Each function follows the Pillow source (src/PIL/*.py, src/libImaging/*.c) so that the RGB bytes are the same,
//! not close: the engine's conversation cache keys on their digest. Images keep Pillow's memory layout: modes 1, L
//! and P use one byte per pixel, I;16 two (little-endian), and LA, RGB, RGBA and CMYK four.
//!
//! Only the outcome matters to the caller: the pixels, a decompression bomb, or a failure (any other exception in
//! Python, which vision.py turns into one fixed message). The failure text is for tests and logs only.

pub mod bmp;
pub mod convert;
#[cfg(target_arch = "x86_64")]
mod crc32_fold;
mod ffi;
pub mod gif;
pub mod jpeg;
mod orientation;
pub mod png;
pub mod resample;
mod unfilter;
pub mod unpack;
pub mod webp;
mod zlib;

use std::fmt;

/// Image.MAXBLOCK: the read size of ImageFile.load.
pub const MAXBLOCK: usize = 65536;
/// ImageFile.SAFEBLOCK
pub const SAFEBLOCK: usize = 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    One,
    L,
    P,
    /// "I;16": 16-bit little-endian gray.
    I16,
    LA,
    Rgb,
    Rgba,
    Cmyk,
}

impl Mode {
    pub fn pixelsize(self) -> usize {
        match self {
            Mode::One | Mode::L | Mode::P => 1,
            Mode::I16 => 2,
            Mode::LA | Mode::Rgb | Mode::Rgba | Mode::Cmyk => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::One => "1",
            Mode::L => "L",
            Mode::P => "P",
            Mode::I16 => "I;16",
            Mode::LA => "LA",
            Mode::Rgb => "RGB",
            Mode::Rgba => "RGBA",
            Mode::Cmyk => "CMYK",
        }
    }
}

/// A pixel row function of libImaging (an unpacker or a converter): (out, in, pixel count).
pub type PixelFn = fn(&mut [u8], &[u8], usize);

/// The outcome of a failed decode. Bomb is Image.DecompressionBombError; Fail is every other exception.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PilError {
    Bomb,
    Fail(String),
}

impl fmt::Display for PilError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PilError::Bomb => write!(f, "decompression bomb"),
            PilError::Fail(text) => write!(f, "{text}"),
        }
    }
}

pub type Res<T> = Result<T, PilError>;

pub fn fail<T>(text: impl Into<String>) -> Res<T> {
    Err(PilError::Fail(text.into()))
}

/// ImagingPaletteInstance: 256 RGBA entries; ImagingPaletteNew makes them opaque black.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Palette {
    pub rgba_mode: bool,
    pub entries: Vec<u8>,
}

impl Palette {
    pub fn new() -> Palette {
        let mut entries = vec![0u8; 1024];
        for i in 0..256 {
            entries[i * 4 + 3] = 255;
        }
        Palette { rgba_mode: false, entries }
    }
}

impl Default for Palette {
    fn default() -> Palette {
        Palette::new()
    }
}

/// An ImagingCore: mode, size, pixels (zeroed at creation, as ImagingNew does) and the palette of P images.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Im {
    pub mode: Mode,
    pub xsize: usize,
    pub ysize: usize,
    pub data: Vec<u8>,
    pub palette: Option<Palette>,
}

impl Im {
    pub fn new(mode: Mode, xsize: usize, ysize: usize) -> Res<Im> {
        let size = xsize
            .checked_mul(ysize)
            .and_then(|n| n.checked_mul(mode.pixelsize()))
            .ok_or_else(|| PilError::Fail("image too large".into()))?;
        let mut data = Vec::new();
        data.try_reserve_exact(size).map_err(|_| PilError::Fail("out of memory".into()))?;
        data.resize(size, 0);
        let palette = (mode == Mode::P).then(Palette::new);
        Ok(Im { mode, xsize, ysize, data, palette })
    }

    /// Image.core.fill(mode, size, color) for the one-band modes: every pixel holds color.
    pub fn fill(mode: Mode, xsize: usize, ysize: usize, color: u8) -> Res<Im> {
        let mut im = Im::new(mode, xsize, ysize)?;
        im.data.fill(color);
        Ok(im)
    }

    /// Fallible clone of an image buffer so callers avoid infallible Vec growth on large pixels.
    pub fn try_clone(&self) -> Res<Im> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.data.len()).map_err(|_| PilError::Fail("out of memory".into()))?;
        data.extend_from_slice(&self.data);
        Ok(Im { mode: self.mode, xsize: self.xsize, ysize: self.ysize, data, palette: self.palette.clone() })
    }

    /// The image on a canvas of one color, with its first pixel at (x, y). Each byte of the canvas is written one time.
    pub fn pad(&self, xsize: usize, ysize: usize, (x, y): (usize, usize), color: [u8; 4]) -> Res<Im> {
        let after = |size: usize, at: usize, own: usize| size.checked_sub(at)?.checked_sub(own);
        let (Some(right), Some(below)) = (after(xsize, x, self.xsize), after(ysize, y, self.ysize)) else {
            return fail("the image does not fit the canvas");
        };
        let pixel = &color[..self.mode.pixelsize()];
        let row_bytes = xsize.checked_mul(pixel.len());
        let (Some(row_bytes), Some(size)) = (row_bytes, row_bytes.and_then(|row| row.checked_mul(ysize))) else {
            return fail("image too large");
        };
        let mut canvas = Im { mode: self.mode, xsize, ysize, data: Vec::new(), palette: self.palette.clone() };
        // One side can be 0 while the other one is too long for a row or for the loops below.
        if size == 0 {
            return Ok(canvas);
        }
        let mut blank = Vec::new();
        for (buffer, bytes) in [(&mut canvas.data, size), (&mut blank, row_bytes)] {
            buffer.try_reserve_exact(bytes).map_err(|_| PilError::Fail("out of memory".into()))?;
        }
        for _ in 0..xsize {
            blank.extend_from_slice(pixel);
        }
        let (left, right) = (&blank[..x * pixel.len()], &blank[..right * pixel.len()]);
        for _ in 0..y {
            canvas.data.extend_from_slice(&blank);
        }
        for row in 0..self.ysize {
            canvas.data.extend_from_slice(left);
            canvas.data.extend_from_slice(self.row(row));
            canvas.data.extend_from_slice(right);
        }
        for _ in 0..below {
            canvas.data.extend_from_slice(&blank);
        }
        Ok(canvas)
    }

    pub fn linesize(&self) -> usize {
        self.xsize * self.mode.pixelsize()
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        let size = self.linesize();
        &mut self.data[y * size..(y + 1) * size]
    }

    pub fn row(&self, y: usize) -> &[u8] {
        let size = self.linesize();
        &self.data[y * size..(y + 1) * size]
    }

    /// im.putpalette(palette_mode "RGB", rawmode, data) (_imaging.c _putpalette).
    pub fn putpalette(&mut self, rawmode: &str, data: &[u8]) -> Res<()> {
        let (bits, unpack): (usize, PixelFn) = match rawmode {
            "RGB" => (24, unpack::rgb),
            "BGR" => (24, unpack::bgr),
            "BGRX" => (32, unpack::bgrx),
            _ => return fail("unrecognized raw mode"),
        };
        if !matches!(self.mode, Mode::L | Mode::LA | Mode::P) {
            return fail("wrong mode");
        }
        if data.len() * 8 / bits > 256 {
            return fail("invalid palette size");
        }
        if self.mode == Mode::L {
            self.mode = Mode::P;
        }
        let mut palette = Palette::new();
        let size = data.len() * 8 / bits;
        unpack(&mut palette.entries, data, size);
        self.palette = Some(palette);
        Ok(())
    }

    /// im.putpalettealpha(index, alpha)
    pub fn putpalettealpha(&mut self, index: i64, alpha: u8) -> Res<()> {
        let Some(palette) = self.palette.as_mut() else { return fail("image has no palette") };
        if !(0..256).contains(&index) {
            return fail("palette index out of range");
        }
        palette.rgba_mode = true;
        palette.entries[index as usize * 4 + 3] = alpha;
        Ok(())
    }

    /// im.putpalettealphas(values)
    pub fn putpalettealphas(&mut self, values: &[u8]) -> Res<()> {
        let Some(palette) = self.palette.as_mut() else { return fail("image has no palette") };
        if values.len() > 256 {
            return fail("palette index out of range");
        }
        palette.rgba_mode = true;
        for (i, value) in values.iter().enumerate() {
            palette.entries[i * 4 + 3] = *value;
        }
        Ok(())
    }
}

/// The info["transparency"] value of an opened image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Transparency {
    Int(i64),
    Rgb(i64, i64, i64),
    Bytes(Vec<u8>),
    /// Any other value (a PNG text chunk named transparency): the conversions refuse it.
    Other,
}

/// A loaded image: the core image, the mode of the Python image object (the core image can differ: a palette
/// makes an L core image P) and its info["transparency"].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loaded {
    pub im: Im,
    pub mode: Mode,
    pub transparency: Option<Transparency>,
}

/// An opened image (Image.open succeeded): the size and a loader for the pixels.
pub struct Opened<'a> {
    pub width: usize,
    pub height: usize,
    pub mode: Mode,
    loader: Loader<'a>,
}

enum Loader<'a> {
    Png(png::PngFile<'a>),
    Jpeg(jpeg::JpegFile<'a>),
    Webp(webp::WebpFile<'a>),
    Gif(gif::GifFile<'a>),
    Bmp(bmp::BmpFile<'a>),
}

impl Opened<'_> {
    pub(super) fn is_animated(&self, raw: &[u8]) -> bool {
        match &self.loader {
            Loader::Png(file) => file.is_animated,
            Loader::Gif(file) => file.has_second_frame(),
            // In an extended WebP header bit 1 of the VP8X flags denotes animation.
            Loader::Webp(_) => raw.get(12..16) == Some(b"VP8X") && raw.get(20).is_some_and(|flags| flags & 2 != 0),
            Loader::Jpeg(_) | Loader::Bmp(_) => false,
        }
    }

    /// image.load()
    pub fn load(self) -> Res<Loaded> {
        match self.loader {
            Loader::Png(file) => file.load(),
            Loader::Jpeg(file) => file.load(),
            Loader::Webp(file) => file.load(),
            Loader::Gif(file) => file.load(),
            Loader::Bmp(file) => file.load(),
        }
    }

    /// image.load() charging PNG post-IDAT text/profile chunks against a shared request budget.
    pub fn load_with_text_budget(self, text_budget: &mut usize) -> Res<Loaded> {
        match self.loader {
            Loader::Png(file) => file.load_with_text_budget(text_budget),
            Loader::Jpeg(file) => file.load(),
            Loader::Webp(file) => file.load(),
            Loader::Gif(file) => file.load(),
            Loader::Bmp(file) => file.load(),
        }
    }
}

/// Image._decompression_bomb_check with Image.MAX_IMAGE_PIXELS = max_image_pixels.
pub fn bomb_check(width: usize, height: usize, max_image_pixels: u64) -> Res<()> {
    let pixels = (width.max(1) as u128) * (height.max(1) as u128);
    if pixels > 2 * max_image_pixels as u128 {
        return Err(PilError::Bomb);
    }
    Ok(())
}

/// Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "GIF", "BMP")) with Image.MAX_IMAGE_PIXELS set.
///
/// A plugin that raises SyntaxError (or IndexError, TypeError, struct.error) lets the next format try; the five
/// accept functions never match the same prefix, so the first match decides. Every other exception ends the open.
pub fn open(raw: &[u8], max_image_pixels: u64) -> Res<Opened<'_>> {
    let mut budget = png::MAX_TEXT_MEMORY;
    open_with_text_budget(raw, max_image_pixels, &mut budget)
}

pub fn open_with_text_budget<'a>(
    raw: &'a [u8],
    max_image_pixels: u64,
    text_budget: &mut usize,
) -> Res<Opened<'a>> {
    let prefix = &raw[..raw.len().min(16)];
    let (width, height, mode, loader) = if png::accept(prefix) {
        let file = png::PngFile::open_with_text_budget(raw, max_image_pixels, text_budget)?;
        (file.width, file.height, file.mode, Loader::Png(file))
    } else if jpeg::accept(prefix) {
        let file = jpeg::JpegFile::open(raw)?;
        (file.width, file.height, file.mode, Loader::Jpeg(file))
    } else if webp::accept(prefix) {
        let file = webp::WebpFile::open(raw, max_image_pixels)?;
        (file.width, file.height, file.mode, Loader::Webp(file))
    } else if gif::accept(prefix) {
        let file = gif::GifFile::open(raw, max_image_pixels)?;
        (file.width, file.height, file.mode, Loader::Gif(file))
    } else if bmp::accept(prefix) {
        let file = bmp::BmpFile::open(raw)?;
        (file.width, file.height, file.mode, Loader::Bmp(file))
    } else {
        return fail("cannot identify image file");
    };
    // ImageFile.__init__: a plugin that leaves no mode or a size below 1 did not identify the file.
    if width == 0 || height == 0 {
        return fail("not identified by this driver");
    }
    bomb_check(width, height, max_image_pixels)?;
    Ok(Opened { width, height, mode, loader })
}

/// io.BytesIO over the file: read(n) returns fewer bytes at the end, seek() may go past it.
#[derive(Clone, Debug)]
pub struct Reader<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, pos: 0 }
    }

    pub fn read(&mut self, n: usize) -> &'a [u8] {
        let start = self.pos.min(self.data.len());
        let end = start.saturating_add(n).min(self.data.len());
        if end > start {
            self.pos = end;
        }
        &self.data[start..end]
    }

    /// fp.read() with no size: the rest of the file.
    pub fn read_all(&mut self) -> &'a [u8] {
        self.read(usize::MAX)
    }

    pub fn seek(&mut self, pos: usize) {
        self.pos = pos;
    }

    pub fn tell(&self) -> usize {
        self.pos
    }

    /// ImageFile._safe_read: exactly size bytes, or OSError("Truncated File Read"). A size of 0 or less reads nothing.
    pub fn safe_read(&mut self, size: i64) -> Res<&'a [u8]> {
        if size <= 0 {
            return Ok(&[]);
        }
        let data = self.read(size as usize);
        if data.len() < size as usize {
            return fail("Truncated File Read");
        }
        Ok(data)
    }
}

/// struct.unpack_from(">H"): struct.error (a failure) when the bytes are short.
pub fn i16be(s: &[u8], o: usize) -> Res<u32> {
    match s.get(o..o + 2) {
        Some(b) => Ok(u32::from(b[0]) << 8 | u32::from(b[1])),
        None => fail("struct.error: unpack_from requires a buffer of at least 2 bytes"),
    }
}

/// struct.unpack_from(">I")
pub fn i32be(s: &[u8], o: usize) -> Res<u32> {
    match s.get(o..o + 4) {
        Some(b) => Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]])),
        None => fail("struct.error: unpack_from requires a buffer of at least 4 bytes"),
    }
}

/// struct.unpack_from("<H")
pub fn i16le(s: &[u8], o: usize) -> Res<u32> {
    match s.get(o..o + 2) {
        Some(b) => Ok(u32::from(b[0]) | u32::from(b[1]) << 8),
        None => fail("struct.error: unpack_from requires a buffer of at least 2 bytes"),
    }
}

/// struct.unpack_from("<I")
pub fn i32le(s: &[u8], o: usize) -> Res<u32> {
    match s.get(o..o + 4) {
        Some(b) => Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        None => fail("struct.error: unpack_from requires a buffer of at least 4 bytes"),
    }
}

/// s[i] in Python: IndexError (a failure) past the end.
pub fn byte(s: &[u8], i: usize) -> Res<u8> {
    s.get(i).copied().ok_or_else(|| PilError::Fail("IndexError: index out of range".into()))
}

/// A C decoder of ImageFile.load: decode(buffer) -> (consumed or -1, errcode).
pub trait Decoder {
    fn decode(&mut self, im: &mut Im, buf: &[u8]) -> (i64, i32);
}

fn truncated<T>(left: usize) -> Res<T> {
    fail(format!("image file is truncated ({left} bytes not processed)"))
}

/// The tile loop of ImageFile.load for one tile and a decoder that does not pull the file: read MAXBLOCK bytes,
/// append them to the bytes that the decoder left, decode, until the decoder returns a negative count. Returns
/// the last error code: ImageFile.load raises for a negative one only after load_end.
///
/// The pieces come from different places of the file, so only bytes that the decoder left need a copy. Without such
/// bytes the decoder reads the piece in place.
pub fn run_decoder_keep<'a>(
    im: &mut Im,
    decoder: &mut dyn Decoder,
    mut read: impl FnMut(usize) -> Res<&'a [u8]>,
) -> Res<i32> {
    let mut left: Vec<u8> = Vec::new();
    loop {
        let piece = read(MAXBLOCK)?;
        if piece.is_empty() {
            return truncated(left.len());
        }
        let in_place = left.is_empty();
        if !in_place {
            left.extend_from_slice(piece);
        }
        let buffer = if in_place { piece } else { &left };
        let (n, err) = decoder.decode(im, buffer);
        if n < 0 {
            return Ok(err);
        }
        let used = (n as usize).min(buffer.len());
        if in_place {
            left.extend_from_slice(&piece[used..]);
        } else {
            left.drain(..used);
        }
    }
}

/// The tile loop of run_decoder_keep for a format whose pixel data is one run of bytes, from the position of fp on, and
/// that has no load_end: a negative error code fails the load. The bytes that the decoder left and the next piece are
/// neighbors in the file, so the decoder always reads them in place.
pub fn run_decoder(im: &mut Im, decoder: &mut dyn Decoder, fp: &mut Reader) -> Res<()> {
    let data = fp.data;
    let mut start = fp.tell();
    loop {
        if fp.read(MAXBLOCK).is_empty() {
            return truncated(fp.tell() - start);
        }
        let buffer = &data[start..fp.tell()];
        let (n, err) = decoder.decode(im, buffer);
        if n < 0 {
            return if err < 0 { fail(format!("decoder error {err}")) } else { Ok(()) };
        }
        start += (n as usize).min(buffer.len());
    }
}

/// The ImageFile.load checks that run before a tile decodes: decoder.setimage(im, extents).
pub fn check_extents(im: &Im, x0: i64, y0: i64, x1: i64, y1: i64) -> Res<()> {
    if x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || x1 > im.xsize as i64 || y1 > im.ysize as i64 {
        return fail("tile cannot extend outside image");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
