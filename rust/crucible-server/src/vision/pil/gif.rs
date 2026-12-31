//! GIF: GifImagePlugin.py (_open, _seek(0), load_prepare) and GifDecode.c, for the first frame.
use super::{bomb_check, byte, fail, i16le, Decoder, Im, Loaded, Mode, Reader, Res, Transparency};

/// The image descriptor of a GIF frame: (box, interlace, bits, data offset).
type FrameHeader = ((i64, i64, i64, i64), bool, u8, usize);

pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(b"GIF87a") || prefix.starts_with(b"GIF89a")
}

/// _is_palette_needed: false for the identity gray ramp. A short palette raises IndexError.
fn palette_needed(p: &[u8]) -> Res<bool> {
    let mut i = 0;
    while i < p.len() {
        let index = (i / 3) as u32;
        let (r, g, b) = (byte(p, i)?, byte(p, i + 1)?, byte(p, i + 2)?);
        if !(index == u32::from(r) && r == g && g == b) {
            return Ok(true);
        }
        i += 3;
    }
    Ok(false)
}

/// The palette of a frame: None (no table), False (a gray ramp) or a table.
#[derive(Clone, Debug)]
enum FramePalette {
    None,
    False,
    Table(Vec<u8>),
}

/// An opened GIF file positioned at its first frame (GifImageFile after _open).
pub struct GifFile<'a> {
    pub width: usize,
    pub height: usize,
    pub mode: Mode,
    raw: &'a [u8],
    palette: Option<Vec<u8>>,
    transparency: Option<u8>,
    extents: (i64, i64, i64, i64),
    offset: usize,
    bits: u8,
    interlace: bool,
}

/// GifImageFile.data(): one sub-block, or None at a zero length or the end of the file.
fn data<'a>(fp: &mut Reader<'a>) -> Option<&'a [u8]> {
    let s = fp.read(1);
    if !s.is_empty() && s[0] != 0 {
        return Some(fp.read(usize::from(s[0])));
    }
    None
}

impl<'a> GifFile<'a> {
    pub fn open(raw: &'a [u8], max_image_pixels: u64) -> Res<GifFile<'a>> {
        let mut fp = Reader::new(raw);
        let s = fp.read(13);
        if !accept(s) {
            return fail("not a GIF file");
        }
        let mut size = (i16le(s, 6)? as usize, i16le(s, 8)? as usize);
        let flags = byte(s, 10)?;
        let mut global_palette: Option<Vec<u8>> = None;
        if flags & 128 != 0 {
            // info["background"]: the first frame does not use it, but a short header still fails here.
            byte(s, 11)?;
            let bits = (flags & 7) + 1;
            let p = fp.read(3 << bits);
            if palette_needed(p)? {
                global_palette = Some(p.to_vec());
            }
        }
        // _seek(0)
        let mut disposal_method = 0u8;
        let mut s = fp.read(1).to_vec();
        if s.is_empty() || s == b";" {
            return fail("no more images in GIF file");
        }
        let mut palette = FramePalette::None;
        let mut frame_transparency: Option<u8> = None;
        let mut frame: Option<FrameHeader> = None;
        loop {
            if s.is_empty() {
                s = fp.read(1).to_vec();
            }
            if s.is_empty() || s == b";" {
                break;
            } else if s == b"!" {
                let kind = fp.read(1);
                let block = data(&mut fp);
                let kind = byte(kind, 0)?;
                if kind == 249 && block.is_some() {
                    let block = block.unwrap_or_default();
                    let flags = byte(block, 0)?;
                    if flags & 1 != 0 {
                        frame_transparency = Some(byte(block, 3)?);
                    }
                    i16le(block, 1)?;
                    let dispose_bits = (flags & 0b0001_1100) >> 2;
                    if dispose_bits != 0 {
                        disposal_method = dispose_bits;
                    }
                } else if kind == 254 {
                    let mut block = block;
                    while block.is_some_and(|b| !b.is_empty()) {
                        block = data(&mut fp);
                    }
                    s.clear();
                    continue;
                } else if kind == 255 && block.is_some_and(|b| b.starts_with(b"NETSCAPE2.0")) {
                    if let Some(next) = data(&mut fp).filter(|next| next.len() >= 3 && next[0] == 1) {
                        i16le(next, 1)?;
                    }
                }
                while data(&mut fp).is_some() {}
            } else if s == b"," {
                let d = fp.read(9);
                let (x0, y0) = (i64::from(i16le(d, 0)?), i64::from(i16le(d, 2)?));
                let (x1, y1) = (x0 + i64::from(i16le(d, 4)?), y0 + i64::from(i16le(d, 6)?));
                if x1 > size.0 as i64 || y1 > size.1 as i64 {
                    size = ((x1 as usize).max(size.0), (y1 as usize).max(size.1));
                    bomb_check(size.0, size.1, max_image_pixels)?;
                }
                let flags = byte(d, 8)?;
                let interlace = flags & 64 != 0;
                if flags & 128 != 0 {
                    let bits = (flags & 7) + 1;
                    let p = fp.read(3 << bits);
                    palette = if palette_needed(p)? { FramePalette::Table(p.to_vec()) } else { FramePalette::False };
                }
                let bits = byte(fp.read(1), 0)?;
                frame = Some(((x0, y0, x1, y1), interlace, bits, fp.tell()));
                break;
            }
            s.clear();
        }
        let Some((extents, interlace, bits, offset)) = frame else {
            return fail("image not found in GIF frame");
        };
        let frame_palette = match palette {
            FramePalette::None => global_palette.clone(),
            FramePalette::False => None,
            FramePalette::Table(p) => Some(p),
        };
        let mode = if frame_palette.is_some() { Mode::P } else { Mode::L };
        if disposal_method >= 2 {
            let (x0, y0, x1, y1) = extents;
            let dispose_size = ((x1 - x0) as usize, (y1 - y0) as usize);
            if disposal_method == 2 || frame_transparency.is_some() {
                bomb_check(dispose_size.0, dispose_size.1, max_image_pixels)?;
            }
        }
        Ok(GifFile {
            width: size.0,
            height: size.1,
            mode,
            raw,
            palette: frame_palette,
            transparency: frame_transparency,
            extents,
            offset,
            bits,
            interlace,
        })
    }

    pub(super) fn has_second_frame(&self) -> bool {
        // Skip compressed data and extensions by block length. A comma inside the payload is not a frame.
        let mut fp = Reader::new(self.raw);
        fp.seek(self.offset);
        loop {
            while data(&mut fp).is_some() {}
            match fp.read(1) {
                b"!" => {
                    fp.read(1);
                }
                b"," => return true,
                _ => return false,
            }
        }
    }

    /// ImageFile.load of the first frame with GifImageFile.load_prepare.
    pub fn load(self) -> Res<Loaded> {
        let mut im = match self.transparency {
            Some(index) => Im::fill(self.mode, self.width, self.height, index)?,
            None => Im::new(self.mode, self.width, self.height)?,
        };
        if let Some(p) = &self.palette {
            im.putpalette("RGB", p)?;
        }
        let (x0, y0, x1, y1) = self.extents;
        super::check_extents(&im, x0, y0, x1, y1)?;
        let mut decoder = GifDecoder::new(
            i32::from(self.bits),
            self.interlace,
            (x1 - x0) as usize,
            (y1 - y0) as usize,
            x0 as usize,
            y0 as usize,
        );
        let mut fp = Reader::new(self.raw);
        fp.seek(self.offset);
        super::run_decoder(&mut im, &mut decoder, |n| Ok(fp.read(n).to_vec()))?;
        Ok(Loaded { im, mode: self.mode, transparency: self.transparency.map(|t| Transparency::Int(i64::from(t))) })
    }
}

const GIFBITS: usize = 12;
const GIFTABLE: usize = 1 << GIFBITS;

const CODEC_BROKEN: i32 = -2;
const CODEC_CONFIG: i32 = -8;
const CODEC_OVERRUN: i32 = -1;

/// A string of the table: the string of the code `link` and then the pixel `data`, `length` pixels in all.
#[derive(Clone, Copy, Default)]
struct Entry {
    link: u16,
    length: u16,
    data: u8,
}

/// Write the string of a code to `out`, which has its length, from the last pixel to the first.
fn expand(table: &[Entry; GIFTABLE], mut code: usize, out: &mut [u8]) {
    for pixel in out[1..].iter_mut().rev() {
        let entry = table[code % GIFTABLE];
        *pixel = entry.data;
        code = usize::from(entry.link);
    }
    out[0] = code as u8;
}

/// ImagingGifDecode with transparency -1 (the first frame).
struct GifDecoder {
    state: i32,
    bits: i32,
    interlace: i32,
    step: usize,
    repeat: usize,
    xsize: usize,
    ysize: usize,
    xoff: usize,
    yoff: usize,
    x: usize,
    y: usize,
    clear: usize,
    end: usize,
    next: usize,
    codesize: usize,
    codemask: usize,
    bitbuffer: u64,
    bitcount: usize,
    blocksize: usize,
    /// The code before this one and the length of its string.
    lastcode: usize,
    lastlength: usize,
    table: Box<[Entry; GIFTABLE]>,
}

impl GifDecoder {
    fn new(bits: i32, interlace: bool, xsize: usize, ysize: usize, xoff: usize, yoff: usize) -> GifDecoder {
        GifDecoder {
            state: 0,
            bits,
            interlace: i32::from(interlace),
            step: 1,
            repeat: 0,
            xsize,
            ysize,
            xoff,
            yoff,
            x: 0,
            y: 0,
            clear: 0,
            end: 0,
            next: 0,
            codesize: 0,
            codemask: 0,
            bitbuffer: 0,
            bitcount: 0,
            blocksize: 0,
            lastcode: 0,
            lastlength: 0,
            table: Box::new([Entry::default(); GIFTABLE]),
        }
    }

    /// Move whole input bytes of the current block to the bit buffer, which has fewer bits than a code: four at once when
    /// the block has them.
    fn refill(&mut self, buf: &[u8], ptr: &mut usize) {
        let count = if self.blocksize >= 4 { 4 } else { 1 };
        let bytes = &buf[*ptr..*ptr + count];
        let word = match bytes.first_chunk::<4>() {
            Some(word) => u32::from_le_bytes(*word),
            None => u32::from(bytes[0]),
        };
        self.bitbuffer |= u64::from(word) << self.bitcount;
        self.bitcount += 8 * count;
        self.blocksize -= count;
        *ptr += count;
    }

    /// Give the whole bytes that no code used back to the input, so that the next call starts at the byte where a
    /// decoder that reads single bytes starts.
    fn unread(&mut self, ptr: &mut usize) {
        let count = self.bitcount / 8;
        *ptr -= count;
        self.blocksize += count;
        self.bitcount %= 8;
        self.bitbuffer &= (1 << self.bitcount) - 1;
    }

    /// Write the pixels from the current position on, one run for each row. False where newline is false.
    fn put(&mut self, im: &mut Im, linesize: usize, mut pixels: &[u8]) -> bool {
        while !pixels.is_empty() {
            let (run, rest) = pixels.split_at(pixels.len().min(self.xsize - self.x));
            let at = (self.y + self.yoff) * linesize + self.xoff + self.x;
            let row = &mut im.data[at..at + run.len()];
            row.copy_from_slice(run);
            self.x += run.len();
            if self.x >= self.xsize && !self.newline() {
                return false;
            }
            pixels = rest;
        }
        true
    }

    /// NEWLINE: false where the C macro returns -1 (the last line of the last pass is done).
    fn newline(&mut self) -> bool {
        self.x = 0;
        self.y += self.step;
        while self.y >= self.ysize {
            match self.interlace {
                1 => {
                    self.repeat = 4;
                    self.y = 4;
                    self.interlace = 2;
                }
                2 => {
                    self.step = 4;
                    self.repeat = 2;
                    self.y = 2;
                    self.interlace = 3;
                }
                3 => {
                    self.step = 2;
                    self.repeat = 1;
                    self.y = 1;
                    self.interlace = 0;
                }
                _ => return false,
            }
        }
        true
    }
}

impl Decoder for GifDecoder {
    fn decode(&mut self, im: &mut Im, buf: &[u8]) -> (i64, i32) {
        let mut ptr = 0usize;
        if self.state == 0 {
            if self.bits < 0 || self.bits > 12 {
                return (-1, CODEC_CONFIG);
            }
            self.clear = 1 << self.bits;
            self.end = self.clear + 1;
            if self.interlace != 0 {
                self.interlace = 1;
                self.step = 8;
                self.repeat = 8;
            } else {
                self.step = 1;
            }
            self.state = 1;
        }
        let linesize = im.linesize();
        // A string that goes on in the next row.
        let mut string = [0; GIFTABLE];
        loop {
            if self.state == 1 {
                self.next = self.clear + 2;
                self.codesize = self.bits as usize + 1;
                self.codemask = (1 << self.codesize) - 1;
                self.state = 2;
            }
            while self.bitcount < self.codesize {
                if self.blocksize > 0 {
                    self.refill(buf, &mut ptr);
                } else {
                    // Wait for the length byte and for the whole block.
                    let Some(&size) = buf.get(ptr) else { return (ptr as i64, 0) };
                    if buf.len() - ptr < usize::from(size) + 1 {
                        return (ptr as i64, 0);
                    }
                    self.blocksize = usize::from(size);
                    ptr += 1;
                }
            }
            let c = (self.bitbuffer as usize) & self.codemask;
            self.bitbuffer >>= self.codesize;
            self.bitcount -= self.codesize;
            if c == self.clear {
                if self.state != 2 {
                    self.state = 1;
                }
                continue;
            }
            if c == self.end {
                self.unread(&mut ptr);
                break;
            }
            // A code that the table does not have yet is the last string and its own first pixel.
            let repeats = self.state == 3 && c == self.next;
            let (code, length) = if repeats && self.lastcode < GIFTABLE {
                (self.lastcode, self.lastlength + 1)
            } else if c < self.clear {
                (c, 1)
            } else if self.state == 3 && c < self.next {
                (c, usize::from(self.table[c].length))
            } else {
                return (-1, CODEC_BROKEN);
            };
            if self.y >= self.ysize {
                return (-1, CODEC_OVERRUN);
            }
            // The C decoder's fast paths and its pixel loop write the same pixels when transparency is -1.
            let at = (self.y + self.yoff) * linesize + self.xoff + self.x;
            let fits = length <= self.xsize - self.x;
            let out = if fits { &mut im.data[at..at + length] } else { &mut string[..length] };
            let end = length - usize::from(repeats);
            expand(&self.table, code, &mut out[..end]);
            let first = out[0];
            if repeats {
                out[length - 1] = first;
            }
            if self.state == 3 && self.next < GIFTABLE {
                self.table[self.next] =
                    Entry { link: self.lastcode as u16, length: self.lastlength as u16 + 1, data: first };
                if self.next == self.codemask && self.codesize < GIFBITS {
                    self.codesize += 1;
                    self.codemask = (1 << self.codesize) - 1;
                }
                self.next += 1;
            }
            self.state = 3;
            (self.lastcode, self.lastlength) = (c, length);
            let more = if fits {
                self.x += length;
                self.x < self.xsize || self.newline()
            } else {
                self.put(im, linesize, &string[..length])
            };
            if !more {
                return (-1, 0);
            }
        }
        (ptr as i64, 0)
    }
}

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;
