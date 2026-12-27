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
const GIFBUFFER: usize = 1 << GIFBITS;

const CODEC_BROKEN: i32 = -2;
const CODEC_CONFIG: i32 = -8;
const CODEC_OVERRUN: i32 = -1;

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
    bitbuffer: u32,
    bitcount: usize,
    blocksize: usize,
    buffer: Vec<u8>,
    bufferindex: usize,
    lastdata: u8,
    lastcode: usize,
    data: Vec<u8>,
    link: Vec<usize>,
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
            buffer: vec![0; GIFBUFFER],
            bufferindex: GIFBUFFER,
            lastdata: 0,
            lastcode: 0,
            data: vec![0; GIFTABLE],
            link: vec![0; GIFTABLE],
        }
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
        let mut bytes = buf.len();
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
        loop {
            if self.state == 1 {
                self.next = self.clear + 2;
                self.codesize = self.bits as usize + 1;
                self.codemask = (1 << self.codesize) - 1;
                self.bufferindex = GIFBUFFER;
                self.state = 2;
            }
            // (start, length) of the string to copy: in self.buffer, or the one byte lastdata.
            let (from_buffer, start, length);
            if self.bufferindex < GIFBUFFER {
                from_buffer = true;
                start = self.bufferindex;
                length = GIFBUFFER - self.bufferindex;
                self.bufferindex = GIFBUFFER;
            } else {
                while self.bitcount < self.codesize {
                    if self.blocksize > 0 {
                        let c = buf[ptr];
                        ptr += 1;
                        bytes -= 1;
                        self.blocksize -= 1;
                        self.bitbuffer |= u32::from(c) << self.bitcount;
                        self.bitcount += 8;
                    } else {
                        if bytes < 1 {
                            return (ptr as i64, 0);
                        }
                        let c = usize::from(buf[ptr]);
                        if bytes < c + 1 {
                            return (ptr as i64, 0);
                        }
                        self.blocksize = c;
                        ptr += 1;
                        bytes -= 1;
                    }
                }
                let mut c = (self.bitbuffer as usize) & self.codemask;
                self.bitbuffer >>= self.codesize;
                self.bitcount -= self.codesize;
                if c == self.clear {
                    if self.state != 2 {
                        self.state = 1;
                    }
                    continue;
                }
                if c == self.end {
                    break;
                }
                if self.state == 2 {
                    if c > self.clear {
                        return (-1, CODEC_BROKEN);
                    }
                    self.lastdata = c as u8;
                    self.lastcode = c;
                    self.state = 3;
                } else {
                    let thiscode = c;
                    if c > self.next {
                        return (-1, CODEC_BROKEN);
                    }
                    if c == self.next {
                        if self.bufferindex == 0 {
                            return (-1, CODEC_BROKEN);
                        }
                        self.bufferindex -= 1;
                        self.buffer[self.bufferindex] = self.lastdata;
                        c = self.lastcode;
                    }
                    while c >= self.clear {
                        if self.bufferindex == 0 || c >= GIFTABLE {
                            return (-1, CODEC_BROKEN);
                        }
                        self.bufferindex -= 1;
                        self.buffer[self.bufferindex] = self.data[c];
                        c = self.link[c];
                    }
                    self.lastdata = c as u8;
                    if self.next < GIFTABLE {
                        self.data[self.next] = c as u8;
                        self.link[self.next] = self.lastcode;
                        if self.next == self.codemask && self.codesize < GIFBITS {
                            self.codesize += 1;
                            self.codemask = (1 << self.codesize) - 1;
                        }
                        self.next += 1;
                    }
                    self.lastcode = thiscode;
                }
                from_buffer = false;
                start = 0;
                length = 1;
            }
            if self.y >= self.ysize {
                return (-1, CODEC_OVERRUN);
            }
            let bytes_of = |me: &GifDecoder, i: usize| if from_buffer { me.buffer[start + i] } else { me.lastdata };
            // The C decoder's fast paths and its pixel loop write the same pixels when transparency is -1.
            for i in 0..length {
                let value = bytes_of(self, i);
                let at = (self.y + self.yoff) * linesize + self.xoff + self.x;
                im.data[at] = value;
                self.x += 1;
                if self.x >= self.xsize && !self.newline() {
                    return (-1, 0);
                }
            }
        }
        (ptr as i64, 0)
    }
}
