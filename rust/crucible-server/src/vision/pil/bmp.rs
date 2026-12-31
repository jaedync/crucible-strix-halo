//! BMP: BmpImagePlugin.py (_open, _bitmap, BmpRleDecoder) and RawDecode.c.
use super::{byte, fail, i16le, i32le, unpack, Decoder, Im, Loaded, Mode, Reader, Res};

pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(b"BM")
}

const RAW: u32 = 0;
const RLE8: u32 = 1;
const RLE4: u32 = 2;
const BITFIELDS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Raw { stride: i64 },
    Rle { rle4: bool },
}

/// An opened BMP file (BmpImageFile after _open).
pub struct BmpFile<'a> {
    pub width: usize,
    pub height: usize,
    pub mode: Mode,
    raw: &'a [u8],
    rawmode: &'static str,
    kind: Kind,
    direction: i64,
    offset: usize,
    palette: Option<(&'static str, Vec<u8>)>,
}

/// MASK_MODES for 32 bits: (r, g, b, a) -> rawmode.
fn mask_mode_32(mask: (u32, u32, u32, u32)) -> Option<&'static str> {
    Some(match mask {
        (0xFF0000, 0xFF00, 0xFF, 0x0) => "BGRX",
        (0xFF000000, 0xFF0000, 0xFF00, 0x0) => "XBGR",
        (0xFF000000, 0xFF00, 0xFF, 0x0) => "BGXR",
        (0xFF000000, 0xFF0000, 0xFF00, 0xFF) => "ABGR",
        (0xFF, 0xFF00, 0xFF0000, 0xFF000000) => "RGBA",
        (0xFF0000, 0xFF00, 0xFF, 0xFF000000) => "BGRA",
        (0xFF000000, 0xFF00, 0xFF, 0xFF0000) => "BGAR",
        (0x0, 0x0, 0x0, 0x0) => "BGRA",
        _ => return None,
    })
}

impl<'a> BmpFile<'a> {
    pub fn open(raw: &'a [u8]) -> Res<BmpFile<'a>> {
        let mut fp = Reader::new(raw);
        let head = fp.read(14);
        if !accept(head) {
            return fail("Not a BMP file");
        }
        let mut offset = u64::from(i32le(head, 10)?);
        let header_size = i64::from(i32le(fp.read(4), 0)?);
        let hd = fp.safe_read(header_size - 4)?;
        let (width, height, bits, compression, palette_padding, colors, direction);
        let mut masks = (0u32, 0u32, 0u32, 0u32);
        if header_size == 12 {
            width = u64::from(i16le(hd, 0)?);
            height = u64::from(i16le(hd, 2)?);
            i16le(hd, 4)?;
            bits = i16le(hd, 6)?;
            compression = RAW;
            palette_padding = 3u64;
            colors = 0u32;
            direction = -1i64;
        } else if matches!(header_size, 40 | 52 | 56 | 64 | 108 | 124) {
            let y_flip = byte(hd, 7)? == 0xFF;
            direction = if y_flip { 1 } else { -1 };
            width = u64::from(i32le(hd, 0)?);
            height = if y_flip { (1u64 << 32) - u64::from(i32le(hd, 4)?) } else { u64::from(i32le(hd, 4)?) };
            i16le(hd, 8)?;
            bits = i16le(hd, 10)?;
            compression = i32le(hd, 12)?;
            i32le(hd, 16)?;
            i32le(hd, 20)?;
            i32le(hd, 24)?;
            colors = i32le(hd, 28)?;
            palette_padding = 4;
            if compression == BITFIELDS {
                if hd.len() >= 48 {
                    masks.0 = i32le(hd, 36)?;
                    masks.1 = i32le(hd, 40)?;
                    masks.2 = i32le(hd, 44)?;
                    if hd.len() >= 52 {
                        masks.3 = i32le(hd, 48)?;
                    }
                } else {
                    masks.0 = i32le(fp.read(4), 0)?;
                    masks.1 = i32le(fp.read(4), 0)?;
                    masks.2 = i32le(fp.read(4), 0)?;
                }
            }
        } else {
            return fail("Unsupported BMP header type");
        }
        // colors: 1 << bits when the header gives 0 (a Python int: no overflow).
        let colors: u128 = if colors == 0 {
            if bits < 100 {
                1u128 << bits
            } else {
                u128::MAX
            }
        } else {
            u128::from(colors)
        };
        if offset == 14 + header_size as u64 && bits <= 8 {
            offset += (u128::from(palette_padding) * colors) as u64;
        }
        let (mut mode, mut rawmode) = match bits {
            1 => (Mode::P, "P;1"),
            4 => (Mode::P, "P;4"),
            8 => (Mode::P, "P"),
            16 => (Mode::Rgb, "BGR;15"),
            24 => (Mode::Rgb, "BGR"),
            32 => (Mode::Rgb, "BGRX"),
            _ => return fail("Unsupported BMP pixel depth"),
        };
        let mut kind_rle = None;
        if compression == BITFIELDS {
            let found = match bits {
                32 => mask_mode_32(masks),
                24 if (masks.0, masks.1, masks.2) == (0xFF0000, 0xFF00, 0xFF) => Some("BGR"),
                16 if (masks.0, masks.1, masks.2) == (0xF800, 0x7E0, 0x1F) => Some("BGR;16"),
                16 if (masks.0, masks.1, masks.2) == (0x7C00, 0x3E0, 0x1F) => Some("BGR;15"),
                _ => None,
            };
            let Some(found) = found else { return fail("Unsupported BMP bitfields layout") };
            rawmode = found;
            if bits == 32 && found.contains('A') {
                mode = Mode::Rgba;
            }
        } else if compression == RAW {
        } else if compression == RLE8 || compression == RLE4 {
            kind_rle = Some(compression == RLE4);
        } else {
            return fail("Unsupported BMP compression");
        }
        let mut palette = None;
        if mode == Mode::P {
            if !(colors > 0 && colors <= 65536) {
                return fail("Unsupported BMP Palette size");
            }
            let padding = palette_padding as usize;
            let data = fp.read(padding * colors as usize);
            let mut grayscale = true;
            let count = colors as usize;
            for ind in 0..if count == 2 { 2 } else { count } {
                let val = if count == 2 { [0u8, 255][ind] } else { (ind & 255) as u8 };
                let start = (ind * padding).min(data.len());
                let rgb = &data[start..(ind * padding + 3).min(data.len())];
                if rgb != [val, val, val] {
                    grayscale = false;
                }
            }
            if grayscale {
                mode = if count == 2 { Mode::One } else { Mode::L };
                rawmode = if count == 2 { "1" } else { "L" };
            } else {
                palette = Some((if padding == 4 { "BGRX" } else { "BGR" }, data.to_vec()));
            }
        }
        let kind = match kind_rle {
            Some(rle4) => Kind::Rle { rle4 },
            None => Kind::Raw { stride: ((width as i64 * i64::from(bits) + 31) >> 3) & !3 },
        };
        let offset = if offset != 0 { offset as usize } else { fp.tell() };
        Ok(BmpFile {
            width: width as usize,
            height: height as usize,
            mode,
            raw,
            rawmode,
            kind,
            direction,
            offset,
            palette,
        })
    }

    pub fn load(self) -> Res<Loaded> {
        let mut im = Im::new(self.mode, self.width, self.height)?;
        if self.mode == Mode::P {
            if let Some((rawmode, data)) = &self.palette {
                im.putpalette(rawmode, data)?;
            }
        }
        let (Ok(xsize), Ok(ysize)) = (i64::try_from(self.width), i64::try_from(self.height)) else {
            return fail("tile cannot extend outside image");
        };
        let mut fp = Reader::new(self.raw);
        fp.seek(self.offset);
        match self.kind {
            Kind::Raw { stride } => {
                let Ok(stride) = i32::try_from(stride) else { return fail("OverflowError: stride") };
                let (bits, unpacker) = unpack::find(self.mode, self.rawmode)?;
                super::check_extents(&im, 0, 0, xsize, ysize)?;
                let mut decoder =
                    RawDecoder::new(bits, unpacker, stride as i64, self.direction, self.width, self.height);
                super::run_decoder(&mut im, &mut decoder, |n| Ok(fp.read(n).to_vec()))?;
            }
            Kind::Rle { rle4 } => {
                super::check_extents(&im, 0, 0, xsize, ysize)?;
                let data = rle_decode(&mut fp, rle4, self.width, self.height)?;
                let rawmode = if self.mode == Mode::L { "L" } else { "P" };
                let (bits, unpacker) = unpack::find(self.mode, rawmode)?;
                let mut decoder = RawDecoder::new(bits, unpacker, 0, self.direction, self.width, self.height);
                let (n, err) = decoder.decode(&mut im, &data);
                if n >= 0 {
                    return fail("not enough image data");
                }
                if err != 0 {
                    return fail("cannot decode image data");
                }
            }
        }
        Ok(Loaded { im, mode: self.mode, transparency: None })
    }
}

fn try_reserve_capped(buf: &mut Vec<u8>, additional: usize, limit: usize) -> Res<()> {
    if buf.capacity().saturating_sub(buf.len()) >= additional {
        return Ok(());
    }
    let needed = buf.len().saturating_add(additional);
    let target = needed.max(buf.capacity().saturating_mul(2)).min(limit.max(needed));
    buf.try_reserve_exact(target - buf.len()).map_err(|_| super::PilError::Fail("out of memory".into()))
}

/// BmpRleDecoder.decode: the 8-bit pixel rows that set_as_raw decodes.
fn rle_decode(fd: &mut Reader, rle4: bool, xsize: usize, ysize: usize) -> Res<Vec<u8>> {
    let mut data: Vec<u8> = vec![];
    let mut x: usize = 0;
    let dest_length = xsize.checked_mul(ysize).ok_or_else(|| super::PilError::Fail("image too large".into()))?;
    while data.len() < dest_length {
        let pixels = fd.read(1);
        let value = fd.read(1);
        if pixels.is_empty() || value.is_empty() {
            break;
        }
        let byte = value[0];
        let remaining = dest_length - data.len();
        if pixels[0] != 0 {
            let num_pixels = usize::from(pixels[0]).min(xsize.saturating_sub(x)).min(remaining);
            try_reserve_capped(&mut data, num_pixels, dest_length)?;
            if rle4 {
                for index in 0..num_pixels {
                    data.push(if index % 2 == 0 { byte >> 4 } else { byte & 0x0F });
                }
            } else {
                data.extend(std::iter::repeat_n(byte, num_pixels));
            }
            x += num_pixels;
        } else if byte == 0 {
            let pad = ((xsize - data.len() % xsize) % xsize).min(remaining);
            try_reserve_capped(&mut data, pad, dest_length)?;
            data.resize(data.len() + pad, 0);
            x = 0;
        } else if byte == 1 {
            break;
        } else if byte == 2 {
            let moved = fd.read(2);
            if moved.len() < 2 {
                break;
            }
            let (right, up) = (usize::from(moved[0]), usize::from(moved[1]));
            let fill = right.saturating_add(up.saturating_mul(xsize)).min(remaining);
            try_reserve_capped(&mut data, fill, dest_length)?;
            data.resize(data.len() + fill, 0);
            x = data.len() % xsize;
        } else {
            let (byte_count, bytes_read) = if rle4 {
                let count = usize::from(byte) / 2;
                let read = fd.read(count);
                let out_len = read.len().saturating_mul(2).min(remaining);
                try_reserve_capped(&mut data, out_len, dest_length)?;
                data.extend(read.iter().flat_map(|&b| [b >> 4, b & 0x0F]).take(remaining));
                (count, read.len())
            } else {
                let count = usize::from(byte);
                let read = fd.read(count);
                let out_len = read.len().min(remaining);
                try_reserve_capped(&mut data, out_len, dest_length)?;
                data.extend_from_slice(&read[..out_len]);
                (count, read.len())
            };
            if bytes_read < byte_count {
                break;
            }
            x = x.saturating_add(usize::from(byte));
            if !fd.tell().is_multiple_of(2) {
                fd.seek(fd.tell() + 1);
            }
        }
    }
    Ok(data)
}

const CODEC_CONFIG: i32 = -8;

/// ImagingRawDecode
struct RawDecoder {
    started: bool,
    bits: usize,
    unpacker: unpack::Unpacker,
    stride: i64,
    skip: usize,
    ystep: i64,
    xsize: usize,
    ysize: usize,
    y: i64,
    skipping: bool,
}

impl RawDecoder {
    fn new(bits: usize, unpacker: unpack::Unpacker, stride: i64, ystep: i64, xsize: usize, ysize: usize) -> RawDecoder {
        RawDecoder { started: false, bits, unpacker, stride, skip: 0, ystep, xsize, ysize, y: 0, skipping: false }
    }
}

impl Decoder for RawDecoder {
    fn decode(&mut self, im: &mut Im, buf: &[u8]) -> (i64, i32) {
        let bytes = (self.xsize * self.bits).div_ceil(8);
        if !self.started {
            if self.stride != 0 {
                let skip = self.stride - bytes as i64;
                if skip < 0 {
                    return (-1, CODEC_CONFIG);
                }
                self.skip = skip as usize;
            }
            if self.ystep < 0 {
                self.y = self.ysize as i64 - 1;
                self.ystep = -1;
            } else {
                self.ystep = 1;
            }
            self.started = true;
        }
        let mut ptr = 0usize;
        loop {
            if self.skipping {
                if buf.len() - ptr < self.skip {
                    return (ptr as i64, 0);
                }
                ptr += self.skip;
                self.skipping = false;
            }
            if buf.len() - ptr < bytes {
                return (ptr as i64, 0);
            }
            let width = self.xsize * im.mode.pixelsize();
            let at = self.y as usize * im.linesize();
            (self.unpacker)(&mut im.data[at..at + width], &buf[ptr..ptr + bytes], self.xsize);
            ptr += bytes;
            self.y += self.ystep;
            if self.y < 0 || self.y >= self.ysize as i64 {
                return (-1, 0);
            }
            self.skipping = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn rle_bmp(width: u32, height: u32, compression: u32, colors: u32, pixels: &[u8]) -> Vec<u8> {
        let offset = 54 + colors * 4;
        let size = offset + pixels.len() as u32;
        let mut bmp = vec![0; 54];
        bmp[..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&size.to_le_bytes());
        bmp[10..14].copy_from_slice(&offset.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&width.to_le_bytes());
        bmp[22..26].copy_from_slice(&height.to_le_bytes());
        bmp[26] = 1;
        bmp[28] = if compression == RLE4 { 4 } else { 8 };
        bmp[30..34].copy_from_slice(&compression.to_le_bytes());
        bmp[34..38].copy_from_slice(&(pixels.len() as u32).to_le_bytes());
        bmp[46..50].copy_from_slice(&colors.to_le_bytes());
        for gray in 0..colors as u8 {
            bmp.extend_from_slice(&[gray, gray, gray, 0]);
        }
        bmp.extend_from_slice(pixels);
        bmp
    }

    /// A file of raw pixels, the bottom row first. masks: the bit fields of red, green, blue and alpha.
    fn raw_bmp(width: usize, bits: usize, masks: [u32; 4], rows: &[Vec<u8>]) -> Vec<u8> {
        const HEADER: u32 = 56;
        let mut bmp = b"BM".to_vec();
        bmp.resize(10, 0);
        for field in [14 + HEADER, HEADER, width as u32, rows.len() as u32, 1 | (bits as u32) << 16, BITFIELDS] {
            bmp.extend_from_slice(&field.to_le_bytes());
        }
        bmp.resize(54, 0);
        for mask in masks {
            bmp.extend_from_slice(&mask.to_le_bytes());
        }
        for row in rows.iter().rev() {
            bmp.extend_from_slice(row);
            bmp.resize(bmp.len() + row.len().next_multiple_of(4) - row.len(), 0);
        }
        bmp
    }

    /// The masks are the definition of each byte order, so they give the expected pixels.
    #[test]
    fn each_bit_field_order_gives_the_channels_of_its_masks() {
        let (byte0, byte1, byte2, byte3) = (0xFF, 0xFF00, 0xFF_0000, 0xFF00_0000);
        for (bits, masks) in [
            (24, [byte2, byte1, byte0, 0]),
            (32, [byte2, byte1, byte0, 0]),
            (32, [byte3, byte2, byte1, 0]),
            (32, [byte3, byte1, byte0, 0]),
            (32, [byte3, byte2, byte1, byte0]),
            (32, [byte0, byte1, byte2, byte3]),
            (32, [byte2, byte1, byte0, byte3]),
            (32, [byte3, byte1, byte0, byte2]),
        ] {
            for width in [1, 7, 8, 9, 10, 31, 32, 33, 70] {
                let row = |y: usize| (0..width * bits / 8).map(|x| (x * 151 + y * 77 + x / 256 + 3) as u8).collect();
                let rows: Vec<Vec<u8>> = (0..3).map(row).collect();
                let channel = |pixel: &[u8], mask: u32| {
                    let value = pixel.iter().rev().fold(0, |value, &byte| value << 8 | u32::from(byte));
                    if mask == 0 {
                        255
                    } else {
                        ((value & mask) >> mask.trailing_zeros()) as u8
                    }
                };
                let pixels = rows.iter().flat_map(|row| row.chunks_exact(bits / 8));
                let expected: Vec<u8> = pixels.flat_map(|pixel| masks.map(|mask| channel(pixel, mask))).collect();
                let file = raw_bmp(width, bits, masks, &rows);
                let image = BmpFile::open(&file).expect("BMP").load().expect("pixels").im;
                assert_eq!(image.data, expected, "{masks:x?} width {width}");
            }
        }
    }

    #[test]
    fn rle_delta_stops_at_the_last_pixel() {
        let width = 12_845_056;
        let delta = [0, 2, 255, 255];
        let bmp = rle_bmp(width, 1, RLE8, 1, &delta);
        assert_eq!(bmp.len(), 62);
        let file = super::super::open(&bmp, u64::from(width) / 2).expect("BMP header");
        // Check the same command on a small row before exercising the full image size.
        assert_eq!(rle_decode(&mut Reader::new(&delta), false, 8, 1).expect("rle").len(), 8);
        let image = file.load().expect("RLE8").im;
        assert_eq!(image.data.len(), width as usize);
        assert!(image.data.iter().all(|&pixel| pixel == 0));
    }

    #[test]
    fn valid_rle_deltas_preserve_rows_and_nibble_order() {
        for (compression, first, last, expected) in [
            (RLE8, 1, 3, [0, 0, 0, 3, 3, 3, 1, 1, 0, 0, 0, 0]),
            (RLE4, 0x12, 0x34, [0, 0, 0, 3, 4, 3, 1, 2, 0, 0, 0, 0]),
        ] {
            let pixels = [2, first, 0, 2, 1, 1, 3, last, 0, 1];
            let bmp = rle_bmp(6, 2, compression, 16, &pixels);
            let image = BmpFile::open(&bmp).expect("BMP").load().expect("RLE");
            assert_eq!(image.im.data, expected);
        }
    }

    #[test]
    fn rle_literals_keep_only_the_remaining_pixels() {
        for (rle4, literal) in [(false, &[0, 4, 1, 2, 3, 4][..]), (true, &[0, 4, 0x12, 0x34][..])] {
            assert_eq!(rle_decode(&mut Reader::new(literal), rle4, 3, 1).expect("rle"), [1, 2, 3]);
        }
    }

    proptest! {
        #[test]
        fn rle_commands_stay_in_the_image(
            width in 1usize..32, height in 1usize..8,
            commands in prop::collection::vec((0u8..4, any::<u8>(), any::<u8>(), any::<u8>()), 1..32),
        ) {
            let pixels: Vec<_> = commands.into_iter().flat_map(|(kind, n, a, b)| match kind {
                0 => [0, 2, a, b],
                1 => [0, 4, a, b],
                2 => [0, 0, n, b],
                _ => [n, a, n, b],
            }).collect();
            for rle4 in [false, true] {
                let data = rle_decode(&mut Reader::new(&pixels), rle4, width, height).expect("rle");
                prop_assert!(data.len() <= width * height);
            }
        }
    }
}
