//! Image URL loaders apply EXIF orientation before computing the patch grid.
use super::{Im, Loader, Mode, Opened, Res};

#[derive(Clone, Copy, Default)]
pub(in crate::vision) struct Orientation(u16);

impl Opened<'_> {
    pub(in crate::vision) fn orientation(&self, raw: &[u8]) -> Orientation {
        match &self.loader {
            Loader::Jpeg(jpeg) => jpeg.orientation,
            Loader::Png(png) => png.orientation(),
            Loader::Webp(_) => webp_exif(raw).and_then(Orientation::read).unwrap_or_default(),
            Loader::Bmp(_) | Loader::Gif(_) => Orientation::default(),
        }
    }
}

fn webp_exif(raw: &[u8]) -> Option<&[u8]> {
    let mut chunks = raw.get(12..)?;
    while let Some((header, rest)) = chunks.split_at_checked(8) {
        let size = u32::from_le_bytes(header[4..].try_into().ok()?) as usize;
        if &header[..4] == b"EXIF" {
            return rest.get(..size);
        }
        // RIFF pads each odd-sized chunk to a word boundary.
        chunks = rest.get(size.checked_add(size % 2)?..)?;
    }
    None
}

impl Orientation {
    // Orientation is one inline SHORT in IFD0. Ignore malformed metadata and do not follow nested offsets.
    pub(super) fn read(data: &[u8]) -> Option<Self> {
        let tiff = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
        let little = match tiff.get(..4)? {
            b"II*\0" => true,
            b"MM\0*" => false,
            _ => return None,
        };
        let short = if little { u16::from_le_bytes } else { u16::from_be_bytes };
        let long = if little { u32::from_le_bytes } else { u32::from_be_bytes };
        let offset = long(tiff.get(4..8)?.try_into().ok()?) as usize;
        let (n, entries) = tiff.get(offset..)?.split_at_checked(2)?;
        for entry in entries.as_chunks::<12>().0.iter().take(short([n[0], n[1]]) as usize) {
            if short([entry[0], entry[1]]) == 0x0112
                && short([entry[2], entry[3]]) == 3
                && long(entry[4..8].try_into().ok()?) == 1
            {
                let value = short([entry[8], entry[9]]);
                return (1..=8).contains(&value).then_some(Self(value));
            }
        }
        None
    }

    pub(in crate::vision) fn size(self, w: usize, h: usize) -> (usize, usize) {
        if self.0 >= 5 {
            (h, w)
        } else {
            (w, h)
        }
    }

    pub(in crate::vision) fn apply(self, image: Im) -> Res<Im> {
        if self.0 <= 1 {
            return Ok(image);
        }
        let (w, h) = (image.xsize, image.ysize);
        let (width, height) = self.size(w, h);
        let mut out = Im::new(Mode::Rgb, width, height)?;
        for y in 0..h {
            for (x, pixel) in image.row(y).as_chunks::<4>().0.iter().enumerate() {
                let (u, v) = match self.0 {
                    2 => (w - 1 - x, y),
                    3 => (w - 1 - x, h - 1 - y),
                    4 => (x, h - 1 - y),
                    5 => (y, x),
                    6 => (h - 1 - y, x),
                    7 => (h - 1 - y, w - 1 - x),
                    _ => (y, w - 1 - x),
                };
                out.row_mut(v)[u * 4..u * 4 + 4].copy_from_slice(pixel);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_vision_exif_maps_all_eight_orientations_and_ignores_truncation() {
        let mut image = Im::new(Mode::Rgb, 3, 2).unwrap();
        for (i, pixel) in image.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[0] = b'a' + i as u8;
        }
        let mut tiff = *b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x01\0\0\0";
        for n in 0..tiff.len() {
            assert!(Orientation::read(&tiff[..n]).is_none());
        }
        for (i, expected) in
            ["abcdef", "cbafed", "fedcba", "defabc", "adbecf", "daebfc", "fcebda", "cfbead"].into_iter().enumerate()
        {
            tiff[18] = i as u8 + 1;
            let out = Orientation::read(&tiff).unwrap().apply(image.clone()).unwrap();
            let red: Vec<_> = out.data.iter().step_by(4).copied().collect();
            assert_eq!(red, expected.as_bytes());
        }
    }
}
