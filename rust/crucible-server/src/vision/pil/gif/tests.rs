//! The decoder gives the pixels, the errors and the input positions of its reference.
use super::reference;
use super::*;
use proptest::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
struct Image {
    bits: i32,
    interlace: bool,
    size: (usize, usize),
    offset: (usize, usize),
}

fn images() -> impl Strategy<Value = Image> {
    (0i32..=12, any::<bool>(), (1usize..=33, 1usize..=20), (0usize..3, 0usize..3))
        .prop_map(|(bits, interlace, size, offset)| Image { bits, interlace, size, offset })
}

/// The LZW codes of the pixels with one more bit for a code when GIF adds one, and a clear code when the table is full.
fn encode(pixels: &[u8], bits: i32, repeats: usize) -> Vec<u8> {
    let (clear, end) = (1u32 << bits, (1u32 << bits) + 1);
    let (mut data, mut buffer, mut count) = (vec![], 0u64, 0);
    let mut put = |code: u32, size: u32| {
        buffer |= u64::from(code) << count;
        count += size;
        while count >= 8 {
            data.push(buffer as u8);
            buffer >>= 8;
            count -= 8;
        }
    };
    let mut table = HashMap::new();
    let (mut size, mut next, mut string) = (bits as u32 + 1, end + 1, None);
    put(clear, size);
    for &pixel in pixels.iter().cycle().take(pixels.len() * repeats) {
        let Some(code) = string else {
            string = Some(u32::from(pixel));
            continue;
        };
        if let Some(&longer) = table.get(&(code, pixel)) {
            string = Some(longer);
            continue;
        }
        put(code, size);
        if next == GIFTABLE as u32 {
            put(clear, size);
            table.clear();
            (size, next) = (bits as u32 + 1, end + 1);
        } else {
            table.insert((code, pixel), next);
            size += u32::from(next == 1 << size);
            next += 1;
        }
        string = Some(u32::from(pixel));
    }
    if let Some(code) = string {
        put(code, size);
        size += u32::from(next == 1 << size && next < GIFTABLE as u32);
    }
    put(end, size);
    put(0, 7);
    data
}

/// The data in blocks of the sizes, one after the other.
fn blocks(data: &[u8], sizes: &[u8]) -> Vec<u8> {
    let (mut out, mut rest) = (vec![], data);
    for &size in sizes.iter().cycle() {
        if rest.is_empty() {
            break;
        }
        let (block, more) = rest.split_at(usize::from(size).min(rest.len()));
        out.push(block.len() as u8);
        out.extend_from_slice(block);
        rest = more;
    }
    out
}

/// Each result of the decoder for input that comes in parts, and the image after it.
fn run(decoder: &mut dyn Decoder, image: &Image, input: &[u8], parts: &[usize]) -> (Vec<(i64, i32)>, Vec<u8>) {
    let ((width, height), (x, y)) = (image.size, image.offset);
    let mut im = Im::fill(Mode::P, width + x + 1, height + y + 1, 9).unwrap();
    let (mut results, mut buffer, mut rest) = (vec![], vec![], input);
    for &part in parts.iter().cycle() {
        let (now, more) = rest.split_at(part.min(rest.len()));
        buffer.extend_from_slice(now);
        rest = more;
        let result = decoder.decode(&mut im, &buffer);
        results.push(result);
        if result.0 < 0 || now.is_empty() {
            break;
        }
        buffer.drain(..result.0 as usize);
    }
    (results, im.data)
}

fn assert_equal_to_the_reference(image: &Image, input: &[u8], parts: &[usize]) -> Vec<(i64, i32)> {
    let Image { bits, interlace, size: (width, height), offset: (x, y) } = *image;
    let new = run(&mut GifDecoder::new(bits, interlace, width, height, x, y), image, input, parts);
    let old = run(&mut reference::GifDecoder::new(bits, interlace, width, height, x, y), image, input, parts);
    assert_eq!(new, old);
    new.0
}

proptest! {
    #[test]
    fn a_whole_image_equals_the_reference(
        image in images(),
        colors in 1u8..=255,
        seed in prop::collection::vec(any::<u8>(), 1..700),
        sizes in prop::collection::vec(1u8..=255, 1..5),
        parts in prop::collection::vec(1usize..400, 1..5),
    ) {
        // With 1 bit the first string has a code that is larger than the first code size, so GIF starts at 2 bits.
        let image = Image { bits: image.bits.clamp(2, 8), ..image };
        let mask = ((1u32 << image.bits) - 1) as u8;
        let pixels: Vec<u8> = seed.iter().map(|byte| (byte % colors) & mask).collect();
        let count = image.size.0 * image.size.1;
        let input = blocks(&encode(&pixels, image.bits, count.div_ceil(pixels.len())), &sizes);
        let results = assert_equal_to_the_reference(&image, &input, &parts);
        prop_assert_eq!(results.last(), Some(&(-1, 0)), "the image is complete");
    }

    /// Random codes: strings that are not in the table, clear and end codes at each place, and input that stops.
    #[test]
    fn broken_input_equals_the_reference(
        image in images(),
        data in prop::collection::vec(prop_oneof![any::<u8>(), Just(0u8), 0u8..4], 0..600),
        sizes in prop::collection::vec(1u8..=255, 1..5),
        cut in 0usize..700,
        parts in prop::collection::vec(1usize..400, 1..5),
    ) {
        let input = blocks(&data, &sizes);
        assert_equal_to_the_reference(&image, &input[..cut.min(input.len())], &parts);
    }

    /// Real codes with some wrong bytes: long strings before the fault.
    #[test]
    fn damaged_images_equal_the_reference(
        image in images(),
        byte in any::<u8>(),
        faults in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 0..3),
        parts in prop::collection::vec(1usize..400, 1..5),
    ) {
        let bits = image.bits.min(8);
        let mut data = encode(&[byte & ((1u32 << bits) - 1) as u8], bits, 700);
        for (at, value) in faults {
            let at = at.index(data.len());
            data[at] = value;
        }
        assert_equal_to_the_reference(&Image { bits, ..image }, &blocks(&data, &[255]), &parts);
    }
}

/// More than 4096 strings: the table is full, and then a clear code starts it again.
#[test]
fn a_full_table_equals_the_reference() {
    let pixels: Vec<u8> = (0..90_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 23) as u8).collect();
    for interlace in [false, true] {
        let image = Image { bits: 8, interlace, size: (300, 300), offset: (0, 0) };
        let input = blocks(&encode(&pixels, 8, 1), &[255]);
        let results = assert_equal_to_the_reference(&image, &input, &[65536]);
        assert_eq!(results.last(), Some(&(-1, 0)));
    }
}

/// With 12 bits for a color the table is full before the first string: a second code after its end has no string.
#[test]
fn codes_after_the_end_of_the_table_equal_the_reference() {
    let (clear, next) = (4096u64, 4098u64);
    let image = Image { bits: 12, interlace: false, size: (3, 3), offset: (0, 0) };
    for (codes, result) in [([clear, 5, next, 7], (8, 0)), ([clear, 5, next, next], (-1, CODEC_BROKEN))] {
        let bits = codes.iter().rev().fold(0, |bits, code| (bits << 13) | code);
        let results = assert_equal_to_the_reference(&image, &blocks(&bits.to_le_bytes()[..7], &[7]), &[8]);
        assert_eq!(results[0], result);
    }
}
