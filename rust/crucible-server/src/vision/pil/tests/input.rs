//! The input of the decoders: the tile loops against the loop that copies each piece, and files of every format that
//! end early.
use super::*;
use proptest::prelude::*;

/// A decoder that takes a scripted share of each buffer (in 256ths), then ends with `end`. It keeps what it saw.
struct Scripted<'s> {
    shares: std::slice::Iter<'s, u16>,
    end: i32,
    seen: Vec<Vec<u8>>,
}

impl Decoder for Scripted<'_> {
    fn decode(&mut self, _im: &mut Im, buf: &[u8]) -> (i64, i32) {
        self.seen.push(buf.to_vec());
        match self.shares.next() {
            // A share above 256 is a count past the end of the buffer.
            Some(&share) => ((buf.len() * usize::from(share)).div_ceil(256) as i64, 0),
            None => (-1, self.end),
        }
    }
}

/// ImageFile.load as Pillow has it: b = b + s, decode(b), b = b[n:].
fn copying_loop<'a>(im: &mut Im, decoder: &mut dyn Decoder, mut read: impl FnMut(usize) -> Res<&'a [u8]>) -> Res<i32> {
    let mut buffer = vec![];
    loop {
        let piece = read(MAXBLOCK)?;
        if piece.is_empty() {
            return fail(format!("image file is truncated ({} bytes not processed)", buffer.len()));
        }
        buffer.extend(piece);
        let (n, err) = decoder.decode(im, &buffer);
        if n < 0 {
            return Ok(err);
        }
        buffer.drain(..(n as usize).min(buffer.len()));
    }
}

fn run<T>(shares: &[u16], end: i32, tile_loop: impl FnOnce(&mut Im, &mut dyn Decoder) -> T) -> (T, Vec<Vec<u8>>) {
    let mut decoder = Scripted { shares: shares.iter(), end, seen: vec![] };
    let mut im = Im::new(Mode::L, 1, 1).expect("image");
    let result = tile_loop(&mut im, &mut decoder);
    (result, decoder.seen)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn the_tile_loops_show_the_decoder_the_bytes_of_the_copying_loop(
        size in 0usize..5 * MAXBLOCK,
        at in prop_oneof![0usize..100, 0usize..6 * MAXBLOCK],
        shares in prop::collection::vec(prop_oneof![Just(256u16), Just(0), 200u16..=256, 0u16..=300], 0..12),
        pieces in prop::collection::vec(1usize..=MAXBLOCK, 1..4),
        end in prop_oneof![Just(0), Just(-2), Just(3)],
    ) {
        let data = sample_bytes(size);
        let reader = || { let mut fp = Reader::new(&data); fp.seek(at); fp };
        let mut fp = reader();
        let expected = run(&shares, end, |im, decoder| copying_loop(im, decoder, |n| Ok(fp.read(n))));
        let mut fp = reader();
        prop_assert_eq!(&run(&shares, end, |im, decoder| run_decoder_keep(im, decoder, |n| Ok(fp.read(n)))), &expected);
        let failed = |code: i32| if code < 0 { fail(format!("decoder error {code}")) } else { Ok(()) };
        let mut fp = reader();
        let window = run(&shares, end, |im, decoder| run_decoder(im, decoder, &mut fp));
        prop_assert_eq!(window, (expected.0.and_then(failed), expected.1));

        // The pieces of a PNG file have other sizes, and other bytes are between them.
        let short = |mut fp: Reader<'_>, mut sizes: std::iter::Cycle<std::vec::IntoIter<usize>>, tile_loop: TileLoop| {
            run(&shares, end, |im, decoder| {
                tile_loop(im, decoder, &mut |n| {
                    fp.read(12);
                    Ok(fp.read(n.min(sizes.next().unwrap_or(n))))
                })
            })
        };
        let sizes = || pieces.clone().into_iter().cycle();
        prop_assert_eq!(
            short(reader(), sizes(), |im, decoder, read| run_decoder_keep(im, decoder, read)),
            short(reader(), sizes(), |im, decoder, read| copying_loop(im, decoder, read))
        );
    }
}

type TileLoop = for<'a> fn(&mut Im, &mut dyn Decoder, &mut dyn FnMut(usize) -> Res<&'a [u8]>) -> Res<i32>;

/// Noise of three reads, so that the end of a read is inside a row. The rows of a file that ends early are an error
/// with the count of bytes that the decoder left.
#[test]
fn an_image_of_several_reads_decodes_and_its_truncated_file_fails() {
    let (width, height) = (300, 200);
    let mut state = 1u32;
    let mut byte = || {
        state = state.wrapping_mul(0x915f_77f5).wrapping_add(0x3039);
        (state >> 24) as u8
    };
    let noise: Vec<u8> = (0..3 * width * height).map(|_| byte()).collect();
    let pixel = |x: usize, y: usize| {
        let at = 3 * (y * width + x);
        u64::from(noise[at]) << 16 | u64::from(noise[at + 1]) << 8 | u64::from(noise[at + 2])
    };
    let mut bmp = b"BM".to_vec();
    for word in
        [54 + noise.len() as u32, 0, 54, 40, width as u32, -(height as i32) as u32, 1 | 24 << 16, 0, 0, 0, 0, 0, 0]
    {
        bmp.extend(word.to_le_bytes());
    }
    bmp.extend(noise.as_chunks::<3>().0.iter().flat_map(|[r, g, b]| [b, g, r]));
    for file in [bmp, png_of((width, height), 8, 2, false, pixel)] {
        let whole = open(&file, 1 << 20).expect("open").load().expect("load");
        for (pixel, expected) in whole.im.data.as_chunks::<4>().0.iter().zip(noise.as_chunks::<3>().0) {
            assert_eq!(pixel[..3], expected[..]);
        }
        for size in [60, MAXBLOCK, MAXBLOCK + 54, 2 * MAXBLOCK + 1, file.len() - 100] {
            let result = open(&file[..size], 1 << 20).and_then(Opened::load);
            assert!(matches!(&result, Err(PilError::Fail(_))), "{size} bytes: {result:?}");
        }
    }
}
