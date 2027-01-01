//! Peak Rust heap of the image resize. This process has its own allocator, which counts the live bytes of each thread.
use crucible_server::vision::pil::resample::{resize_bicubic, resize_lanczos};
use crucible_server::vision::pil::{Im, Mode};
use crucible_server::vision::{decode_bytes, VisionSettings, MUSE_GLIMMER_VISION};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Write;

const MIB: i64 = 1 << 20;

struct Track;
thread_local! {
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

// SAFETY: the counters use const TLS with no allocation or destructor. System receives each original pointer and
// layout without modification. The default realloc and alloc_zeroed call these two methods.
unsafe impl GlobalAlloc for Track {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.set(LIVE.get() + layout.size() as i64);
        PEAK.set(PEAK.get().max(LIVE.get()));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.set(LIVE.get() - layout.size() as i64);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Track = Track;

/// The result of run and the most bytes that it held at one time.
fn peak<T>(run: impl FnOnce() -> T) -> (T, i64) {
    let start = LIVE.get();
    PEAK.set(start);
    let result = run();
    (result, PEAK.get() - start)
}

fn gray_png(width: u32, height: u32) -> Vec<u8> {
    png_rows(width, height, 0, 1)
}

fn png_rows(width: u32, height: u32, color: u8, channels: usize) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        let mut crc = flate2::Crc::new();
        crc.update(kind);
        crc.update(data);
        png.extend((data.len() as u32).to_be_bytes());
        png.extend(kind);
        png.extend(data);
        png.extend(crc.sum().to_be_bytes());
    };
    let header = [&width.to_be_bytes()[..], &height.to_be_bytes()[..], &[8, color, 0, 0, 0]].concat();
    chunk(b"IHDR", &header);
    let mut row = vec![200; width as usize * channels + 1];
    row[0] = 0; // no filter
    let mut pixels = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    for _ in 0..height {
        pixels.write_all(&row).expect("compress");
    }
    chunk(b"IDAT", &pixels.finish().expect("zlib stream"));
    chunk(b"IEND", &[]);
    png
}

#[test]
fn rgba_png_does_not_hold_four_full_size_buffers() {
    let png = png_rows(2048, 2048, 6, 4);
    let (image, bytes) = peak(|| decode_bytes(&png, &VisionSettings::default(), 0).expect("decodes"));
    assert!(image.rgb.iter().all(|&c| c == 212));
    assert!(bytes <= 48 * MIB, "{bytes} bytes");
}

#[test]
fn a_strip_resize_keeps_a_small_coefficient_table() {
    // Every output pixel needs thousands of taps, so one table for the whole axis holds 16 to 24 MB.
    for (width, height, out_width, out_height) in [(1_000_000, 1, 1_000, 1), (1, 1_000_000, 1, 1_000)] {
        let im = Im::new(Mode::Rgb, width, height).expect("image");
        for resize in [resize_bicubic, resize_lanczos] {
            let (out, bytes) = peak(|| resize(&im, out_width, out_height).expect("resize"));
            assert_eq!((out.xsize, out.ysize), (out_width, out_height));
            assert!(bytes <= 5 * MIB, "{width}x{height}: {bytes} bytes");
        }
    }
}

#[test]
fn one_wide_output_pixel_makes_no_second_table() {
    // One output pixel with a million taps needs 12 bytes per tap: a weight and a coefficient.
    const TAPS: usize = 1_000_000;
    for (width, height) in [(TAPS, 1), (1, TAPS)] {
        let im = Im::new(Mode::Rgb, width, height).expect("image");
        for resize in [resize_bicubic, resize_lanczos] {
            let (_, bytes) = peak(|| resize(&im, 1, 1).expect("resize"));
            assert!(bytes <= 12 * TAPS as i64 + MIB, "{width}x{height}: {bytes} bytes");
        }
    }
}

#[test]
fn the_longest_muse_strip_decodes_in_the_memory_of_its_pixels() {
    let settings = VisionSettings {
        family: MUSE_GLIMMER_VISION,
        max_pixels: MUSE_GLIMMER_VISION.max_pixels,
        ..VisionSettings::default()
    };
    let width = 4 * MUSE_GLIMMER_VISION.max_pixels;
    let png = gray_png(width as u32, 1);
    let (image, bytes) = peak(|| decode_bytes(&png, &settings, 0).expect("decodes"));
    assert_eq!((image.height, image.width, image.tokens()), (5 * 28, 819 * 28, 4095));
    assert_eq!(image.rgb.len(), 3 * 140 * 22_932);
    let row = |y: usize| &image.rgb[3 * 22_932 * y..3 * 22_932 * (y + 1)];
    assert!(row(69).iter().all(|&v| v == 200));
    assert!((0..140).filter(|&y| y != 69).all(|y| row(y).iter().all(|&v| v == 128)));
    // The decoder holds the gray pixels and the RGB copy: five bytes per pixel.
    assert!(bytes <= 5 * width + 24 * MIB, "{bytes} bytes");
}
