//! Builds the C side of the image decoders (src/vision/pil/shim.c) and links the image codec libraries:
//! libjpeg-turbo, zlib, and libwebp (with libwebpdemux).
//!
//! When `CRUCIBLE_STATIC_CODECS=1` is set (used for the M3c glibc-baseline portable release build), links the
//! static `.a` archives so the shipped `crucible` binary has zero distro-specific SONAME dependencies (such as
//! `libjpeg.so.8` vs `libjpeg.so.62`).
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=src/vision/pil/shim.c");
    println!("cargo:rerun-if-env-changed=CRUCIBLE_STATIC_CODECS");
    println!("cargo:rerun-if-env-changed=CRUCIBLE_STATIC_CODECS_DIR");
    cc::Build::new().file("src/vision/pil/shim.c").warnings(true).extra_warnings(true).compile("crucible_pil_shim");
    if std::env::var("CRUCIBLE_STATIC_CODECS").as_deref() == Ok("1") {
        let custom_dir = std::env::var("CRUCIBLE_STATIC_CODECS_DIR").ok().filter(|d| !d.is_empty());
        let has_sharpyuv = if let Some(dir) = custom_dir {
            println!("cargo:rustc-link-search=native={dir}");
            Path::new(&dir).join("libsharpyuv.a").is_file()
        } else {
            let sys_dirs = ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"];
            for dir in sys_dirs {
                if Path::new(dir).is_dir() {
                    println!("cargo:rustc-link-search=native={dir}");
                }
            }
            sys_dirs.iter().any(|dir| Path::new(dir).join("libsharpyuv.a").is_file())
        };
        for library in ["jpeg", "z", "webpdemux", "webp"] {
            println!("cargo:rustc-link-lib=static={library}");
        }
        if has_sharpyuv {
            println!("cargo:rustc-link-lib=static=sharpyuv");
        }
    } else {
        for library in ["jpeg", "z", "webpdemux", "webp"] {
            println!("cargo:rustc-link-lib=dylib={library}");
        }
    }
}
