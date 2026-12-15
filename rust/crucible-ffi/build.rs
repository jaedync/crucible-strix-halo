//! Links the engine C ABI: the CPU fake library (built here from engine/ffi, with the serve-line relay) or, with the
//! `engine` feature, the real libcrucible_engine.a of a CMake build (CRUCIBLE_ENGINE_BUILD_DIR) and the HIP runtime of
//! ROCM_PATH. No RPATH is set: the HIP runtime comes from the system library path at run time.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const FFI_FILES: [&str; 15] = [
    "crucible_c_api.h",
    "crucible_c_api.cc",
    "crucible_plugin_v1.h",
    "plugin_v1.cc",
    "plugin_v1.map",
    "backend.h",
    "fake_backend.h",
    "fake_backend.cc",
    "serve_relay.cc",
    "inkling2_backend.h",
    "inkling2_backend.cc",
    "glm5next_backend.h",
    "glm5next_backend.cc",
    "deepseekv41_backend.h",
    "deepseekv41_backend.cc",
];
const ENGINE_LIBS: [&str; 4] = ["crucible_engine", "crucible_constraint", "crucible_xgr_core", "crucible_host"];

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let ffi = manifest.join("../../engine/ffi");
    for file in FFI_FILES {
        println!("cargo:rerun-if-changed={}", ffi.join(file).display());
    }
    println!("cargo:rerun-if-changed={}", manifest.join("tests/layout_probe.c").display());
    println!("cargo:rerun-if-changed={}", manifest.join("../../engine/serve/batch_conversation_cache.h").display());
    // The fake, Inkling 2, GLM-5.3-Flash, and DeepSeek-V4.1 host plugins include runtime/exl3/model headers.
    for dir in [
        "runtime",
        "serve/phase_protocol.h",
        "layers",
        "exl3",
        "model/flashnext",
        "model/inkling2",
        "model/glm5next",
        "model/deepseekv41",
        "switches.h",
    ] {
        println!("cargo:rerun-if-changed={}", manifest.join("../../engine").join(dir).display());
    }
    for var in ["CRUCIBLE_ENGINE_BUILD_DIR", "ROCM_PATH", "CRUCIBLE_FFI_SANITIZE", "CXX", "CC", "AR"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if env::var_os("CARGO_FEATURE_ENGINE").is_some() {
        link_engine();
    } else if env::var_os("CARGO_FEATURE_STATIC_FAKE").is_some() {
        build_fake(&ffi, &manifest);
    }
    // Without `engine` or `static-fake`, crucible-ffi operates in plugin-only dlopen mode with zero static engine
    // or libstdc++ link dependency.
}

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|error| panic!("cannot run {command:?}: {error}"));
    assert!(status.success(), "{command:?} failed with {status}");
}

fn build_fake(ffi: &Path, manifest: &Path) {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".into());
    let sanitize = env::var("CRUCIBLE_FFI_SANITIZE").is_ok_and(|value| value == "1");
    // -O2 as the Makefile and CMake builds. GCC 16.2.1 at -O1 -fPIC (its x86_cse pass) puts a TLS local-dynamic call
    // (last_error) at the start of a catch landing pad, before the exception pointer (rax) and selector (rdx) are read:
    // __cxa_begin_catch gets the TLS base and std::current_exception() returns NULL (a SIGSEGV in
    // std::rethrow_exception, fake_abi.rs info_and_one_session_per_engine). The -O2 code has no such landing pad. The
    // sanitizer build keeps -O1: its instrumented code has none either.
    let mut flags =
        vec![if sanitize { "-O1" } else { "-O2" }, "-g", "-fPIC", "-Wall", "-Wextra", "-Werror", "-UNDEBUG"];
    if sanitize {
        flags.extend(["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"]);
    }
    let mut objects = Vec::new();
    // serve_relay.cc: the serve line of the fake library relays to a child process (FAKE_SERVE_COMMAND).
    for source in ["crucible_c_api.cc", "fake_backend.cc", "serve_relay.cc"] {
        let object = out.join(source.replace(".cc", ".o"));
        run(Command::new(&cxx).arg("-std=c++20").args(&flags).arg("-c").arg(ffi.join(source)).arg("-o").arg(&object));
        objects.push(object);
    }
    // The C view of the structs (sizes and offsets), compared with the Rust structs by tests/fake_abi.rs.
    let probe = out.join("layout_probe.o");
    run(Command::new(&cc)
        .arg("-std=c99")
        .args(&flags)
        .arg("-I")
        .arg(ffi)
        .arg("-c")
        .arg(manifest.join("tests/layout_probe.c"))
        .arg("-o")
        .arg(&probe));
    objects.push(probe);
    let archive = out.join("libcrucible_engine_fake.a");
    let _ = std::fs::remove_file(&archive);
    run(Command::new(&ar).arg("crs").arg(&archive).args(&objects));

    // Also build the dynamic plugin libcrucible_fake.so exporting ONLY crucible_plugin_v1 via plugin_v1.map.
    let plugin_obj = out.join("plugin_v1_fake.o");
    run(Command::new(&cxx)
        .arg("-std=c++20")
        .args(&flags)
        .arg("-fvisibility=hidden")
        .arg("-DCRUCIBLE_PLUGIN_FAMILY=\"fake\"")
        .arg("-c")
        .arg(ffi.join("plugin_v1.cc"))
        .arg("-o")
        .arg(&plugin_obj));
    let plugin_so = out.join("libcrucible_fake.so");
    let _ = std::fs::remove_file(&plugin_so);
    let mut so_cmd = Command::new(&cxx);
    so_cmd
        .arg("-shared")
        .arg("-fPIC")
        .arg(format!("-Wl,--version-script={}", ffi.join("plugin_v1.map").display()))
        .arg(&objects[0]) // crucible_c_api.o
        .arg(&objects[1]) // fake_backend.o
        .arg(&objects[2]) // serve_relay.o
        .arg(&plugin_obj)
        .arg("-pthread")
        .arg("-o")
        .arg(&plugin_so);
    if sanitize {
        so_cmd.args(["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]);
    }
    run(&mut so_cmd);
    println!("cargo:rustc-env=CRUCIBLE_FAKE_PLUGIN_SO={}", plugin_so.display());

    // Build pure-host libcrucible_inkling2_host.so (family="inkling2") for live Rust BatchedEngineBackend tests.
    let inkling_plugin_obj = out.join("plugin_v1_inkling2.o");
    run(Command::new(&cxx)
        .arg("-std=c++20")
        .args(&flags)
        .arg("-fvisibility=hidden")
        .arg("-DCRUCIBLE_PLUGIN_FAMILY=\"inkling2\"")
        .arg("-c")
        .arg(ffi.join("plugin_v1.cc"))
        .arg("-o")
        .arg(&inkling_plugin_obj));
    let inkling_backend_obj = out.join("inkling2_backend.o");
    run(Command::new(&cxx)
        .arg("-std=c++20")
        .args(&flags)
        .arg("-fvisibility=hidden")
        .arg("-c")
        .arg(ffi.join("inkling2_backend.cc"))
        .arg("-o")
        .arg(&inkling_backend_obj));
    let inkling_so = out.join("libcrucible_inkling2_host.so");
    let _ = std::fs::remove_file(&inkling_so);
    let mut inkling_cmd = Command::new(&cxx);
    inkling_cmd
        .arg("-shared")
        .arg("-fPIC")
        .arg(format!("-Wl,--version-script={}", ffi.join("plugin_v1.map").display()))
        .arg(&objects[0]) // crucible_c_api.o
        .arg(&inkling_backend_obj)
        .arg(&inkling_plugin_obj)
        .arg("-pthread")
        .arg("-o")
        .arg(&inkling_so);
    if sanitize {
        inkling_cmd.args(["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]);
    }
    run(&mut inkling_cmd);
    println!("cargo:rustc-env=CRUCIBLE_INKLING2_HOST_SO={}", inkling_so.display());

    // Build pure-host libcrucible_glm5next_host.so (family="glm5next") for live Rust plugin tests.
    let glm5_plugin_obj = out.join("plugin_v1_glm5next.o");
    run(Command::new(&cxx)
        .arg("-std=c++20")
        .args(&flags)
        .arg("-fvisibility=hidden")
        .arg("-DCRUCIBLE_PLUGIN_FAMILY=\"glm5next\"")
        .arg("-c")
        .arg(ffi.join("plugin_v1.cc"))
        .arg("-o")
        .arg(&glm5_plugin_obj));
    let fixture = manifest.join("tests/glm5next_fixture.cc");
    println!("cargo:rerun-if-changed={}", fixture.display());
    let glm5_so = out.join("libcrucible_glm5next_host.so");
    for (source, library) in
        [(ffi.join("glm5next_backend.cc"), glm5_so.clone()), (fixture, out.join("libcrucible_glm5next_fixture.so"))]
    {
        run(Command::new(&cxx)
            .arg("-std=c++20")
            .args(&flags)
            .arg("-fvisibility=hidden")
            .arg("-shared")
            .arg(format!("-Wl,--version-script={}", ffi.join("plugin_v1.map").display()))
            .arg(&objects[0]) // crucible_c_api.o
            .arg(source)
            .arg(&glm5_plugin_obj)
            .arg("-pthread")
            .arg("-o")
            .arg(library));
    }
    println!("cargo:rustc-env=CRUCIBLE_GLM5NEXT_HOST_SO={}", glm5_so.display());

    // Build pure-host libcrucible_deepseekv41_host.so (family="deepseekv41") for live Rust plugin tests.
    let dsv41_plugin_obj = out.join("plugin_v1_deepseekv41.o");
    run(Command::new(&cxx)
        .arg("-std=c++20")
        .args(&flags)
        .arg("-fvisibility=hidden")
        .arg("-DCRUCIBLE_PLUGIN_FAMILY=\"deepseekv41\"")
        .arg("-c")
        .arg(ffi.join("plugin_v1.cc"))
        .arg("-o")
        .arg(&dsv41_plugin_obj));
    let dsv41_so = out.join("libcrucible_deepseekv41_host.so");
    let _ = std::fs::remove_file(&dsv41_so);
    let mut dsv41_cmd = Command::new(&cxx);
    dsv41_cmd
        .arg("-std=c++20")
        .args(&flags)
        .arg("-fvisibility=hidden")
        .arg("-shared")
        .arg(format!("-Wl,--version-script={}", ffi.join("plugin_v1.map").display()))
        .arg(&objects[0]) // crucible_c_api.o
        .arg(ffi.join("deepseekv41_backend.cc"))
        .arg(&dsv41_plugin_obj)
        .arg("-pthread")
        .arg("-o")
        .arg(&dsv41_so);
    if sanitize {
        dsv41_cmd.args(["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]);
    }
    run(&mut dsv41_cmd);
    println!("cargo:rustc-env=CRUCIBLE_DEEPSEEKV41_HOST_SO={}", dsv41_so.display());

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=crucible_engine_fake");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    if sanitize {
        // The gcc sanitizer runtimes. rustc links with -nodefaultlibs, so -fsanitize at link time adds nothing; run the
        // tests with LD_PRELOAD=$(gcc -print-file-name=libasan.so) so that ASan comes first (rust/README.md).
        println!("cargo:rustc-link-lib=dylib=asan");
        println!("cargo:rustc-link-lib=dylib=ubsan");
    }
}

fn link_engine() {
    let dir = PathBuf::from(env::var("CRUCIBLE_ENGINE_BUILD_DIR").unwrap_or_else(|_| {
        panic!("the engine feature needs CRUCIBLE_ENGINE_BUILD_DIR: a CMake build dir with libcrucible_engine.a")
    }));
    let rocm = PathBuf::from(env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into()));
    for lib in ENGINE_LIBS {
        let path = dir.join(format!("lib{lib}.a"));
        assert!(path.is_file(), "missing {}: build the CMake target crucible_engine first", path.display());
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let hip = rocm.join("lib/libamdhip64.so");
    assert!(hip.exists(), "missing {}: set ROCM_PATH", hip.display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    // Whole archive (DESIGN.md risk 1): every HIP object and its fat binary registration stays in the program.
    // -bundle: the archive stays where it is and is not copied into the rlib.
    println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=crucible_engine");
    for lib in &ENGINE_LIBS[1..] {
        println!("cargo:rustc-link-lib=static:-bundle={lib}");
    }
    println!("cargo:rustc-link-search=native={}", rocm.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
