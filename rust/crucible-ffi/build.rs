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
        "serve/logprobs.h",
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
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("../../third_party/patches/xgrammar/0001-bounded-string-control-characters.patch").display()
    );
    println!("cargo:rerun-if-changed={}", manifest.join("../../tools/vendor_patch.py").display());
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

fn is_newer(dst: &Path, srcs: &[&Path]) -> bool {
    let Ok(dm) = dst.metadata().and_then(|m| m.modified()) else {
        return false;
    };
    srcs.iter().all(|s| s.metadata().and_then(|m| m.modified()).is_ok_and(|sm| dm >= sm))
}

/// Builds vendored xgrammar + embedded crucible-grammar-helper into OUT_DIR for libcrucible_deepseekv41_host.so.
///
/// The host static archives (`libcrucible_constraint.a`, `libcrucible_xgr_core.a`) match `sanitize` so STL types
/// passed across `deepseekv41_backend.cc` <-> `constraint_xgr.cc` share one ABI. The embedded
/// `crucible-grammar-helper` executable runs in its own isolated child process via `fexecve`, so it is built cleanly
/// without ASan runtime coupling in a separate object directory.
fn build_constraint_for_host_plugin(
    manifest: &Path,
    out: &Path,
    cxx: &str,
    ar: &str,
    sanitize: bool,
) -> (PathBuf, PathBuf) {
    let root = manifest.join("../..");
    let xgr = root.join("third_party/xgrammar");
    let runtime = root.join("engine/runtime");
    let build_rs = manifest.join("build.rs");
    for rel in [
        "third_party/xgrammar/cpp",
        "third_party/xgrammar/include",
        "third_party/patches/xgrammar/0001-bounded-string-control-characters.patch",
        "tools/vendor_patch.py",
        "engine/runtime/constraint.h",
        "engine/runtime/constraint_vocab.h",
        "engine/runtime/constraint_helper.h",
        "engine/runtime/constraint_xgr.cc",
        "engine/runtime/constraint_helper_main.cc",
        "engine/runtime/constraint_helper_image.cc",
        "engine/runtime/constraint_helper_image.S",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(rel).display());
    }

    let patch_src = xgr.join("cpp/json_schema_converter.cc");
    let patch_file = root.join("third_party/patches/xgrammar/0001-bounded-string-control-characters.patch");
    let patch_tool = root.join("tools/vendor_patch.py");
    let patched_out = out.join("patched/third_party/xgrammar/cpp/json_schema_converter.cc");
    if let Some(parent) = patched_out.parent() {
        std::fs::create_dir_all(parent).expect("create patched xgrammar dir");
    }
    if !is_newer(&patched_out, &[&patch_src, &patch_file, &patch_tool, &build_rs]) {
        run(Command::new("python3")
            .arg("-I")
            .arg(&patch_tool)
            .arg(&patch_src)
            .arg(&patch_file)
            .arg(&patched_out)
            .arg("--path")
            .arg("third_party/xgrammar/cpp/json_schema_converter.cc"));
    }

    let mut xgr_srcs = Vec::new();
    let mut xgr_hdrs = Vec::new();
    for rel in ["cpp", "cpp/support", "cpp/converter_ext", "include/xgrammar"] {
        let dir = xgr.join(rel);
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
            .flatten()
            .map(|e| e.path())
            .collect();
        entries.sort();
        for p in entries {
            match p.extension().and_then(|e| e.to_str()) {
                Some("cc") if rel != "include/xgrammar" && p != patch_src => xgr_srcs.push(p),
                Some("h" | "hpp") => xgr_hdrs.push(p),
                _ => {}
            }
        }
    }
    xgr_srcs.push(patched_out.clone());
    let mut common_deps: Vec<&Path> = vec![&build_rs];
    common_deps.extend(xgr_hdrs.iter().map(PathBuf::as_path));

    let inc_include = xgr.join("include");
    let inc_cpp = xgr.join("cpp");
    let inc_picojson = xgr.join("3rdparty/picojson");
    let inc_dlpack = xgr.join("3rdparty/dlpack/include");
    let patched_prefix = format!("-fmacro-prefix-map={}/=", out.join("patched").display());
    let jobs = env::var("CARGO_BUILD_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(4)
        .min(4);

    let compile_xgr_archive = |dir: &Path, san: bool| -> (PathBuf, PathBuf) {
        let obj_dir = dir.join("xgr_objs");
        std::fs::create_dir_all(&obj_dir).expect("create xgr_objs dir");
        let mut xgr_objs = Vec::with_capacity(xgr_srcs.len());
        let mut to_compile = Vec::new();
        for (idx, src) in xgr_srcs.iter().enumerate() {
            let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("xgr");
            let obj = obj_dir.join(format!("{idx:02}_{stem}.o"));
            let mut deps = common_deps.clone();
            deps.push(src.as_path());
            if !is_newer(&obj, &deps) {
                to_compile.push((src.clone(), obj.clone(), *src == patched_out));
            }
            xgr_objs.push(obj);
        }
        if !to_compile.is_empty() {
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..jobs.min(to_compile.len()) {
                    scope.spawn(|| loop {
                        let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((src, obj, is_patched)) = to_compile.get(i) else { break };
                        let mut cmd = Command::new(cxx);
                        cmd.args([
                            "-std=c++17",
                            if san { "-O1" } else { "-O2" },
                            "-fPIC",
                            "-DXGRAMMAR_ENABLE_CPPTRACE=0",
                            "-DXGRAMMAR_LOG_CUSTOMIZE=1",
                        ]);
                        if san {
                            cmd.args([
                                "-g",
                                "-fsanitize=address,undefined",
                                "-fno-sanitize-recover=undefined",
                                "-fno-omit-frame-pointer",
                            ]);
                        }
                        cmd.arg("-I")
                            .arg(&inc_include)
                            .arg("-I")
                            .arg(&inc_cpp)
                            .arg("-isystem")
                            .arg(&inc_picojson)
                            .arg("-isystem")
                            .arg(&inc_dlpack);
                        if *is_patched {
                            cmd.arg(&patched_prefix);
                        }
                        cmd.arg("-c").arg(src).arg("-o").arg(obj);
                        run(&mut cmd);
                    });
                }
            });
        }
        let xgr_core_a = dir.join("libcrucible_xgr_core.a");
        let obj_refs: Vec<&Path> = xgr_objs.iter().map(PathBuf::as_path).collect();
        if !is_newer(&xgr_core_a, &obj_refs) {
            let _ = std::fs::remove_file(&xgr_core_a);
            run(Command::new(ar).arg("crs").arg(&xgr_core_a).args(&xgr_objs));
        }

        let constraint_xgr_cc = runtime.join("constraint_xgr.cc");
        let constraint_xgr_o = dir.join("constraint_xgr.o");
        let c_h = runtime.join("constraint.h");
        let cv_h = runtime.join("constraint_vocab.h");
        let ch_h = runtime.join("constraint_helper.h");
        let mut cx_deps = common_deps.clone();
        cx_deps.extend([constraint_xgr_cc.as_path(), c_h.as_path(), cv_h.as_path(), ch_h.as_path()]);
        if !is_newer(&constraint_xgr_o, &cx_deps) {
            let mut cmd = Command::new(cxx);
            cmd.args([
                "-std=c++20",
                if san { "-O1" } else { "-O2" },
                "-g",
                "-fPIC",
                "-DXGRAMMAR_ENABLE_CPPTRACE=0",
                "-DXGRAMMAR_LOG_CUSTOMIZE=1",
            ]);
            if san {
                cmd.args(["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"]);
            }
            cmd.arg("-I")
                .arg(&inc_include)
                .arg("-isystem")
                .arg(&inc_cpp)
                .arg("-isystem")
                .arg(&inc_picojson)
                .arg("-isystem")
                .arg(&inc_dlpack)
                .arg("-c")
                .arg(&constraint_xgr_cc)
                .arg("-o")
                .arg(&constraint_xgr_o);
            run(&mut cmd);
        }
        (xgr_core_a, constraint_xgr_o)
    };

    // Always build the standalone helper executable without ASan in `constraint/` so `fexecve` runs cleanly.
    let plain_dir = out.join("constraint");
    let (plain_xgr_a, plain_cx_o) = compile_xgr_archive(&plain_dir, false);
    let helper_main_cc = runtime.join("constraint_helper_main.cc");
    let helper_bin = plain_dir.join("crucible-grammar-helper");
    if !is_newer(&helper_bin, &[&helper_main_cc, &plain_cx_o, &plain_xgr_a, &build_rs]) {
        run(Command::new(cxx)
            .args(["-std=c++20", "-O2"])
            .arg(&helper_main_cc)
            .arg(&plain_cx_o)
            .arg(&plain_xgr_a)
            .arg("-pthread")
            .arg("-o")
            .arg(&helper_bin));
    }

    let helper_s = runtime.join("constraint_helper_image.S");
    let helper_data_o = plain_dir.join("constraint_helper_image_data.o");
    if !is_newer(&helper_data_o, &[&helper_s, &helper_bin, &build_rs]) {
        run(Command::new(cxx)
            .arg("-c")
            .arg(format!("-DGRAMMAR_HELPER_PATH=\"{}\"", helper_bin.display()))
            .arg(&helper_s)
            .arg("-o")
            .arg(&helper_data_o));
    }

    let host_dir = if sanitize { out.join("constraint_asan") } else { plain_dir.clone() };
    let (xgr_core_a, constraint_xgr_o) = if sanitize {
        compile_xgr_archive(&host_dir, true)
    } else {
        (plain_xgr_a, plain_cx_o)
    };

    let helper_img_cc = runtime.join("constraint_helper_image.cc");
    let helper_img_o = host_dir.join("constraint_helper_image.o");
    if !is_newer(&helper_img_o, &[&helper_img_cc, &runtime.join("constraint_helper.h"), &build_rs]) {
        let mut cmd = Command::new(cxx);
        cmd.args(["-std=c++20", if sanitize { "-O1" } else { "-O2" }, "-fPIC"]);
        if sanitize {
            cmd.args(["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"]);
        }
        cmd.arg("-c").arg(&helper_img_cc).arg("-o").arg(&helper_img_o);
        run(&mut cmd);
    }

    let constraint_a = host_dir.join("libcrucible_constraint.a");
    if !is_newer(&constraint_a, &[&constraint_xgr_o, &helper_img_o, &helper_data_o, &build_rs]) {
        let _ = std::fs::remove_file(&constraint_a);
        run(Command::new(ar).arg("crs").arg(&constraint_a).args([&constraint_xgr_o, &helper_img_o, &helper_data_o]));
    }
    (constraint_a, xgr_core_a)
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
    let (constraint_a, xgr_core_a) = build_constraint_for_host_plugin(manifest, &out, &cxx, &ar, sanitize);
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
        .arg("-Wl,--start-group")
        .arg(&constraint_a)
        .arg(&xgr_core_a)
        .arg("-Wl,--end-group")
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
