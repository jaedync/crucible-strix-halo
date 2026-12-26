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
    // Watch for the host backend when building from the contract-only checkout as well.
    println!("cargo:rerun-if-changed={}", ffi.display());
    // Host plugins include runtime/exl3/model headers.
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
        "model/hy4flash",
        "switches.h",
    ] {
        println!("cargo:rerun-if-changed={}", manifest.join("../../engine").join(dir).display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("../../third_party/patches/xgrammar/0001-bounded-string-control-characters.patch").display()
    );
    println!("cargo:rerun-if-changed={}", manifest.join("../../tools/vendor_patch.py").display());
    for var in [
        "CRUCIBLE_ENGINE_BUILD_DIR",
        "ROCM_PATH",
        "CRUCIBLE_FFI_SANITIZE",
        "CRUCIBLE_CXX_LAUNCHER",
        "CXX",
        "CC",
        "AR",
    ] {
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

struct CompileCtx<'a> {
    root: &'a Path,
    cxx: &'a str,
    ar: &'a str,
    launcher: Option<&'a str>,
    sanitize: bool,
}

impl CompileCtx<'_> {
    fn compile_cmd(&self, tool: &str) -> Command {
        let mut cmd = if let Some(wrap) = self.launcher {
            let mut c = Command::new(wrap);
            c.arg(tool);
            c
        } else {
            Command::new(tool)
        };
        // Compile from repo root with repo-relative source and include paths plus -fno-working-directory (and no
        // absolute worktree path in CLI flags) so sccache and ccache share C/C++ cache keys across git worktrees.
        // Preprocessed output and __FILE__ stay worktree-free; dev/test DWARF DW_AT_comp_dir keeps the originating
        // build dir because GCC lacks a flag-free debug-dir remap, while release binaries never run build_fake()
        // and keep -ffile-prefix-map.
        cmd.current_dir(self.root).arg("-fno-working-directory");
        cmd
    }
}

fn rel_to_root(root: &Path, path: &Path) -> PathBuf {
    if let Ok(rel) = path.strip_prefix(root) {
        return rel.to_path_buf();
    }
    if let Ok(canon) = std::fs::canonicalize(path) {
        if let Ok(rel) = canon.strip_prefix(root) {
            return rel.to_path_buf();
        }
    }
    path.to_path_buf()
}

fn build_jobs() -> usize {
    env::var("CARGO_BUILD_JOBS").ok().and_then(|s| s.parse::<usize>().ok()).filter(|&n| n >= 1).unwrap_or(4).min(8)
}

fn run_parallel<T: Sync>(jobs: usize, items: &[T], work: impl Fn(&T) + Sync) {
    if items.is_empty() {
        return;
    }
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(items.len()) {
            scope.spawn(|| loop {
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(item) = items.get(i) else { break };
                work(item);
            });
        }
    });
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
fn build_constraint_for_host_plugin(manifest: &Path, out: &Path, ctx: &CompileCtx<'_>) -> (PathBuf, PathBuf) {
    let root = ctx.root;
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

    let inc_include = Path::new("third_party/xgrammar/include");
    let inc_cpp = Path::new("third_party/xgrammar/cpp");
    let inc_picojson = Path::new("third_party/xgrammar/3rdparty/picojson");
    let inc_dlpack = Path::new("third_party/xgrammar/3rdparty/dlpack/include");
    let patched_root = rel_to_root(root, &out.join("patched"));
    let patched_macro_prefix = format!("-fmacro-prefix-map={}/=", patched_root.display());
    let jobs = build_jobs();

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
        run_parallel(jobs, &to_compile, |(src, obj, is_patched)| {
            let mut cmd = ctx.compile_cmd(ctx.cxx);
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
                .arg(inc_include)
                .arg("-I")
                .arg(inc_cpp)
                .arg("-isystem")
                .arg(inc_picojson)
                .arg("-isystem")
                .arg(inc_dlpack);
            if *is_patched {
                cmd.arg(&patched_macro_prefix);
            }
            cmd.arg("-c").arg(rel_to_root(root, src)).arg("-o").arg(obj);
            run(&mut cmd);
        });
        let xgr_core_a = dir.join("libcrucible_xgr_core.a");
        let obj_refs: Vec<&Path> = xgr_objs.iter().map(PathBuf::as_path).collect();
        if !is_newer(&xgr_core_a, &obj_refs) {
            let _ = std::fs::remove_file(&xgr_core_a);
            run(Command::new(ctx.ar).arg("crs").arg(&xgr_core_a).args(&xgr_objs));
        }

        let constraint_xgr_cc = runtime.join("constraint_xgr.cc");
        let constraint_xgr_o = dir.join("constraint_xgr.o");
        let c_h = runtime.join("constraint.h");
        let cv_h = runtime.join("constraint_vocab.h");
        let ch_h = runtime.join("constraint_helper.h");
        let mut cx_deps = common_deps.clone();
        cx_deps.extend([constraint_xgr_cc.as_path(), c_h.as_path(), cv_h.as_path(), ch_h.as_path()]);
        if !is_newer(&constraint_xgr_o, &cx_deps) {
            let mut cmd = ctx.compile_cmd(ctx.cxx);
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
                .arg(inc_include)
                .arg("-isystem")
                .arg(inc_cpp)
                .arg("-isystem")
                .arg(inc_picojson)
                .arg("-isystem")
                .arg(inc_dlpack)
                .arg("-c")
                .arg("engine/runtime/constraint_xgr.cc")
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
    let helper_main_o = plain_dir.join("constraint_helper_main.o");
    if !is_newer(&helper_main_o, &[&helper_main_cc, &runtime.join("constraint_helper.h"), &build_rs]) {
        run(ctx
            .compile_cmd(ctx.cxx)
            .args(["-std=c++20", "-O2", "-c", "engine/runtime/constraint_helper_main.cc", "-o"])
            .arg(&helper_main_o));
    }
    let helper_bin = plain_dir.join("crucible-grammar-helper");
    if !is_newer(&helper_bin, &[&helper_main_o, &plain_cx_o, &plain_xgr_a, &build_rs]) {
        run(Command::new(ctx.cxx)
            .args(["-std=c++20", "-O2"])
            .arg(&helper_main_o)
            .arg(&plain_cx_o)
            .arg(&plain_xgr_a)
            .arg("-pthread")
            .arg("-o")
            .arg(&helper_bin));
    }

    let helper_s = runtime.join("constraint_helper_image.S");
    let helper_data_o = plain_dir.join("constraint_helper_image_data.o");
    if !is_newer(&helper_data_o, &[&helper_s, &helper_bin, &build_rs]) {
        run(Command::new(ctx.cxx)
            .arg("-c")
            .arg(format!("-DGRAMMAR_HELPER_PATH=\"{}\"", helper_bin.display()))
            .arg(&helper_s)
            .arg("-o")
            .arg(&helper_data_o));
    }

    let host_dir = if ctx.sanitize { out.join("constraint_asan") } else { plain_dir.clone() };
    let (xgr_core_a, constraint_xgr_o) = if ctx.sanitize {
        compile_xgr_archive(&host_dir, true)
    } else {
        (plain_xgr_a, plain_cx_o)
    };

    let helper_img_cc = runtime.join("constraint_helper_image.cc");
    let helper_img_o = host_dir.join("constraint_helper_image.o");
    if !is_newer(&helper_img_o, &[&helper_img_cc, &runtime.join("constraint_helper.h"), &build_rs]) {
        let mut cmd = ctx.compile_cmd(ctx.cxx);
        cmd.args(["-std=c++20", if ctx.sanitize { "-O1" } else { "-O2" }, "-fPIC"]);
        if ctx.sanitize {
            cmd.args(["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"]);
        }
        cmd.arg("-c").arg("engine/runtime/constraint_helper_image.cc").arg("-o").arg(&helper_img_o);
        run(&mut cmd);
    }

    let constraint_a = host_dir.join("libcrucible_constraint.a");
    if !is_newer(&constraint_a, &[&constraint_xgr_o, &helper_img_o, &helper_data_o, &build_rs]) {
        let _ = std::fs::remove_file(&constraint_a);
        run(Command::new(ctx.ar).arg("crs").arg(&constraint_a).args([&constraint_xgr_o, &helper_img_o, &helper_data_o]));
    }
    (constraint_a, xgr_core_a)
}

fn link_host_plugin(
    cxx: &str,
    version_script: &Path,
    objects: &[&Path],
    archives: &[&Path],
    output: &Path,
    sanitize: bool,
) {
    let _ = std::fs::remove_file(output);
    let mut cmd = Command::new(cxx);
    cmd.arg("-shared")
        .arg("-fPIC")
        .arg(format!("-Wl,--version-script={}", version_script.display()))
        .args(objects);
    if !archives.is_empty() {
        cmd.arg("-Wl,--start-group").args(archives).arg("-Wl,--end-group");
    }
    cmd.arg("-pthread").arg("-o").arg(output);
    if sanitize {
        cmd.args(["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]);
    }
    run(&mut cmd);
}

fn build_fake(ffi: &Path, manifest: &Path) {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let root = std::fs::canonicalize(manifest.join("../..")).unwrap_or_else(|_| manifest.join("../.."));
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".into());
    let launcher = env::var("CRUCIBLE_CXX_LAUNCHER")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let sanitize = env::var("CRUCIBLE_FFI_SANITIZE").is_ok_and(|value| value == "1");
    let jobs = build_jobs();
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

    let fixture = manifest.join("tests/glm5next_fixture.cc");
    println!("cargo:rerun-if-changed={}", fixture.display());

    let c_api_o = out.join("crucible_c_api.o");
    let fake_o = out.join("fake_backend.o");
    let relay_o = out.join("serve_relay.o");
    let probe_o = out.join("layout_probe.o");
    let plugin_fake_o = out.join("plugin_v1_fake.o");
    let plugin_inkling_o = out.join("plugin_v1_inkling2.o");
    let inkling_o = out.join("inkling2_backend.o");
    let plugin_glm5_o = out.join("plugin_v1_glm5next.o");
    let glm5_o = out.join("glm5next_backend.o");
    let glm5_fixture_o = out.join("glm5next_fixture.o");
    let plugin_dsv41_o = out.join("plugin_v1_deepseekv41.o");
    let dsv41_o = out.join("deepseekv41_backend.o");

    // Compile every C/C++ TU from repo root with relative paths and -fno-working-directory so ccache/sccache
    // share identical preprocessed cache keys across concurrent git worktrees.
    struct Unit {
        is_c: bool,
        src: &'static str,
        obj: PathBuf,
        extra: Vec<String>,
    }
    let hidden = || vec!["-fvisibility=hidden".to_string()];
    let plugin_extra = |fam: &str| vec!["-fvisibility=hidden".to_string(), format!("-DCRUCIBLE_PLUGIN_FAMILY=\"{fam}\"")];
    let mut units = vec![
        Unit { is_c: false, src: "engine/ffi/deepseekv41_backend.cc", obj: dsv41_o.clone(), extra: hidden() },
        Unit { is_c: false, src: "engine/ffi/glm5next_backend.cc", obj: glm5_o.clone(), extra: hidden() },
        Unit { is_c: false, src: "rust/crucible-ffi/tests/glm5next_fixture.cc", obj: glm5_fixture_o.clone(), extra: hidden() },
        Unit { is_c: false, src: "engine/ffi/inkling2_backend.cc", obj: inkling_o.clone(), extra: hidden() },
        Unit { is_c: false, src: "engine/ffi/fake_backend.cc", obj: fake_o.clone(), extra: vec![] },
        Unit { is_c: false, src: "engine/ffi/serve_relay.cc", obj: relay_o.clone(), extra: vec![] },
        Unit { is_c: false, src: "engine/ffi/crucible_c_api.cc", obj: c_api_o.clone(), extra: vec![] },
        Unit {
            is_c: true,
            src: "rust/crucible-ffi/tests/layout_probe.c",
            obj: probe_o.clone(),
            extra: vec!["-I".to_string(), "engine/ffi".to_string()],
        },
        Unit { is_c: false, src: "engine/ffi/plugin_v1.cc", obj: plugin_fake_o.clone(), extra: plugin_extra("fake") },
        Unit { is_c: false, src: "engine/ffi/plugin_v1.cc", obj: plugin_inkling_o.clone(), extra: plugin_extra("inkling2") },
        Unit { is_c: false, src: "engine/ffi/plugin_v1.cc", obj: plugin_glm5_o.clone(), extra: plugin_extra("glm5next") },
        Unit { is_c: false, src: "engine/ffi/plugin_v1.cc", obj: plugin_dsv41_o.clone(), extra: plugin_extra("deepseekv41") },
    ];
    const HY4FLASH: &str = "engine/ffi/hy4flash_backend.cc";
    let hy4flash = root.join(HY4FLASH).is_file();
    let hy4flash_o = out.join("hy4flash_backend.o");
    let plugin_hy4flash_o = out.join("plugin_v1_hy4flash.o");
    if hy4flash {
        units.push(Unit { is_c: false, src: HY4FLASH, obj: hy4flash_o.clone(), extra: hidden() });
        units.push(Unit {
            is_c: false, src: "engine/ffi/plugin_v1.cc", obj: plugin_hy4flash_o.clone(), extra: plugin_extra("hy4flash"),
        });
    }
    let ctx = CompileCtx {
        root: &root,
        cxx: &cxx,
        ar: &ar,
        launcher: launcher.as_deref(),
        sanitize,
    };
    run_parallel(jobs, &units, |u| {
        let mut cmd = if u.is_c {
            let mut c = ctx.compile_cmd(&cc);
            c.arg("-std=c99");
            c
        } else {
            let mut c = ctx.compile_cmd(&cxx);
            c.arg("-std=c++20");
            c
        };
        cmd.args(&flags).args(&u.extra).arg("-c").arg(u.src).arg("-o").arg(&u.obj);
        run(&mut cmd);
    });

    let archive = out.join("libcrucible_engine_fake.a");
    let _ = std::fs::remove_file(&archive);
    run(Command::new(&ar).arg("crs").arg(&archive).args([&c_api_o, &fake_o, &relay_o, &probe_o]));

    let version_script = ffi.join("plugin_v1.map");
    let (constraint_a, xgr_core_a) = build_constraint_for_host_plugin(manifest, &out, &ctx);

    let plugin_so = out.join("libcrucible_fake.so");
    link_host_plugin(&cxx, &version_script, &[&c_api_o, &fake_o, &relay_o, &plugin_fake_o], &[], &plugin_so, sanitize);
    println!("cargo:rustc-env=CRUCIBLE_FAKE_PLUGIN_SO={}", plugin_so.display());

    let inkling_so = out.join("libcrucible_inkling2_host.so");
    link_host_plugin(&cxx, &version_script, &[&c_api_o, &inkling_o, &plugin_inkling_o], &[], &inkling_so, sanitize);
    println!("cargo:rustc-env=CRUCIBLE_INKLING2_HOST_SO={}", inkling_so.display());

    let glm5_so = out.join("libcrucible_glm5next_host.so");
    link_host_plugin(&cxx, &version_script, &[&c_api_o, &glm5_o, &plugin_glm5_o], &[], &glm5_so, sanitize);
    let glm5_fixture_so = out.join("libcrucible_glm5next_fixture.so");
    link_host_plugin(
        &cxx,
        &version_script,
        &[&c_api_o, &glm5_fixture_o, &plugin_glm5_o],
        &[],
        &glm5_fixture_so,
        sanitize,
    );
    println!("cargo:rustc-env=CRUCIBLE_GLM5NEXT_HOST_SO={}", glm5_so.display());

    if hy4flash {
        let so = out.join("libcrucible_hy4flash_host.so");
        link_host_plugin(
            &cxx,
            &version_script,
            &[&c_api_o, &hy4flash_o, &plugin_hy4flash_o],
            &[&constraint_a, &xgr_core_a],
            &so,
            sanitize,
        );
        println!("cargo:rustc-env=CRUCIBLE_HY4FLASH_HOST_SO={}", so.display());
    }

    let dsv41_so = out.join("libcrucible_deepseekv41_host.so");
    link_host_plugin(
        &cxx,
        &version_script,
        &[&c_api_o, &dsv41_o, &plugin_dsv41_o],
        &[&constraint_a, &xgr_core_a],
        &dsv41_so,
        sanitize,
    );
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
