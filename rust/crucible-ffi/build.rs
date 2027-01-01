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

/// The patches of one source apply in the order of the list.
const XGR_PATCHES: [(&str, &[&str]); 9] = [
    (
        "json_schema_converter.cc",
        &["0001-bounded-string-control-characters.patch", "0010-optional-property-separator.patch"],
    ),
    (
        "grammar_matcher.cc",
        &["0002-single-leaf-replay.patch", "0007-accepted-mask-in-output.patch", "0008-configuration-mask-cache.patch"],
    ),
    ("grammar_functor.cc", &["0003-xml-bounded-repeat-functor.patch"]),
    ("compiled_grammar.cc", &["0004-xml-bounded-repeat-bitsets.patch"]),
    ("grammar_parser.cc", &["0005-repeat-bound-overflow.patch"]),
    ("grammar_compiler.cc", &["0006-compile-dfa-and-parser-reuse.patch"]),
    ("tokenizer_info.cc", &["0009-trie-subtree-prefix.patch"]),
    ("structural_tag.cc", &["0011-shared-tag-prefix.patch"]),
    ("grammar_printer.cc", &["0012-ebnf-hex-escapes.patch"]),
];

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
    for patch in XGR_PATCHES.iter().flat_map(|(_, patches)| patches.iter()) {
        println!(
            "cargo:rerun-if-changed={}",
            manifest.join("../../third_party/patches/xgrammar").join(patch).display()
        );
    }
    println!("cargo:rerun-if-changed={}", manifest.join("../../tools/vendor_patch.py").display());
    for var in [
        "CRUCIBLE_ENGINE_BUILD_DIR",
        "ROCM_PATH",
        "CRUCIBLE_FFI_SANITIZE",
        "CRUCIBLE_CXX_LAUNCHER",
        "CRUCIBLE_DISABLE_LLD",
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
    use_lld: bool,
}

fn detect_lld(cxx: &str) -> bool {
    if env::var("CRUCIBLE_DISABLE_LLD").is_ok_and(|v| v == "1") {
        return false;
    }
    // The compiler driver can select a different linker from the one on PATH.
    Command::new("ld.lld").arg("--version").output().is_ok_and(|o| o.status.success())
        && Command::new(cxx)
            .args(["-shared", "-fuse-ld=lld", "-Wl,--version"])
            .output()
            .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("LLD"))
}

impl CompileCtx<'_> {
    fn link_cmd(&self) -> Command {
        let mut cmd = Command::new(self.cxx);
        if self.use_lld {
            cmd.arg("-fuse-ld=lld");
        }
        cmd
    }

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
    env::var("CARGO_BUILD_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
        .unwrap_or(4)
        .min(8)
}

struct CompileTask {
    priority: u8,
    command: Command,
}

impl CompileTask {
    fn new(mut command: Command, src: &Path, obj: &Path) -> Self {
        // Start the longest compiles first, across both plugin and grammar sources.
        let priority = match src.file_name().and_then(|name| name.to_str()) {
            Some("deepseekv41_backend.cc") => 0,
            Some("constraint_xgr.cc") => 1,
            Some("glm5next_backend.cc") => 2,
            Some("hy4flash_backend.cc") => 3,
            Some("grammar_compiler.cc") => 4,
            Some("json_schema_converter.cc") => 5,
            _ => 6,
        };
        command.arg("-c").arg(src).arg("-o").arg(obj);
        Self { priority, command }
    }
}

fn run_parallel<T: Send>(jobs: usize, items: &mut [T], work: impl Fn(&mut T) + Sync) {
    let workers = jobs.min(items.len());
    let queue = std::sync::Mutex::new(items.iter_mut());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let Some(item) = queue.lock().expect("build queue").next() else { break };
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

struct XgrArchive {
    path: PathBuf,
    objects: Vec<PathBuf>,
    constraint_obj: PathBuf,
}

struct ConstraintPlan {
    compile_tasks: Vec<CompileTask>,
    plain: XgrArchive,
    asan: Option<XgrArchive>,
    helper_main: PathBuf,
    helper_image: PathBuf,
    constraint_a: PathBuf,
}

fn xgr_sources(root: &Path, out: &Path, build_rs: &Path) -> (Vec<PathBuf>, Vec<PathBuf>, PathBuf) {
    let xgr = root.join("third_party/xgrammar");
    for rel in [
        "third_party/xgrammar/cpp",
        "third_party/xgrammar/include",
        "tools/vendor_patch.py",
        "engine/runtime/constraint.h",
        "engine/runtime/constraint_vocab.h",
        "engine/runtime/constraint_repeat.h",
        "engine/runtime/constraint_helper.h",
        "engine/runtime/constraint_xgr.cc",
        "engine/runtime/constraint_helper_main.cc",
        "engine/runtime/constraint_helper_image.cc",
        "engine/runtime/constraint_helper_image.S",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(rel).display());
    }

    let patch_tool = root.join("tools/vendor_patch.py");
    let patched = out.join("patched");
    let mut replacements = Vec::new();
    for (source, patches) in XGR_PATCHES {
        let rel = format!("third_party/xgrammar/cpp/{source}");
        let src = root.join(&rel);
        let diffs: Vec<PathBuf> =
            patches.iter().map(|patch| root.join("third_party/patches/xgrammar").join(patch)).collect();
        let dest = patched.join(&rel);
        let mut inputs: Vec<&Path> = vec![&src, &patch_tool, build_rs];
        inputs.extend(diffs.iter().map(PathBuf::as_path));
        if !is_newer(&dest, &inputs) {
            run(Command::new("python3")
                .arg("-I")
                .arg(&patch_tool)
                .arg(&src)
                .args(&diffs)
                .arg(&dest)
                .arg("--path")
                .arg(rel));
        }
        replacements.push((src, dest));
    }

    let mut xgr_srcs = Vec::new();
    let mut xgr_hdrs = Vec::new();
    for rel in ["cpp", "cpp/support", "cpp/converter_ext", "include/xgrammar"] {
        let dir = xgr.join(rel);
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
            .map(|e| e.expect("read xgrammar directory entry").path())
            .collect();
        entries.sort();
        for p in entries {
            match p.extension().and_then(|e| e.to_str()) {
                Some("cc") if rel != "include/xgrammar" => {
                    let dest = replacements.iter().find(|(src, _)| *src == p);
                    xgr_srcs.push(dest.map_or(p, |(_, path)| path.clone()));
                }
                Some("h" | "hpp") => xgr_hdrs.push(p),
                _ => {}
            }
        }
    }
    (xgr_srcs, xgr_hdrs, patched)
}

const SANITIZE_FLAGS: [&str; 3] =
    ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"];

fn xgr_compile_cmd(ctx: &CompileCtx<'_>, sanitize: bool, constraint: bool) -> Command {
    let mut cmd = ctx.compile_cmd(ctx.cxx);
    cmd.args([
        if constraint { "-std=c++20" } else { "-std=c++17" },
        if sanitize { "-O1" } else { "-O2" },
        "-fPIC",
        "-DXGRAMMAR_ENABLE_CPPTRACE=0",
        "-DXGRAMMAR_LOG_CUSTOMIZE=1",
    ]);
    if constraint || sanitize {
        cmd.arg("-g1");
    }
    if sanitize {
        cmd.args(SANITIZE_FLAGS);
    }
    cmd.args([
        "-I",
        "third_party/xgrammar/include",
        if constraint { "-isystem" } else { "-I" },
        "third_party/xgrammar/cpp",
        "-isystem",
        "third_party/xgrammar/3rdparty/picojson",
        "-isystem",
        "third_party/xgrammar/3rdparty/dlpack/include",
    ]);
    cmd
}

// The host archives must match the plugin ABI. The embedded helper runs in a separate
// process via fexecve and must stay independent of the sanitizer runtime.
fn prepare_constraint_tasks(manifest: &Path, out: &Path, ctx: &CompileCtx<'_>) -> ConstraintPlan {
    let root = ctx.root;
    let runtime = root.join("engine/runtime");
    let build_rs = manifest.join("build.rs");
    let (xgr_srcs, xgr_hdrs, patched) = xgr_sources(root, out, &build_rs);
    let mut common_deps: Vec<&Path> = vec![&build_rs];
    common_deps.extend(xgr_hdrs.iter().map(PathBuf::as_path));
    let patched_root = rel_to_root(root, &patched);
    let mut compile_tasks = Vec::new();
    let mut prepare_archive = |dir: &Path, sanitize: bool| {
        let obj_dir = dir.join("xgr_objs");
        std::fs::create_dir_all(&obj_dir).expect("create xgr_objs dir");
        let mut objects = Vec::with_capacity(xgr_srcs.len());
        for (idx, src) in xgr_srcs.iter().enumerate() {
            let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("xgr");
            let obj = obj_dir.join(format!("{idx:02}_{stem}.o"));
            let mut deps = common_deps.clone();
            deps.push(src);
            if !is_newer(&obj, &deps) {
                let mut cmd = xgr_compile_cmd(ctx, sanitize, false);
                if src.starts_with(&patched) {
                    cmd.arg(format!("-fmacro-prefix-map={}/=", patched_root.display()));
                }
                compile_tasks.push(CompileTask::new(cmd, &rel_to_root(root, src), &obj));
            }
            objects.push(obj);
        }

        let constraint_obj = dir.join("constraint_xgr.o");
        let constraint_deps =
            ["constraint_xgr.cc", "constraint.h", "constraint_vocab.h", "constraint_repeat.h", "constraint_helper.h"]
                .map(|s| runtime.join(s));
        let mut deps = common_deps.clone();
        deps.extend(constraint_deps.iter().map(PathBuf::as_path));
        if !is_newer(&constraint_obj, &deps) {
            let cmd = xgr_compile_cmd(ctx, sanitize, true);
            compile_tasks.push(CompileTask::new(cmd, Path::new("engine/runtime/constraint_xgr.cc"), &constraint_obj));
        }
        XgrArchive { path: dir.join("libcrucible_xgr_core.a"), objects, constraint_obj }
    };

    let plain_dir = out.join("constraint");
    let host_dir = if ctx.sanitize { out.join("constraint_asan") } else { plain_dir.clone() };
    let plain = prepare_archive(&plain_dir, false);
    let asan = ctx.sanitize.then(|| prepare_archive(&host_dir, true));
    let helper_header = runtime.join("constraint_helper.h");
    let helper_main = plain_dir.join("constraint_helper_main.o");
    if !is_newer(&helper_main, &[&runtime.join("constraint_helper_main.cc"), &helper_header, &build_rs]) {
        let mut cmd = ctx.compile_cmd(ctx.cxx);
        cmd.args(["-std=c++20", "-O2"]);
        compile_tasks.push(CompileTask::new(cmd, Path::new("engine/runtime/constraint_helper_main.cc"), &helper_main));
    }
    let helper_image = host_dir.join("constraint_helper_image.o");
    if !is_newer(&helper_image, &[&runtime.join("constraint_helper_image.cc"), &helper_header, &build_rs]) {
        let mut cmd = ctx.compile_cmd(ctx.cxx);
        cmd.args(["-std=c++20", if ctx.sanitize { "-O1" } else { "-O2" }, "-fPIC"]);
        if ctx.sanitize {
            cmd.arg("-g1").args(SANITIZE_FLAGS);
        }
        compile_tasks.push(CompileTask::new(
            cmd,
            Path::new("engine/runtime/constraint_helper_image.cc"),
            &helper_image,
        ));
    }
    let constraint_a = host_dir.join("libcrucible_constraint.a");
    ConstraintPlan { compile_tasks, plain, asan, helper_main, helper_image, constraint_a }
}

fn archive_cmd(ar: &str, path: &Path, objects: &[&Path]) -> Command {
    // ar replaces named members but keeps objects that no longer belong in the archive.
    if path.exists() {
        std::fs::remove_file(path).unwrap_or_else(|e| panic!("replace {}: {e}", path.display()));
    }
    let mut cmd = Command::new(ar);
    cmd.arg("crs").arg(path).args(objects);
    cmd
}

fn finish_constraint_archives(plan: &ConstraintPlan, ctx: &CompileCtx<'_>) -> (PathBuf, PathBuf) {
    let archive = |xgr: &XgrArchive| {
        let objects: Vec<&Path> = xgr.objects.iter().map(PathBuf::as_path).collect();
        if !is_newer(&xgr.path, &objects) {
            run(&mut archive_cmd(ctx.ar, &xgr.path, &objects));
        }
    };
    let host = plan.asan.as_ref().unwrap_or(&plan.plain);
    std::thread::scope(|scope| {
        if let Some(asan) = &plan.asan {
            scope.spawn(|| archive(asan));
        }
        archive(&plan.plain);
        let helper_bin = plan.helper_main.with_file_name("crucible-grammar-helper");
        let inputs: [&Path; 3] = [&plan.helper_main, &plan.plain.constraint_obj, &plan.plain.path];
        if !is_newer(&helper_bin, &inputs) {
            run(ctx.link_cmd().args(["-std=c++20", "-O2"]).args(inputs).arg("-pthread").arg("-o").arg(&helper_bin));
        }
        let helper_s = ctx.root.join("engine/runtime/constraint_helper_image.S");
        let helper_data = plan.helper_main.with_file_name("constraint_helper_image_data.o");
        if !is_newer(&helper_data, &[&helper_s, &helper_bin]) {
            run(Command::new(ctx.cxx)
                .arg("-c")
                .arg(format!("-DGRAMMAR_HELPER_PATH=\"{}\"", helper_bin.display()))
                .arg(&helper_s)
                .arg("-o")
                .arg(&helper_data));
        }
        let objects: [&Path; 3] = [&host.constraint_obj, &plan.helper_image, &helper_data];
        if !is_newer(&plan.constraint_a, &objects) {
            run(&mut archive_cmd(ctx.ar, &plan.constraint_a, &objects));
        }
    });
    (plan.constraint_a.clone(), host.path.clone())
}

fn link_host_plugin(
    ctx: &CompileCtx<'_>,
    version_script: &Path,
    objects: &[&Path],
    archives: &[&Path],
    output: &Path,
) -> Command {
    if output.exists() {
        std::fs::remove_file(output).unwrap_or_else(|e| panic!("replace {}: {e}", output.display()));
    }
    let mut cmd = ctx.link_cmd();
    cmd.arg("-shared").arg("-fPIC").arg(format!("-Wl,--version-script={}", version_script.display())).args(objects);
    if !archives.is_empty() {
        cmd.arg("-Wl,--start-group").args(archives).arg("-Wl,--end-group");
    }
    cmd.arg("-pthread").arg("-o").arg(output);
    if ctx.sanitize {
        cmd.args(["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]);
    }
    cmd
}

fn ffi_compile_cmd(ctx: &CompileCtx<'_>, cc: &str, src: &str) -> Command {
    let is_c = src.ends_with(".c");
    let mut cmd = ctx.compile_cmd(if is_c { cc } else { ctx.cxx });
    cmd.arg(if is_c { "-std=c99" } else { "-std=c++20" });
    // -O2 as the Makefile and CMake builds. GCC 16.2.1 at -O1 -fPIC (its x86_cse pass) puts a TLS local-dynamic call
    // (last_error) at the start of a catch landing pad, before the exception pointer (rax) and selector (rdx) are read:
    // __cxa_begin_catch gets the TLS base and std::current_exception() returns NULL (a SIGSEGV in
    // std::rethrow_exception, fake_abi.rs info_and_one_session_per_engine). The -O2 code has no such landing pad. The
    // sanitizer build keeps -O1: its instrumented code has none either.
    cmd.args([if ctx.sanitize { "-O1" } else { "-O2" }, "-g1", "-fPIC", "-Wall", "-Wextra", "-Werror", "-UNDEBUG"]);
    if ctx.sanitize {
        cmd.args(SANITIZE_FLAGS);
    }
    cmd
}

fn build_fake(ffi: &Path, manifest: &Path) {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let root = std::fs::canonicalize(manifest.join("../..")).unwrap_or_else(|_| manifest.join("../.."));
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".into());
    let launcher = env::var("CRUCIBLE_CXX_LAUNCHER").ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let sanitize = env::var("CRUCIBLE_FFI_SANITIZE").is_ok_and(|value| value == "1");
    let jobs = build_jobs();
    let ctx = CompileCtx {
        root: &root,
        cxx: &cxx,
        ar: &ar,
        launcher: launcher.as_deref(),
        sanitize,
        use_lld: detect_lld(&cxx),
    };
    println!("cargo:rerun-if-changed={}", manifest.join("tests/glm5next_fixture.cc").display());
    let mut constraint_plan = prepare_constraint_tasks(manifest, &out, &ctx);
    let mut all_tasks = std::mem::take(&mut constraint_plan.compile_tasks);
    let mut compile = |src: &str, object: &str, extra: &[&str]| {
        let obj = out.join(object);
        let mut command = ffi_compile_cmd(&ctx, &cc, src);
        command.args(extra);
        all_tasks.push(CompileTask::new(command, Path::new(src), &obj));
        obj
    };
    let hidden = &["-fvisibility=hidden"];
    let c_api = compile("engine/ffi/crucible_c_api.cc", "crucible_c_api.o", &[]);
    let fake = compile("engine/ffi/fake_backend.cc", "fake_backend.o", &[]);
    let relay = compile("engine/ffi/serve_relay.cc", "serve_relay.o", &[]);
    let probe = compile("rust/crucible-ffi/tests/layout_probe.c", "layout_probe.o", &["-I", "engine/ffi"]);
    let inkling = compile("engine/ffi/inkling2_backend.cc", "inkling2_backend.o", hidden);
    let glm5 = compile("engine/ffi/glm5next_backend.cc", "glm5next_backend.o", hidden);
    let glm5_fixture = compile("rust/crucible-ffi/tests/glm5next_fixture.cc", "glm5next_fixture.o", hidden);
    let dsv41 = compile("engine/ffi/deepseekv41_backend.cc", "deepseekv41_backend.o", hidden);
    const HY4FLASH: &str = "engine/ffi/hy4flash_backend.cc";
    let hy4flash = root.join(HY4FLASH).is_file().then(|| compile(HY4FLASH, "hy4flash_backend.o", hidden));
    let mut plugin = |family: &str| {
        compile(
            "engine/ffi/plugin_v1.cc",
            &format!("plugin_v1_{family}.o"),
            &["-fvisibility=hidden", &format!("-DCRUCIBLE_PLUGIN_FAMILY=\"{family}\"")],
        )
    };
    let plugin_fake = plugin("fake");
    let plugin_inkling = plugin("inkling2");
    let plugin_glm5 = plugin("glm5next");
    let plugin_dsv41 = plugin("deepseekv41");
    let hy4_objects = hy4flash.map(|backend| (backend, plugin("hy4flash")));
    all_tasks.sort_by_key(|task| task.priority);
    run_parallel(jobs, &mut all_tasks, |task| run(&mut task.command));

    let version_script = ffi.join("plugin_v1.map");
    let link = |output: &Path, objects: &[&Path], archives: &[&Path]| {
        link_host_plugin(&ctx, &version_script, objects, archives, output)
    };
    let plugin_so = out.join("libcrucible_fake.so");
    let inkling_so = out.join("libcrucible_inkling2_host.so");
    let glm5_so = out.join("libcrucible_glm5next_host.so");
    let glm5_fixture_so = out.join("libcrucible_glm5next_fixture.so");
    let dsv41_so = out.join("libcrucible_deepseekv41_host.so");
    let hy4_so = out.join("libcrucible_hy4flash_host.so");
    let mut non_constraint_outputs = [
        archive_cmd(ctx.ar, &out.join("libcrucible_engine_fake.a"), &[&c_api, &fake, &relay, &probe]),
        link(&plugin_so, &[&c_api, &fake, &relay, &plugin_fake], &[]),
        link(&inkling_so, &[&c_api, &inkling, &plugin_inkling], &[]),
        link(&glm5_so, &[&c_api, &glm5, &plugin_glm5], &[]),
        link(&glm5_fixture_so, &[&c_api, &glm5_fixture, &plugin_glm5], &[]),
    ];
    std::thread::scope(|scope| {
        scope.spawn(|| run_parallel(jobs.min(4), &mut non_constraint_outputs, run));
        let (constraint_a, xgr_core_a) = finish_constraint_archives(&constraint_plan, &ctx);
        let archives: [&Path; 2] = [&constraint_a, &xgr_core_a];
        let mut hosts = vec![link(&dsv41_so, &[&c_api, &dsv41, &plugin_dsv41], &archives)];
        if let Some((backend, entry)) = &hy4_objects {
            hosts.push(link(&hy4_so, &[&c_api, backend, entry], &archives));
        }
        run_parallel(jobs.min(2), &mut hosts, run);
    });

    println!("cargo:rustc-env=CRUCIBLE_FAKE_PLUGIN_SO={}", plugin_so.display());
    println!("cargo:rustc-env=CRUCIBLE_INKLING2_HOST_SO={}", inkling_so.display());
    println!("cargo:rustc-env=CRUCIBLE_GLM5NEXT_HOST_SO={}", glm5_so.display());
    if hy4_objects.is_some() {
        println!("cargo:rustc-env=CRUCIBLE_HY4FLASH_HOST_SO={}", hy4_so.display());
    }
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
