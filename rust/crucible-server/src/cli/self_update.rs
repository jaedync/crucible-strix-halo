//! Native zero-Python `crucible update [--check] [--yes] [--tag vX.Y.Z]` with strict SHA256SUMS,
//! flat USTAR/gzip `manifest.json` verification, pre/post self-test, `.prev` backup, and automatic rollback.
use super::hf_hub::{self, DownloadProgress};
use super::http_fetch::{build_agent, build_metadata_agent, get_bytes, hex_digest, stream_to_writer_with, TransferHooks};
use super::update_check::{self, is_valid_release_tag, SemVer, DEFAULT_RELEASES_API_URL};
use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub const DEFAULT_RELEASE_DOWNLOAD_BASE: &str = "https://github.com/jaedync/crucible-strix-halo/releases/download";
pub const ARCH: &str = "gfx1151";
pub const ROCM_SERIES: &str = "10.2";
pub const CORE_FAMILIES: [&str; 5] = ["deepseekv41", "flashnext", "glm5next", "inkling2", "qwen4"];
const MAX_SUMS_BYTES: u64 = 1024;
const MAX_ARCHIVE_BYTES: u64 = 3u64 << 30;
const MAX_UNPACKED_BYTES: u64 = 4u64 << 30;
const MAX_MANIFEST_BYTES: u64 = 1u64 << 20;
const MIN_UPDATE_FREE_BYTES: u64 = 1u64 << 30;
const TAR_BLOCK: usize = 512;
const TAR_RECORDSIZE: usize = 10240;

pub const EXIT_OK: i32 = 0;
pub const EXIT_FAILED: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_ROLLED_BACK: i32 = 4;

/// Expected release archive filename for `tag`.
pub fn asset_name(tag: &str) -> String {
    format!("crucible-{tag}-linux-x86_64-{ARCH}.tar.gz")
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Strictly parse `SHA256SUMS` (must contain exactly one line matching `expected_asset`).
pub fn parse_sums(data: &[u8], expected_asset: &str) -> Result<String, String> {
    let text = std::str::from_utf8(data).map_err(|_| "SHA256SUMS is not valid UTF-8".to_string())?;
    let trimmed = text.strip_suffix('\n').unwrap_or(text);
    if trimmed.contains('\n') || trimmed.contains('\r') {
        return Err(format!("SHA256SUMS must list only {expected_asset} with one SHA-256 hash."));
    }
    if trimmed.len() < 66 {
        return Err(format!("SHA256SUMS must list only {expected_asset} with one SHA-256 hash."));
    }
    let (hash, rest) = trimmed.split_at(64);
    let mut chars = rest.bytes();
    let sep1 = chars.next();
    let sep2 = chars.next();
    let name = &rest[2..];
    if !is_hex(hash, 64) || sep1 != Some(b' ') || !matches!(sep2, Some(b' ' | b'*')) || name != expected_asset {
        return Err(format!("SHA256SUMS must list only {expected_asset} with one SHA-256 hash."));
    }
    Ok(hash.to_string())
}

/// True when `name` is a valid flat bundle member (`manifest.json`, `crucible`, or `libcrucible_<fam>.so`).
pub fn is_valid_member_name(name: &str) -> bool {
    if name == "manifest.json" || name == "crucible" {
        return true;
    }
    let Some(rest) = name.strip_prefix("libcrucible_") else { return false };
    let Some(fam) = rest.strip_suffix(".so") else { return false };
    !fam.is_empty() && fam.len() <= 32 && fam.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Reject duplicate object keys anywhere in a JSON document (mirrors Python `object_pairs_hook=_unique`).
fn reject_duplicate_json_keys(text: &str) -> Result<(), String> {
    #[derive(Clone, Copy)]
    enum Container {
        Object { expect_key: bool },
        Array,
    }
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<(Container, HashSet<String>)> = Vec::new();

    let parse_str = |bytes: &[u8], start: usize| -> Result<(String, usize), String> {
        let mut j = start + 1;
        let mut out = String::new();
        while j < bytes.len() {
            match bytes[j] {
                b'"' => return Ok((out, j + 1)),
                b'\\' => {
                    j += 1;
                    if j >= bytes.len() {
                        return Err("unterminated JSON string escape".into());
                    }
                    match bytes[j] {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if j + 4 >= bytes.len() {
                                return Err("truncated unicode escape in JSON".into());
                            }
                            let hex = std::str::from_utf8(&bytes[j + 1..j + 5])
                                .map_err(|_| "invalid unicode escape in JSON".to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in JSON unicode escape".to_string())?;
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                            j += 4;
                        }
                        _ => return Err("unsupported JSON escape".into()),
                    }
                    j += 1;
                }
                b => {
                    out.push(b as char);
                    j += 1;
                }
            }
        }
        Err("unterminated JSON string".into())
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'{' => {
                stack.push((Container::Object { expect_key: true }, HashSet::new()));
                i += 1;
            }
            b'}' => {
                stack.pop();
                i += 1;
            }
            b'[' => {
                stack.push((Container::Array, HashSet::new()));
                i += 1;
            }
            b']' => {
                stack.pop();
                i += 1;
            }
            b',' => {
                if let Some((Container::Object { expect_key }, _)) = stack.last_mut() {
                    *expect_key = true;
                }
                i += 1;
            }
            b':' => {
                if let Some((Container::Object { expect_key }, _)) = stack.last_mut() {
                    *expect_key = false;
                }
                i += 1;
            }
            b'"' => {
                let (s, next_i) = parse_str(bytes, i)?;
                if let Some((Container::Object { expect_key }, seen)) = stack.last_mut() {
                    if *expect_key {
                        if !seen.insert(s) {
                            return Err("duplicate key in release manifest".into());
                        }
                        *expect_key = false;
                    }
                }
                i = next_i;
            }
            _ => {
                i += 1;
            }
        }
    }
    Ok(())
}

/// Validated `manifest.json` from a schema-2 release bundle.
#[derive(Clone, Debug)]
pub struct VerifiedManifest {
    pub raw_doc: Dict,
    pub tag: String,
    pub commit: String,
    pub members: BTreeMap<String, (u64, String)>,
}

/// Strictly validate `manifest.json` against schema v2 rules (`tag`, `arch`, `rocm_series`, `dirty=0`, member hashes).
pub fn parse_and_validate_manifest(bytes: &[u8], expected_tag: &str) -> Result<VerifiedManifest, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "manifest.json is not valid UTF-8".to_string())?;
    reject_duplicate_json_keys(text)?;
    let Value::Dict(doc) = pyjson::loads(text).map_err(|e| format!("invalid manifest.json: {e}"))? else {
        return Err("manifest.json must be a JSON object".into());
    };
    if !matches!(doc.get("schema_version"), Some(Value::Int(2))) {
        return Err("unknown release manifest format (expected schema_version 2)".into());
    }
    for (key, expected) in [("tag", expected_tag), ("arch", ARCH), ("rocm_series", ROCM_SERIES)] {
        if doc.get(key).and_then(Value::as_str) != Some(expected) {
            return Err(format!("release manifest {key} mismatch (expected {expected:?})"));
        }
    }
    let commit = doc
        .get("commit")
        .and_then(Value::as_str)
        .filter(|s| is_hex(s, 40))
        .ok_or_else(|| "invalid release manifest commit".to_string())?
        .to_string();
    let Some(Value::Dict(build_info)) = doc.get("build_info") else {
        return Err("release manifest missing build_info".into());
    };
    let dirty_ok = match build_info.get("dirty") {
        Some(Value::Str(s)) => s == "0",
        Some(Value::Int(0)) => true,
        _ => false,
    };
    if !dirty_ok {
        return Err("release manifest build_info.dirty must be 0".into());
    }
    if build_info.get("commit").and_then(Value::as_str) != Some(commit.as_str()) {
        return Err("release manifest build_info.commit differs from manifest commit".into());
    }
    let Some(Value::Dict(raw_members)) = doc.get("members") else {
        return Err("release manifest missing members map".into());
    };
    let mut members = BTreeMap::new();
    for (name, val) in raw_members {
        if name == "manifest.json" || !is_valid_member_name(name) {
            return Err(format!("invalid release manifest member {name:?}"));
        }
        let Value::Dict(entry) = val else {
            return Err(format!("invalid manifest entry for {name}"));
        };
        let size = match entry.get("size") {
            Some(Value::Int(i)) if *i > 0 => *i as u64,
            _ => return Err(format!("invalid size for {name} in release manifest")),
        };
        let sha = entry
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| is_hex(s, 64))
            .ok_or_else(|| format!("invalid SHA-256 for {name} in release manifest"))?
            .to_string();
        members.insert(name.clone(), (size, sha));
    }
    if !members.contains_key("crucible") {
        return Err("release manifest missing crucible binary".into());
    }
    for fam in CORE_FAMILIES {
        let plugin = format!("libcrucible_{fam}.so");
        if !members.contains_key(&plugin) {
            return Err(format!("release manifest missing required plugin {plugin}"));
        }
    }
    Ok(VerifiedManifest { raw_doc: doc, tag: expected_tag.to_string(), commit, members })
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut got = 0;
    while got < buf.len() {
        let n = r.read(&mut buf[got..]).map_err(|e| format!("archive read failed: {e}"))?;
        if n == 0 {
            break;
        }
        got += n;
    }
    Ok(got)
}

fn parse_octal(field: &[u8]) -> Result<u64, String> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..end]).map_err(|_| "non-ASCII octal field in tar header".to_string())?.trim();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|_| format!("invalid octal field {s:?} in tar header"))
}

fn verify_tar_checksum(hdr: &[u8; TAR_BLOCK]) -> Result<(), String> {
    let stored = parse_octal(&hdr[148..156])?;
    let mut sum: u64 = 0;
    for (idx, &b) in hdr.iter().enumerate() {
        if (148..156).contains(&idx) {
            sum += b' ' as u64;
        } else {
            sum += b as u64;
        }
    }
    if sum != stored {
        return Err("invalid tar header checksum".into());
    }
    Ok(())
}

fn cstr_field(field: &[u8]) -> Result<&str, String> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    std::str::from_utf8(&field[..end]).map_err(|_| "non-UTF-8 tar header field".to_string())
}

/// Read a flat USTAR `.tar.gz` release archive in one pass, verifying every entry, padding, trailer, and SHA-256,
/// and extracting binaries directly into the private `0700` `stage_dir`.
pub fn verify_and_extract_bundle(
    archive_path: &Path,
    expected_tag: &str,
    stage_dir: &Path,
) -> Result<VerifiedManifest, String> {
    let file = File::open(archive_path).map_err(|e| format!("open {} failed: {e}", archive_path.display()))?;
    let mut gz = GzDecoder::new(file);
    let mut actual: HashMap<String, (u64, String)> = HashMap::new();
    let mut manifest: Option<VerifiedManifest> = None;
    let mut total_unpacked: u64 = 0;

    loop {
        let mut hdr = [0u8; TAR_BLOCK];
        let n = read_exact_or_eof(&mut gz, &mut hdr)?;
        if n == 0 {
            return Err("truncated release archive (missing end markers)".into());
        }
        if n != TAR_BLOCK {
            return Err("truncated tar header in release archive".into());
        }
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&hdr)?;
        let typeflag = hdr[156];
        if !matches!(typeflag, b'0' | 0) {
            return Err(format!("non-regular archive member rejected (typeflag {typeflag})"));
        }
        if !cstr_field(&hdr[157..257])?.is_empty() {
            return Err("linked archive member rejected".into());
        }
        if !cstr_field(&hdr[345..500])?.is_empty() {
            return Err("nested path prefix in archive member rejected".into());
        }
        let name = cstr_field(&hdr[0..100])?;
        if !is_valid_member_name(name) {
            return Err(format!("unexpected or unsafe archive member {name:?}"));
        }
        let size = parse_octal(&hdr[124..136])?;
        if size == 0 {
            return Err(format!("empty archive member {name:?}"));
        }
        total_unpacked = total_unpacked.saturating_add(size);
        if total_unpacked > MAX_UNPACKED_BYTES || (name == "manifest.json" && size > MAX_MANIFEST_BYTES) {
            return Err(format!("archive member {name:?} exceeds size limit"));
        }
        if name == "manifest.json" {
            if manifest.is_some() {
                return Err("duplicate manifest.json in release archive".into());
            }
            let mut mbytes = vec![0u8; size as usize];
            if read_exact_or_eof(&mut gz, &mut mbytes)? != mbytes.len() {
                return Err("truncated manifest.json in release archive".into());
            }
            manifest = Some(parse_and_validate_manifest(&mbytes, expected_tag)?);
        } else {
            if actual.contains_key(name) {
                return Err(format!("duplicate archive member {name:?}"));
            }
            let dest = stage_dir.join(name);
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW)
                .mode(0o755)
                .open(&dest)
                .map_err(|e| format!("create staged {} failed: {e}", dest.display()))?;
            let mut hasher = Sha256::new();
            let mut rem = size;
            let mut buf = vec![0u8; 256 * 1024];
            while rem > 0 {
                let want = (rem as usize).min(buf.len());
                let got = read_exact_or_eof(&mut gz, &mut buf[..want])?;
                if got != want {
                    return Err(format!("truncated archive payload for {name}"));
                }
                hasher.update(&buf[..got]);
                out.write_all(&buf[..got]).map_err(|e| format!("write staged {name} failed: {e}"))?;
                rem -= got as u64;
            }
            out.flush().map_err(|e| format!("flush staged {name} failed: {e}"))?;
            let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(0o755));
            actual.insert(name.to_string(), (size, hex_digest(&hasher.finalize())));
        }

        let pad = (TAR_BLOCK - (size as usize % TAR_BLOCK)) % TAR_BLOCK;
        if pad > 0 {
            let mut pad_buf = [0u8; TAR_BLOCK];
            if read_exact_or_eof(&mut gz, &mut pad_buf[..pad])? != pad {
                return Err(format!("truncated padding after {name}"));
            }
            if pad_buf[..pad].iter().any(|&b| b != 0) {
                return Err(format!("invalid non-zero padding after {name}"));
            }
        }
    }

    // Consume trailing zero blocks and verify gzip trailer CRC/ISIZE cleanly.
    let mut tail = Vec::new();
    std::io::Read::by_ref(&mut gz)
        .take((TAR_RECORDSIZE + 1025) as u64)
        .read_to_end(&mut tail)
        .map_err(|e| format!("corrupt release archive trailer: {e}"))?;
    let total_tail = TAR_BLOCK + tail.len();
    if total_tail < 1024
        || !total_tail.is_multiple_of(TAR_BLOCK)
        || total_tail > TAR_RECORDSIZE + TAR_BLOCK
        || tail.iter().any(|&b| b != 0)
    {
        return Err("unexpected trailing data or invalid end of release archive".into());
    }

    let manifest = manifest.ok_or_else(|| "release archive missing manifest.json".to_string())?;
    if actual.len() != manifest.members.len() {
        return Err("release archive member set does not match manifest.json".into());
    }
    for (name, expected) in &manifest.members {
        match actual.get(name) {
            Some(got) if got == expected => {}
            _ => return Err(format!("size or SHA-256 of {name} does not match manifest.json")),
        }
    }
    Ok(manifest)
}

/// Detected layout of the currently running `crucible` installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstallLayout {
    SourceCheckout { exe_path: PathBuf },
    Bundle {
        bin_path: PathBuf,
        plugin_dir: PathBuf,
        release_record: Option<PathBuf>,
    },
}

/// Inspect `exe_path` to determine whether it is a source-tree dev build or an updatable bundle installation.
pub fn detect_install_layout(exe_path: &Path) -> Result<InstallLayout, String> {
    let meta = fs::symlink_metadata(exe_path)
        .map_err(|e| format!("cannot inspect executable {}: {e}", exe_path.display()))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(format!("refusing to update through symlink or non-file {}", exe_path.display()));
    }
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| format!("executable {} has no parent directory", exe_path.display()))?;

    // Cargo dev/release output under `<repo>/rust/target/...`.
    let path_str = exe_path.to_string_lossy();
    if path_str.contains("/rust/target/") || path_str.contains("/rust/target-asan/") {
        return Ok(InstallLayout::SourceCheckout { exe_path: exe_path.to_path_buf() });
    }

    // Check bundle layouts.
    let fhs_lib = exe_dir.parent().map(|p| p.join("lib/crucible"));
    if let Some(ref lib) = fhs_lib {
        if lib.is_dir() && !lib.is_symlink() {
            return Ok(InstallLayout::Bundle {
                bin_path: exe_path.to_path_buf(),
                plugin_dir: lib.clone(),
                release_record: None,
            });
        }
    }

    let sibling_lib = exe_dir.join("lib");
    let release_json = exe_dir.join("engine/release.json");
    let has_bundle_plugins = CORE_FAMILIES.iter().any(|f| sibling_lib.join(format!("libcrucible_{f}.so")).is_file());
    let has_flat_plugins = CORE_FAMILIES.iter().any(|f| exe_dir.join(format!("libcrucible_{f}.so")).is_file());

    // Source checkout `<repo>/build/crucible` without a bundle record or bundled plugins.
    if exe_dir.file_name().and_then(|n| n.to_str()) == Some("build") {
        if let Some(repo) = exe_dir.parent() {
            if repo.join(".git").exists() && !release_json.is_file() && !has_bundle_plugins {
                return Ok(InstallLayout::SourceCheckout { exe_path: exe_path.to_path_buf() });
            }
        }
    }

    if has_flat_plugins && !sibling_lib.is_dir() {
        return Ok(InstallLayout::Bundle {
            bin_path: exe_path.to_path_buf(),
            plugin_dir: exe_dir.to_path_buf(),
            release_record: None,
        });
    }

    let record = release_json.is_file().then_some(release_json);
    Ok(InstallLayout::Bundle {
        bin_path: exe_path.to_path_buf(),
        plugin_dir: sibling_lib,
        release_record: record,
    })
}

/// Optional post-swap verification hook injected by tests.
pub type PostSwapHook = Box<dyn Fn(&Path, &Path) -> Result<(), String>>;

/// Configuration for executing a native self-update (fully injectable for mock-HTTP tests).
pub struct UpdateConfig {
    pub api_url: String,
    pub release_base: String,
    pub installed_version: String,
    pub exe_path: PathBuf,
    pub allow_insecure_local: bool,
    pub free_space_override: Option<u64>,
    pub progress_tty_override: Option<bool>,
    pub check_only: bool,
    pub yes: bool,
    pub target_tag: Option<String>,
    pub post_swap_hook: Option<PostSwapHook>,
}

impl UpdateConfig {
    pub fn from_env(check_only: bool, yes: bool, target_tag: Option<String>) -> Result<Self, String> {
        let exe_path = std::env::current_exe().map_err(|e| format!("cannot locate current executable: {e}"))?;
        let release_base = std::env::var("CRUCIBLE_RELEASE_BASE")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_RELEASE_DOWNLOAD_BASE.into());
        Ok(Self {
            api_url: DEFAULT_RELEASES_API_URL.into(),
            release_base,
            installed_version: crate::version::binary_version(),
            exe_path,
            allow_insecure_local: false,
            free_space_override: None,
            progress_tty_override: None,
            check_only,
            yes,
            target_tag,
            post_swap_hook: None,
        })
    }
}

fn run_binary_self_test(bin_path: &Path, plugin_dir: &Path, expected_tag: &str) -> Result<(), String> {
    let want_ver = expected_tag.strip_prefix('v').unwrap_or(expected_tag);
    let ver_out = Command::new(bin_path)
        .arg("--version")
        .env("CRUCIBLE_NO_UPDATE_CHECK", "1")
        .output()
        .map_err(|e| format!("self-test '{} --version' failed to run: {e}", bin_path.display()))?;
    if !ver_out.status.success() {
        return Err(format!("self-test '{} --version' exited {}", bin_path.display(), ver_out.status));
    }
    let ver_stdout = String::from_utf8_lossy(&ver_out.stdout);
    if !ver_stdout.contains(want_ver) {
        return Err(format!(
            "self-test version mismatch: expected {want_ver:?}, got {:?}",
            ver_stdout.trim()
        ));
    }
    let chk_out = Command::new(bin_path)
        .args(["setup", "--check"])
        .env("CRUCIBLE_PLUGIN_DIR", plugin_dir)
        .env("CRUCIBLE_NO_UPDATE_CHECK", "1")
        .output()
        .map_err(|e| format!("self-test '{} setup --check' failed to run: {e}", bin_path.display()))?;
    if !chk_out.status.success() {
        return Err(format!(
            "self-test '{} setup --check' exited {}: {}",
            bin_path.display(),
            chk_out.status,
            String::from_utf8_lossy(&chk_out.stderr).trim()
        ));
    }
    Ok(())
}

fn prev_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".prev");
    path.with_file_name(name)
}

fn replace_file_atomic(src: &Path, dst: &Path) -> Result<(), String> {
    if fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    // Cross-device fallback (e.g. plugin_dir on a separate mount): copy to sibling temp in dst's dir, then rename.
    let parent = dst.parent().ok_or_else(|| format!("destination {} has no parent", dst.display()))?;
    let tmp = parent.join(format!(
        ".{}.new.{}",
        dst.file_name().and_then(|s| s.to_str()).unwrap_or("crucible"),
        std::process::id()
    ));
    let _ = fs::remove_file(&tmp);
    fs::copy(src, &tmp).map_err(|e| format!("copy {} -> {} failed: {e}", src.display(), tmp.display()))?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755));
    fs::rename(&tmp, dst).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {} failed: {e}", tmp.display(), dst.display())
    })?;
    let _ = fs::remove_file(src);
    Ok(())
}

fn rollback_files(backups: &[(PathBuf, PathBuf)], created: &[PathBuf], log: &mut dyn FnMut(&str)) {
    for path in created {
        let _ = fs::remove_file(path);
    }
    for (live, bak) in backups.iter().rev() {
        if bak.exists() {
            if let Err(e) = replace_file_atomic(bak, live) {
                log(&format!("crucible update: rollback error restoring {}: {e}", live.display()));
            }
        }
    }
}

fn say_line<W: Write>(writer: &mut W, line: &str) {
    let _ = writeln!(writer, "{line}");
    let _ = writer.flush();
}

/// Execute `crucible update` with injectable reader/writer for tests.
pub fn execute_update<R: BufRead, W: Write>(
    cfg: &UpdateConfig,
    is_tty: bool,
    reader: &mut R,
    writer: &mut W,
) -> i32 {
    let installed_ver = SemVer::parse(&cfg.installed_version);
    let installed_tag = installed_ver
        .map(SemVer::tag_string)
        .unwrap_or_else(|| cfg.installed_version.clone());

    if let Some(ref tag) = cfg.target_tag {
        if !is_valid_release_tag(tag) {
            say_line(writer, &format!("crucible update: invalid release tag {tag:?} (expected vX.Y.Z)"));
            return EXIT_USAGE;
        }
    }

    if cfg.check_only {
        let latest = match update_check::fetch_latest_release(
            &cfg.api_url,
            Duration::from_secs(10),
            cfg.allow_insecure_local,
        ) {
            Ok(info) => info,
            Err(err) => {
                say_line(writer, &format!("crucible update: {err}"));
                return EXIT_FAILED;
            }
        };
        let status = match installed_ver {
            Some(cur) if latest.version > cur => "update available",
            Some(_) => "up to date",
            None => "unknown installed version",
        };
        say_line(writer, &format!("Installed: {installed_tag}"));
        say_line(writer, &format!("Latest:    {} ({status})", latest.tag));
        say_line(writer, &format!("Release:   {}", latest.html_url));
        return EXIT_OK;
    }

    let layout = match detect_install_layout(&cfg.exe_path) {
        Ok(l) => l,
        Err(err) => {
            say_line(writer, &format!("crucible update: {err}"));
            return EXIT_FAILED;
        }
    };
    let (bin_path, plugin_dir, release_record) = match layout {
        InstallLayout::SourceCheckout { exe_path } => {
            say_line(
                writer,
                &format!(
                    "This binary is a source-tree build ({}). Run 'git pull && make update' to update a source checkout.",
                    exe_path.display()
                ),
            );
            return EXIT_FAILED;
        }
        InstallLayout::Bundle { bin_path, plugin_dir, release_record } => (bin_path, plugin_dir, release_record),
    };

    let target_tag = match &cfg.target_tag {
        Some(tag) => tag.clone(),
        None => match update_check::fetch_latest_release(
            &cfg.api_url,
            Duration::from_secs(10),
            cfg.allow_insecure_local,
        ) {
            Ok(info) => {
                if installed_ver.is_some_and(|cur| info.version <= cur) {
                    say_line(writer, &format!("Crucible is up to date ({installed_tag})."));
                    return EXIT_OK;
                }
                info.tag
            }
            Err(err) => {
                say_line(writer, &format!("crucible update: {err}"));
                return EXIT_FAILED;
            }
        },
    };

    if !cfg.yes {
        if !is_tty {
            say_line(writer, "crucible update: confirmation requires a terminal. Pass --yes to update without prompting.");
            return EXIT_USAGE;
        }
        let _ = write!(writer, "Update Crucible from {installed_tag} to {target_tag}? [y/N] ");
        let _ = writer.flush();
        let mut line = String::new();
        let _ = std::io::Read::by_ref(reader).take(64).read_line(&mut line);
        if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            say_line(writer, "Stopped. Nothing was changed.");
            return EXIT_OK;
        }
    }

    let bin_dir = bin_path.parent().unwrap_or_else(|| Path::new("."));
    if plugin_dir.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        say_line(writer, &format!("crucible update: refusing symlinked plugin folder {}", plugin_dir.display()));
        return EXIT_FAILED;
    }

    // Acquire non-blocking lock in bin_dir so concurrent updates cannot collide.
    let lock_path = bin_dir.join(".crucible-update.lock");
    let lock_file = match OpenOptions::new().read(true).write(true).create(true).truncate(false).mode(0o600).open(&lock_path) {
        Ok(f) => f,
        Err(e) => {
            say_line(writer, &format!("crucible update: cannot open lock file in {}: {e}", bin_dir.display()));
            return EXIT_FAILED;
        }
    };
    // SAFETY: flock on an open regular file descriptor owned by `lock_file`.
    if unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        say_line(writer, "crucible update: another update is already running. Nothing was changed.");
        return EXIT_FAILED;
    }

    // Pre-download statvfs space check (fail closed before downloading).
    if let Err(err) = hf_hub::check_download_space(bin_dir, 0, MIN_UPDATE_FREE_BYTES, cfg.free_space_override) {
        say_line(writer, &format!("crucible update: {err}"));
        return EXIT_FAILED;
    }

    let stage_dir = bin_dir.join(format!(".crucible-update-{}.tmp", std::process::id()));
    let _ = fs::remove_dir_all(&stage_dir);
    if let Err(e) = fs::create_dir(&stage_dir) {
        say_line(writer, &format!("crucible update: cannot create staging directory {}: {e}", stage_dir.display()));
        return EXIT_FAILED;
    }
    let _ = fs::set_permissions(&stage_dir, fs::Permissions::from_mode(0o700));

    let mut say = |line: &str| say_line(writer, line);
    let res = stage_and_swap(
        cfg,
        &target_tag,
        &stage_dir,
        &bin_path,
        &plugin_dir,
        release_record.as_deref(),
        &mut say,
    );
    let _ = fs::remove_dir_all(&stage_dir);
    let _ = fs::remove_file(&lock_path);
    drop(lock_file);
    res
}

#[allow(clippy::too_many_arguments)]
fn stage_and_swap(
    cfg: &UpdateConfig,
    target_tag: &str,
    stage_dir: &Path,
    bin_path: &Path,
    plugin_dir: &Path,
    release_record: Option<&Path>,
    say: &mut dyn FnMut(&str),
) -> i32 {
    let base = cfg.release_base.trim_end_matches('/');
    let tag_base = if base.ends_with(target_tag) {
        base.to_string()
    } else {
        format!("{base}/{target_tag}")
    };
    let archive_name = asset_name(target_tag);
    let sums_url = format!("{tag_base}/SHA256SUMS");
    let archive_url = format!("{tag_base}/{archive_name}");

    let meta_agent = build_metadata_agent(cfg.allow_insecure_local);
    let dl_agent = build_agent(cfg.allow_insecure_local);

    say(&format!("Downloading Crucible {target_tag} ({archive_name})..."));
    let sums_bytes = match get_bytes(&meta_agent, &sums_url, MAX_SUMS_BYTES, None, None, cfg.allow_insecure_local) {
        Ok(b) => b,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };
    let expected_sha = match parse_sums(&sums_bytes, &archive_name) {
        Ok(h) => h,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };

    let archive_path = stage_dir.join(&archive_name);
    let mut archive_file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(0o600)
        .open(&archive_path)
    {
        Ok(f) => f,
        Err(e) => {
            say(&format!("crucible update: cannot create {}: {e}", archive_path.display()));
            return EXIT_FAILED;
        }
    };
    let mut progress = DownloadProgress::new(1, 0, 0, cfg.progress_tty_override);
    let mut dl_bytes = 0u64;
    let dl_res = {
        let mut on_bytes = |delta: u64| {
            dl_bytes = dl_bytes.saturating_add(delta);
            progress.on_chunk(1, &archive_name, dl_bytes, dl_bytes, delta, say);
        };
        stream_to_writer_with(
            &dl_agent,
            &archive_url,
            MAX_ARCHIVE_BYTES,
            None,
            None,
            cfg.allow_insecure_local,
            &mut archive_file,
            TransferHooks { limit_rate_bps: None, on_bytes: Some(&mut on_bytes) },
        )
    };
    if let Err(e) = dl_res {
        progress.abort_line();
        say(&format!("crucible update: {e}"));
        return EXIT_FAILED;
    }
    if let Err(e) = archive_file.flush() {
        say(&format!("crucible update: flush failed: {e}"));
        return EXIT_FAILED;
    }
    drop(archive_file);
    progress.finish_file(1, &archive_name, dl_bytes, false, say);

    // Verify archive SHA-256 against SHA256SUMS.
    let got_sha = match sha256_file(&archive_path) {
        Ok(h) => h,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };
    if got_sha != expected_sha {
        say(&format!("crucible update: SHA-256 mismatch for {archive_name} (expected {expected_sha}, got {got_sha})"));
        return EXIT_FAILED;
    }

    // Verify flat USTAR archive, manifest.json, and all member sizes & SHA-256 hashes.
    let extract_dir = stage_dir.join("files");
    if let Err(e) = fs::create_dir(&extract_dir) {
        say(&format!("crucible update: mkdir failed: {e}"));
        return EXIT_FAILED;
    }
    let _ = fs::set_permissions(&extract_dir, fs::Permissions::from_mode(0o700));
    let manifest = match verify_and_extract_bundle(&archive_path, target_tag, &extract_dir) {
        Ok(m) => m,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };
    say(&format!("Verified {archive_name} (server + {} plugins).", manifest.members.len() - 1));

    // Pre-swap self-test on staged binaries BEFORE touching the live installation.
    let staged_bin = extract_dir.join("crucible");
    if let Err(e) = run_binary_self_test(&staged_bin, &extract_dir, target_tag) {
        say(&format!("crucible update: staged self-test failed (live installation untouched): {e}"));
        return EXIT_FAILED;
    }

    if let Err(e) = fs::create_dir_all(plugin_dir) {
        say(&format!("crucible update: cannot create plugin directory {}: {e}", plugin_dir.display()));
        return EXIT_FAILED;
    }

    // Atomic backup (.prev) and swap of binary + all plugins (+ optional release.json).
    let mut backups: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut created: Vec<PathBuf> = Vec::new();

    let mut swap_one = |src: &Path, dst: &Path| -> Result<(), String> {
        if dst.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!("refusing to replace symlink {}", dst.display()));
        }
        if dst.exists() {
            let bak = prev_path(dst);
            if bak.symlink_metadata().is_ok() {
                let _ = fs::remove_file(&bak);
            }
            fs::rename(dst, &bak).map_err(|e| format!("backup {} -> {} failed: {e}", dst.display(), bak.display()))?;
            backups.push((dst.to_path_buf(), bak));
        } else {
            created.push(dst.to_path_buf());
        }
        replace_file_atomic(src, dst)
    };

    let swap_res: Result<(), String> = (|| {
        swap_one(&staged_bin, bin_path)?;
        for name in manifest.members.keys() {
            if name == "crucible" {
                continue;
            }
            swap_one(&extract_dir.join(name), &plugin_dir.join(name))?;
        }
        if let Some(rec_path) = release_record {
            let mut rec = manifest.raw_doc.clone();
            rec.insert("format".into(), Value::Int(2));
            rec.insert("asset".into(), Value::str(&archive_name));
            let rec_stage = stage_dir.join("release.json");
            fs::write(&rec_stage, format!("{}\n", pyjson::dumps(&Value::Dict(rec))))
                .map_err(|e| format!("write staged release.json failed: {e}"))?;
            let _ = fs::set_permissions(&rec_stage, fs::Permissions::from_mode(0o644));
            swap_one(&rec_stage, rec_path)?;
        }
        Ok(())
    })();

    if let Err(e) = swap_res {
        say(&format!("crucible update: swap failed ({e}); rolling back..."));
        rollback_files(&backups, &created, say);
        return EXIT_ROLLED_BACK;
    }

    // Post-swap verification; roll back automatically from .prev on failure.
    let verify_res = match &cfg.post_swap_hook {
        Some(hook) => hook(bin_path, plugin_dir),
        None => run_binary_self_test(bin_path, plugin_dir, target_tag),
    };
    if let Err(e) = verify_res {
        say(&format!("crucible update: post-swap verification failed ({e}); rolling back to previous version..."));
        rollback_files(&backups, &created, say);
        return EXIT_ROLLED_BACK;
    }

    say(&format!("Updated Crucible to {target_tag}. Previous binaries saved with .prev suffix."));
    EXIT_OK
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {} failed: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex_digest(&h.finalize()))
}

/// CLI entrypoint for `crucible update [--check] [--yes] [--tag vX.Y.Z]`.
pub fn run_update(args: &[String]) -> i32 {
    let mut check_only = false;
    let mut yes = false;
    let mut target_tag: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible update [--check] [--yes] [--tag vX.Y.Z]\n\
                     \n\
                     Check GitHub for a newer Crucible release or update a bundle installation in place."
                );
                return EXIT_OK;
            }
            "--check" => check_only = true,
            "--yes" | "-y" => yes = true,
            "--tag" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible update: --tag requires a release tag such as v0.45.0");
                    return EXIT_USAGE;
                };
                target_tag = Some(v.clone());
                i += 1;
            }
            other => {
                eprintln!("crucible update: unknown option {other:?}");
                return EXIT_USAGE;
            }
        }
        i += 1;
    }
    let cfg = match UpdateConfig::from_env(check_only, yes, target_tag) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("crucible update: {e}");
            return EXIT_FAILED;
        }
    };
    let is_tty = update_check::stdin_stderr_are_tty();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stderr = std::io::stderr();
    let mut writer = stderr.lock();
    execute_update(&cfg, is_tty, &mut reader, &mut writer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::sync::Arc;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("crucible-selfupd-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn tar_header(name: &str, size: u64, typeflag: u8, linkname: &str) -> [u8; TAR_BLOCK] {
        let mut hdr = [0u8; TAR_BLOCK];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[100..108].copy_from_slice(b"0000755\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let sz = format!("{size:011o}\0");
        hdr[124..136].copy_from_slice(sz.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = typeflag;
        hdr[157..157 + linkname.len()].copy_from_slice(linkname.as_bytes());
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let sum: u64 = hdr.iter().map(|&b| b as u64).sum();
        let cks = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(cks.as_bytes());
        hdr
    }

    fn build_tar_gz(entries: &[(&str, &[u8], u8, &str)], extra_tail: &[u8]) -> Vec<u8> {
        let mut tar = Vec::new();
        for &(name, data, tf, link) in entries {
            tar.extend_from_slice(&tar_header(name, data.len() as u64, tf, link));
            tar.extend_from_slice(data);
            let pad = (TAR_BLOCK - (data.len() % TAR_BLOCK)) % TAR_BLOCK;
            tar.extend(std::iter::repeat_n(0u8, pad));
        }
        tar.extend(std::iter::repeat_n(0u8, 1024));
        tar.extend_from_slice(extra_tail);
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&tar).unwrap();
        enc.finish().unwrap()
    }

    fn make_fake_bundle(tag: &str, ver_script: &str, dirty: &str) -> (Vec<u8>, String) {
        let commit = "b".repeat(40);
        let bin_bytes = ver_script.as_bytes().to_vec();
        let mut payloads: Vec<(String, Vec<u8>)> = vec![("crucible".into(), bin_bytes)];
        for fam in CORE_FAMILIES {
            payloads.push((format!("libcrucible_{fam}.so"), format!("plugin-{fam}-{tag}\n").into_bytes()));
        }
        let mut members = Dict::new();
        for (name, data) in &payloads {
            let mut entry = Dict::new();
            entry.insert("size".into(), Value::Int(data.len() as i64));
            entry.insert("sha256".into(), Value::str(hex_digest(&Sha256::digest(data))));
            members.insert(name.clone(), Value::Dict(entry));
        }
        let mut build_info = Dict::new();
        build_info.insert("commit".into(), Value::str(&commit));
        build_info.insert("dirty".into(), Value::str(dirty));
        let mut manifest = Dict::new();
        manifest.insert("schema_version".into(), Value::Int(2));
        manifest.insert("tag".into(), Value::str(tag));
        manifest.insert("commit".into(), Value::str(&commit));
        manifest.insert("arch".into(), Value::str(ARCH));
        manifest.insert("rocm_series".into(), Value::str(ROCM_SERIES));
        manifest.insert("build_info".into(), Value::Dict(build_info));
        manifest.insert("members".into(), Value::Dict(members));
        let manifest_bytes = pyjson::dumps(&Value::Dict(manifest)).into_bytes();

        let mut tar_entries: Vec<(&str, &[u8], u8, &str)> = Vec::new();
        for (name, data) in &payloads {
            tar_entries.push((name.as_str(), data.as_slice(), b'0', ""));
        }
        tar_entries.push(("manifest.json", &manifest_bytes, b'0', ""));
        let gz = build_tar_gz(&tar_entries, &[]);
        let sums = format!("{}  {}\n", hex_digest(&Sha256::digest(&gz)), asset_name(tag));
        (gz, sums)
    }

    fn spawn_mock_http(routes: HashMap<String, Vec<u8>>, max_reqs: usize) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let routes = Arc::new(routes);
        let handle = std::thread::spawn(move || {
            for _ in 0..max_reqs {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
                if let Some(body) = routes.get(path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(body);
                } else {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });
        (format!("http://127.0.0.1:{port}"), handle)
    }

    fn write_exec(path: &Path, content: &str) {
        fs::write(path, content).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn verify_bundle_rejects_traversal_symlinks_dirty_and_duplicate_json_keys() {
        let dir = temp_dir("sec");
        // Path traversal member
        let bad_trav = dir.join("trav.tar.gz");
        fs::write(&bad_trav, build_tar_gz(&[("../evil", b"x", b'0', "")], &[])).unwrap();
        assert!(verify_and_extract_bundle(&bad_trav, "v0.45.0", &dir.join("s1")).is_err());

        // Symlink member
        let bad_sym = dir.join("sym.tar.gz");
        fs::write(&bad_sym, build_tar_gz(&[("crucible", b"", b'2', "/etc/passwd")], &[])).unwrap();
        let s2 = dir.join("s2");
        fs::create_dir_all(&s2).unwrap();
        assert!(verify_and_extract_bundle(&bad_sym, "v0.45.0", &s2).is_err());

        // Dirty build_info
        let (dirty_gz, _) = make_fake_bundle("v0.45.0", "#!/bin/sh\necho 0.45.0\n", "1");
        let bad_dirty = dir.join("dirty.tar.gz");
        fs::write(&bad_dirty, dirty_gz).unwrap();
        let s3 = dir.join("s3");
        fs::create_dir_all(&s3).unwrap();
        assert!(verify_and_extract_bundle(&bad_dirty, "v0.45.0", &s3).unwrap_err().contains("dirty"));

        // Duplicate JSON keys in manifest
        assert!(reject_duplicate_json_keys(r#"{"a":1,"a":2}"#).is_err());
        assert!(reject_duplicate_json_keys(r#"{"a":1,"b":{"a":2}}"#).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn self_update_valid_swap_bad_sha_refusal_and_automatic_rollback() {
        let dir = temp_dir("e2e");
        let build = dir.join("build");
        let lib = build.join("lib");
        fs::create_dir_all(&lib).unwrap();

        let old_script = "#!/bin/sh\necho 'crucible 0.44.33'\n";
        let new_script = "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'crucible 0.45.0'; exit 0; fi\nexit 0\n";
        let bin = build.join("crucible");
        write_exec(&bin, old_script);
        for fam in CORE_FAMILIES {
            write_exec(&lib.join(format!("libcrucible_{fam}.so")), &format!("old-{fam}\n"));
        }

        let (gz, sums) = make_fake_bundle("v0.45.0", new_script, "0");
        let api_json = r#"{"tag_name":"v0.45.0","html_url":"https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.45.0"}"#;

        // 1. --check prints latest version cleanly.
        let mut routes = HashMap::new();
        routes.insert("/api/latest".into(), api_json.as_bytes().to_vec());
        let (base, h) = spawn_mock_http(routes, 1);
        let cfg_chk = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: true,
            yes: false,
            target_tag: None,
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_chk, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_OK);
        let _ = h.join();
        let txt = String::from_utf8(out).unwrap();
        assert!(txt.contains("v0.44.33") && txt.contains("v0.45.0") && txt.contains("update available"), "{txt}");

        // 2. Bad SHA256SUMS fails BEFORE touching live binary!
        let mut bad_routes = HashMap::new();
        bad_routes.insert("/dl/v0.45.0/SHA256SUMS".into(), format!("{}  {}\n", "0".repeat(64), asset_name("v0.45.0")).into_bytes());
        bad_routes.insert(format!("/dl/v0.45.0/{}", asset_name("v0.45.0")), gz.clone());
        let (base, h) = spawn_mock_http(bad_routes, 2);
        let cfg_bad = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.45.0".into()),
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_bad, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_FAILED);
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), old_script);

        // 3. Failed post-swap verification rolls back automatically from .prev!
        let mut good_routes = HashMap::new();
        good_routes.insert("/dl/v0.45.0/SHA256SUMS".into(), sums.as_bytes().to_vec());
        good_routes.insert(format!("/dl/v0.45.0/{}", asset_name("v0.45.0")), gz.clone());
        let (base, h) = spawn_mock_http(good_routes.clone(), 2);
        let cfg_rb = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.45.0".into()),
            post_swap_hook: Some(Box::new(|_, _| Err("simulated post-swap failure".into()))),
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_rb, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_ROLLED_BACK);
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), old_script);
        assert_eq!(fs::read_to_string(lib.join("libcrucible_qwen4.so")).unwrap(), "old-qwen4\n");

        // 4. Valid bundle update swaps binary + all 5 plugins and keeps .prev backups!
        let (base, h) = spawn_mock_http(good_routes, 2);
        let cfg_ok = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.45.0".into()),
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_ok, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_OK);
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), new_script);
        assert_eq!(fs::read_to_string(prev_path(&bin)).unwrap(), old_script);
        assert_eq!(fs::read_to_string(lib.join("libcrucible_qwen4.so")).unwrap(), "plugin-qwen4-v0.45.0\n");

        // 5. Source-tree dev build refuses in-place overwrite with clear hint.
        let dev_bin = dir.join("rust/target/release/crucible");
        fs::create_dir_all(dev_bin.parent().unwrap()).unwrap();
        write_exec(&dev_bin, old_script);
        assert!(matches!(detect_install_layout(&dev_bin).unwrap(), InstallLayout::SourceCheckout { .. }));

        let _ = fs::remove_dir_all(&dir);
    }
}
