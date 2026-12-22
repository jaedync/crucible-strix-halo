//! `crucible api-key`: make, check or rotate the API key file. No model, no engine, no Python and no service.
//!
//! tools/crucible_cli/api_key_cmd.py is the same command for a checkout with no binary: the same rules and the same
//! text (tests/test_api_key_command.py runs both). The key text never goes to stdout, stderr or an error.
use super::api_key::{read_key_at, strerror};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use ring::rand::{SecureRandom, SystemRandom};
use std::ffi::{CString, OsStr};
use std::fs::File;
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

const USAGE: &str = "usage: crucible api-key [--path PATH] [--force]\n\
\n\
Make the API key file for --api-key-file: one random key, mode 0600, in a folder with mode 0700.\n\
A valid file stays as it is. The command prints the path and never the key.\n\
\n\
options:\n  \
--path PATH  the key file (default: $XDG_CONFIG_HOME/crucible/api-key or ~/.config/crucible/api-key)\n  \
--force      replace the key in an existing file with a new one";
const DIR_FLAGS: libc::c_int = libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC;

/// What the command did with the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Made,
    Kept,
    Rotated,
}

/// The default key file, with no "." or ".." name. A relative XDG_CONFIG_HOME is not valid (XDG spec) and is ignored.
pub fn default_path(xdg: Option<&OsStr>, home: Option<&OsStr>) -> Option<PathBuf> {
    let absolute = |v: Option<&OsStr>| v.map(PathBuf::from).filter(|p| p.is_absolute());
    let base = absolute(xdg).or_else(|| absolute(home).map(|h| h.join(".config")))?;
    Some(plain(&base.join("crucible/api-key")))
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn c_name(name: &OsStr) -> Result<CString, String> {
    CString::new(name.as_bytes()).map_err(|_| "The path of the API key file has a null byte.".to_string())
}

fn stat_at(dir: &OwnedFd, name: &CString) -> Result<libc::stat, i32> {
    // SAFETY: a zeroed stat buffer; dir is open and name is a valid C string.
    let mut info: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: as above; info is a valid out pointer.
    match unsafe { libc::fstatat(dir.as_raw_fd(), name.as_ptr(), &mut info, libc::AT_SYMLINK_NOFOLLOW) } {
        0 => Ok(info),
        _ => Err(errno()),
    }
}

fn open_at(dir: &OwnedFd, name: &CString, flags: libc::c_int, mode: libc::c_uint) -> Result<OwnedFd, i32> {
    // SAFETY: dir is open and name is a valid C string. The new descriptor is owned by the result.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags, mode) };
    if fd < 0 {
        return Err(errno());
    }
    // SAFETY: fd is a new open descriptor that nothing else owns.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// A link that only root can change, such as /home -> /var/home of an OSTree system.
fn is_system_link(dir: &OwnedFd, link: &libc::stat) -> bool {
    let dot = c".".to_owned();
    link.st_uid == 0 && stat_at(dir, &dot).is_ok_and(|d| d.st_uid == 0 && d.st_mode & 0o022 == 0)
}

/// Open FOLDER (absolute, with no ".." name) one name at a time from "/", and make each missing name with mode 0700. A link is refused, so no other
/// folder can take the place of a parent between the check and the write.
fn open_folder(folder: &Path) -> Result<OwnedFd, String> {
    let root = c"/";
    // SAFETY: a constant C string; the descriptor is owned by the result.
    let fd = unsafe { libc::open(root.as_ptr(), DIR_FLAGS) };
    if fd < 0 {
        return Err(format!("Cannot open /: {}.", strerror(errno())));
    }
    // SAFETY: fd is a new open descriptor that nothing else owns.
    let mut at = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut shown = PathBuf::from("/");
    for part in folder.components() {
        let name = match part {
            Component::Normal(name) => name,
            Component::RootDir | Component::CurDir => continue,
            _ => return Err(format!("The folder {} has a \"..\" name. Use a path without it.", folder.display())),
        };
        shown.push(name);
        let name = c_name(name)?;
        let nofollow = DIR_FLAGS | libc::O_NOFOLLOW;
        let mut next = open_at(&at, &name, nofollow, 0);
        if matches!(next, Err(libc::ENOENT)) {
            // SAFETY: at is open and name is a valid C string.
            if unsafe { libc::mkdirat(at.as_raw_fd(), name.as_ptr(), 0o700) } != 0 && errno() != libc::EEXIST {
                return Err(format!("Cannot make the folder {}: {}.", shown.display(), strerror(errno())));
            }
            next = open_at(&at, &name, nofollow, 0);
        }
        at = match next {
            Ok(fd) => fd,
            Err(code) => match stat_at(&at, &name) {
                Ok(info) if info.st_mode & libc::S_IFMT == libc::S_IFLNK => {
                    if !is_system_link(&at, &info) {
                        return Err(format!(
                            "The folder {} is a symbolic link. Use a path with no links.",
                            shown.display()
                        ));
                    }
                    open_at(&at, &name, DIR_FLAGS, 0)
                        .map_err(|e| format!("Cannot open the folder {}: {}.", shown.display(), strerror(e)))?
                }
                _ => return Err(format!("Cannot open the folder {}: {}.", shown.display(), strerror(code))),
            },
        };
    }
    Ok(at)
}

/// The "crucible" folder of the default path is ours: it gets mode 0700. A folder that the user names stays as it is.
fn tighten_folder(dir: &OwnedFd, folder: &Path, uid: u32) -> Result<(), String> {
    let dot = c".".to_owned();
    let info =
        stat_at(dir, &dot).map_err(|e| format!("Cannot read the folder {}: {}.", folder.display(), strerror(e)))?;
    if info.st_uid != uid {
        return Err(format!("The folder {} belongs to another user.", folder.display()));
    }
    // SAFETY: dir is open and dot is a valid C string.
    if info.st_mode & 0o7777 != 0o700 && unsafe { libc::fchmodat(dir.as_raw_fd(), dot.as_ptr(), 0o700, 0) } != 0 {
        return Err(format!("Cannot set mode 0700 on {}: {}.", folder.display(), strerror(errno())));
    }
    Ok(())
}

fn random_bytes<const N: usize>() -> Result<[u8; N], String> {
    let mut raw = [0u8; N];
    SystemRandom::new().fill(&mut raw).map_err(|_| "Cannot read random bytes from the system.".to_string())?;
    Ok(raw)
}

/// Write a complete new key file next to NAME, then give it the name in one step. A reader sees the old file or the
/// new one, never a part. Without REPLACE an existing name wins: Ok(false).
fn write_key(dir: &OwnedFd, name: &CString, path: &Path, replace: bool) -> Result<bool, String> {
    let tag: String = random_bytes::<8>()?.iter().map(|b| format!("{b:02x}")).collect();
    let tmp = c_name(OsStr::new(&format!(".api-key.{tag}.tmp")))?;
    let fail = |code: i32| format!("Cannot write the API key file {}: {}.", path.display(), strerror(code));
    let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    let fd = open_at(dir, &tmp, flags, 0o600).map_err(fail)?;
    let raw_dir = dir.as_raw_fd();
    let done = (|| {
        // The umask cuts the create mode, so set 0600 exactly.
        // SAFETY: fd is open.
        if unsafe { libc::fchmod(fd.as_raw_fd(), 0o600) } != 0 {
            return Err(fail(errno()));
        }
        let key = URL_SAFE_NO_PAD.encode(random_bytes::<32>()?);
        let mut file = File::from(fd);
        file.write_all(format!("crucible-{key}\n").as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|e| fail(e.raw_os_error().unwrap_or(0)))?;
        let rc = if replace {
            // SAFETY: dir is open and both names are valid C strings.
            unsafe { libc::renameat(raw_dir, tmp.as_ptr(), raw_dir, name.as_ptr()) }
        } else {
            // SAFETY: as above.
            unsafe { libc::linkat(raw_dir, tmp.as_ptr(), raw_dir, name.as_ptr(), 0) }
        };
        match rc {
            0 => Ok(true),
            _ if !replace && errno() == libc::EEXIST => Ok(false),
            _ => Err(fail(errno())),
        }
    })();
    if !(replace && done.is_ok()) {
        // SAFETY: dir is open and tmp is a valid C string. This removes only the file made above.
        unsafe { libc::unlinkat(raw_dir, tmp.as_ptr(), 0) };
    }
    done
}

/// Make, check or rotate the key file PATH (absolute). PRIVATE_FOLDER sets mode 0700 on an existing parent folder.
pub fn ensure(path: &Path, force: bool, private_folder: bool, uid: u32) -> Result<Outcome, String> {
    let (Some(folder), Some(file)) = (path.parent(), path.file_name()) else {
        return Err(format!("{} is not the path of a file.", path.display()));
    };
    let dir = open_folder(folder)?;
    if private_folder {
        tighten_folder(&dir, folder, uid)?;
    }
    let name = c_name(file)?;
    let there = match stat_at(&dir, &name) {
        Ok(info) => Some(info),
        Err(libc::ENOENT) => None,
        Err(code) => return Err(format!("Cannot read the API key file {}: {}.", path.display(), strerror(code))),
    };
    if let Some(info) = &there {
        match info.st_mode & libc::S_IFMT {
            libc::S_IFREG => {}
            libc::S_IFLNK => {
                return Err(format!("The API key file {} is a symbolic link. Use the file itself.", path.display()))
            }
            _ => return Err(format!("The API key file {} is not a regular file.", path.display())),
        }
        if force && info.st_uid != uid {
            return Err(format!("The API key file {} belongs to another user.", path.display()));
        }
    }
    if (there.is_none() || force) && write_key(&dir, &name, path, force)? {
        return Ok(if there.is_some() { Outcome::Rotated } else { Outcome::Made });
    }
    // KEY_RULE in the message names --force. The other problems have their own fix.
    read_key_at(dir.as_raw_fd(), file, path, uid).map(|_| Outcome::Kept)
}

fn shell_word(text: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c);
    if !text.is_empty() && text.chars().all(plain) {
        text.to_string()
    } else {
        format!("'{}'", text.replace('\'', "'\"'\"'"))
    }
}

fn report(path: &Path, outcome: Outcome, is_default: bool) -> String {
    let shown = path.display().to_string();
    let first = match outcome {
        Outcome::Made => format!("Made the API key file {shown} (mode 0600). The key is in that file only."),
        Outcome::Kept => format!("The API key file {shown} is valid. It did not change."),
        Outcome::Rotated => format!(
            "Made a new key in the API key file {shown} (mode 0600). Restart the server: it reads the file at start."
        ),
    };
    let mut out = format!("{first}\nUse it with: ./crucible serve MODEL --api-key-file {}", shell_word(&shown));
    if is_default {
        out.push_str("\nFor ./crucible start and the service: ./crucible setup --api-key");
    }
    out
}

/// The absolute PATH with no "." or ".." name. open_folder refuses links, so the text rule names the same file.
fn plain(path: &Path) -> PathBuf {
    let mut out = PathBuf::from("/");
    for part in path.components() {
        match part {
            Component::Normal(name) => out.push(name),
            Component::ParentDir => {
                out.pop();
            }
            _ => {}
        }
    }
    out
}

fn absolute(path: &Path) -> Result<PathBuf, String> {
    let cwd = if path.is_absolute() {
        PathBuf::new()
    } else {
        std::env::current_dir().map_err(|e| format!("Cannot read the current folder: {e}."))?
    };
    Ok(plain(&cwd.join(path)))
}

/// Entrypoint for `crucible api-key [--path PATH] [--force]`.
pub fn run_api_key(args: &[String]) -> i32 {
    let (mut force, mut given) = (false, None);
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return 0;
            }
            "--force" => force = true,
            "--path" => match it.next() {
                Some(v) => given = Some(v.clone()),
                None => {
                    eprintln!("crucible api-key: --path needs a file path");
                    return 2;
                }
            },
            s if s.starts_with("--path=") => given = Some(s["--path=".len()..].to_string()),
            other => {
                eprintln!("crucible api-key: unknown option {other:?}\n\n{USAGE}");
                return 2;
            }
        }
    }
    if given.as_deref().is_some_and(|p| p.is_empty() || p.ends_with('/')) {
        eprintln!("crucible api-key: --path needs a file path");
        return 2;
    }
    let default = default_path(std::env::var_os("XDG_CONFIG_HOME").as_deref(), std::env::var_os("HOME").as_deref());
    let target = match &given {
        Some(p) => absolute(Path::new(p)),
        None => default.clone().ok_or_else(|| "HOME is not set. Use --path PATH.".to_string()),
    };
    // SAFETY: geteuid has no preconditions.
    let uid = unsafe { libc::geteuid() };
    let done = target.and_then(|path| {
        let is_default = default.as_deref() == Some(path.as_path());
        ensure(&path, force, is_default, uid).map(|outcome| report(&path, outcome, is_default))
    });
    match done {
        Ok(text) => {
            println!("{text}");
            0
        }
        Err(problem) => {
            eprintln!("crucible api-key: {problem}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::api_key::read_key;
    use super::*;
    use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};

    fn uid() -> u32 {
        // SAFETY: geteuid has no preconditions.
        unsafe { libc::geteuid() }
    }

    fn folder(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("crs-key-file-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::canonicalize(d).unwrap()
    }

    fn mode(p: &Path) -> u32 {
        std::fs::metadata(p).unwrap().mode() & 0o777
    }

    #[test]
    fn default_path_follows_xdg_and_ignores_a_relative_value() {
        let home = Some(OsStr::new("/h/u"));
        assert_eq!(default_path(None, home).unwrap(), Path::new("/h/u/.config/crucible/api-key"));
        assert_eq!(default_path(Some(OsStr::new("rel")), home).unwrap(), Path::new("/h/u/.config/crucible/api-key"));
        assert_eq!(default_path(Some(OsStr::new("/x")), home).unwrap(), Path::new("/x/crucible/api-key"));
        assert_eq!(default_path(Some(OsStr::new("/x/b/..")), home).unwrap(), Path::new("/x/crucible/api-key"));
        assert_eq!(
            default_path(None, Some(OsStr::new("/h/./b/.."))).unwrap(),
            Path::new("/h/.config/crucible/api-key")
        );
        assert_eq!(default_path(None, None), None);
    }

    #[test]
    fn makes_a_private_valid_file_then_keeps_it_then_rotates_it() {
        let d = folder("make");
        let path = d.join("a/b/api-key");
        assert_eq!(ensure(&path, false, false, uid()), Ok(Outcome::Made));
        assert_eq!((mode(&path), mode(path.parent().unwrap()), mode(&d.join("a"))), (0o600, 0o700, 0o700));
        let first = std::fs::read(&path).unwrap();
        assert_eq!(first.last(), Some(&b'\n'));
        let key = read_key(&path, uid()).unwrap();
        assert!(!report(&path, Outcome::Made, true).contains(&key));

        assert_eq!(ensure(&path, false, false, uid()), Ok(Outcome::Kept));
        assert!(std::fs::read(&path).unwrap() == first, "a valid file must not change");
        assert_eq!(ensure(&path, true, false, uid()), Ok(Outcome::Rotated));
        assert!(std::fs::read(&path).unwrap() != first, "--force must make a new key");
        assert_eq!(mode(&path), 0o600);
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1, "no temporary file stays");
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_bad_file_is_an_error_until_force() {
        let d = folder("bad");
        let path = d.join("api-key");
        std::fs::write(&path, "short\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let e = ensure(&path, false, false, uid()).unwrap_err();
        assert!(e.contains("does not hold a valid key") && e.contains("./crucible api-key --force"), "{e}");
        assert_eq!(std::fs::read(&path).unwrap(), b"short\n");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(ensure(&path, false, false, uid()).unwrap_err().contains("chmod 600"));
        assert_eq!(ensure(&path, true, false, uid()), Ok(Outcome::Rotated));
        assert!(read_key(&path, uid()).is_ok());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn links_are_refused_at_the_file_and_at_each_parent() {
        let d = folder("links");
        std::fs::create_dir_all(d.join("real/sub")).unwrap();
        let target = d.join("target");
        std::fs::write(&target, "mine\n").unwrap();
        symlink(&target, d.join("real/api-key")).unwrap();
        symlink(d.join("real"), d.join("link")).unwrap();
        for force in [false, true] {
            assert!(ensure(&d.join("real/api-key"), force, false, uid()).unwrap_err().contains("symbolic link"));
            for path in ["link/new-key", "link/sub/new-key"] {
                assert!(ensure(&d.join(path), force, false, uid()).unwrap_err().contains("symbolic link"), "{path}");
            }
        }
        assert_eq!(std::fs::read(&target).unwrap(), b"mine\n");
        assert!(!d.join("real/new-key").exists() && !d.join("real/sub/new-key").exists());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_dot_dot_name_is_an_error_and_makes_nothing() {
        let d = folder("dotdot");
        std::fs::create_dir(d.join("b")).unwrap();
        let e = ensure(&d.join("b/../c/api-key"), false, false, uid()).unwrap_err();
        assert!(e.contains("\"..\""), "{e}");
        assert_eq!(std::fs::read_dir(d.join("b")).unwrap().count(), 0);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn the_check_reads_the_folder_that_the_walk_opened() {
        let d = folder("swap");
        let path = d.join("keys/api-key");
        assert_eq!(ensure(&path, false, false, uid()), Ok(Outcome::Made));
        let dir = open_folder(path.parent().unwrap()).unwrap();
        std::fs::rename(d.join("keys"), d.join("moved")).unwrap();
        std::fs::create_dir(d.join("keys")).unwrap();
        std::fs::write(&path, "short\n").unwrap();
        assert!(read_key(&path, uid()).is_err());
        assert!(read_key_at(dir.as_raw_fd(), OsStr::new("api-key"), &path, uid()).is_ok());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn only_the_default_folder_gets_a_new_mode() {
        let d = folder("mode");
        for (name, private, want) in [("own", true, 0o700), ("shared", false, 0o755)] {
            let dir = d.join(name);
            std::fs::create_dir(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            ensure(&dir.join("api-key"), false, private, uid()).unwrap();
            assert_eq!(mode(&dir), want, "{name}");
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn paths_become_absolute_and_shell_words_are_quoted() {
        assert_eq!(absolute(Path::new("/a/./b/../c")).unwrap(), Path::new("/a/c"));
        assert!(absolute(Path::new("k")).unwrap().is_absolute());
        assert_eq!(shell_word("/a/b-c_1"), "/a/b-c_1");
        assert_eq!(shell_word("/a b/it's"), "'/a b/it'\"'\"'s'");
    }
}
