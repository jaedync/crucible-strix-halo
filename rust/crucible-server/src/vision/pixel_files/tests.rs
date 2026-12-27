//! Mirrors of server/tests/test_pixel_files.py. The free space of /dev/shm comes from with_free_bytes (the Python
//! tests patch os.statvfs); a refused folder (mode 0500) gives a real write fault.
use super::*;
use std::sync::Mutex as StdMutex;

/// A scratch folder that is removed when the test ends.
pub(in crate::vision) struct Scratch(PathBuf);

impl Scratch {
    pub(in crate::vision) fn new() -> Scratch {
        Scratch(mkdtemp(&std::env::temp_dir(), "crucible-pixel-test-").expect("scratch folder"))
    }

    pub(in crate::vision) fn dir(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir(&path).expect("make the folder");
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // A refused folder from a failed test must not block the removal.
        if let Ok(entries) = fs::read_dir(&self.0) {
            for entry in entries.flatten() {
                fs::set_permissions(entry.path(), fs::Permissions::from_mode(0o700)).expect("chmod the folder");
            }
        }
        fs::remove_dir_all(&self.0).expect("remove the scratch folder");
    }
}

const SIZE: u64 = 256 * 256 * 3;

proptest::proptest! {
    #[test]
    fn staging_accounts_for_pending_bytes_and_margin(
        size in 1u64..=SIZE, pending in 0u64..=SIZE, free in 0u64..=SHM_MARGIN + 2 * SIZE,
    ) {
        let store = PixelStore::new(None, None).with_free_bytes(move |_| Some(free));
        let mut state = store.lock();
        state.pending = pending;
        proptest::prop_assert_eq!(store.has_room(&state, size), free.saturating_sub(SHM_MARGIN) >= size + pending);
    }
}

fn image(height: i64, width: i64, fill: u8) -> VisionImage {
    let rgb = vec![fill; (height * width * 3) as usize];
    let digest = super::super::image_digest(height, width, &rgb);
    VisionImage { height, width, rgb: rgb.into(), digest, unit: crate::vision::UNIT, row_end: false, downsample_ratio: 0 }
}

fn files_under(root: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for entry in fs::read_dir(root).expect("read the folder").flatten() {
        if entry.path().is_dir() {
            out.extend(files_under(&entry.path()));
        } else {
            out.push(entry.path());
        }
    }
    out
}

fn mode(path: &Path) -> u32 {
    fs::metadata(path).expect("stat").permissions().mode() & 0o777
}

fn check_bytes(files: &PixelFiles, images: &[VisionImage]) {
    assert_eq!(files.paths.len(), images.len());
    for (path, item) in files.paths.iter().zip(images) {
        assert_eq!(fs::read(path).expect("read the pixel file"), &item.rgb[..]);
        assert_eq!(mode(path), 0o600);
    }
}

/// A log sink that keeps the lines.
fn collect() -> (LogSink, Arc<StdMutex<Vec<String>>>) {
    let lines = Arc::new(StdMutex::new(vec![]));
    let sink = lines.clone();
    (Arc::new(move |line: &str| sink.lock().expect("log lock").push(line.to_string())), lines)
}

#[test]
fn files_are_private_and_hold_the_pixels() {
    let scratch = Scratch::new();
    let store = PixelStore::new(Some(scratch.dir("shm")), Some(scratch.dir("tmp")));
    let (one, two) = (image(32, 64, 1), image(32, 64, 2));
    let files = store.write(&[one.clone(), two.clone()]).expect("write");
    assert_eq!(files.paths.len(), 2);
    assert_ne!(files.paths[0], files.paths[1]);
    let directory = files.paths[0].parent().expect("parent").to_path_buf();
    assert_eq!(mode(&directory), 0o700);
    let name = directory.file_name().expect("name").to_string_lossy().into_owned();
    assert!(name.starts_with(&format!("crucible-vision-{}-", std::process::id())), "{name}");
    check_bytes(&files, &[one.clone(), two.clone()]);
    for (path, item) in files.paths.iter().zip([&one, &two]) {
        assert!(path.is_absolute());
        // Names carry no image identity.
        assert!(!path.to_string_lossy().contains(&item.digest[..16]));
    }
    files.remove().expect("remove");
    assert!(files.paths.iter().all(|path| !path.exists()));
    files.remove().expect("idempotent");
    store.close();
    assert!(!directory.exists());
}

#[test]
fn shared_files_stay_until_the_last_owner_removes_them() {
    let scratch = Scratch::new();
    let store = PixelStore::new(Some(scratch.dir("shm")), Some(scratch.dir("tmp")));
    let first = store.write(&[image(32, 64, 7)]).expect("write");
    let second = first.share();
    assert_eq!(first.paths, second.paths);
    first.remove().expect("remove");
    first.remove().expect("idempotent");
    assert!(second.paths[0].exists());
    second.remove().expect("remove");
    assert!(!second.paths[0].exists());
}

#[test]
fn muse_vision_drop_releases_cancelled_or_failed_jobs_in_any_owner_order() {
    use proptest::prelude::*;
    proptest!(|(actions in prop::collection::vec(any::<u8>(), 1..24))| {
        let scratch = Scratch::new();
        let store = PixelStore::new(Some(scratch.dir("shm")), Some(scratch.dir("tmp")));
        let first = store.write(&[image(28, 56, 1), image(56, 28, 2)]).unwrap();
        let paths = first.paths.clone();
        let mut owners = vec![first];
        for action in actions {
            let index = action as usize % owners.len();
            if action % 3 == 0 || owners.len() == 1 {
                let next = owners[index].share();
                owners.push(next);
            } else {
                let owner = owners.swap_remove(index);
                if action % 3 == 1 {
                    owner.remove().unwrap();
                }
            }
            prop_assert!(paths.iter().all(|p| p.is_file()));
        }
        drop(owners);
        prop_assert!(paths.iter().all(|p| !p.exists()));
        store.close();
    });
}

#[test]
fn muse_vision_cleanup_attempts_every_file_even_after_a_filesystem_error() {
    let scratch = Scratch::new();
    let dir = scratch.dir("pixels");
    let first = dir.join("invalid");
    fs::create_dir(&first).unwrap();
    let second = dir.join("valid");
    fs::write(&second, [1, 2, 3]).unwrap();
    let owner = PixelFiles::new(vec![first, second.clone()]);
    assert!(owner.remove().is_err());
    assert!(!second.exists());
}

#[test]
fn close_removes_files_that_a_request_still_holds() {
    let scratch = Scratch::new();
    let store = PixelStore::new(Some(scratch.dir("shm")), Some(scratch.dir("tmp")));
    let files = store.write(&[image(32, 64, 7)]).expect("write");
    store.close();
    assert!(!files.paths[0].exists());
    files.remove().expect("no error after close");
}

#[test]
fn stale_directories_of_dead_servers_are_removed() {
    let scratch = Scratch::new();
    let root = scratch.dir("shm");
    let mut dead = std::process::Command::new("true").spawn().expect("spawn true");
    let pid = dead.id();
    dead.wait().expect("wait for true");
    let stale = root.join(format!("crucible-vision-{pid}-abc"));
    fs::create_dir(&stale).expect("stale folder");
    fs::write(stale.join("left"), b"x").expect("stale file");
    // SAFETY: getppid has no preconditions and cannot fail.
    let parent = unsafe { libc::getppid() };
    let live = root.join(format!("crucible-vision-{parent}-def"));
    fs::create_dir(&live).expect("live folder");
    let other = root.join("unrelated");
    fs::create_dir(&other).expect("other folder");
    let store = PixelStore::new(Some(root.clone()), Some(scratch.dir("tmp")));
    store.write(&[image(32, 64, 7)]).expect("write").remove().expect("remove");
    assert!(!stale.exists() && live.exists() && other.exists());
    store.close();
}

#[test]
fn a_request_that_does_not_fit_in_shm_goes_to_the_temp_folder_with_one_log_line() {
    let scratch = Scratch::new();
    let (shm, fallback) = (scratch.dir("shm"), scratch.dir("tmp"));
    let (log, lines) = collect();
    let store = PixelStore::new(Some(shm.clone()), Some(fallback.clone()))
        .with_log(log)
        .with_free_bytes(|_| Some(SHM_MARGIN + SIZE + SIZE / 2));
    let images = [image(256, 256, 1), image(256, 256, 2)];
    let files = store.write(&images).expect("write");
    check_bytes(&files, &images);
    assert!(files.paths.iter().all(|path| path.starts_with(&fallback)));
    assert_eq!(files_under(&shm), Vec::<PathBuf>::new());
    assert_eq!(mode(files.paths[0].parent().expect("parent")), 0o700);
    files.remove().expect("remove");
    assert_eq!(files_under(&fallback), Vec::<PathBuf>::new());
    for fill in [3, 4] {
        store.write(&[image(256, 256, fill)]).expect("write").remove().expect("remove");
    }
    let lines = lines.lock().expect("log lock").clone();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains(&shm.display().to_string()) && lines[0].contains("--shm-size"), "{}", lines[0]);
    assert!(lines[0].contains("has no room for") && lines[0].contains("(0.4 MB)"), "{}", lines[0]);
    store.close();
    assert_eq!(fs::read_dir(&shm).expect("read").count() + fs::read_dir(&fallback).expect("read").count(), 0);
}

#[test]
fn a_request_that_fits_stays_in_shm() {
    let scratch = Scratch::new();
    let (shm, fallback) = (scratch.dir("shm"), scratch.dir("tmp"));
    let store =
        PixelStore::new(Some(shm.clone()), Some(fallback.clone())).with_free_bytes(|_| Some(SHM_MARGIN + 2 * SIZE));
    let images = [image(256, 256, 1), image(256, 256, 2)];
    let files = store.write(&images).expect("write");
    check_bytes(&files, &images);
    assert!(files.paths.iter().all(|path| path.starts_with(&shm)));
    files.remove().expect("remove");
    store.close();
    assert_eq!(fs::read_dir(&fallback).expect("read").count(), 0);
}

#[test]
fn writes_in_progress_count_against_the_room() {
    // The first request holds its room in /dev/shm, so a second request that fits alone goes to the temp folder.
    let scratch = Scratch::new();
    let store = PixelStore::new(Some(scratch.dir("shm")), Some(scratch.dir("tmp")))
        .with_free_bytes(|_| Some(SHM_MARGIN + SIZE + SIZE / 2));
    let mut state = store.lock();
    assert!(store.has_room(&state, SIZE));
    state.pending += SIZE;
    assert!(!store.has_room(&state, SIZE));
    state.pending -= SIZE;
    drop(state);
    store.write(&[image(256, 256, 1)]).expect("write").remove().expect("remove");
    assert_eq!(store.lock().pending, 0);
    store.close();
}

#[test]
fn unknown_free_space_counts_as_room() {
    let scratch = Scratch::new();
    let store = PixelStore::new(Some(scratch.dir("shm")), Some(scratch.dir("tmp"))).with_free_bytes(|_| None);
    assert!(store.has_room(&store.lock(), u64::MAX / 2));
    store.close();
}

#[test]
fn a_shm_folder_that_refuses_the_directory_uses_the_temp_folder() {
    // SAFETY: geteuid has no preconditions and cannot fail.
    if unsafe { libc::geteuid() } == 0 {
        return; // root can write a mode-0500 folder
    }
    let scratch = Scratch::new();
    let (shm, fallback) = (scratch.dir("shm"), scratch.dir("tmp"));
    fs::set_permissions(&shm, fs::Permissions::from_mode(0o500)).expect("chmod");
    let (log, lines) = collect();
    let store = PixelStore::new(Some(shm.clone()), Some(fallback.clone())).with_log(log);
    let item = image(32, 64, 7);
    let files = store.write(std::slice::from_ref(&item)).expect("write");
    check_bytes(&files, &[item]);
    assert!(files.paths[0].starts_with(&fallback));
    let lines = lines.lock().expect("log lock").clone();
    assert!(lines.len() == 1 && lines[0].contains("failed (EACCES) to take"), "{lines:?}");
    files.remove().expect("remove");
    store.close();
    fs::set_permissions(&shm, fs::Permissions::from_mode(0o700)).expect("chmod");
}

#[test]
fn no_usable_folder_is_an_os_error_and_leaves_no_file() {
    // SAFETY: geteuid has no preconditions and cannot fail.
    if unsafe { libc::geteuid() } == 0 {
        return; // root can write a mode-0500 folder
    }
    let scratch = Scratch::new();
    let (shm, fallback) = (scratch.dir("shm"), scratch.dir("tmp"));
    for folder in [&shm, &fallback] {
        fs::set_permissions(folder, fs::Permissions::from_mode(0o500)).expect("chmod");
    }
    let (log, _) = collect();
    let store = PixelStore::new(Some(shm.clone()), Some(fallback.clone())).with_log(log);
    match store.write(&[image(32, 64, 7)]) {
        Err(PixelError::Io(error)) => assert_eq!(error.raw_os_error(), Some(libc::EACCES)),
        other => panic!("expected an OSError, got {other:?}"),
    }
    store.close();
}

#[test]
fn errno_names_and_the_no_space_test() {
    assert_eq!(errno_name(libc::EACCES), "EACCES");
    assert_eq!(errno_name(9999), "OSError");
    assert!(is_no_space(&io::Error::from_raw_os_error(libc::ENOSPC)));
    assert!(is_no_space(&io::Error::from_raw_os_error(libc::EDQUOT)));
    assert!(!is_no_space(&io::Error::from_raw_os_error(libc::EIO)));
}

#[test]
fn statvfs_free_reports_a_real_folder_and_refuses_a_missing_one() {
    assert!(statvfs_free(&std::env::temp_dir()).is_some());
    assert_eq!(statvfs_free(Path::new("/no/such/folder/crucible")), None);
}

#[test]
fn token_hex_is_32_hex_digits() {
    let token = token_hex().expect("random bytes");
    assert_eq!(token.len(), 32);
    assert!(token.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(token, token_hex().expect("random bytes"));
}
