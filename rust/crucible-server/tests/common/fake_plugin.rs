//! Locate the fake C ABI plugin built by the CPU test profile, also when the
//! workspace enables the static GPU engine through crucible-gen.
use std::path::PathBuf;

pub fn find_fake_plugin_so() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let build_dir = exe
        .ancestors()
        .find_map(|p| {
            if p.file_name().and_then(|n| n.to_str()) == Some("build") && p.is_dir() {
                Some(p.to_path_buf())
            } else if p.join("build").is_dir() {
                Some(p.join("build"))
            } else {
                None
            }
        })
        .expect("locate target build dir");
    let mut found: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&build_dir).expect("read target/debug/build").flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("crucible-ffi") {
            let direct = p.join("out/libcrucible_fake.so");
            if direct.is_file() {
                found.push(direct);
            }
            if let Ok(sub) = std::fs::read_dir(&p) {
                for s in sub.flatten() {
                    let nested = s.path().join("out/libcrucible_fake.so");
                    if nested.is_file() {
                        found.push(nested);
                    }
                }
            }
        }
    }
    found
        .into_iter()
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .unwrap_or_else(|| panic!("libcrucible_fake.so not found under {}", build_dir.display()))
}
