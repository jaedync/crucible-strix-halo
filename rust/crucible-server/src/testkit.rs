//! Shared parts of the characterization tests: checkpoint folders and digest checks.
//!
//! A characterization test renders its outputs as text sections, and the test source keeps one digest for each section.
//! To find a changed value, set `CRUCIBLE_GOLDEN_DIR` to a folder, run the test before and after the change, and
//! compare the files.
use crate::cli::family::FamilyId;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// A folder that the drop deletes.
pub(crate) struct TestDir(pub PathBuf);

impl TestDir {
    pub fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("crucible-golden-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// A folder that `detect_family` reads as `family`.
    pub fn checkpoint(tag: &str, family: FamilyId) -> Self {
        let dir = Self::new(&format!("{tag}-{family:?}"));
        write_family_config(&dir.0, family);
        dir
    }

    pub fn write(&self, name: &str, text: &str) {
        std::fs::write(self.0.join(name), text).unwrap();
    }

    /// The text without the folder name, which holds the process ID.
    pub fn redact(&self, text: &str) -> String {
        text.replace(&*self.0.to_string_lossy(), "DIR")
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The smallest metadata files that `detect_family` reads as `family`.
pub(crate) fn write_family_config(dir: &Path, family: FamilyId) {
    let config = match family {
        FamilyId::NemoChonk => {
            let params = r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#;
            std::fs::write(dir.join("params.json"), params).unwrap();
            std::fs::write(dir.join("tekken.json"), "{}").unwrap();
            return;
        }
        FamilyId::DeepseekV41 => r#"{"model_type":"deepseek_v41"}"#,
        FamilyId::Glm => r#"{"model_type":"glm5_next"}"#,
        FamilyId::Inkling => r#"{"model_type":"inkling2_loop"}"#,
        FamilyId::MuseGlimmer => r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#,
        FamilyId::Hy4Flash => include_str!("../../../tests/hy4flash/config.json"),
        FamilyId::Hy4 => r#"{"model_type":"hy_v4_flash"}"#,
        FamilyId::Qwen4Dense => r#"{"model_type":"qwen4"}"#,
        FamilyId::Qwen4Moe => r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
        FamilyId::FlashNext => r#"{"model_type":"qwen4_exp","hidden_size":2560}"#,
        FamilyId::Unknown => r#"{"model_type":"other"}"#,
    };
    std::fs::write(dir.join("config.json"), config).unwrap();
}

/// A small deterministic generator (xorshift64) that picks the same cases in every run.
pub(crate) struct Picks(pub u64);

impl Picks {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Compare the digest of each section with the table in the test source.
pub(crate) fn assert_digests(group: &str, golden: &[(&str, &str)], sections: &[(String, String)]) {
    let mut actual = Vec::with_capacity(sections.len());
    for (name, text) in sections {
        if let Some(dir) = std::env::var_os("CRUCIBLE_GOLDEN_DIR") {
            std::fs::write(Path::new(&dir).join(format!("{group}-{name}.txt")), text).unwrap();
        }
        let digest = crate::cli::http_fetch::hex_digest(&Sha256::digest(text.as_bytes()));
        actual.push((name.as_str(), digest[..16].to_string()));
    }
    let same = golden.len() == actual.len() && golden.iter().zip(&actual).all(|(g, a)| g.0 == a.0 && g.1 == a.1);
    let table: String = actual.iter().map(|(name, digest)| format!("    ({name:?}, {digest:?}),\n")).collect();
    assert!(same, "changed {group} outputs. The digests are now:\n{table}");
}
