//! Private DCT3. The record layout is shared with tools/spec_train/dct.py, but
//! a capture always starts with the canary, never the public-source declaration.
use super::{canary, check_ids, open_regular, CaptureErr, CaptureMode, CaptureState, DraftCapture, CLASSES};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

pub const SPOOL_MAGIC: &[u8; 4] = b"DCT1";
pub const SPOOL_V2_MAGIC: &[u8; 4] = b"DCT2";
pub const SPOOL_V3_MAGIC: &[u8; 4] = b"DCT3";
const LEGACY_HEADER_SIZE: usize = 9;
pub const RECORD_HEADER_SIZE: usize = 56;
const MAX_RECORD_TOKENS: usize = 1 << 20;

pub fn spool_header() -> Vec<u8> {
    [SPOOL_V3_MAGIC.as_slice(), canary::canary_bytes()].concat()
}

pub(super) fn legacy_header() -> Vec<u8> {
    [SPOOL_V2_MAGIC.as_slice(), canary::canary_bytes()].concat()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureModel {
    pub vocab_size: u32,
    pub model_fingerprint: [u8; 16],
}

impl Default for CaptureModel {
    fn default() -> Self {
        Self { vocab_size: crate::traits::LEGACY_VOCAB as u32, model_fingerprint: [0; 16] }
    }
}

impl CaptureModel {
    pub(crate) fn for_service(service: &crate::service::Service) -> crate::error::Res<Self> {
        let vocab_size = u32::try_from(service.vocab()?)
            .ok()
            .filter(|v| *v > 0)
            .ok_or_else(|| CaptureErr::value("invalid model vocabulary for draft capture"))?;
        let mut hash = Sha256::new();
        hash.update(b"DCT3/model\0");
        hash.update(vocab_size.to_le_bytes());
        if let Some(engine) = service.backend.engine_identity() {
            hash.update(engine.layers.to_le_bytes());
            hash.update(engine.hidden.to_le_bytes());
            hash.update(engine.arch.as_bytes());
        }
        // Use the existing checkpoint manifest, not a user-supplied model alias or a new weight scan.
        if let Some(manifest) = service.identity().and_then(|id| id.manifest()) {
            hash.update(b"\0manifest\0");
            hash.update(manifest.manifest_sha256.as_bytes());
        } else {
            hash.update(b"\0model\0");
            hash.update(service.opt.model.as_bytes());
        }
        let mut model_fingerprint = [0; 16];
        model_fingerprint.copy_from_slice(&hash.finalize()[..16]);
        Ok(Self { vocab_size, model_fingerprint })
    }
}

#[derive(Clone, Copy, Default)]
pub struct TurnMetadata {
    /// 0 unknown, 1 stop, 2 length, 3 tool calls, 4 content filter.
    pub finish_reason: u8,
    /// Bits 0..3: streaming, speculation requested, images, forced tokens.
    pub flags: u16,
    /// Logical conversation ID. Zero means unknown, so replay groups by prompt roots.
    pub session: u64,
}

pub(super) struct Record<'a> {
    pub model: CaptureModel,
    pub meta: TurnMetadata,
    pub class: u8,
    pub prompt: &'a [i64],
    pub output: &'a [i64],
}

fn token_count(prompt: usize, output: usize) -> Result<usize, CaptureErr> {
    prompt
        .checked_add(output)
        .filter(|&tokens| tokens <= MAX_RECORD_TOKENS)
        .ok_or_else(|| CaptureErr::value(format!("draft token record exceeds {MAX_RECORD_TOKENS} tokens")))
}

fn hashes(ids: &[u8], prompt: usize) -> [u8; 16] {
    let mut h = Sha256::new();
    let (prefix, suffix) = ids.split_at(prompt * 4);
    h.update(prefix);
    let mut digest = [0; 16];
    digest[..8].copy_from_slice(&h.clone().finalize()[..8]);
    h.update(suffix);
    digest[8..].copy_from_slice(&h.finalize()[..8]);
    digest
}

impl Record<'_> {
    fn append(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.model.model_fingerprint);
        buf.extend_from_slice(&self.model.vocab_size.to_le_bytes());
        buf.push(self.class);
        buf.push(self.meta.finish_reason);
        buf.extend_from_slice(&self.meta.flags.to_le_bytes());
        buf.extend_from_slice(&(self.prompt.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.output.len() as u32).to_le_bytes());
        let offset = buf.len();
        buf.extend_from_slice(&[0; 16]);
        buf.extend_from_slice(&self.meta.session.to_le_bytes());
        let start = buf.len();
        for &id in self.prompt.iter().chain(self.output) {
            buf.extend_from_slice(&(id as u32).to_le_bytes());
        }
        let digest = hashes(&buf[start..], self.prompt.len());
        buf[offset..offset + 16].copy_from_slice(&digest);
        buf.resize(buf.len() + self.prompt.len(), 0);
        buf.resize(buf.len() + self.output.len(), 1);
    }
}

fn truncated() -> CaptureErr {
    CaptureErr::value("truncated draft token spool")
}

fn read_version(file: &mut impl Read) -> Result<bool, CaptureErr> {
    let mut magic = [0; 4];
    file.read_exact(&mut magic).map_err(|_| truncated())?;
    if &magic == SPOOL_MAGIC {
        return Ok(false);
    }
    if &magic != SPOOL_V2_MAGIC && &magic != SPOOL_V3_MAGIC {
        return Err(CaptureErr::value("not a draft token spool"));
    }
    let canary = canary::canary_bytes();
    let mut marker = vec![0; canary.len()];
    if file.read_exact(&mut marker).is_err() || marker != canary {
        return Err(CaptureErr::value("the draft token spool canary is missing"));
    }
    Ok(&magic == SPOOL_V3_MAGIC)
}

/// The directory lock excludes other writers. Recheck record boundaries on restart, replacement or size change.
#[derive(PartialEq)]
pub(super) struct SpoolEnd {
    device: u64,
    inode: u64,
    len: u64,
}

impl SpoolEnd {
    fn at(meta: &fs::Metadata, len: u64) -> Self {
        Self { device: meta.dev(), inode: meta.ino(), len }
    }
}

fn truncate_and_sync(file: &File, len: u64) -> Result<(), CaptureErr> {
    file.set_len(len).and_then(|()| file.sync_all()).map_err(CaptureErr::io)
}

/// Only short reads implied by the file length indicate a torn append. Propagate I/O errors and
/// invalid headers instead of treating them as permission to discard data.
fn complete_end(file: &File, size: u64, mut end: u64) -> Result<u64, CaptureErr> {
    if size < end {
        return Err(truncated());
    }
    let mut header = [0; RECORD_HEADER_SIZE];
    while size - end >= RECORD_HEADER_SIZE as u64 {
        file.read_exact_at(&mut header, end).map_err(CaptureErr::io)?;
        if usize::from(header[20]) >= CLASSES.len() {
            return Err(CaptureErr::value("invalid DCT3 record class"));
        }
        let field = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().expect("fixed header field"));
        let tokens = token_count(field(24) as usize, field(28) as usize)?;
        let bytes = (RECORD_HEADER_SIZE + 5 * tokens) as u64;
        if bytes > size - end {
            break;
        }
        end += bytes;
    }
    Ok(end)
}

/// Yesterday's last record may never get another append. Leave intact, read-only archives alone.
pub(super) fn recover_on_open(path: &Path, source: &File, header: u64) -> Result<(), CaptureErr> {
    let original = source.metadata().map_err(CaptureErr::io)?;
    let size = original.len();
    let end = complete_end(source, size, header)?;
    if end == size {
        return Ok(());
    }
    let mut file = File::options()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .map_err(CaptureErr::io)?;
    let meta = file.metadata().map_err(CaptureErr::io)?;
    if !meta.is_file()
        || meta.nlink() != 1
        || SpoolEnd::at(&meta, meta.len()) != SpoolEnd::at(&original, size)
        || !read_version(&mut file)?
        || complete_end(&file, size, header)? != end
    {
        return Err(CaptureErr::value("invalid private DCT3 spool"));
    }
    let modified = original.modified().map_err(CaptureErr::io)?;
    file.set_len(end).map_err(CaptureErr::io)?;
    file.set_modified(modified).map_err(CaptureErr::io)?;
    file.sync_all().map_err(CaptureErr::io)
}

impl DraftCapture {
    // Do not relabel historical records with today's model or expand them beyond the byte budget.
    fn spool_path(&self, day: &str) -> Result<PathBuf, CaptureErr> {
        let path = self.dir.join(format!("draft-tokens-{day}.bin"));
        let mut file = match open_regular(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(path),
            Err(e) => return Err(CaptureErr::io(e)),
        };
        if file.metadata().map_err(CaptureErr::io)?.len() == 0 || read_version(&mut file)? {
            return Ok(path);
        }
        self.upgrade_spool(&path, day)?;
        Ok(self.dir.join(format!("draft-tokens-{day}-v3.bin")))
    }

    pub(super) fn write_spool(&self, st: &mut CaptureState, day: &str, record: Record<'_>) -> Result<(), CaptureErr> {
        if self.mode != CaptureMode::Tokens {
            return Err(CaptureErr::runtime("only the tokens mode writes token IDs"));
        }
        let n = token_count(record.prompt.len(), record.output.len())?;
        canary::shield_folder(&self.dir)?;
        let path = self.spool_path(day)?;
        let used = self.spool_bytes()?;
        let header = spool_header();
        let start = canary::day_start_epoch(day)?;
        let stamp = || canary::utime_ns_nofollow(&path, start, 0, start, 0);
        let size = RECORD_HEADER_SIZE + 5 * n;
        let new = match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_file() => meta.len() == 0,
            Ok(_) => return Err(CaptureErr::value("the draft token spool must be a regular file")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => true,
            Err(e) => return Err(CaptureErr::io(e)),
        };
        let bytes = size + if new { header.len() } else { 0 };
        if new && used.saturating_add(bytes as u64) > self.max_bytes {
            st.dropped += 1;
            return Ok(());
        }
        let mut file = File::options()
            .read(true)
            .append(true)
            .create(new)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(&path)
            .map_err(CaptureErr::io)?;
        let meta = file.metadata().map_err(CaptureErr::io)?;
        if !meta.is_file() || meta.nlink() != 1 || (meta.len() == 0) != new || (!new && !read_version(&mut file)?) {
            return Err(CaptureErr::value("invalid private DCT3 spool"));
        }
        file.set_permissions(fs::Permissions::from_mode(0o600)).map_err(CaptureErr::io)?;
        let end = if new || st.spool_end.as_ref() == Some(&SpoolEnd::at(&meta, meta.len())) {
            meta.len()
        } else {
            let end = complete_end(&file, meta.len(), header.len() as u64)?;
            if end != meta.len() {
                truncate_and_sync(&file, end)?;
            }
            st.spool_end = Some(SpoolEnd::at(&meta, end));
            end
        };
        if used.saturating_sub(meta.len() - end).saturating_add(bytes as u64) > self.max_bytes {
            if end != meta.len() {
                stamp()?;
            }
            st.dropped += 1;
            return Ok(());
        }
        let mut buf = Vec::with_capacity(bytes);
        if new {
            buf.extend_from_slice(&header);
        }
        record.append(&mut buf);
        if let Err(error) = file.write_all(&buf).and_then(|()| file.sync_all()) {
            st.spool_end = None;
            truncate_and_sync(&file, end)?;
            stamp()?;
            st.spool_end = Some(SpoolEnd::at(&meta, end));
            return Err(CaptureErr::io(error));
        }
        st.spool_end = Some(SpoolEnd::at(&meta, end + bytes as u64));
        stamp()
    }
}

pub type SpoolRecord = (String, Vec<i64>, Vec<i64>);

/// Read class and IDs from DCT1 or a canary-marked DCT2/DCT3 spool. This never authorizes export.
pub fn read_spool(path: &Path) -> Result<Vec<SpoolRecord>, CaptureErr> {
    let file = open_regular(path).map_err(CaptureErr::io)?;
    let size = file.metadata().map_err(CaptureErr::io)?.len();
    let mut stream = file.take(size);
    let v3 = read_version(&mut stream)?;
    let mut out = Vec::new();
    while stream.limit() != 0 {
        let mut header = [0; RECORD_HEADER_SIZE];
        let len = if v3 { RECORD_HEADER_SIZE } else { LEGACY_HEADER_SIZE };
        stream.read_exact(&mut header[..len]).map_err(|_| truncated())?;
        let field = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().expect("fixed header field"));
        let class = header[if v3 { 20 } else { 0 }] as usize;
        let counts = if v3 { 24 } else { 1 };
        let prompt = field(counts) as usize;
        let n = token_count(prompt, field(counts + 4) as usize)?;
        let bytes = n * if v3 { 5 } else { 4 };
        if class >= CLASSES.len() || bytes as u64 > stream.limit() {
            return Err(truncated());
        }
        let mut body = vec![0; bytes];
        stream.read_exact(&mut body).map_err(|_| truncated())?;
        let (ids, mask) = body.split_at(n * 4);
        if v3 && (hashes(ids, prompt) != header[32..48] || mask.iter().any(|&m| m > 1)) {
            return Err(CaptureErr::value("invalid DCT3 token hash or mask"));
        }
        let (prompt, output) = ids.as_chunks::<4>().0.split_at(prompt);
        let decode = |ids: &[[u8; 4]]| ids.iter().map(|id| i64::from(u32::from_le_bytes(*id))).collect::<Vec<_>>();
        let (prompt, output) = (decode(prompt), decode(output));
        if v3 {
            check_ids(&prompt, field(16))?;
            check_ids(&output, field(16))?;
        }
        out.push((CLASSES[class].to_string(), prompt, output));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct3_golden_record_is_byte_exact() {
        let record = Record {
            model: CaptureModel { vocab_size: 4, model_fingerprint: [0; 16] },
            meta: TurnMetadata::default(),
            class: 0,
            prompt: &[1],
            output: &[2],
        };
        // Synthetic public fixture from tools/spec_train/dct.py. The real writer never emits PUB1.
        let mut bytes = b"DCT3PUB1".to_vec();
        record.append(&mut bytes);
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            concat!(
                "4443543350554231000000000000000000000000000000000400000000000000",
                "010000000100000067abdd721024f0ff34fb5c825de7ca4a0000000000000000",
                "01000000020000000001"
            )
        );
    }

    #[test]
    fn dct3_record_keeps_nonzero_metadata_and_empty_spans() {
        let record = Record {
            model: CaptureModel { vocab_size: 262_144, model_fingerprint: [42; 16] },
            meta: TurnMetadata { finish_reason: 3, flags: 0x1234, session: 0xfedc_ba98_7654_3210 },
            class: 2,
            prompt: &[],
            output: &[262_143],
        };
        let mut buf = vec![];
        record.append(&mut buf);
        assert_eq!(&buf[..16], &[42; 16]);
        assert_eq!(&buf[16..24], &[0, 0, 4, 0, 2, 3, 0x34, 0x12]);
        assert_eq!(&buf[32..40], &Sha256::digest([])[..8]);
        assert_eq!(&buf[48..56], &record.meta.session.to_le_bytes());
        assert_eq!(&buf[56..], &[255, 255, 3, 0, 1]);
        assert_eq!(token_count(0, MAX_RECORD_TOKENS).unwrap(), MAX_RECORD_TOKENS);
        assert!(token_count(1, MAX_RECORD_TOKENS).is_err());
    }
}
