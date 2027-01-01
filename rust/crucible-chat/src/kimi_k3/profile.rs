use crate::fs_bounded::{self, read_regular_utf8_bounded};
use crate::tiktoken::{load_ranks, Tiktoken, TiktokenError};
use crate::{pyjson, Error, Result, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

// The fastokens Kimi split rules (Apache-2.0, see docs/THIRD_PARTY.md).
// Exclude Han from both branches of the case-sensitive word pattern.
const PATTERN: &str = concat!(
    r"\p{Han}+|[^\p{L}\p{N}\r\n]?(?:",
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}--\p{Han}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}--\p{Han}]+|",
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}--\p{Han}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}--\p{Han}]*",
    r")(?i:'(?:s|t|re|ve|m|ll|d))?|\p{N}{1,3}| ?[^\p{L}\p{N}\s]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Version {
    K3,
    K31Pro,
}

/// The model manifest supplies these independently of tokenizer_config.json.
#[derive(Clone, Debug)]
pub struct Profile {
    pub version: Version,
    pub vocab_size: u32,
    pub stop_ids: Vec<u32>,
    /// None disables media, even if the tokenizer lists a pad token.
    pub media_id: Option<u32>,
}

pub struct Tokenizer {
    bpe: Tiktoken,
    base_size: u32,
    added: HashMap<u32, (String, bool)>,
    pub(super) profile: Profile,
    pub(super) open: u32,
    pub(super) close: u32,
    pub(super) sep: u32,
    pub(super) end: u32,
}

fn invalid(message: &str) -> Error {
    Error::Tokenizer(message.into())
}
fn bpe_error(error: TiktokenError) -> Error {
    Error::Tokenizer(error.0)
}

fn ranks(text: &str, limit: u32) -> Result<HashMap<Vec<u8>, u32>> {
    let mut entries = HashMap::new();
    let mut ids = HashSet::new();
    // The common reader accepts repeated byte strings. Read each record in
    // isolation so neither form of duplicate can overwrite an earlier entry.
    for (i, row) in text.lines().enumerate() {
        let record = load_ranks(row).map_err(|_| invalid(&format!("Invalid rank at line {}", i + 1)))?;
        for (bytes, id) in record {
            if id >= limit || !ids.insert(id) || entries.contains_key(&bytes) {
                return Err(invalid("Duplicate or out-of-range BPE entry"));
            }
            entries.insert(bytes, id);
        }
    }
    if !(0..=255u8).all(|b| entries.contains_key([b].as_slice())) {
        return Err(invalid("Missing BPE byte"));
    }
    Ok(entries)
}

fn decoder(
    config: &str,
    base: u32,
    limit: u32,
    entries: &HashMap<Vec<u8>, u32>,
) -> Result<HashMap<u32, (String, bool)>> {
    let options = pyjson::LoadOptions { replace_surrogates: false, ..crate::tools::output::strict_json() };
    let root = pyjson::loads_with_limits(config, options, fs_bounded::CONFIG_JSON_LIMITS)
        .map_err(|_| invalid("Invalid tokenizer_config.json"))?;
    let rows =
        root.get("added_tokens_decoder").and_then(Value::as_dict).ok_or_else(|| invalid("Missing token decoder"))?;
    let mut names = HashSet::new();
    let mut added = HashMap::new();
    for (key, row) in rows {
        let id = key.parse::<u32>().map_err(|_| invalid("Invalid added ID"))?;
        let (Some(name), Some(Value::Bool(special))) = (row.get("content").and_then(Value::as_str), row.get("special"))
        else {
            return Err(invalid("Missing token content or special flag"));
        };
        if id.to_string() != *key
            || !(base..limit).contains(&id)
            || name.is_empty()
            || entries.contains_key(name.as_bytes())
            || !names.insert(name)
        {
            return Err(invalid("Invalid or conflicting added token"));
        }
        added.insert(id, (name.to_owned(), *special));
    }
    Ok(added)
}

impl Tokenizer {
    pub fn load(dir: &Path, profile: Profile) -> Result<Self> {
        let read = |file: &str, max| {
            let path = dir.join(file);
            read_regular_utf8_bounded(&path, max).map_err(|e| Error::io(&path, e))
        };
        Self::from_text(
            &read("tiktoken.model", fs_bounded::MAX_TIKTOKEN_VOCAB_BYTES)?,
            &read("tokenizer_config.json", fs_bounded::MAX_TOKENIZER_CONFIG_BYTES)?,
            profile,
        )
    }

    pub fn from_text(model: &str, config: &str, profile: Profile) -> Result<Self> {
        let entries = ranks(model, profile.vocab_size)?;
        // Every rank is below the u32 vocabulary bound. Gaps are not added-token slots.
        let base_size = entries.values().max().copied().unwrap_or_default() + 1;
        let added = decoder(config, base_size, profile.vocab_size, &entries)?;
        // Added-token special flags control decoding, not XTML syntax. The three
        // delimiters have dedicated IDs even in profiles that mark them ordinary.
        let marker = |text: &str| {
            added.iter().find_map(|(&i, (s, _))| (s == text).then_some(i)).ok_or_else(|| invalid("Missing XTML marker"))
        };
        let open = marker("<|open|>")?;
        let close = marker("<|close|>")?;
        let sep = marker("<|sep|>")?;
        let end = marker("<|end_of_msg|>")?;
        if let Some(id) = profile.media_id {
            if id != marker("<|media_pad|>")? {
                return Err(invalid("Conflicting media mapping"));
            }
        }
        let mut stops = HashSet::new();
        for &id in &profile.stop_ids {
            if !stops.insert(id)
                || [open, close, sep].contains(&id)
                || !matches!(added.get(&id),Some((s,true)) if s!="<|media_pad|>")
            {
                return Err(invalid("Invalid stop token"));
            }
        }
        if !stops.contains(&end) {
            return Err(invalid("Missing end-of-message stop"));
        }
        // No added-token matcher: only the renderer inserts controls.
        let bpe = Tiktoken::new(entries, HashMap::new(), PATTERN).map_err(bpe_error)?;
        Ok(Self { bpe, base_size, added, profile, open, close, sep, end })
    }
    pub fn profile(&self) -> &Profile {
        &self.profile
    }
    pub fn base_size(&self) -> u32 {
        self.base_size
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.bpe.encode(text, false).map_err(bpe_error)
    }
    pub(super) fn ordinary(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        self.bpe.encode_ordinary(0, text, out, false).map_err(bpe_error)
    }
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bpe.token_bytes(id).or_else(|| self.added.get(&id).map(|(s, _)| s.as_bytes()))
    }
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id).ok_or_else(|| invalid("Unknown token ID"))?);
        }
        Ok(out)
    }
    pub(super) fn control(&self, id: u32) -> bool {
        id >= self.base_size
            && ([self.open, self.close, self.sep].contains(&id)
                || self.profile.stop_ids.contains(&id)
                || self.profile.media_id == Some(id)
                || matches!(self.added.get(&id), Some((_, true))))
    }
}
