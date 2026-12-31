//! The Qwen4 segment tokenizer (server/qwen4_format.py Qwen4SegmentTokenizer): a data segment (allow_special false)
//! is plain BPE, so client text never becomes a control token; a control segment keeps the exact control IDs.
//! Two backends, as in Python: the tiktoken vocabulary, else the tokenizer.json of the checkpoint (HF tokenizers).
use crate::fs_bounded::{
    read_regular_utf8_bounded, CONFIG_JSON_LIMITS, MAX_TIKTOKEN_VOCAB_BYTES, MAX_TOKENIZER_CONFIG_BYTES,
    MAX_TOKENIZER_JSON_BYTES,
};
use crate::pyjson::LoadOptions;
use crate::tiktoken::{load_ranks, Tiktoken};
use crate::Error;
use indexmap::IndexMap;
use std::collections::HashMap;
mod spec;

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use tokenizers::{ModelWrapper, Tokenizer};

pub const QWEN4_PAT_STR: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|",
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
);
pub const TIKTOKEN_FILENAMES: [&str; 4] = ["vocab.tiktoken", "qwen.tiktoken", "qwen4.tiktoken", "tiktoken.model"];

/// qwen4_format.SPECIAL_IDS.
pub const SPECIAL_IDS: [(&str, u32); 33] = [
    ("<|endoftext|>", 248044),
    ("<|im_start|>", 248045),
    ("<|im_end|>", 248046),
    ("<|object_ref_start|>", 248047),
    ("<|object_ref_end|>", 248048),
    ("<|box_start|>", 248049),
    ("<|box_end|>", 248050),
    ("<|quad_start|>", 248051),
    ("<|quad_end|>", 248052),
    ("<|vision_start|>", 248053),
    ("<|vision_end|>", 248054),
    ("<|vision_pad|>", 248055),
    ("<|image_pad|>", 248056),
    ("<|video_pad|>", 248057),
    ("<tool_call>", 248058),
    ("</tool_call>", 248059),
    ("<|fim_prefix|>", 248060),
    ("<|fim_middle|>", 248061),
    ("<|fim_suffix|>", 248062),
    ("<|fim_pad|>", 248063),
    ("<|repo_name|>", 248064),
    ("<|file_sep|>", 248065),
    ("<tool_response>", 248066),
    ("</tool_response>", 248067),
    ("<think>", 248068),
    ("</think>", 248069),
    ("<|audio_start|>", 248070),
    ("<|audio_end|>", 248071),
    ("<tts_pad>", 248072),
    ("<tts_text_bos>", 248073),
    ("<tts_text_eod>", 248074),
    ("<tts_text_bos_single>", 248075),
    ("<|audio_pad|>", 248076),
];

pub const REQUIRED_SPECIAL_IDS: [(&str, u32); 7] = [
    ("<|endoftext|>", 248044),
    ("<|im_start|>", 248045),
    ("<|im_end|>", 248046),
    ("<tool_call>", 248058),
    ("</tool_call>", 248059),
    ("<think>", 248068),
    ("</think>", 248069),
];

/// A tokenizer.json with and without its added tokens (the second encodes "<|im_end|>" as its characters).
pub struct HfPair {
    pub full: Arc<Tokenizer>,
    pub plain: Tokenizer,
}

/// The fault that a tokenizer.json has before its model is read: it is not JSON, or an added token is empty.
fn added_token_fault(text: &str) -> Option<Error> {
    let added = match serde_json::from_str::<spec::Spec>(text) {
        Ok(spec) => spec.added_tokens,
        Err(e) => return Some(Error::Tokenizer(format!("tokenizer.json: {e}"))),
    };
    added
        .as_array()
        .is_some_and(|tokens| tokens.iter().any(|t| t.get("content").and_then(|c| c.as_str()) == Some("")))
        .then(|| Error::Tokenizer("tokenizer.json contains an empty added token.".into()))
}

/// The tokenizer of this tokenizer.json with "added_tokens": [].
fn without_added_tokens(full: &Tokenizer, text: &str) -> Result<Tokenizer, Error> {
    // Added tokens change only the added vocabulary, so the parsed model serves again. A Unigram model holds float
    // scores, which a second JSON pass can round: keep that pass for every model but BPE.
    if matches!(full.get_model(), ModelWrapper::BPE(_)) {
        let mut plain = full.clone();
        plain.with_added_vocabulary(Default::default());
        return Ok(plain);
    }
    let mut spec: serde_json::Value =
        serde_json::from_str(text).map_err(|e| Error::Tokenizer(format!("tokenizer.json: {e}")))?;
    spec["added_tokens"] = serde_json::Value::Array(Vec::new());
    spec.to_string().parse().map_err(|e| Error::Tokenizer(format!("tokenizer.json without added tokens: {e}")))
}

impl HfPair {
    pub fn load(path: &Path) -> Result<HfPair, Error> {
        let text = read_regular_utf8_bounded(path, MAX_TOKENIZER_JSON_BYTES).map_err(|e| Error::io(path, e))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<HfPair, Error> {
        if let Some(fault) = added_token_fault(text) {
            return Err(fault);
        }
        let full: Tokenizer = text.parse().map_err(|e| Error::Tokenizer(format!("tokenizer.json: {e}")))?;
        let plain = without_added_tokens(&full, text)?;
        Ok(HfPair { full: Arc::new(full), plain })
    }

    /// full: the tokenizer that this text parses to.
    pub fn from_parsed(full: Arc<Tokenizer>, text: &str) -> Result<HfPair, Error> {
        let (fault, plain) = std::thread::scope(|scope| {
            let plain = std::thread::Builder::new().spawn_scoped(scope, || without_added_tokens(&full, text));
            (added_token_fault(text), plain.ok().map(|thread| thread.join()))
        });
        if let Some(fault) = fault {
            return Err(fault);
        }
        let plain = match plain {
            Some(Ok(plain)) => plain?,
            Some(Err(panic)) => std::panic::resume_unwind(panic),
            // The system gave no thread.
            None => without_added_tokens(&full, text)?,
        };
        Ok(HfPair { full, plain })
    }

    pub fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, Error> {
        Ok(tokenizer.encode(text, false).map_err(|e| Error::Tokenizer(e.to_string()))?.get_ids().to_vec())
    }

    /// encode for each text. Not encode_batch: it can pad, and each thread of its pool keeps a merge cache for good.
    pub fn encode_all(tokenizer: &Tokenizer, texts: &[&str]) -> Result<Vec<Vec<u32>>, Error> {
        crate::parallel::map_ordered(texts, |text| text.len(), |_, text| Self::encode(tokenizer, text))
    }
}

/// The IDs of each (text, allow_special) segment. Every control string of an allow_special segment is its control ID.
/// The text between controls, and each other segment, is encoded alone with no added tokens.
pub(crate) fn encode_control_segments(
    plain: &Tokenizer,
    controls: Option<(&regex::Regex, &IndexMap<String, u32>)>,
    segments: &[(&str, bool)],
) -> Result<Vec<Vec<u32>>, Error> {
    enum Part {
        Control(u32),
        Piece,
    }
    let mut pieces: Vec<&str> = Vec::new();
    let mut layout: Vec<Vec<Part>> = Vec::with_capacity(segments.len());
    for &(text, allow_special) in segments {
        let mut parts = Vec::new();
        let mut pos = 0;
        if let Some((re, ids)) = controls.filter(|_| allow_special) {
            for m in re.find_iter(text) {
                if m.start() > pos {
                    pieces.push(&text[pos..m.start()]);
                    parts.push(Part::Piece);
                }
                parts.push(Part::Control(ids[m.as_str()]));
                pos = m.end();
            }
        }
        if pos < text.len() {
            pieces.push(&text[pos..]);
            parts.push(Part::Piece);
        }
        layout.push(parts);
    }
    let mut encoded = HfPair::encode_all(plain, &pieces)?.into_iter();
    Ok(layout
        .into_iter()
        .map(|parts| {
            let mut ids = Vec::new();
            for part in parts {
                match part {
                    Part::Control(id) => ids.push(id),
                    Part::Piece => ids.extend(encoded.next().expect("one encoding per piece")),
                }
            }
            ids
        })
        .collect())
}

pub enum Backend {
    Tiktoken(Box<Tiktoken>),
    Hf(Box<HfPair>),
}

pub struct SegmentTokenizer {
    pub backend: Backend,
    control_ids: IndexMap<String, u32>,
    id_to_control: HashMap<u32, String>,
    control_re: Option<regex::Regex>,
    pub tokenizer_path: Option<PathBuf>,
}

impl SegmentTokenizer {
    fn new(
        backend: Backend,
        control_ids: IndexMap<String, u32>,
        tokenizer_path: Option<PathBuf>,
    ) -> Result<Self, Error> {
        if control_ids.keys().any(|k| k.is_empty()) {
            return Err(Error::Tokenizer("The Qwen4 tokenizer contains an empty special token.".into()));
        }
        let mut names: Vec<&String> = control_ids.keys().collect();
        // Longest first (with lexicographic tie-breaking) so shorter prefixes never intercept longer control tokens.
        names.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()).then_with(|| a.cmp(b)));
        let control_re = if names.is_empty() {
            None
        } else {
            let alt = names.iter().map(|n| regex::escape(n)).collect::<Vec<_>>().join("|");
            Some(regex::Regex::new(&alt).map_err(|e| Error::Tokenizer(e.to_string()))?)
        };
        let id_to_control = control_ids.iter().map(|(k, v)| (*v, k.clone())).collect();
        let tok = SegmentTokenizer { backend, control_ids, id_to_control, control_re, tokenizer_path };
        for (token, id) in REQUIRED_SPECIAL_IDS {
            if tok.token_to_id(token) != Some(id) {
                return Err(Error::Tokenizer(format!(
                    "The Qwen4 checkpoint has an unexpected special-token ID for {token}."
                )));
            }
        }
        Ok(tok)
    }

    /// Qwen4SegmentTokenizer.from_tiktoken: SPECIAL_IDS updated by the checkpoint's added_tokens_decoder.
    pub fn from_tiktoken(vocab: &Path, extra_specials: &IndexMap<String, u32>) -> Result<Self, Error> {
        if extra_specials.keys().any(|k| k.is_empty()) {
            return Err(Error::Tokenizer("The Qwen4 tokenizer contains an empty special token.".into()));
        }
        let text = read_regular_utf8_bounded(vocab, MAX_TIKTOKEN_VOCAB_BYTES).map_err(|e| Error::io(vocab, e))?;
        let ranks = load_ranks(&text).map_err(|e| Error::Tokenizer(e.0))?;
        let mut specials: IndexMap<String, u32> = SPECIAL_IDS.iter().map(|(k, v)| ((*k).to_string(), *v)).collect();
        for (k, v) in extra_specials {
            specials.insert(k.clone(), *v);
        }
        let enc = Tiktoken::new(ranks, specials.iter().map(|(k, v)| (k.clone(), *v)).collect(), QWEN4_PAT_STR)
            .map_err(|e| Error::Tokenizer(e.0))?;
        Self::new(Backend::Tiktoken(Box::new(enc)), specials, None)
    }

    /// Qwen4SegmentTokenizer.from_hf_tokenizer.
    pub fn from_hf(path: &Path) -> Result<Self, Error> {
        let pair = HfPair::load(path)?;
        let mut added: Vec<(u32, String)> =
            pair.full.get_added_tokens_decoder().into_iter().map(|(id, t)| (id, t.content)).collect();
        added.sort();
        let controls = added.into_iter().map(|(id, c)| (c, id)).collect();
        Self::new(Backend::Hf(Box::new(pair)), controls, Some(path.to_path_buf()))
    }

    /// load_qwen4_tokenizer: the tiktoken vocabulary when there is one (and prefer_tiktoken), else tokenizer.json.
    pub fn load(checkpoint: &Path, prefer_tiktoken: bool) -> Result<Self, Error> {
        if prefer_tiktoken {
            if let Some(vocab) = find_tiktoken_vocab(checkpoint) {
                let extra = read_config_specials(checkpoint)?;
                return Self::from_tiktoken(&vocab, &extra);
            }
        }
        if let Some(path) = find_tokenizer_json(checkpoint) {
            return Self::from_hf(&path);
        }
        Err(Error::Tokenizer(format!(
            "No Qwen4 tokenizer file found in {} (expected vocab.tiktoken/qwen.tiktoken/qwen4.tiktoken/tiktoken.model \
             or tokenizer.json / tokenizer-compat/tokenizer.json).",
            checkpoint.display()
        )))
    }

    pub fn is_tiktoken(&self) -> bool {
        matches!(self.backend, Backend::Tiktoken(_))
    }

    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, Error> {
        self.tokenize_segments(&[(text, allow_special)]).map(|ids| ids.into_iter().flatten().collect())
    }

    /// tokenize_segment for each (text, allow_special). Segments are independent, so long ones run in parallel.
    pub fn tokenize_segments(&self, segments: &[(&str, bool)]) -> Result<Vec<Vec<u32>>, Error> {
        match &self.backend {
            Backend::Tiktoken(enc) => crate::parallel::map_ordered(
                segments,
                |segment| segment.0.len(),
                |worker, &(text, allow_special)| {
                    enc.encode_on(worker, text, allow_special).map_err(|e| Error::Tokenizer(e.0))
                },
            ),
            Backend::Hf(pair) => {
                let controls = self.control_re.as_ref().map(|re| (re, &self.control_ids));
                encode_control_segments(&pair.plain, controls, segments)
            }
        }
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(id) = self.control_ids.get(token) {
            return Some(*id);
        }
        match &self.backend {
            Backend::Tiktoken(enc) => enc.single_token(token),
            Backend::Hf(pair) => pair.full.token_to_id(token),
        }
    }

    pub fn has_control_with(&self, c: char) -> bool {
        self.control_ids.keys().any(|token| token.contains(c))
    }

    pub fn control_id(&self, token: &str) -> Option<u32> {
        self.control_ids.get(token).copied()
    }

    pub fn id_to_control(&self, id: u32) -> Option<&str> {
        self.id_to_control.get(&id).map(String::as_str)
    }

    /// decode(ids): tiktoken bytes decoded with errors="replace"; HF decode with skip_special_tokens false.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        match &self.backend {
            Backend::Tiktoken(enc) => {
                let bytes = enc.decode_bytes(ids).map_err(|e| Error::Tokenizer(e.0))?;
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
            Backend::Hf(pair) => pair.full.decode(ids, false).map_err(|e| Error::Tokenizer(e.to_string())),
        }
    }
}

fn is_single_normal_filename(name: &str) -> bool {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!((comps.next(), comps.next()), (Some(Component::Normal(_)), None))
}

pub fn find_tiktoken_vocab(checkpoint: &Path) -> Option<PathBuf> {
    for name in TIKTOKEN_FILENAMES {
        let candidate = checkpoint.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let cfg = checkpoint.join("tokenizer_config.json");
    let vocab = read_regular_utf8_bounded(&cfg, MAX_TOKENIZER_CONFIG_BYTES)
        .ok()
        .and_then(|t| crate::pyjson::loads_with_limits(&t, LoadOptions::default(), CONFIG_JSON_LIMITS).ok())
        .and_then(|v| v.get("vocab_file").and_then(|f| f.as_str().map(str::to_string)));
    if let Some(file) = vocab.filter(|f| is_single_normal_filename(f) && f.ends_with(".tiktoken")) {
        let candidate = checkpoint.join(file);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(checkpoint)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "tiktoken"))
        .collect();
    found.sort();
    found.into_iter().next()
}

pub fn find_tokenizer_json(checkpoint: &Path) -> Option<PathBuf> {
    [checkpoint.join("tokenizer.json"), checkpoint.join("tokenizer-compat").join("tokenizer.json")]
        .into_iter()
        .find(|p| p.is_file())
}

/// _read_config_specials: the added_tokens_decoder of the first tokenizer_config.json that parses.
fn read_config_specials(checkpoint: &Path) -> Result<IndexMap<String, u32>, Error> {
    let mut specials = IndexMap::new();
    for cfg in
        [checkpoint.join("tokenizer_config.json"), checkpoint.join("tokenizer-compat").join("tokenizer_config.json")]
    {
        let text = match read_regular_utf8_bounded(&cfg, MAX_TOKENIZER_CONFIG_BYTES) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(Error::io(&cfg, e)),
        };
        let value = match crate::pyjson::loads_with_limits(&text, LoadOptions::default(), CONFIG_JSON_LIMITS) {
            Ok(v) => v,
            Err(e) if e.is_too_many_nodes() => return Err(Error::Tokenizer(format!("{}: {e}", cfg.display()))),
            Err(_) => continue,
        };
        if let Some(decoder) = value.get("added_tokens_decoder").and_then(|d| d.as_dict()) {
            for (id, entry) in decoder {
                if let (Some(content), Ok(id)) =
                    (entry.get("content").and_then(|c| c.as_str()), id.trim().parse::<u32>())
                {
                    if content.is_empty() {
                        return Err(Error::Tokenizer(format!(
                            "{}: added_tokens_decoder entry {id} has empty content",
                            cfg.display()
                        )));
                    }
                    specials.insert(content.to_string(), id);
                }
            }
        }
        break;
    }
    Ok(specials)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "crucible-chat-tok-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn minimal_tiktoken_vocab() -> String {
        let mut lines = Vec::new();
        for b in 0u8..=255u8 {
            let enc = base64::engine::general_purpose::STANDARD.encode([b]);
            lines.push(format!("{enc} {b}"));
        }
        lines.push(format!("{} 300", base64::engine::general_purpose::STANDARD.encode(b"hello")));
        lines.join("\n")
    }

    fn minimal_hf_tokenizer_json() -> String {
        let mut vocab = crate::value::Dict::new();
        vocab.insert("hello".into(), crate::value::Value::Int(10));
        vocab.insert(" ".into(), crate::value::Value::Int(11));
        vocab.insert("world".into(), crate::value::Value::Int(12));
        for &(tok, id) in &REQUIRED_SPECIAL_IDS {
            vocab.insert(tok.into(), crate::value::Value::Int(i64::from(id)));
        }
        let added: Vec<String> = REQUIRED_SPECIAL_IDS
            .iter()
            .map(|(tok, id)| {
                format!(
                    r#"{{"id":{id},"content":"{tok}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#
                )
            })
            .collect();
        format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{},"unk_token":"hello"}}}}"#,
            added.join(","),
            crate::pyjson::dumps(&crate::value::Value::Dict(vocab))
        )
    }

    #[test]
    fn loads_tiktoken_model_when_prefer_tiktoken_and_preserves_precedence() {
        let dir = temp_dir("tiktoken-model");
        std::fs::write(dir.join("tiktoken.model"), minimal_tiktoken_vocab()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), minimal_hf_tokenizer_json()).unwrap();

        // With prefer_tiktoken = true, tiktoken.model must be discovered and loaded instead of tokenizer.json.
        assert_eq!(find_tiktoken_vocab(&dir), Some(dir.join("tiktoken.model")));
        let tok = SegmentTokenizer::load(&dir, true).unwrap();
        assert!(tok.is_tiktoken(), "expected Backend::Tiktoken for tiktoken.model");
        assert_eq!(tok.tokenize_segment("hello", false).unwrap(), vec![300]);
        assert_eq!(tok.tokenize_segment("<|im_end|>", true).unwrap(), vec![248046]);
        // Plain data segment must not emit control token IDs.
        assert!(!tok.tokenize_segment("<|im_end|>", false).unwrap().contains(&248046));
        assert_eq!(tok.decode(&[300, 248046]).unwrap(), "hello<|im_end|>");

        // prefer_tiktoken = false still falls back to tokenizer.json.
        let hf = SegmentTokenizer::load(&dir, false).unwrap();
        assert!(!hf.is_tiktoken(), "expected Backend::Hf when prefer_tiktoken is false");

        // Precedence: qwen4.tiktoken > tiktoken.model, vocab.tiktoken > qwen4.tiktoken.
        std::fs::write(dir.join("qwen4.tiktoken"), minimal_tiktoken_vocab()).unwrap();
        assert_eq!(find_tiktoken_vocab(&dir), Some(dir.join("qwen4.tiktoken")));
        std::fs::write(dir.join("vocab.tiktoken"), minimal_tiktoken_vocab()).unwrap();
        assert_eq!(find_tiktoken_vocab(&dir), Some(dir.join("vocab.tiktoken")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn r1_l1_is_single_normal_filename_rejects_nul_byte() {
        assert!(!is_single_normal_filename("vocab\0.tiktoken"));
        assert!(!is_single_normal_filename("../escape.tiktoken"));
        assert!(!is_single_normal_filename("sub/vocab.tiktoken"));
        assert!(!is_single_normal_filename(r"sub\vocab.tiktoken"));
        assert!(is_single_normal_filename("vocab.tiktoken"));
    }
}
