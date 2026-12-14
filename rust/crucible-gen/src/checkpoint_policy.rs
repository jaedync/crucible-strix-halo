//! Dense-checkpoint detection for MoE-only CLI flags (`--moe-top-k`, `--moe-alpha-norm`).
use std::fs;
use std::path::Path;

/// Returns `true` when `<checkpoint>/config.json` identifies a dense (non-MoE) model:
/// top-level or nested `text_config.model_type` of `"qwen4"` / `"qwen4_text"`, or explicit `"num_experts": 0`.
pub fn is_dense_checkpoint(checkpoint: &Path) -> bool {
    let Ok(text) = fs::read_to_string(checkpoint.join("config.json")) else {
        return false;
    };
    is_dense_config_json(&text)
}

pub fn validate_moe_flags(checkpoint: &str, moe_top_k: Option<i32>, moe_alpha_norm: bool) -> Result<(), String> {
    if (moe_top_k.is_some() || moe_alpha_norm) && is_dense_checkpoint(Path::new(checkpoint)) {
        return Err(
            "--moe-top-k and --moe-alpha-norm apply only to MoE models; remove them for dense checkpoints".into(),
        );
    }
    Ok(())
}

fn is_dense_config_json(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut top_model_type: Option<String> = None;
    let mut text_model_type: Option<String> = None;
    let mut num_experts_zero = false;

    skip_ws(bytes, &mut i);
    if i >= bytes.len() || bytes[i] != b'{' {
        return false;
    }
    i += 1;
    parse_object(bytes, &mut i, false, &mut top_model_type, &mut text_model_type, &mut num_experts_zero);

    if matches!(top_model_type.as_deref(), Some("qwen4" | "qwen4_text"))
        || matches!(text_model_type.as_deref(), Some("qwen4" | "qwen4_text"))
    {
        return true;
    }
    num_experts_zero
}

fn parse_object(
    bytes: &[u8],
    i: &mut usize,
    in_text_config: bool,
    top_model_type: &mut Option<String>,
    text_model_type: &mut Option<String>,
    num_experts_zero: &mut bool,
) {
    loop {
        skip_ws(bytes, i);
        if *i >= bytes.len() {
            return;
        }
        if bytes[*i] == b'}' {
            *i += 1;
            return;
        }
        let Some(key) = parse_string(bytes, i) else {
            return;
        };
        skip_ws(bytes, i);
        if *i >= bytes.len() || bytes[*i] != b':' {
            return;
        }
        *i += 1;
        skip_ws(bytes, i);
        if *i >= bytes.len() {
            return;
        }
        match key.as_str() {
            "model_type" if bytes[*i] == b'"' => {
                if let Some(val) = parse_string(bytes, i) {
                    if in_text_config {
                        *text_model_type = Some(val);
                    } else {
                        *top_model_type = Some(val);
                    }
                }
            }
            "num_experts" => {
                let start = *i;
                skip_value(bytes, i);
                if let Ok(tok) = std::str::from_utf8(&bytes[start..*i]) {
                    if tok.trim() == "0" {
                        *num_experts_zero = true;
                    }
                }
            }
            "text_config" if !in_text_config && bytes[*i] == b'{' => {
                *i += 1;
                parse_object(bytes, i, true, top_model_type, text_model_type, num_experts_zero);
            }
            _ => skip_value(bytes, i),
        }
        skip_ws(bytes, i);
        if *i < bytes.len() && bytes[*i] == b',' {
            *i += 1;
        }
    }
}

fn skip_ws(bytes: &[u8], i: &mut usize) {
    while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
        *i += 1;
    }
}

fn parse_string(bytes: &[u8], i: &mut usize) -> Option<String> {
    if *i >= bytes.len() || bytes[*i] != b'"' {
        return None;
    }
    *i += 1;
    let mut out = String::new();
    while *i < bytes.len() {
        let b = bytes[*i];
        *i += 1;
        if b == b'"' {
            return Some(out);
        }
        if b == b'\\' {
            if *i >= bytes.len() {
                return None;
            }
            let esc = bytes[*i];
            *i += 1;
            out.push(esc as char);
        } else {
            out.push(b as char);
        }
    }
    None
}

fn skip_value(bytes: &[u8], i: &mut usize) {
    skip_ws(bytes, i);
    if *i >= bytes.len() {
        return;
    }
    match bytes[*i] {
        b'"' => {
            let _ = parse_string(bytes, i);
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            while *i < bytes.len() {
                match bytes[*i] {
                    b'"' => {
                        let _ = parse_string(bytes, i);
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' | b']' => {
                        *i += 1;
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return;
                        }
                    }
                    _ => *i += 1,
                }
            }
        }
        _ => {
            while *i < bytes.len() && !matches!(bytes[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                *i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_moe_flags_on_dense_and_allows_on_moe() {
        let base = std::env::temp_dir().join(format!("crucible-gen-dense-policy-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cases = [
            ("qwen4_dense", r#"{"model_type":"qwen4","hidden_size":2048}"#, true),
            ("qwen4_text", r#"{"text_config":{"model_type":"qwen4_text","hidden_size":2048}}"#, true),
            ("num_experts_0", r#"{"model_type":"custom","num_experts":0}"#, true),
            ("qwen4_moe", r#"{"model_type":"qwen4_moe","num_experts":256}"#, false),
            ("flashnext", r#"{"model_type":"qwen4_exp","num_experts":512}"#, false),
            ("missing_cfg", "", false),
        ];
        for (name, cfg, dense) in cases {
            let dir = base.join(name);
            fs::create_dir_all(&dir).unwrap();
            if !cfg.is_empty() {
                fs::write(dir.join("config.json"), cfg).unwrap();
            }
            let s = dir.to_string_lossy();
            assert_eq!(is_dense_checkpoint(&dir), dense, "case {name}");
            assert!(validate_moe_flags(&s, None, false).is_ok(), "case {name} default");
            assert_eq!(validate_moe_flags(&s, Some(12), false).is_err(), dense, "case {name} top_k");
            assert_eq!(validate_moe_flags(&s, None, true).is_err(), dense, "case {name} alpha_norm");
            assert_eq!(validate_moe_flags(&s, Some(12), true).is_err(), dense, "case {name} both");
        }
        let _ = fs::remove_dir_all(&base);
    }
}
