use super::*;
use crate::cli::zero_config::prepare_serve_with;
use crate::testkit::TestDir;
use std::io::Write;

pub(in crate::cli) fn write_gate(dir: &Path, qwen4: bool) {
    fs::create_dir_all(dir).unwrap();
    let (hidden, experts) = if qwen4 { (2048, 256) } else { (2560, 512) };
    let a = 64 * hidden;
    let end = a + 64 * experts;
    fs::write(
        dir.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":32,"lora_alpha":64,"target_modules":["gate"]}"#,
    )
    .unwrap();
    let header = format!(
        r#"{{
        "layers.0.mlp.gate.lora_A.weight":{{"dtype":"BF16","shape":[32,{hidden}],"data_offsets":[0,{a}]}},
        "layers.0.mlp.gate.lora_B.weight":{{"dtype":"BF16","shape":[{experts},32],"data_offsets":[{a},{end}]}}
    }}"#
    );
    let mut file = fs::File::create(dir.join("adapter_model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    // The estimate must reserve even the pairs that the engine later skips as zero.
    file.set_len(8 + header.len() as u64 + end).unwrap();
}

#[test]
fn lora_auto_fit_charges_registered_weights_even_on_text_only_runs() {
    let dir = TestDir::checkpoint("lora-uma", FamilyId::Qwen4Moe);
    dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":21474836480}}"#);
    let adapter = dir.0.join("adapter");
    write_gate(&adapter, true);
    let base = MoeFit::resolve(None, Some(0), false);
    let (fp, storage, moe) = measure_checkpoint_for_run(&dir.0, 0, None, base, false, None).unwrap();
    let layout = QsaLayout {
        streams: 1,
        ctx: 8192,
        reserve_mib: 8192,
        cache_mib: 2048,
        static_backend: std::env::var_os("CRUCIBLE_LOOP_ADAPTER").is_some(),
        ..Default::default()
    };
    let stock = layout.budget(&dir.0, &fp, storage, moe).total();
    let host = HostMemory {
        mem_total_kb: Some(128 << 20),
        mem_available_kb: Some(120 << 20),
        hard_cap_kb: Some(stock.div_ceil(1024)),
        kfd_gfx: vec![],
        class: MemoryClass::Full128G,
    };
    let mut args = [
        "crucible",
        dir.0.to_str().unwrap(),
        "--offline",
        "--no-auto-mtp",
        "--no-vision",
        "--streams=1",
        "--ctx=8192",
        "--mtp-window=0",
        "--prefill=0",
        "--conversation-cache-mib=2048",
        "--host-reserve-mib=8192",
    ]
    .map(String::from)
    .to_vec();
    let prepare = |argv: &[String]| prepare_serve_with(argv, None, &host, &Default::default(), &Default::default());
    prepare(&args).unwrap();
    args.push(format!("--lora={}", adapter.display()));
    let refusal = prepare(&args).unwrap_err();
    assert!(refusal.contains("UMA memory fit"), "{refusal}");
}

fn tensor_file(header: &str) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes
}

const CONFIG: &str = r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":"all-linear"}"#;
const HEAD: &str = r#"{
    "lm_head.lora_A.weight":{"dtype":"BF16","shape":[2,2048],"data_offsets":[0,8192]},
    "lm_head.lora_B.weight":{"dtype":"F16","shape":[248320,2],"data_offsets":[8192,1001472]}
}"#;

#[test]
fn lora_header_read_stops_before_payload_and_expands_f16() {
    let mut bytes = tensor_file(HEAD);
    let size = bytes.len() as u64 + 1_001_472;
    bytes.extend_from_slice(b"payload");
    let mut input = bytes.as_slice();
    let fit = lora::from_reader(CONFIG, &mut input, size, FamilyId::Qwen4Moe, 1.0).unwrap();
    assert_eq!(input, b"payload");
    let device = 8192 + 248_320 * 2 * 4;
    let host = device + 2048 * 2 * 4;
    for native in [true, false] {
        assert_eq!(fit.lora_estimate_bytes(native, 0), device + host + 32 * 2 * 4);
        assert_eq!(fit.lora_estimate_bytes(native, 4096), device + host + 4096 * 2 * 4);
    }
}

#[test]
fn lora_preflight_checks_config_and_complete_non_overlapping_pairs() {
    let check = |config: &str, header: &str| {
        let bytes = tensor_file(header);
        lora::from_reader(config, bytes.as_slice(), bytes.len() as u64 + 1_001_472, FamilyId::Qwen4Moe, 1.0)
    };
    let rslora = CONFIG.replace(":2,", r#":2,"use_rslora":true,"rank_pattern":{},"layers_to_transform":null,"#);
    let f32_a = HEAD.replace("BF16", "F32").replace("8192", "16384").replace("1001472", "1009664");
    let file = tensor_file(&f32_a);
    let size = file.len() as u64 + 1_009_664;
    let fit = lora::from_reader(&rslora, file.as_slice(), size, FamilyId::Qwen4Moe, 1.0).unwrap();
    assert_eq!(fit.lora_estimate_bytes(true, 32), 2 * (16384 + 248_320 * 2 * 4) + 32 * 2 * 4);
    for bad in [
        CONFIG.replace("LORA", "IA3"),
        CONFIG.replace(":2,", ":0,"),
        CONFIG.replace(":2,", ":257,"),
        CONFIG.replace(":2,", ":2.0,"),
        CONFIG.replace(":4,", ":1e-100,"),
        CONFIG.replace(":4,", ":-4,"),
        CONFIG.replace(r#""all-linear""#, "[]"),
        CONFIG.replace(":2,", r#":2,"r":2,"#),
        CONFIG.replace(":2,", r#":2,"bias":"all","#),
        CONFIG.replace(":2,", r#":2,"use_dora":true,"#),
        CONFIG.replace(":2,", r#":2,"rank_pattern":{"a":1},"#),
        CONFIG.replace(":2,", r#":2,"modules_to_save":["gate"],"#),
    ] {
        assert!(check(&bad, HEAD).is_err(), "{bad}");
    }
    for bad in [
        "{}".into(),
        HEAD.replace("lm_head", "embed_tokens"),
        HEAD.replace("BF16", "I16"),
        HEAD.replace("[2,2048]", "[2048,2]"),
        HEAD.replace("[2,2048]", "[true,2048]"),
        HEAD.replace("8192,1001472", "8190,1001470"),
        HEAD.replace("8192,1001472", "8193,1001473"),
        HEAD.replace("0,8192", "0,8190"),
        HEAD.replace("lm_head.lora_B", "language_model.lm_head.lora_A.default"),
        HEAD.split_once(",\n").map(|(a, _)| format!("{a}}}")).unwrap(),
        HEAD.replace("lm_head.lora_B", "layers.0.mlp.gate.lora_B"),
        HEAD.replace(r#""dtype":"F16""#, r#""dtype":"BF16","dtype":"F16""#),
    ] {
        assert!(check(CONFIG, &bad).is_err(), "{bad}");
    }
    for (prefix, size) in [(u64::MAX, 32), (0, 32), (64, 32), (17 << 20, 20 << 20), (16, (512 << 20) + 1)] {
        assert!(lora::from_reader(CONFIG, prefix.to_le_bytes().as_slice(), size, FamilyId::Qwen4Moe, 1.0).is_err());
    }
}

#[test]
fn lora_all_targets_match_compile_geometry_and_share_scratch() {
    for (qwen4, hidden, heads, experts, last) in [(true, 2048, 32, 256, 39), (false, 2560, 48, 512, 47)] {
        let width = heads * 128;
        let inter = hidden / 4;
        let mut tensors = Vec::new();
        let mut offset = 0;
        let mut inputs = 0;
        for (layer, name, input, output) in [
            (0, "linear_attn.in_proj_qkv", hidden, width + 4096),
            (0, "linear_attn.in_proj_z", hidden, width),
            (0, "linear_attn.in_proj_a", hidden, heads),
            (0, "linear_attn.in_proj_b", hidden, heads),
            (0, "linear_attn.out_proj", width, hidden),
            (last, "self_attn.q_proj", hidden, width * 2),
            (last, "self_attn.k_proj", hidden, 512),
            (last, "self_attn.v_proj", hidden, 512),
            (last, "self_attn.o_proj", width, hidden),
            (0, "mlp.gate", hidden, experts),
            (0, "mlp.shared_expert.gate_proj", hidden, inter),
            (0, "mlp.shared_expert.up_proj", hidden, inter),
            (0, "mlp.shared_expert.down_proj", inter, hidden),
            (0, "lm_head", hidden, 248_320),
        ] {
            let stem = if name == "lm_head" {
                "language_model.lm_head".into()
            } else {
                format!("model.layers.{layer}.{name}")
            };
            inputs += input;
            for (side, rows, cols) in [("A", 2, input), ("B", output, 2)] {
                let end = offset + rows * cols * 2;
                tensors.push(format!(r#""{stem}.lora_{side}.weight":{{"dtype":"BF16","shape":[{rows},{cols}],"data_offsets":[{offset},{end}]}}"#));
                offset = end;
            }
        }
        let header = format!("{{{}}}", tensors.join(","));
        let check = |config: &str, text: &str| {
            let bytes = tensor_file(text);
            lora::from_reader(
                config,
                bytes.as_slice(),
                bytes.len() as u64 + offset,
                if qwen4 { FamilyId::Qwen4Moe } else { FamilyId::FlashNext },
                1.0,
            )
        };
        let fit = check(CONFIG, &header).unwrap();
        let native = 2 * offset + inputs * 2 * 4 + 32 * 2 * heads * 4 + 512 * 2 * 4;
        let rotation = (2 * width + inter) * 2 * (4 + 2);
        let fallback = (32 * (2 * hidden + 3 * inter) + 512) * 4;
        assert_eq!(fit.lora_estimate_bytes(true, 512), native);
        assert_eq!(fit.lora_estimate_bytes(false, 512), native + rotation + fallback);
        let restricted = CONFIG.replace(":2,", r#":2,"layers_to_transform":[0],"#);
        assert!(check(&restricted, &header).is_err());
        for layer in ["00", "-1", "3", "48"] {
            assert!(check(CONFIG, &header.replace("layers.0.", &format!("layers.{layer}."))).is_err());
        }
    }
}

fn nano_header(pairs: &[(i64, &str, u64, u64, u64)]) -> (String, String, u64) {
    let mut tensors = Vec::new();
    let mut ranks = Vec::new();
    let mut offset = 0;
    for &(block, module, rank, input, output) in pairs {
        let stem = format!("layers.{block}.{module}");
        if rank != 64 {
            ranks.push(format!(r#""{stem}":{rank}"#));
        }
        for (side, rows, cols) in [("A", rank, input), ("B", output, rank)] {
            let end = offset + rows * cols * 2;
            tensors.push(format!(
                r#""base_model.model.{stem}.lora_{side}.weight":{{"dtype":"BF16","shape":[{rows},{cols}],"data_offsets":[{offset},{end}]}}"#
            ));
            offset = end;
        }
    }
    let targets: std::collections::BTreeSet<_> = pairs.iter().map(|p| p.1).collect();
    let targets = targets.into_iter().map(|name| format!(r#""{name}""#)).collect::<Vec<_>>().join(",");
    let config = format!(
        r#"{{"peft_type":"LORA","r":64,"lora_alpha":8,"use_rslora":true,"target_modules":[{targets}],"rank_pattern":{{{}}}}}"#,
        ranks.join(",")
    );
    (config, format!("{{{}}}", tensors.join(",")), offset)
}

fn nano_fit(config: &str, header: &str, payload: u64) -> Result<u64, &'static str> {
    let bytes = tensor_file(header);
    lora::from_reader(config, bytes.as_slice(), bytes.len() as u64 + payload, FamilyId::NemoChonk, 1.0)
        .map(|fit| fit.nano_bytes())
}

#[test]
fn lora_nano_mixed_rank_adapter_matches_all_29_pairs_and_uma_peak() {
    let mut pairs = vec![];
    for block in [32, 33, 34, 36, 37] {
        pairs.extend([
            (block, "ffn.shared_w1", 8, 3072, 4096),
            (block, "ffn.shared_w2", 64, 4096, 3072),
            (block, "ffn.routed_expert_down_proj", 8, 3072, 768),
            (block, "ffn.routed_expert_up_proj", 8, 768, 3072),
        ]);
    }
    for block in [32, 36] {
        pairs.push((block, "self_attn.q_proj", 8, 3072, 4096));
        pairs.push((block, "self_attn.v_proj", 8, 3072, 256));
    }
    for block in [33, 34, 35, 37] {
        pairs.push((block, "self_attn.o_proj", 8, 1536, 3072));
    }
    pairs.push((38, "ffn.w2", 32, 12288, 3072));
    assert_eq!(pairs.len(), 29);
    let (cfg, header, payload) = nano_header(&pairs);
    let cfg = cfg.replace(r#""rank_pattern""#, r#""alpha_pattern":{"layers.38.ffn.w2":6.0},"rank_pattern""#);
    assert_eq!(payload, 7_389_184);
    let expected = payload * 2 + 4 * 64 * 16_384 + 192 * 1024;
    assert_eq!(nano_fit(&cfg, &header, payload), Ok(expected));
    for (block, mixer) in [(32, 57), (33, 59), (34, 61), (35, 63), (36, 64), (37, 66), (38, 68)] {
        assert_eq!(lora::nano_sublayer(block, "self_attn.o_proj").unwrap().0, mixer);
    }
    assert_eq!(lora::nano_sublayer(35, "ffn.shared_w1"), None);
    assert_eq!(lora::nano_sublayer(38, "ffn.w2"), Some((69, b'-')));
    let canonical = cfg.replace("layers.38.ffn.w2", "model.language_model.layers.38.ffn.w2");
    let prefixed = header.replace("model.layers.", "model.model.language_model.layers.");
    assert_eq!(nano_fit(&canonical, &prefixed, payload), Ok(expected));
    assert_eq!(nano_fit(&cfg.replace("layers.38.ffn.w2", "ffn.w2"), &header, payload), Ok(expected));
    for bad in [
        cfg.replace(":6.0", ":0.0"),
        cfg.replace(":6.0", ":1e-100"),
        cfg.replace(":6.0", ":true"),
        cfg.replace(":32}", ":33}"),
        cfg.replace(
            r#""layers.32.ffn.shared_w1":8"#,
            r#""layers.32.ffn.shared_w1":8,"model.layers.32.ffn.shared_w1":8"#,
        ),
        cfg.replace("layers.38.ffn.w2", "layers.39.ffn.w2"),
        cfg.replace("layers.38.ffn.w2", ".*ffn.w2"),
        cfg.replace(r#""ffn.w2""#, r#""ffn.w1""#),
        cfg.replace(r#""ffn.w2""#, r#""ffn.w2","ffn.w1""#),
        cfg.replace(r#""layers.38.ffn.w2":6.0"#, r#""layers.38.ffn.w2":6.0,"w2":6.0"#),
        cfg.replace("layers.32.ffn.shared_w1", "layers.35.ffn.shared_w1"),
    ] {
        assert!(nano_fit(&bad, &header, payload).is_err(), "{bad}");
    }
    for bad in [
        header.replace("BF16", "F16"),
        header.replacen("model.layers.", "model.language_model.layers.", 1),
        header.replace("layers.32.", "layers.032."),
        header.replace("layers.32.", "layers.40."),
        header.replace("self_attn.q_proj", "self_attn.o_proj"),
        header.replace("layers.35.self_attn", "layers.32.self_attn"),
        header.replace("ffn.w2", "ffn.w1"),
        header.replace("ffn.shared_w1", "ffn.gate"),
        header.replace("layers.38.ffn.w2.lora_A", "layers.38.ffn.w2.lora_B.default"),
    ] {
        assert!(nano_fit(&cfg, &bad, payload).is_err());
    }
}

#[test]
fn lora_nano_checks_effective_scale_and_only_reserves_raw_input_for_w1() {
    let (cfg, header, payload) = nano_header(&[(32, "self_attn.q_proj", 8, 3072, 4096)]);
    let bytes = tensor_file(&header);
    let inspect = |cfg: &str, scale| {
        lora::from_reader(cfg, bytes.as_slice(), bytes.len() as u64 + payload, FamilyId::NemoChonk, scale)
            .map(|fit| fit.nano_bytes())
    };
    assert_eq!(inspect(&cfg, 64.0), Ok(2 * payload + 4 * 8 * 16_384));
    let huge = cfg.replace(r#""lora_alpha":8"#, r#""lora_alpha":1e38"#);
    assert!(inspect(&huge, 1.0).is_ok());
    assert!(inspect(&huge, 64.0).is_err());
    assert!(inspect(&cfg, f32::from_bits(1)).is_err());
}

#[test]
fn lora_nano_uses_registered_max_rank_and_rejects_wrong_sublayers() {
    let (cfg, header, bytes) = nano_header(&[
        (32, "self_attn.k_proj", 4, 3072, 256),
        (32, "self_attn.o_proj", 16, 4096, 3072),
        (38, "ffn.w1", 8, 3072, 12288),
    ]);
    assert_eq!(nano_fit(&cfg, &header, bytes), Ok(2 * bytes + 4 * 16 * 16_384 + 192 * 1024));
    for (layer, module, input, output) in [
        (35, "ffn.shared_w2", 4096, 3072),
        (33, "self_attn.k_proj", 3072, 256),
        (32, "self_attn.o_proj", 1536, 3072),
        (38, "ffn.shared_w1", 3072, 4096),
        (36, "ffn.w1", 3072, 12288),
        (72, "self_attn.q_proj", 3072, 4096),
    ] {
        let (cfg, header, bytes) = nano_header(&[(layer, module, 64, input, output)]);
        assert!(nano_fit(&cfg, &header, bytes).is_err());
    }
}
