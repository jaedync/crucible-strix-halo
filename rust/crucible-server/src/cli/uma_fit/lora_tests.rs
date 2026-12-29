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
    let fit = lora::from_reader(CONFIG, &mut input, size, true).unwrap();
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
        lora::from_reader(config, bytes.as_slice(), bytes.len() as u64 + 1_001_472, true)
    };
    let rslora = CONFIG.replace(":2,", r#":2,"use_rslora":true,"rank_pattern":{},"layers_to_transform":null,"#);
    let f32_a = HEAD.replace("BF16", "F32").replace("8192", "16384").replace("1001472", "1009664");
    let file = tensor_file(&f32_a);
    let size = file.len() as u64 + 1_009_664;
    let fit = lora::from_reader(&rslora, file.as_slice(), size, true).unwrap();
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
        assert!(lora::from_reader(CONFIG, prefix.to_le_bytes().as_slice(), size, true).is_err());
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
            lora::from_reader(config, bytes.as_slice(), bytes.len() as u64 + offset, qwen4)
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
