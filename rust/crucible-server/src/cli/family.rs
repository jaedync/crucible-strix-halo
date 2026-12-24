//! Single model-family registry, checkpoint detector, and capability table for `crucible-server`.
//!
//! Every CLI default, plugin/binary lookup, UMA budget allowance, paged-KV cache rule, and flag check
//! reads [`FAMILY_CAPABILITIES`] instead of maintaining a parallel family list.
use super::formats;
use crucible_chat::{pyjson, Value};
use std::path::Path;

/// Canonical model family identifier detected once from checkpoint metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FamilyId {
    NemoChonk,
    DeepseekV41,
    Glm,
    Inkling,
    MuseGlimmer,
    Hy4,
    Qwen4Dense,
    Qwen4Moe,
    FlashNext,
    Unknown,
}

/// Paged KV pool policy for a model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPoolKind {
    None,
    /// Paged when `!static_backend && short_streams == 0`.
    QsaPaged,
    /// Unified paged KV pool always active in batch mode (`!serial`).
    AlwaysPaged,
}

/// Step-down preference when `zero_config` tightens implicit defaults for a paged family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepDownOrder {
    None,
    /// GLM-5.3: 77.6 MiB per-slot KDA state makes stream reduction cheaper than dropping cache.
    StreamsFirst,
    /// DeepSeek-V4.1: 3.1 MiB per-slot state makes cache reduction cheaper than dropping streams.
    CacheFirst,
}

/// Vision preprocessing template identifier for a model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionTemplate {
    None,
    Qwen,
    FlashNext,
    Glm5Next,
    DeepseekV41,
    NemoChonk,
    Hy4,
}

/// Verified per-family startup, memory, cache, and CLI capability metadata.
#[derive(Clone, Copy, Debug)]
pub struct FamilyCapabilities {
    pub id: FamilyId,
    pub plugin_name: &'static str,
    /// Canonical engine `ready.model.arch` identifier, or `None` for [`FamilyId::Unknown`].
    pub engine_arch: Option<&'static str>,
    pub engine_binary: &'static str,
    pub default_model_name: Option<&'static str>,
    pub catalog_alias: Option<&'static str>,
    pub kv_pool: KvPoolKind,
    pub has_cache_at_zero: bool,
    pub host_reserve_without_cache: bool,
    /// True when the family's C++ serve backend accepts `--admission-reserve-mib` on its CLI.
    pub accepts_admission_reserve_mib: bool,
    pub budget_reclaim_gib: u64,
    pub step_down: StepDownOrder,
    pub supports_dflash: bool,
    pub dflash_batch_only: bool,
    pub dflash_tree_max_streams: i64,
    pub supports_lora: bool,
    pub supports_ablate: bool,
    pub supports_startup_moe_override: bool,
    pub supports_kv_cache_quant: bool,
    pub supports_serial: bool,
    pub serial_sends_mtp_prefix: bool,
    pub supports_state_dir: bool,
    pub has_ple_table: bool,
    /// Enable `CRUCIBLE_PLE_HOST=1` automatically when a PLE sidecar exists and env is unset.
    pub auto_ple_host: bool,
    /// Prefix `--vision` tower faults with the family display name in zero-config pre-flight.
    pub prefix_vision_fault_with_family: bool,
    /// Inject `--host-reserve-mib` even when `--conversation-cache-mib` was passed explicitly.
    pub always_inject_host_reserve_with_cache: bool,
    pub auto_mtp_patch: bool,
    pub inject_mtp_window: bool,
    pub default_mtp_window: i64,
    pub default_thinking: bool,
    pub default_extend_tool_tails: bool,
    pub default_lookup: i64,
    pub default_spec: i64,
    pub max_spec: i64,
    pub dflash_spec: Option<i64>,
    pub sampled_spec_cap: Option<i64>,
    pub default_native_positions: i64,
    pub default_ctx: i64,
    pub vision_template: VisionTemplate,
}

/// Complete ordered capability table covering all ten [`FamilyId`] variants.
pub const FAMILY_CAPABILITIES: [FamilyCapabilities; 10] = [
    FamilyCapabilities {
        id: FamilyId::NemoChonk,
        plugin_name: "nemochonk",
        engine_arch: Some("nemochonk"),
        engine_binary: "crucible-nemochonk",
        default_model_name: Some("nemochonk-nano-95b-a7b-preview"),
        catalog_alias: Some("nemochonk"),
        kv_pool: KvPoolKind::AlwaysPaged,
        // nemochonk_serve.cc:122 requires cache_mib > 0 for session replay.
        has_cache_at_zero: false,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::None,
        supports_dflash: true,
        dflash_batch_only: true,
        dflash_tree_max_streams: 8,
        supports_lora: false,
        supports_ablate: true,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_serial: false,
        serial_sends_mtp_prefix: false,
        supports_state_dir: true,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: false,
        default_mtp_window: 4096,
        default_thinking: true,
        default_extend_tool_tails: true,
        default_lookup: 0,
        default_spec: 3,
        max_spec: 5,
        dflash_spec: Some(15),
        sampled_spec_cap: Some(3),
        default_native_positions: super::nemochonk::MAX_CONTEXT,
        default_ctx: super::nemochonk::MAX_CONTEXT,
        vision_template: VisionTemplate::NemoChonk,
    },
    FamilyCapabilities {
        id: FamilyId::DeepseekV41,
        plugin_name: "deepseekv41",
        engine_arch: Some("deepseek_v41"),
        engine_binary: formats::DEEPSEEKV41_ENGINE_NAME,
        default_model_name: Some(formats::DEEPSEEKV41_MODEL_NAME),
        catalog_alias: Some("deepseek"),
        kv_pool: KvPoolKind::AlwaysPaged,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::CacheFirst,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        supports_lora: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_serial: true,
        serial_sends_mtp_prefix: false,
        supports_state_dir: true,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: true,
        always_inject_host_reserve_with_cache: true,
        auto_mtp_patch: false,
        inject_mtp_window: true,
        default_mtp_window: 4096,
        default_thinking: true,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: formats::DEEPSEEKV41_MAX_POSITION_EMBEDDINGS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::DeepseekV41,
    },
    FamilyCapabilities {
        id: FamilyId::Glm,
        plugin_name: "glm5next",
        engine_arch: Some("glm5_next"),
        engine_binary: formats::GLM5NEXT_ENGINE_NAME,
        default_model_name: Some(formats::GLM5NEXT_MODEL_NAME),
        catalog_alias: Some("glm5"),
        kv_pool: KvPoolKind::AlwaysPaged,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::StreamsFirst,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        supports_lora: false,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: false,
        supports_serial: true,
        serial_sends_mtp_prefix: false,
        supports_state_dir: true,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: true,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: true,
        default_mtp_window: 4096,
        default_thinking: true,
        default_extend_tool_tails: false,
        default_lookup: 7,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: formats::GLM5NEXT_MAX_POSITION_EMBEDDINGS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::Glm5Next,
    },
    FamilyCapabilities {
        id: FamilyId::Inkling,
        plugin_name: "inkling2",
        engine_arch: Some("inkling2_loop"),
        engine_binary: formats::INKLING2_ENGINE_NAME,
        default_model_name: Some(formats::INKLING2_MODEL_NAME),
        catalog_alias: Some("inkling2"),
        kv_pool: KvPoolKind::None,
        has_cache_at_zero: false,
        host_reserve_without_cache: false,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: true,
        dflash_batch_only: true,
        dflash_tree_max_streams: 1,
        supports_lora: false,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: false,
        supports_serial: true,
        serial_sends_mtp_prefix: false,
        supports_state_dir: false,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: false,
        default_mtp_window: 4096,
        default_thinking: true,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: formats::INKLING2_MAX_POSITION_EMBEDDINGS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::None,
    },
    FamilyCapabilities {
        id: FamilyId::MuseGlimmer,
        plugin_name: "muse_glimmer",
        engine_arch: Some("muse_glimmer"),
        engine_binary: formats::MUSE_GLIMMER_ENGINE_NAME,
        default_model_name: Some(formats::MUSE_GLIMMER_MODEL_NAME),
        catalog_alias: Some("muse-glimmer"),
        kv_pool: KvPoolKind::None,
        has_cache_at_zero: false,
        host_reserve_without_cache: false,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: true,
        dflash_batch_only: true,
        dflash_tree_max_streams: 8,
        supports_lora: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_serial: true,
        serial_sends_mtp_prefix: false,
        supports_state_dir: false,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: false,
        default_mtp_window: 4096,
        default_thinking: true,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 0,
        max_spec: 0,
        dflash_spec: Some(15),
        sampled_spec_cap: None,
        default_native_positions: formats::MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::None,
    },
    FamilyCapabilities {
        id: FamilyId::Hy4,
        plugin_name: "hy4",
        engine_arch: Some("hy_v4_flash"),
        engine_binary: formats::HY4_ENGINE_NAME,
        default_model_name: Some(formats::HY4_MODEL_NAME),
        catalog_alias: None,
        kv_pool: KvPoolKind::None,
        has_cache_at_zero: false,
        host_reserve_without_cache: false,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        supports_lora: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_serial: false,
        serial_sends_mtp_prefix: false,
        supports_state_dir: false,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: false,
        default_mtp_window: 0,
        default_thinking: false,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 0,
        max_spec: 0,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: crate::rope::ROPE_NATIVE_POSITIONS,
        default_ctx: 32_768,
        vision_template: VisionTemplate::Hy4,
    },
    FamilyCapabilities {
        id: FamilyId::Qwen4Dense,
        plugin_name: "qwen4",
        engine_arch: Some("qwen4_dense"),
        engine_binary: formats::QWEN4_ENGINE_NAME,
        default_model_name: Some(formats::QWEN4_DENSE_MODEL_NAME),
        catalog_alias: None,
        kv_pool: KvPoolKind::QsaPaged,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        supports_lora: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_serial: true,
        serial_sends_mtp_prefix: true,
        supports_state_dir: true,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: true,
        default_mtp_window: 0,
        default_thinking: true,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: formats::QWEN4_MAX_POSITION_EMBEDDINGS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::Qwen,
    },
    FamilyCapabilities {
        id: FamilyId::Qwen4Moe,
        plugin_name: "qwen4",
        engine_arch: Some("qwen4_moe"),
        engine_binary: formats::QWEN4_ENGINE_NAME,
        default_model_name: Some(formats::QWEN4_MODEL_NAME),
        catalog_alias: Some("qwen4"),
        kv_pool: KvPoolKind::QsaPaged,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: true,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        supports_lora: true,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: true,
        supports_serial: true,
        serial_sends_mtp_prefix: true,
        supports_state_dir: true,
        has_ple_table: true,
        auto_ple_host: true,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: true,
        inject_mtp_window: true,
        default_mtp_window: 0,
        default_thinking: true,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: formats::QWEN4_MAX_POSITION_EMBEDDINGS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::Qwen,
    },
    FamilyCapabilities {
        id: FamilyId::FlashNext,
        plugin_name: "flashnext",
        engine_arch: Some("qwen4_exp"),
        engine_binary: "crucible",
        default_model_name: Some(formats::FLASHNEXT_MODEL_NAME),
        catalog_alias: Some("flash-next"),
        kv_pool: KvPoolKind::QsaPaged,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        supports_lora: true,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: true,
        supports_serial: true,
        serial_sends_mtp_prefix: true,
        supports_state_dir: true,
        has_ple_table: true,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: true,
        default_mtp_window: 4096,
        default_thinking: false,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: crate::rope::ROPE_NATIVE_POSITIONS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::FlashNext,
    },
    // Unrecognized checkpoints default to the legacy Flash-Next binary (`crucible`) for basic
    // startup and QSA weight/slot fallback estimation, but stay fail-closed on family-specific flags
    // (`supports_*: false`) and skip QSA-only sidecar accounting (`has_ple_table: false`,
    // `kv_pool: KvPoolKind::None`) so unknown directories never get charged for QSA PLE or vision_k6
    // sidecars or gain implicit paged-KV assumptions.
    FamilyCapabilities {
        id: FamilyId::Unknown,
        plugin_name: "flashnext",
        engine_arch: None,
        engine_binary: "crucible",
        default_model_name: None,
        catalog_alias: None,
        kv_pool: KvPoolKind::None,
        has_cache_at_zero: false,
        host_reserve_without_cache: false,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        supports_lora: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_serial: true,
        serial_sends_mtp_prefix: true,
        supports_state_dir: false,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: false,
        auto_mtp_patch: false,
        inject_mtp_window: false,
        default_mtp_window: 4096,
        default_thinking: false,
        default_extend_tool_tails: true,
        default_lookup: 7,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: crate::rope::ROPE_NATIVE_POSITIONS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::FlashNext,
    },
];

impl FamilyId {
    /// All ten variants in canonical precedence order.
    pub const ALL: [FamilyId; 10] = [
        Self::NemoChonk,
        Self::DeepseekV41,
        Self::Glm,
        Self::Inkling,
        Self::MuseGlimmer,
        Self::Hy4,
        Self::Qwen4Dense,
        Self::Qwen4Moe,
        Self::FlashNext,
        Self::Unknown,
    ];

    /// Return the static capability record for this family.
    pub const fn caps(self) -> &'static FamilyCapabilities {
        let idx = match self {
            Self::NemoChonk => 0,
            Self::DeepseekV41 => 1,
            Self::Glm => 2,
            Self::Inkling => 3,
            Self::MuseGlimmer => 4,
            Self::Hy4 => 5,
            Self::Qwen4Dense => 6,
            Self::Qwen4Moe => 7,
            Self::FlashNext => 8,
            Self::Unknown => 9,
        };
        &FAMILY_CAPABILITIES[idx]
    }

    /// Resolve an engine `ready.model.arch` string to its canonical [`FamilyId`].
    pub fn from_engine_arch(arch: &str) -> Self {
        for cap in &FAMILY_CAPABILITIES {
            if cap.engine_arch == Some(arch) {
                return cap.id;
            }
        }
        Self::Unknown
    }

    /// True for Qwen4 MoE and Qwen4 dense checkpoints.
    pub const fn is_qwen4(self) -> bool {
        matches!(self, Self::Qwen4Moe | Self::Qwen4Dense)
    }

    /// True for QSA-family checkpoints (Flash-Next, Qwen4 MoE, Qwen4 dense).
    pub const fn is_qsa(self) -> bool {
        matches!(self.caps().kv_pool, KvPoolKind::QsaPaged)
    }

    /// Human-readable family label for error messages and help text.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::NemoChonk => "NemoChonk",
            Self::DeepseekV41 => "DeepSeek-V4.1",
            Self::Glm => "GLM-5.3-Flash",
            Self::Inkling => "Inkling 2",
            Self::MuseGlimmer => "Muse-Glimmer",
            Self::Hy4 => "Hy4-flash",
            Self::Qwen4Dense => "Qwen4 dense",
            Self::Qwen4Moe => "Qwen4-35B-A3B",
            Self::FlashNext => "Flash-Next",
            Self::Unknown => "unknown",
        }
    }

    /// Help-text product name for user-facing option lists.
    pub const fn help_name(self) -> &'static str {
        match self {
            Self::NemoChonk => "NemoChonk",
            Self::DeepseekV41 => "DeepSeek-V4.1",
            Self::Glm => "GLM-5.3-Flash",
            Self::Inkling => "Inkling 2 Mini",
            Self::MuseGlimmer => "Muse-Glimmer-1.5-30B",
            Self::Hy4 => "HY4",
            Self::Qwen4Dense => "Qwen4-27B",
            Self::Qwen4Moe => "Qwen4-35B-A3B",
            Self::FlashNext => "Flash-Next",
            Self::Unknown => "unknown",
        }
    }
}

/// Detect the model family of `checkpoint` by parsing `config.json` (or K4-MC `config.k8.json`) once.
///
/// Exact precedence order:
/// 1. `NemoChonk` (`params.json`)
/// 2. `DeepseekV41`
/// 3. `Glm`
/// 4. `Inkling`
/// 5. `MuseGlimmer`
/// 6. `Hy4` (including K4-MC packs)
/// 7. `Qwen4Dense`
/// 8. `Qwen4Moe`
/// 9. `FlashNext`
/// 10. `Unknown`
pub fn detect_family(checkpoint: &Path) -> FamilyId {
    if super::nemochonk::is_nano(checkpoint) {
        return FamilyId::NemoChonk;
    }
    let cfg_path = formats::config_path(checkpoint, None);
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return FamilyId::Unknown;
    };
    let Ok(Value::Dict(config)) = pyjson::loads(&raw) else {
        return FamilyId::Unknown;
    };
    let model_type = config.get("model_type").and_then(Value::as_str);
    if matches!(model_type, Some(formats::DEEPSEEKV41_MODEL_TYPE | formats::DEEPSEEKV41_TEXT_MODEL_TYPE)) {
        return FamilyId::DeepseekV41;
    }
    if matches!(model_type, Some(formats::GLM5NEXT_MODEL_TYPE | formats::GLM5NEXT_TEXT_MODEL_TYPE)) {
        return FamilyId::Glm;
    }
    if model_type == Some(formats::INKLING2_MODEL_TYPE) {
        return FamilyId::Inkling;
    }
    let is_muse = matches!(model_type, Some(formats::MUSE_GLIMMER_MODEL_TYPE | formats::MUSE_GLIMMER_TEXT_MODEL_TYPE))
        || config
            .get("text_config")
            .and_then(Value::as_dict)
            .and_then(|t| t.get("model_type"))
            .and_then(Value::as_str)
            .is_some_and(|mt| matches!(mt, formats::MUSE_GLIMMER_MODEL_TYPE | formats::MUSE_GLIMMER_TEXT_MODEL_TYPE));
    if is_muse {
        return FamilyId::MuseGlimmer;
    }
    if model_type == Some(formats::HY4_MODEL_TYPE) {
        return FamilyId::Hy4;
    }
    if model_type.is_some_and(|t| formats::QWEN4_DENSE_MODEL_TYPES.contains(&t)) {
        return FamilyId::Qwen4Dense;
    }
    if model_type.is_some_and(|t| formats::QWEN4_MOE_MODEL_TYPES.contains(&t)) {
        let hidden = match config.get("text_config") {
            Some(Value::Dict(t)) if t.contains_key("hidden_size") => t.get("hidden_size"),
            _ => config.get("hidden_size"),
        };
        let is_qwen4_hidden = match hidden {
            Some(Value::Int(i)) => *i == formats::QWEN4_HIDDEN_SIZE,
            Some(Value::Float(f)) => *f == formats::QWEN4_HIDDEN_SIZE as f64,
            _ => false,
        };
        if is_qwen4_hidden {
            return FamilyId::Qwen4Moe;
        }
    }
    if model_type.is_some_and(|t| formats::FLASHNEXT_MODEL_TYPES.contains(&t)) {
        return FamilyId::FlashNext;
    }
    FamilyId::Unknown
}

/// Unique plugin family names across all concrete families in [`FAMILY_CAPABILITIES`].
pub fn unique_plugin_names() -> Vec<&'static str> {
    let mut out = Vec::new();
    for cap in &FAMILY_CAPABILITIES {
        if cap.id != FamilyId::Unknown && !out.contains(&cap.plugin_name) {
            out.push(cap.plugin_name);
        }
    }
    out
}

/// Unique default engine binary names across [`FAMILY_CAPABILITIES`].
pub fn unique_engine_binaries() -> Vec<&'static str> {
    let mut out = Vec::new();
    for cap in &FAMILY_CAPABILITIES {
        if !out.contains(&cap.engine_binary) {
            out.push(cap.engine_binary);
        }
    }
    out
}

/// Format a human-readable comma/and list of families matching `predicate`.
pub fn format_family_list(predicate: impl Fn(&FamilyCapabilities) -> bool) -> String {
    let mut names: Vec<&'static str> = Vec::new();
    for cap in &FAMILY_CAPABILITIES {
        if cap.id != FamilyId::Unknown && predicate(cap) {
            let name = cap.id.help_name();
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    match names.as_slice() {
        [] => String::new(),
        [only] => (*only).to_string(),
        [a, b] => format!("{a} and {b}"),
        [head @ .., last] => format!("{}, and {last}", head.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_family_has_capabilities() {
        assert_eq!(FAMILY_CAPABILITIES.len(), FamilyId::ALL.len());
        let mut seen = HashSet::new();
        for (idx, cap) in FAMILY_CAPABILITIES.iter().enumerate() {
            assert!(seen.insert(cap.id), "duplicate FamilyCapabilities entry for {:?}", cap.id);
            assert_eq!(cap.id, FamilyId::ALL[idx], "table order matches FamilyId::ALL");
            assert_eq!(cap.id.caps().id, cap.id);
        }
        for id in FamilyId::ALL {
            assert!(seen.contains(&id), "missing FamilyCapabilities entry for {id:?}");
        }
    }

    #[test]
    fn detect_family_matches_plugin_link_and_catalog_for_all_families() {
        let root = std::env::temp_dir().join(format!("crucible-family-detect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let fixtures: &[(&str, FamilyId, Option<&str>, Option<&str>)] = &[
            (
                "nemochonk",
                FamilyId::NemoChonk,
                Some("params.json"),
                Some(r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"moe":{"num_experts":512},"converted":{"PackMxfp4RoutedExperts":true}}"#),
            ),
            (
                "deepseekv41",
                FamilyId::DeepseekV41,
                Some("config.json"),
                Some(r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#),
            ),
            (
                "glm",
                FamilyId::Glm,
                Some("config.json"),
                Some(r#"{"model_type":"glm5_next"}"#),
            ),
            (
                "inkling",
                FamilyId::Inkling,
                Some("config.json"),
                Some(r#"{"model_type":"inkling2_loop"}"#),
            ),
            (
                "muse",
                FamilyId::MuseGlimmer,
                Some("config.json"),
                Some(r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#),
            ),
            (
                "hy4",
                FamilyId::Hy4,
                Some("config.json"),
                Some(r#"{"model_type":"hy_v4_flash"}"#),
            ),
            (
                "qwen4_dense",
                FamilyId::Qwen4Dense,
                Some("config.json"),
                Some(r#"{"model_type":"qwen4"}"#),
            ),
            (
                "qwen4_moe",
                FamilyId::Qwen4Moe,
                Some("config.json"),
                Some(r#"{"model_type":"qwen4_moe","hidden_size":2048}"#),
            ),
            (
                "flashnext",
                FamilyId::FlashNext,
                Some("config.json"),
                Some(r#"{"model_type":"qwen4_exp"}"#),
            ),
            ("unknown", FamilyId::Unknown, None, None),
        ];

        for &(name, expected, file, body) in fixtures {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            if let (Some(f), Some(b)) = (file, body) {
                std::fs::write(dir.join(f), b).unwrap();
            }
            if expected == FamilyId::NemoChonk {
                std::fs::write(dir.join("tekken.json"), "{}").unwrap();
            }
            let detected = detect_family(&dir);
            if expected == FamilyId::NemoChonk && !super::super::nemochonk::is_nano(&dir) {
                // Write the exact fields crucible_chat::nemochonk::is_nano expects if our minimal JSON missed one.
                panic!("nemochonk fixture must satisfy nemochonk::is_nano");
            }
            assert_eq!(detected, expected, "detect_family({name})");
            assert_eq!(super::super::plugin_link::checkpoint_family(&dir), expected.caps().plugin_name, "plugin_link({name})");
            let expected_catalog = if expected == FamilyId::Unknown { None } else { Some(expected.caps().plugin_name) };
            assert_eq!(super::super::catalog::detect_checkpoint_family(&dir), expected_catalog, "catalog({name})");
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
