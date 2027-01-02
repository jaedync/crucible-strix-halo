//! Single model-family registry, checkpoint detector, and capability table for `crucible-server`.
//!
//! Every CLI default, plugin/binary lookup, UMA budget allowance, paged-KV cache rule, and flag check
//! reads [`FAMILY_CAPABILITIES`] instead of maintaining a parallel family list.
use super::formats;
use crate::sched::batch::NANO_CONTENDED_ROWS;
use crate::vision::{self, VisionFamily};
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
    Hy4Flash,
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
    MuseGlimmer,
    Hy4,
}

impl VisionTemplate {
    /// Every template with the name that a start passes to `vision_settings`.
    const NAMES: [(VisionTemplate, &'static str); 7] = [
        (Self::Qwen, "qwen"),
        (Self::FlashNext, "flashnext"),
        (Self::Glm5Next, "glm5next"),
        (Self::DeepseekV41, "deepseekv41"),
        (Self::NemoChonk, "nemochonk"),
        (Self::MuseGlimmer, "muse_glimmer"),
        (Self::Hy4, "hy4"),
    ];

    /// The name of this template. `None` has the name of the default template.
    pub fn name(self) -> &'static str {
        Self::NAMES.iter().find(|(template, _)| *template == self).map_or("flashnext", |(_, name)| *name)
    }

    pub fn from_name(name: &str) -> Self {
        Self::NAMES.iter().find(|(_, known)| *known == name).map_or(Self::None, |(template, _)| *template)
    }

    /// Muse checkpoints include a tower even for deployments that use only text.
    pub fn auto_vision(self, checkpoint: &Path) -> bool {
        self != Self::MuseGlimmer && formats::has_runnable_vision_tower(checkpoint)
    }

    /// The image placeholder and the pixel limits, without the values that a checkpoint can change.
    pub const fn vision_family(self) -> VisionFamily {
        match self {
            Self::None | Self::Qwen | Self::FlashNext => vision::QWEN_VISION,
            Self::Glm5Next => vision::GLM5NEXT_VISION,
            Self::DeepseekV41 => vision::DEEPSEEKV41_VISION,
            Self::NemoChonk => vision::NEMOCHONK_VISION,
            Self::MuseGlimmer => vision::MUSE_GLIMMER_VISION,
            Self::Hy4 => vision::HY4_VISION,
        }
    }

    /// The name of [`VisionTemplate::vision_family`] in the Python module `server.vision`.
    pub const fn python_family(self) -> &'static str {
        match self {
            Self::None | Self::Qwen | Self::FlashNext => "QWEN_VISION",
            Self::Glm5Next => "GLM5NEXT_VISION",
            Self::DeepseekV41 => "DEEPSEEKV41_VISION",
            Self::NemoChonk => "NEMOCHONK_VISION",
            Self::MuseGlimmer => "MUSE_GLIMMER_VISION",
            Self::Hy4 => "HY4_VISION",
        }
    }

    /// The value of `reorder_tool_results` in the vision settings.
    pub const fn reorders_tool_results(self) -> bool {
        matches!(self, Self::Qwen | Self::Glm5Next | Self::DeepseekV41 | Self::NemoChonk)
    }
}

/// Sizing model (config type and byte formulas) that prices the UMA layout of a model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UmaSizing {
    /// QSA slots and pages with two fixed geometries ([`FamilyId::is_qwen4`] selects one).
    Qsa,
    /// QSA slots and pages with the geometry of a Qwen4 dense config. The KV cache is always FP16.
    DenseQsa,
    Hy4Flash,
    DeepseekV41,
    Glm,
    Inkling,
    MuseGlimmer,
}

/// Per-family facts that `uma_fit` needs to measure, recommend and check a layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UmaPolicy {
    pub sizing: UmaSizing,
    /// Auto-fit recommends streams and context. False for a fixed single-slot contract.
    pub recommends_layout: bool,
    /// The shared startup check prices the final layout. False when the family checks it elsewhere.
    pub checks_startup_layout: bool,
    /// `--kv-min-segments` changes the size of the paged pool.
    pub has_kv_segment_floor: bool,
    /// Hidden size of the EXL3 lm_head screen, or `None` without a QSA head screen.
    pub qsa_head_screen_hidden: Option<u64>,
    /// Indexer dimension of a QSA page when no checkpoint config gives it.
    pub qsa_indexer_dim: u64,
}

/// Which position limit bounds `max_tokens: all`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionLimit {
    /// The slot context itself.
    Context,
    /// The 1M position limit of the checkpoint.
    MaxPositions,
    /// The trained positions before YaRN.
    RopeNative,
}

/// Per-family facts that `service` needs to plan a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestPolicy {
    /// Tool-call grammar of the family, or `None` for the shared form.
    pub call_form: Option<&'static str>,
    pub position_limit: PositionLimit,
    /// `--rope-reserve` applies to the request.
    pub uses_rope_reserve: bool,
    /// The model can open a think block at each effort, also with thinking off.
    pub always_thinks: bool,
    /// A reply too short for a forced close gets its think end in the prompt.
    pub closes_short_replies_in_prompt: bool,
}

impl RequestPolicy {
    /// The policy of the family whose [`FamilyCapabilities::plugin_name`] the tokenizer flags. Both Qwen4 families
    /// have the flag `qwen4` and one policy. A tokenizer without a flag gets the policy of [`FamilyId::Unknown`].
    pub fn from_tokenizer_flag(flag: impl Fn(&str) -> bool) -> Self {
        let flagged = FAMILY_CAPABILITIES.iter().find(|cap| flag(cap.plugin_name));
        flagged.map_or(FamilyId::Unknown, |cap| cap.id).request_policy()
    }
}

/// Shared-prefix admission strategy for a batched engine family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixAdmissionKind {
    None,
    /// GLM-5.3: align shared cuts to the engine's reported prefill row grid.
    GlmGrid,
    /// NemoChonk: share only explicit system/tools boundaries when host cache > 0.
    HostBoundaryOnly,
    /// Paged 64-token grid, 256-token floor, disabled under exact mode.
    PagedQsa,
}

/// Architecture-specific override of C++ `PackedPassRowCap` for telemetry (`rows_per_pass`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedRowCapPolicy {
    Standard,
    /// One anchor and up to seven DFly2-LC proposals per slot.
    Dfly,
    /// Qwen4 MoE and Qwen4 dense use 8 rows at C=1..2, 24 at C=3, and `decoders * 4` clamped to 16..=32 from C=4.
    Qwen4Linear4x,
    /// Flash-Next widens to `DEFAULT_PACKED_ROWS` (16) at C=2..3 and reaches full `PACKED_ROWS` (32) at `AR_DECODERS`.
    FlashNextArFull,
}

/// How the scheduler resolves `--prefill 0`, the request for the family default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultPrefill {
    /// The requested value stays as it is.
    AsRequested,
    /// The rows that the engine reports. `fixed` is the family's own setting and means the same as 0.
    EngineReported { fixed: i64 },
    /// This many rows, or the context when it is smaller.
    ContextCap(i64),
    /// The rows that the engine reports, if they are its fast or its exact default.
    ReportedFastOrExact,
    /// The fast grid can shrink to fit the requested expert count.
    RoutedFastOrExact,
}

/// Complete typed scheduler policy for one model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedFamilyPolicy {
    pub family: FamilyId,
    /// Forward `--conversation-cache-mib 0` explicitly because the engine defaults higher when omitted.
    pub forwards_zero_conversation_cache: bool,
    /// Forward `--mtp-window` to the engine CLI.
    pub forwards_mtp_window_flag: bool,
    /// Allow `--slot-resume` even when `--session-replay` is disabled.
    pub allows_slot_resume_without_replay: bool,
    /// Expose `think_moe_top_k_max` in sampling limits when `model_reported` is true.
    pub supports_think_moe_override: bool,
    /// Accept `think_moe_start`, `router_bias`, and `route_dump` ready flags.
    pub supports_think_moe_start: bool,
    pub supports_router_bias: bool,
    pub supports_route_dump: bool,
    /// Attach `penalty_prompt` during thinking turns even with neutral penalties.
    pub penalty_prompt_when_thinking: bool,
    /// Model family opens thinking by default without relying on GLM marker IDs.
    pub think_open_from_model: bool,
    /// The reply parser ends an open thought at a tool start, if the request offers tools.
    pub tool_start_closes_thinking: bool,
    /// The reply parser reads a call before a think end as a rehearsal, and the answer goes on. This is false for
    /// DeepSeek V4.1: a think end in the arguments of its calls is text.
    pub think_end_closes_tool: bool,
    /// Require the engine's `engram_token_map` handshake after `ready`.
    pub requires_engram_map: bool,
    /// The plugin reports draft totals and emits a verified prefix per speculative step.
    pub tally_accepted_prefix: bool,
    /// Validate NemoChonk Nano fixed ready layout invariants.
    pub validates_nano_ready_layout: bool,
    /// Trust engine-reported decode row counts on speculative verify passes.
    pub uses_reported_decode_rows: bool,
    /// Cap prefill interleave to a single pass when `prefill_rows <= cap`.
    pub single_pass_interleave_cap: Option<i64>,
    /// Allow bounded solo short-decoder burst ahead of waiting long prefills.
    pub supports_short_decoder_tail_burst: bool,
    pub prefix_admission: PrefixAdmissionKind,
    pub packed_row_cap: PackedRowCapPolicy,
    /// Last prompt tokens after which the model can open a think block or answer directly.
    pub optional_think_tails: &'static [i64],
    /// The prefill pass that a request for the default gets.
    pub default_prefill: DefaultPrefill,
    /// Layer count and hidden size of the supported PD engine, or `None` without one.
    pub pd_geometry: Option<(i64, i64)>,
}

/// The family step that `main()` runs after the common option checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartupSetup {
    Common,
    /// `cli/nemochonk.rs` checks and fills the whole slot layout.
    CheckedLayout,
    /// The prefill rows depend on the routed experts of each token.
    RoutedPrefill,
    /// Paged MLA slots with external Engram and optional DFly2-LC weights.
    Dfly,
    /// One slot without a conversation cache. The engine takes the Engram options of a K4-MC pack.
    SingleSlot,
}

/// Per-family facts that `cli::run` needs to check the options of a start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StartupPolicy {
    /// `--trunk` applies.
    pub accepts_trunk_options: bool,
    /// `--hy4-engram` and `--hy4-view` apply to a K4-MC pack.
    pub accepts_pack_options: bool,
    pub setup: StartupSetup,
}

/// Where a checkpoint keeps its draft head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpAssets {
    /// A sidecar file, or `mtp.` tensors in the index.
    HeadFiles,
    /// [`MtpAssets::HeadFiles`], or the draft layer count of the config.
    HeadFilesOrConfig,
    /// An indexed model.dfly_layers.* shard or a local mtp.safetensors.
    Dfly,
    /// The one file with this name.
    ShardFile(&'static str),
}

/// Per-family facts that `crucible list` needs to name the modifiers of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogPolicy {
    pub offers_prime: bool,
    pub mtp_assets: MtpAssets,
    /// The Engram table is on NVMe, and `external_engram.json` can name it.
    pub has_nvme_engram: bool,
}

/// PEFT adapter geometry and startup policy. NemoChonk Flash cannot use the Nano adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraFormat {
    Qwen4Moe,
    FlashNext,
    NemoChonkNano,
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
    /// True when the family allocates and uses a host conversation / prefix cache.
    pub supports_conversation_cache: bool,
    pub has_cache_at_zero: bool,
    pub host_reserve_without_cache: bool,
    /// True when the family's C++ serve backend accepts `--admission-reserve-mib` on its CLI.
    pub accepts_admission_reserve_mib: bool,
    pub budget_reclaim_gib: u64,
    pub step_down: StepDownOrder,
    pub supports_dflash: bool,
    pub dflash_batch_only: bool,
    pub dflash_tree_max_streams: i64,
    pub lora_format: Option<LoraFormat>,
    pub supports_draft_overlay: bool,
    pub supports_ablate: bool,
    pub supports_startup_moe_override: bool,
    pub supports_kv_cache_quant: bool,
    /// False when the plugin refuses `top_logprobs` in a request (UnsupportedFields in its backend header).
    pub supports_logprobs: bool,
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
    pub accepts_tiktoken_vocab: bool,
    pub accepts_compat_tokenizer_json: bool,
    pub default_lookup: i64,
    pub default_spec: i64,
    pub max_spec: i64,
    pub dflash_spec: Option<i64>,
    pub sampled_spec_cap: Option<i64>,
    pub default_native_positions: i64,
    pub default_ctx: i64,
    pub vision_template: VisionTemplate,
}

/// Complete ordered capability table covering all eleven [`FamilyId`] variants.
pub const FAMILY_CAPABILITIES: [FamilyCapabilities; 11] = [
    FamilyCapabilities {
        id: FamilyId::NemoChonk,
        plugin_name: "nemochonk",
        engine_arch: Some("nemochonk"),
        engine_binary: "crucible-nemochonk",
        default_model_name: Some("nemochonk-nano-95b-a7b-preview"),
        catalog_alias: Some("nemochonk"),
        kv_pool: KvPoolKind::AlwaysPaged,
        supports_conversation_cache: true,
        // nemochonk_serve.cc:122 requires cache_mib > 0 for session replay.
        has_cache_at_zero: false,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::None,
        supports_dflash: true,
        dflash_batch_only: true,
        dflash_tree_max_streams: 8,
        lora_format: Some(LoraFormat::NemoChonkNano),
        supports_draft_overlay: true,
        supports_ablate: true,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_logprobs: true,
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
        default_extend_tool_tails: false,
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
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
        supports_conversation_cache: true,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::CacheFirst,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: None,
        supports_draft_overlay: true,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_logprobs: true,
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
        default_extend_tool_tails: false,
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: true,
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
        supports_conversation_cache: true,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::StreamsFirst,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: None,
        supports_draft_overlay: false,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: false,
        supports_logprobs: false,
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
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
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
        kv_pool: KvPoolKind::AlwaysPaged,
        supports_conversation_cache: true,
        has_cache_at_zero: false,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::CacheFirst,
        supports_dflash: true,
        dflash_batch_only: true,
        dflash_tree_max_streams: 1,
        lora_format: None,
        supports_draft_overlay: false,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: false,
        supports_logprobs: false,
        supports_serial: true,
        serial_sends_mtp_prefix: false,
        supports_state_dir: true,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: true,
        auto_mtp_patch: false,
        inject_mtp_window: false,
        default_mtp_window: 4096,
        default_thinking: true,
        default_extend_tool_tails: false,
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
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
        kv_pool: KvPoolKind::AlwaysPaged,
        supports_conversation_cache: true,
        has_cache_at_zero: false,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::CacheFirst,
        supports_dflash: true,
        dflash_batch_only: true,
        dflash_tree_max_streams: 8,
        lora_format: None,
        supports_draft_overlay: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_logprobs: false,
        supports_serial: true,
        serial_sends_mtp_prefix: false,
        supports_state_dir: true,
        has_ple_table: false,
        auto_ple_host: false,
        prefix_vision_fault_with_family: false,
        always_inject_host_reserve_with_cache: true,
        auto_mtp_patch: false,
        inject_mtp_window: false,
        default_mtp_window: 4096,
        default_thinking: true,
        default_extend_tool_tails: false,
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
        default_lookup: 7,
        default_spec: 0,
        max_spec: 0,
        dflash_spec: Some(15),
        sampled_spec_cap: None,
        default_native_positions: formats::MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS,
        default_ctx: 262_144,
        vision_template: VisionTemplate::MuseGlimmer,
    },
    FamilyCapabilities {
        id: FamilyId::Hy4Flash,
        plugin_name: "hy4flash",
        engine_arch: Some("hy4flash"),
        engine_binary: "crucible-hy4flash",
        default_model_name: Some("Hy4.1-flash"),
        catalog_alias: Some("hy4flash"),
        kv_pool: KvPoolKind::AlwaysPaged,
        supports_conversation_cache: true,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::CacheFirst,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: None,
        supports_draft_overlay: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_logprobs: true,
        supports_serial: false,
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
        default_extend_tool_tails: false,
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
        default_lookup: 0,
        default_spec: 7,
        max_spec: 7,
        dflash_spec: None,
        sampled_spec_cap: None,
        default_native_positions: 1_048_576,
        default_ctx: 1_048_576,
        vision_template: VisionTemplate::Hy4,
    },
    FamilyCapabilities {
        id: FamilyId::Hy4,
        plugin_name: "hy4",
        engine_arch: Some("hy_v4_flash"),
        engine_binary: formats::HY4_ENGINE_NAME,
        default_model_name: Some(formats::HY4_MODEL_NAME),
        catalog_alias: None,
        kv_pool: KvPoolKind::None,
        supports_conversation_cache: false,
        has_cache_at_zero: false,
        host_reserve_without_cache: false,
        accepts_admission_reserve_mib: false,
        budget_reclaim_gib: 0,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: None,
        supports_draft_overlay: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_logprobs: true,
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
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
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
        supports_conversation_cache: true,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: None,
        supports_draft_overlay: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_logprobs: true,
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
        accepts_tiktoken_vocab: true,
        accepts_compat_tokenizer_json: true,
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
        supports_conversation_cache: true,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: true,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: Some(LoraFormat::Qwen4Moe),
        supports_draft_overlay: false,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: true,
        supports_logprobs: true,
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
        accepts_tiktoken_vocab: true,
        accepts_compat_tokenizer_json: true,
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
        supports_conversation_cache: true,
        has_cache_at_zero: true,
        host_reserve_without_cache: true,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: Some(LoraFormat::FlashNext),
        supports_draft_overlay: false,
        supports_ablate: true,
        supports_startup_moe_override: true,
        supports_kv_cache_quant: true,
        supports_logprobs: true,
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
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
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
        supports_conversation_cache: true,
        has_cache_at_zero: false,
        host_reserve_without_cache: false,
        accepts_admission_reserve_mib: true,
        budget_reclaim_gib: 4,
        step_down: StepDownOrder::None,
        supports_dflash: false,
        dflash_batch_only: false,
        dflash_tree_max_streams: 0,
        lora_format: None,
        supports_draft_overlay: false,
        supports_ablate: false,
        supports_startup_moe_override: false,
        supports_kv_cache_quant: false,
        supports_logprobs: true,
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
        accepts_tiktoken_vocab: false,
        accepts_compat_tokenizer_json: false,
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

impl FamilyCapabilities {
    /// Nano resolves the adapter in its own preflight and forwards the scale to the engine.
    pub(super) const fn uses_nano_lora(&self) -> bool {
        matches!(self.lora_format, Some(LoraFormat::NemoChonkNano))
    }
}

impl FamilyId {
    /// All variants in canonical precedence order.
    pub const ALL: [FamilyId; 11] = [
        Self::NemoChonk,
        Self::DeepseekV41,
        Self::Glm,
        Self::Inkling,
        Self::MuseGlimmer,
        Self::Hy4Flash,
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
            Self::Hy4Flash => 5,
            Self::Hy4 => 6,
            Self::Qwen4Dense => 7,
            Self::Qwen4Moe => 8,
            Self::FlashNext => 9,
            Self::Unknown => 10,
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

    /// Resolve a plugin name. A name that two families share gives the first one in [`FAMILY_CAPABILITIES`].
    pub fn from_plugin_name(name: &str) -> Self {
        let known = FAMILY_CAPABILITIES.iter().find(|cap| cap.id.is_known() && cap.plugin_name == name);
        known.map_or(Self::Unknown, |cap| cap.id)
    }

    /// False for a checkpoint that no family matches.
    pub const fn is_known(self) -> bool {
        !matches!(self, Self::Unknown)
    }

    /// The max_position_embeddings of the checked config, or the family default when no parser reads it.
    pub fn read_max_positions(self, checkpoint: &Path) -> Result<i64, String> {
        Ok(match self {
            Self::Hy4Flash => formats::hy4flash_config(checkpoint)?.max_positions,
            Self::DeepseekV41 => formats::deepseekv41_config(checkpoint)?.max_position_embeddings,
            Self::Glm => formats::glm5next_config(checkpoint)?.max_position_embeddings,
            Self::Inkling => formats::inkling2_config(checkpoint)?.max_position_embeddings,
            Self::MuseGlimmer => formats::muse_glimmer_config(checkpoint)?.max_position_embeddings,
            Self::Qwen4Dense => formats::qwen4_dense_config(checkpoint)?.max_position_embeddings,
            Self::NemoChonk | Self::Hy4 | Self::Qwen4Moe | Self::FlashNext | Self::Unknown => {
                self.caps().default_native_positions
            }
        })
    }

    /// A paged batch has a bounded GPU step, not a bounded number of requests.
    /// The loop adapter and split contexts select the static QSA backend.
    pub(super) fn paged_step_width(self, loop_adapter: bool, short: i64, tree: bool) -> Option<i64> {
        match self.caps().kv_pool {
            KvPoolKind::None => return None,
            KvPoolKind::QsaPaged if loop_adapter || short != 0 => return None,
            _ => {}
        }
        Some(match self {
            Self::NemoChonk | Self::Inkling | Self::MuseGlimmer if tree => self.caps().dflash_tree_max_streams,
            Self::Inkling | Self::MuseGlimmer => super::memory_fit::MAX_BF16_LANES,
            Self::DeepseekV41 | Self::Glm => 8,
            Self::NemoChonk => super::nemochonk::MAX_STREAMS,
            Self::Hy4Flash => super::memory_fit::hy4flash::MAX_SLOTS as i64,
            _ => 16, // QSA: kMaxStreams in engine/gfx1151/limits.h
        })
    }

    /// Return the start facts of this family.
    pub const fn startup_policy(self) -> StartupPolicy {
        let base =
            StartupPolicy { accepts_trunk_options: false, accepts_pack_options: false, setup: StartupSetup::Common };
        match self {
            Self::NemoChonk => {
                StartupPolicy { accepts_trunk_options: true, setup: StartupSetup::CheckedLayout, ..base }
            }
            Self::Inkling => StartupPolicy { setup: StartupSetup::RoutedPrefill, ..base },
            Self::Hy4 => StartupPolicy { accepts_pack_options: true, setup: StartupSetup::SingleSlot, ..base },
            Self::Hy4Flash => StartupPolicy { setup: StartupSetup::Dfly, ..base },
            Self::DeepseekV41
            | Self::Glm
            | Self::MuseGlimmer
            | Self::Qwen4Dense
            | Self::Qwen4Moe
            | Self::FlashNext
            | Self::Unknown => base,
        }
    }

    /// Return the checkpoint listing facts of this family.
    pub const fn catalog_policy(self) -> CatalogPolicy {
        let base = CatalogPolicy {
            offers_prime: self.caps().has_ple_table,
            mtp_assets: MtpAssets::HeadFiles,
            has_nvme_engram: false,
        };
        match self {
            Self::NemoChonk => CatalogPolicy {
                offers_prime: true,
                mtp_assets: MtpAssets::ShardFile("consolidated-00004-of-00004.safetensors"),
                ..base
            },
            Self::Hy4Flash => CatalogPolicy { mtp_assets: MtpAssets::Dfly, has_nvme_engram: true, ..base },
            Self::DeepseekV41 => {
                CatalogPolicy { mtp_assets: MtpAssets::HeadFilesOrConfig, has_nvme_engram: true, ..base }
            }
            Self::Glm
            | Self::Inkling
            | Self::MuseGlimmer
            | Self::Hy4
            | Self::Qwen4Dense
            | Self::Qwen4Moe
            | Self::FlashNext
            | Self::Unknown => base,
        }
    }

    /// Return the scheduler facts of this family.
    pub const fn sched_policy(self) -> SchedFamilyPolicy {
        let base = SchedFamilyPolicy {
            family: self,
            forwards_zero_conversation_cache: false,
            forwards_mtp_window_flag: true,
            allows_slot_resume_without_replay: false,
            supports_think_moe_override: false,
            supports_think_moe_start: false,
            supports_router_bias: false,
            supports_route_dump: false,
            penalty_prompt_when_thinking: false,
            think_open_from_model: false,
            tool_start_closes_thinking: false,
            think_end_closes_tool: false,
            requires_engram_map: false,
            tally_accepted_prefix: false,
            validates_nano_ready_layout: false,
            uses_reported_decode_rows: false,
            single_pass_interleave_cap: None,
            supports_short_decoder_tail_burst: false,
            prefix_admission: PrefixAdmissionKind::None,
            packed_row_cap: PackedRowCapPolicy::Standard,
            optional_think_tails: &[],
            default_prefill: DefaultPrefill::AsRequested,
            pd_geometry: None,
        };
        match self {
            Self::NemoChonk => SchedFamilyPolicy {
                allows_slot_resume_without_replay: true,
                supports_think_moe_override: true,
                supports_think_moe_start: true,
                supports_router_bias: true,
                supports_route_dump: true,
                penalty_prompt_when_thinking: true,
                think_open_from_model: true,
                tool_start_closes_thinking: true,
                think_end_closes_tool: true,
                validates_nano_ready_layout: true,
                uses_reported_decode_rows: true,
                single_pass_interleave_cap: Some(NANO_CONTENDED_ROWS),
                supports_short_decoder_tail_burst: true,
                prefix_admission: PrefixAdmissionKind::HostBoundaryOnly,
                // Tekken v15 [/INST] and [/TOOL_RESULTS].
                optional_think_tails: &[4, 8],
                default_prefill: DefaultPrefill::EngineReported { fixed: super::nemochonk::PREFILL },
                ..base
            },
            Self::DeepseekV41 => SchedFamilyPolicy {
                supports_think_moe_override: true,
                tool_start_closes_thinking: true,
                requires_engram_map: true,
                tally_accepted_prefix: true,
                default_prefill: DefaultPrefill::ContextCap(4096),
                ..base
            },
            Self::Glm => SchedFamilyPolicy {
                supports_think_moe_override: true,
                prefix_admission: PrefixAdmissionKind::GlmGrid,
                default_prefill: DefaultPrefill::ContextCap(2048),
                ..base
            },
            Self::Inkling => SchedFamilyPolicy {
                supports_think_moe_override: true,
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                default_prefill: DefaultPrefill::RoutedFastOrExact,
                ..base
            },
            Self::MuseGlimmer => SchedFamilyPolicy {
                forwards_zero_conversation_cache: true,
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                default_prefill: DefaultPrefill::ReportedFastOrExact,
                ..base
            },
            Self::Hy4Flash => SchedFamilyPolicy {
                uses_reported_decode_rows: true,
                packed_row_cap: PackedRowCapPolicy::Dfly,
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                default_prefill: DefaultPrefill::ContextCap(4096),
                ..base
            },
            Self::Hy4 => SchedFamilyPolicy {
                forwards_mtp_window_flag: false,
                ..base
            },
            Self::Qwen4Dense => SchedFamilyPolicy {
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                packed_row_cap: PackedRowCapPolicy::Qwen4Linear4x,
                ..base
            },
            Self::Qwen4Moe => SchedFamilyPolicy {
                supports_think_moe_override: true,
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                packed_row_cap: PackedRowCapPolicy::Qwen4Linear4x,
                pd_geometry: Some((40, 2048)),
                ..base
            },
            Self::FlashNext => SchedFamilyPolicy {
                supports_think_moe_override: true,
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                packed_row_cap: PackedRowCapPolicy::FlashNextArFull,
                pd_geometry: Some((48, 2560)),
                ..base
            },
            Self::Unknown => base,
        }
    }

    /// Return the UMA sizing facts of this family.
    pub const fn uma_policy(self) -> UmaPolicy {
        let base = UmaPolicy {
            sizing: UmaSizing::Qsa,
            recommends_layout: true,
            checks_startup_layout: true,
            has_kv_segment_floor: true,
            qsa_head_screen_hidden: None,
            qsa_indexer_dim: 128,
        };
        match self {
            // cli/nemochonk.rs checks the final layout.
            Self::NemoChonk => UmaPolicy { checks_startup_layout: false, ..base },
            Self::DeepseekV41 => UmaPolicy { sizing: UmaSizing::DeepseekV41, ..base },
            Self::Glm => UmaPolicy { sizing: UmaSizing::Glm, ..base },
            Self::Inkling => UmaPolicy { sizing: UmaSizing::Inkling, ..base },
            Self::MuseGlimmer => UmaPolicy { sizing: UmaSizing::MuseGlimmer, ..base },
            Self::Hy4Flash => UmaPolicy { sizing: UmaSizing::Hy4Flash, ..base },
            Self::Hy4 => UmaPolicy {
                recommends_layout: false,
                checks_startup_layout: false,
                has_kv_segment_floor: false,
                ..base
            },
            Self::Qwen4Dense => UmaPolicy { sizing: UmaSizing::DenseQsa, qsa_indexer_dim: 256, ..base },
            Self::Qwen4Moe => UmaPolicy { qsa_head_screen_hidden: Some(2048), ..base },
            Self::FlashNext => UmaPolicy { qsa_head_screen_hidden: Some(2560), ..base },
            Self::Unknown => base,
        }
    }

    /// Return the request planning facts of this family.
    pub const fn request_policy(self) -> RequestPolicy {
        let base = RequestPolicy {
            call_form: None,
            position_limit: PositionLimit::RopeNative,
            uses_rope_reserve: true,
            always_thinks: false,
            closes_short_replies_in_prompt: false,
        };
        match self {
            Self::NemoChonk => RequestPolicy {
                call_form: Some("nemochonk"),
                position_limit: PositionLimit::Context,
                uses_rope_reserve: false,
                always_thinks: false,
                ..base
            },
            Self::DeepseekV41 => RequestPolicy {
                call_form: Some("deepseekv41"),
                position_limit: PositionLimit::MaxPositions,
                uses_rope_reserve: false,
                ..base
            },
            Self::Glm => RequestPolicy {
                position_limit: PositionLimit::Context,
                uses_rope_reserve: false,
                always_thinks: true,
                closes_short_replies_in_prompt: true,
                ..base
            },
            Self::Hy4Flash => RequestPolicy {
                call_form: Some("hy4"),
                position_limit: PositionLimit::MaxPositions,
                uses_rope_reserve: false,
                ..base
            },
            Self::Hy4 => RequestPolicy { call_form: Some("hy4"), ..base },
            Self::Qwen4Dense | Self::Qwen4Moe => {
                RequestPolicy { position_limit: PositionLimit::MaxPositions, ..base }
            }
            Self::Inkling | Self::MuseGlimmer => RequestPolicy {
                position_limit: PositionLimit::MaxPositions,
                uses_rope_reserve: false,
                ..base
            },
            Self::FlashNext | Self::Unknown => base,
        }
    }

    pub const fn supports_dflash_adaptive(self) -> bool {
        matches!(self, Self::MuseGlimmer)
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
            Self::Hy4Flash => "Hy4.1-flash",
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
            Self::Hy4Flash => "Hy4.1-flash",
            Self::Hy4 => "HY4",
            Self::Qwen4Dense => "Qwen4-27B",
            Self::Qwen4Moe => "Qwen4-35B-A3B",
            Self::FlashNext => "Flash-Next",
            Self::Unknown => "unknown",
        }
    }
}

/// Host cache allowance that QSA planning, the PLE margin and final admission share.
pub const SHARED_BUDGET_RECLAIM_GIB: u64 = FamilyId::Qwen4Moe.caps().budget_reclaim_gib;
/// Host cache allowance of the GLM budget.
pub const GLM_BUDGET_RECLAIM_GIB: u64 = FamilyId::Glm.caps().budget_reclaim_gib;

/// Detect the model family of `checkpoint` by parsing `config.json` (or K4-MC `config.k8.json`) once.
///
/// Exact precedence order:
/// 1. `NemoChonk` (`params.json` of Nano, or `config.json` of Flash)
/// 2. `DeepseekV41`
/// 3. `Glm`
/// 4. `Inkling`
/// 5. `MuseGlimmer`
/// 6. `Hy4Flash` (Hy4.1 multimodal schema)
/// 7. `Hy4` (including K4-MC packs)
/// 8. `Qwen4Dense`
/// 9. `Qwen4Moe`
/// 10. `FlashNext`
/// 11. `Unknown`
pub fn detect_family(checkpoint: &Path) -> FamilyId {
    if super::nemochonk::is_nemochonk(checkpoint) {
        return FamilyId::NemoChonk;
    }
    let cfg_path = formats::config_path(checkpoint, None);
    let Ok(raw) = crucible_chat::fs_bounded::read_regular_utf8_bounded(
        &cfg_path,
        crucible_chat::fs_bounded::MAX_CONFIG_BYTES,
    ) else {
        return FamilyId::Unknown;
    };
    let Ok(Value::Dict(config)) = pyjson::loads_with_limits(
        &raw,
        pyjson::LoadOptions::default(),
        crucible_chat::fs_bounded::CONFIG_JSON_LIMITS,
    ) else {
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
    if formats::hy4flash_schema(&config) && !formats::is_k4mc(checkpoint) {
        return FamilyId::Hy4Flash;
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
mod golden_tests;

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

    /// Each policy field against the family checks that uma_fit.rs had before the policy table.
    #[test]
    fn uma_policy_matches_the_former_family_checks() {
        use FamilyId::*;
        for id in FamilyId::ALL {
            let policy = id.uma_policy();
            let own_sizing = matches!(id, DeepseekV41 | Glm | Inkling | MuseGlimmer | Hy4Flash);
            assert_eq!(policy.sizing == UmaSizing::Hy4Flash, id == Hy4Flash, "{id:?}");
            assert_eq!(matches!(policy.sizing, UmaSizing::Qsa | UmaSizing::DenseQsa), !own_sizing, "{id:?}");
            assert_eq!(policy.sizing == UmaSizing::DenseQsa, id == Qwen4Dense, "{id:?}");
            assert_eq!(policy.sizing == UmaSizing::DeepseekV41, id == DeepseekV41, "{id:?}");
            assert_eq!(policy.sizing == UmaSizing::Glm, id == Glm, "{id:?}");
            assert_eq!(policy.sizing == UmaSizing::Inkling, id == Inkling, "{id:?}");
            assert_eq!(policy.sizing == UmaSizing::MuseGlimmer, id == MuseGlimmer, "{id:?}");
            assert_eq!(policy.recommends_layout, id != Hy4, "{id:?}");
            assert_eq!(policy.checks_startup_layout, !matches!(id, Hy4 | NemoChonk), "{id:?}");
            assert_eq!(policy.has_kv_segment_floor, id != Hy4, "{id:?}");
            let screened = id.caps().kv_pool == KvPoolKind::QsaPaged && id != Qwen4Dense;
            let hidden = screened.then_some(if id.is_qwen4() { 2048 } else { 2560 });
            assert_eq!(policy.qsa_head_screen_hidden, hidden, "{id:?}");
            assert_eq!(policy.qsa_indexer_dim, if id == Qwen4Dense { 256 } else { 128 }, "{id:?}");
        }
        assert_eq!((SHARED_BUDGET_RECLAIM_GIB, GLM_BUDGET_RECLAIM_GIB), (4, 0));
    }

    /// Each policy field against the tokenizer flag checks that service.rs had before the policy table.
    #[test]
    fn vision_templates_match_the_former_name_checks() {
        // Name, Python family, reordered tool results. A name without a template gets the Qwen family.
        let table = [
            ("qwen", "QWEN_VISION", vision::QWEN_VISION, true),
            ("flashnext", "QWEN_VISION", vision::QWEN_VISION, false),
            ("glm5next", "GLM5NEXT_VISION", vision::GLM5NEXT_VISION, true),
            ("deepseekv41", "DEEPSEEKV41_VISION", vision::DEEPSEEKV41_VISION, true),
            ("nemochonk", "NEMOCHONK_VISION", vision::NEMOCHONK_VISION, true),
            ("muse_glimmer", "MUSE_GLIMMER_VISION", vision::MUSE_GLIMMER_VISION, false),
            ("hy4", "HY4_VISION", vision::HY4_VISION, false),
            ("other", "QWEN_VISION", vision::QWEN_VISION, false),
        ];
        for (name, python, family, reorders) in table {
            let template = VisionTemplate::from_name(name);
            assert_eq!(template.python_family(), python, "{name}");
            assert_eq!(template.vision_family(), family, "{name}");
            assert_eq!(template.reorders_tool_results(), reorders, "{name}");
            assert_eq!(template.name(), if name == "other" { "flashnext" } else { name });
        }
    }

    #[test]
    fn startup_and_catalog_policies_match_the_former_family_checks() {
        for id in FamilyId::ALL {
            let (nano, hy4) = (id == FamilyId::NemoChonk, id == FamilyId::Hy4);
            let setup = match id {
                FamilyId::NemoChonk => StartupSetup::CheckedLayout,
                FamilyId::Inkling => StartupSetup::RoutedPrefill,
                FamilyId::Hy4Flash => StartupSetup::Dfly,
                FamilyId::Hy4 => StartupSetup::SingleSlot,
                _ => StartupSetup::Common,
            };
            let startup = StartupPolicy { accepts_trunk_options: nano, accepts_pack_options: hy4, setup };
            assert_eq!(id.startup_policy(), startup, "{id:?}");
            let mtp_assets = match id {
                FamilyId::NemoChonk => MtpAssets::ShardFile("consolidated-00004-of-00004.safetensors"),
                FamilyId::Hy4Flash => MtpAssets::Dfly,
                FamilyId::DeepseekV41 => MtpAssets::HeadFilesOrConfig,
                _ => MtpAssets::HeadFiles,
            };
            let catalog = CatalogPolicy {
                offers_prime: nano || id.caps().has_ple_table,
                mtp_assets,
                has_nvme_engram: matches!(id, FamilyId::DeepseekV41 | FamilyId::Hy4Flash),
            };
            assert_eq!(id.catalog_policy(), catalog, "{id:?}");
        }
    }

    #[test]
    fn from_plugin_name_never_gives_a_family_with_another_name() {
        for name in unique_plugin_names() {
            let family = FamilyId::from_plugin_name(name);
            assert!(family.is_known() && family.caps().plugin_name == name, "{name}");
        }
        for name in ["", "other", "glm5_next"] {
            assert_eq!(FamilyId::from_plugin_name(name), FamilyId::Unknown, "{name}");
        }
    }

    #[test]
    fn request_policy_matches_the_former_tokenizer_flags() {
        use FamilyId::Unknown;
        for id in FamilyId::ALL {
            let name = id.caps().plugin_name;
            let flag = |wanted: &str| wanted == name;
            let policy = RequestPolicy::from_tokenizer_flag(flag);
            assert_eq!(policy, id.request_policy(), "{id:?}");
            let call_form = ["hy4", "nemochonk", "deepseekv41"].into_iter().find(|form| flag(form))
                .or_else(|| flag("hy4flash").then_some("hy4"));
            assert_eq!(policy.call_form, call_form, "{id:?}");
            let native_slot = flag("glm5next") || flag("nemochonk");
            let native_million = flag("hy4flash") || flag("deepseekv41") || flag("inkling2") || flag("muse_glimmer");
            let limit = if native_slot {
                PositionLimit::Context
            } else if flag("qwen4") || native_million {
                PositionLimit::MaxPositions
            } else {
                PositionLimit::RopeNative
            };
            assert_eq!(policy.position_limit, limit, "{id:?}");
            assert_eq!(policy.uses_rope_reserve, !native_slot && !native_million, "{id:?}");
            assert_eq!(policy.always_thinks, flag("glm5next"), "{id:?}");
            assert_eq!(policy.closes_short_replies_in_prompt, flag("glm5next"), "{id:?}");
        }
        assert_eq!(RequestPolicy::from_tokenizer_flag(|_| false), Unknown.request_policy());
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
                "hy4flash",
                FamilyId::Hy4Flash,
                Some("config.json"),
                Some(include_str!("../../../../tests/hy4flash/config.json")),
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

    #[test]
    fn plugin_families_without_cache_tail_disable_extend_tool_tails_by_default() {
        for id in [
            FamilyId::NemoChonk,
            FamilyId::DeepseekV41,
            FamilyId::Glm,
            FamilyId::Inkling,
            FamilyId::MuseGlimmer,
        ] {
            assert!(
                !id.caps().default_extend_tool_tails,
                "{id:?} emits cache_tail=false and must disable default_extend_tool_tails"
            );
        }
        for id in [FamilyId::Qwen4Dense, FamilyId::Qwen4Moe, FamilyId::FlashNext] {
            assert!(
                id.caps().default_extend_tool_tails,
                "{id:?} supports cache_tail=true and must keep default_extend_tool_tails enabled"
            );
        }
    }
}
