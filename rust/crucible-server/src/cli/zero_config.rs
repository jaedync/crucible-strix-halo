//! Zero-config orchestration for the unified `crucible` CLI (Pillar 2 M3b):
//! - `crucible serve`: HF repo resolution, automatic `CRUCIBLE_PLE_HOST=1`, native `mtp_fc_hidden_bf16.safetensors`
//!   fetch with SHA-256 verification (`--offline` opt-out), and 96 GB / 128 GB Strix Halo UMA auto-fit.
//! - `crucible setup`: machine/ROCm/plugin inspection (`--check`) and pinned ROCm runtime bootstrap.
//! - `crucible pull`: native Hugging Face Hub checkpoint download.
//! - `crucible fetch-mtp`: standalone native Qwen4 BF16 MTP sidecar fetch or `--from-local` extraction.
mod argv;
mod commands;
mod prepare;
mod state_dir;
mod uma_policy;

pub use self::argv::{scan_serve_argv, should_auto_ple_host, PreFlightFlags, PreparedServe};
pub use self::commands::{
    check_kernel_gtt, read_nvme_max_temp_c, run_fetch_mtp, run_guided_model_step, run_list, run_models, run_pull,
    run_setup, GuidedModelOpts,
};
pub use self::prepare::prepare_serve_with;
pub use self::state_dir::{
    decide_auto_state_dir, default_auto_state_dir, probe_live_state_dir, unsuitable_state_fs_name, StateDirProbe,
    AUTO_STATE_DIR_MAX_CAP_GIB, AUTO_STATE_DIR_MIN_FREE_BYTES,
};

use super::hf_hub::HfOptions;
use super::mtp_fetch::MtpFetchOptions;
use super::uma_fit;
use super::update_check::{self, PromptOutcome};
use std::os::unix::process::CommandExt;
use std::path::Path;

fn reexec_after_update(exe_path: Option<&Path>, full_args: &[String]) -> i32 {
    let Some(exe) = exe_path else {
        eprintln!("crucible: updated successfully; re-exec skipped (binary path unavailable). Run the command again.");
        return 1;
    };
    if !exe.is_file() {
        eprintln!(
            "crucible: updated successfully; re-exec skipped ({} missing). Run the command again.",
            exe.display()
        );
        return 1;
    }
    let mut cmd = std::process::Command::new(exe);
    // One-shot guard prevents an update re-exec loop if version metadata lags.
    cmd.env("CRUCIBLE_NO_UPDATE_CHECK", "1");
    if let Some(a0) = full_args.first() {
        cmd.arg0(a0);
    }
    if full_args.len() > 1 {
        cmd.args(&full_args[1..]);
    }
    let err = cmd.exec();
    eprintln!("crucible: updated successfully; re-exec failed ({err}), run the command again.");
    1
}

/// Entrypoint for `crucible serve`: runs zero-config pre-flight and enters `cli::native::serve`.
pub fn run_serve(argv: Vec<String>) -> i32 {
    let (_, _, flags) = scan_serve_argv(&argv);
    if !flags.help_or_version {
        if let Err(err) = super::temp_env::check_process_temp_env() {
            eprintln!("crucible: error: {err}");
            return 2;
        }
        let exe_before = std::env::current_exe().ok();
        let outcome = update_check::maybe_prompt_on_cli(
            &crate::version::binary_version(),
            update_check::startup_disabled(
                flags.update_check,
                flags.no_update_check,
                std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref(),
            ),
            flags.offline,
            flags.systemd,
            true,
        );
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
        }
    }
    let existing_ple = std::env::var("CRUCIBLE_PLE_HOST").ok();
    let host = uma_fit::probe_host(Path::new("/proc"), Path::new("/sys"));
    let hf_opts = HfOptions::default();
    let mtp_opts = MtpFetchOptions::default();
    let prepared = match prepare_serve_with(&argv, existing_ple.as_deref(), &host, &hf_opts, &mtp_opts) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("crucible: error: {err}");
            return 1;
        }
    };
    for note in &prepared.notes {
        eprintln!("{note}");
    }
    if prepared.set_ple_host {
        // Precondition: still single-threaded prior to NativeStartup::new and plugin dlopen.
        std::env::set_var("CRUCIBLE_PLE_HOST", "1");
    }
    super::native::serve(prepared.argv)
}

#[cfg(test)]
use self::argv::resolve_cli_path;
#[cfg(test)]
use self::prepare::prepare_for_backend;
#[cfg(test)]
use self::state_dir::{is_rope_non_plain, local_ssd, state_dir_has_no_foreign_files, suggest_state_dir};
#[cfg(test)]
use self::uma_policy::{glm_prefill_default, step_down_paged_defaults};
#[cfg(test)]
mod tests;
