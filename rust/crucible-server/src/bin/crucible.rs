//! Unified `crucible` CLI binary (Pillar 2 M3): zero-Python server and tooling front-end loading per-family engine
//! plugins (`libcrucible_qwen4.so`, `libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_inkling2.so`, `libcrucible_deepseekv41.so`, `libcrucible_nemochonk.so`, ...) at runtime through `crucible_plugin_v1`.
fn usage_text(prog: &str) -> String {
    format!(
        "usage: {prog} <command> [options]\n\
         \n\
         commands:\n\
           serve CHECKPOINT [options]   start the OpenAI/Anthropic/Responses server (alias, HF repo, or path)\n\
           models [--json]              list supported models, RAM fit, disk sizes, and cache status\n\
           list [--json] [--dir DIR]    list cached and local Crucible checkpoints\n\
           pull MODEL [options]         download a model by alias or ORG/REPO[@REV] into the local cache\n\
           setup [options]              check host/GPU/plugins, install ROCm runtime, and pick a model\n\
           update [options]             check GitHub for updates or update this bundle installation\n\
           api-key [options]            make, check or rotate the API key file (never prints the key)\n\
           fetch-mtp TARGET_DIR         fetch or extract Qwen4 mtp_fc_hidden_bf16.safetensors\n\
           version                      print the Crucible version\n\
           help                         show this help text"
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let prog = args.first().and_then(|s| s.rsplit('/').next()).filter(|s| !s.is_empty()).unwrap_or("crucible");

    if args.len() == 4 && args[1] == "--test-rpc" {
        crucible_server::rpc::serve(&args[2], &args[3]);
    }
    match args.get(1).map(String::as_str) {
        Some("serve") => {
            crucible_server::cli::plugin_link::maybe_reexec_private_runtime();
            crucible_server::listener::configure_server_allocator();
            let mut argv = vec![args[0].clone()];
            argv.extend(args[2..].iter().cloned());
            let code = crucible_server::cli::zero_config::run_serve(argv);
            std::process::exit(crucible_server::cli::plugin_link::exit_now_if_pass_runs(code));
        }
        Some("models") => {
            std::process::exit(crucible_server::cli::zero_config::run_models(&args[2..]));
        }
        Some("list") => {
            std::process::exit(crucible_server::cli::zero_config::run_list(&args[2..]));
        }
        Some("setup") => {
            // Setup starts the server in this process when it cannot find its own executable.
            let code = crucible_server::cli::zero_config::run_setup(&args[2..]);
            std::process::exit(crucible_server::cli::plugin_link::exit_now_if_pass_runs(code));
        }
        Some("pull") => {
            std::process::exit(crucible_server::cli::zero_config::run_pull(&args[2..]));
        }
        Some("update") => {
            std::process::exit(crucible_server::cli::self_update::run_update(&args[2..]));
        }
        Some("api-key") => {
            std::process::exit(crucible_server::cli::api_key_file::run_api_key(&args[2..]));
        }
        Some("fetch-mtp") => {
            std::process::exit(crucible_server::cli::zero_config::run_fetch_mtp(&args[2..]));
        }
        Some("--version" | "-V" | "version") => {
            println!("crucible {}", crucible_server::version::binary_version());
            std::process::exit(0);
        }
        Some("--help" | "-h" | "help") => {
            println!("{}", usage_text(prog));
            std::process::exit(0);
        }
        None => {
            eprintln!("{}", usage_text(prog));
            std::process::exit(2);
        }
        Some(other) => {
            eprintln!("{prog}: unknown command {other:?}\n\n{}", usage_text(prog));
            std::process::exit(2);
        }
    }
}
