//! server/__main__.py and server/sd_notify.py: the command line and the start of the server.
//!
//! main() (run.rs) is the Python main() line by line. Everything that it builds or calls goes through the Startup
//! trait (startup.rs): native.rs for the product (`crucible-server serve ...`), rpc_startup.rs for the parity tests
//! (each collaborator is the patched Python name in the test process).
pub mod api_key;
pub mod api_key_file;
pub mod argparse;
pub mod banner;
pub mod catalog;
pub mod defaults;
pub mod family;
pub mod formats;
mod glm5next_fit;
pub mod hf_hub;
pub mod http_fetch;
pub mod ip;
pub mod memory_fit;
mod moe_fit;
mod muse_fit;
pub mod mtp_fetch;
pub mod native;
pub mod native_backend;
pub mod native_tokenizer;
pub mod nemochonk;
pub mod options;
pub mod plugin_link;
pub mod rocm_setup;
pub mod rpc_startup;
pub mod run;
pub mod sd_notify;
pub mod self_update;
mod stage_fit;
mod stage_swap;
pub mod startup;
pub mod temp_env;
pub mod uma_fit;
pub mod update_check;
pub mod zero_config;
