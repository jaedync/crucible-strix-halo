//! crucible-server: `crucible-server serve CHECKPOINT [options]` runs the server (the options of python -m server), and
//! `crucible-server --test-rpc <rpc-socket> <control-socket>` runs the parity test seam.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "--test-rpc" {
        crucible_server::rpc::serve(&args[2], &args[3]);
    }
    if args.get(1).map(String::as_str) == Some("serve") {
        crucible_server::cli::plugin_link::maybe_reexec_private_runtime();
        crucible_server::listener::configure_server_allocator();
        // argv[0] stays the program; "serve" is part of prog ("crucible-server serve").
        let mut argv = vec![args[0].clone()];
        argv.extend(args[2..].iter().cloned());
        let code = crucible_server::cli::native::serve(argv);
        std::process::exit(crucible_server::cli::plugin_link::exit_now_if_pass_runs(code));
    }
    eprintln!("usage: crucible-server serve CHECKPOINT [options]\n       crucible-server --test-rpc <rpc-socket> <control-socket>");
    std::process::exit(2);
}
