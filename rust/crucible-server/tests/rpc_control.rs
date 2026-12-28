//! Exercise the test-only socket in a separate process so its umask cannot affect other tests.
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};

#[test]
fn io_hardening_rpc_socket_is_private_and_accepts_its_owner() {
    for mask in [0, 0o777] {
        let dir = std::env::temp_dir().join(format!("crs-rpc-{}-{mask}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("control");
        let mut command = Command::new(env!("CARGO_BIN_EXE_crucible-server"));
        command.args(["--test-rpc", "unused"]).arg(&path).stdout(Stdio::piped());
        // SAFETY: umask is async-signal-safe and affects only the child before exec.
        unsafe {
            command.pre_exec(move || {
                libc::umask(mask);
                Ok(())
            });
        }
        let mut child = command.spawn().unwrap();
        let mut ready = String::new();
        BufReader::new(child.stdout.take().unwrap()).read_line(&mut ready).unwrap();
        let mode = std::fs::metadata(&path).map(|m| m.mode() & 0o777);
        let reply = UnixStream::connect(&path).and_then(|mut stream| {
            stream.set_read_timeout(Some(std::time::Duration::from_secs(5)))?;
            stream.write_all(b"{\"op\":\"served\"}\n")?;
            let mut line = String::new();
            BufReader::new(stream).read_line(&mut line)?;
            Ok(line)
        });
        child.kill().unwrap();
        child.wait().unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        assert_eq!(ready.trim(), "crucible-server test-rpc ready");
        assert_eq!(mode.unwrap(), 0o600);
        assert_eq!(reply.unwrap().trim(), r#"{"ok":0}"#);
    }
}
