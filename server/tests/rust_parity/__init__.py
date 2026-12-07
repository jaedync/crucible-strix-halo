"""The Tier 1 parity adapter of Pillar 2 M2: the HTTP tests of server/tests run against the Rust server binary.

Use: RUST_PARITY_SERVER_BIN=<path to crucible-server> python -m pytest -p server.tests.rust_parity.plugin server/tests/...

The tests keep their assertions and their own fake backends and tokenizers. The plugin replaces server.http.Service and
handler_for, and ThreadingHTTPServer for a Rust handler, so every request goes to the Rust binary. The binary calls the
test's Python objects back over a Unix socket (rpc.py). The adapter fails closed: a path that would run the Python
Service raises, and each reply must prove that the Rust binary made it (canary.py).

server/__main__.py main() runs in the Rust binary too (startup.py, src/cli): the binary calls back for each
collaborator (ModelTokenizer, the backends, Service, the HTTP server, signal.signal) by its name at call time, so the
test's patches apply. `python -m server` of this repository in a subprocess runs `crucible-server serve`."""
