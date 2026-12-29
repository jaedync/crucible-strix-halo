# Security

## Network exposure and the API key

The Crucible server listens on `127.0.0.1:8790` by default. It needs no key there.

A key is required for a public address, except in the Docker image.
Private addresses need no key: loopback (`127.0.0.0/8`, `::1`), RFC1918, link-local (`169.254.0.0/16`, `fe80::/10`) and ULA (`fc00::/7`).
A private address outside loopback prints one warning at each start without a key. Every device that can reach it can use its sessions.
The wildcard addresses `0.0.0.0` and `::` need a key. They can also listen on public interfaces.
IPv4-mapped IPv6, reserved and documentation addresses also need a key.
Make the key file with `./crucible api-key`. Give it to the server with `--api-key-file PATH`.
Without that file, a public bind exits with code 2 before it loads the model.
Setup asks about network access and the listen address. On a private LAN address, its key question defaults to no.
Use `./crucible setup --api-key` to turn the key on. Use `./crucible setup --no-api-key` to turn it off on a private address.
With a key, every route but `GET /health` needs it. The server keeps only a digest of the key and never prints it.

The server has no TLS. To reach it from other machines, use a reverse proxy
(see [Remote access](docs/REMOTE_ACCESS.md)).

## Limits on connections

Each connection must send its request head (the first line and the headers) within 10 seconds.
A server with a key also limits unauthenticated connections. One address can hold at most 16
such connections for more than 2 seconds. When all 256 slots are full, the server closes the oldest
connection of the busiest address and takes the new one. If every address holds one connection, the server closes
only a connection older than 2 seconds. If none is that old, it refuses the new connection with HTTP 503. An IPv6 `/64`
counts as one address. A client that sent the key is never counted.
A server with no key (default on `127.0.0.1`) enforces the 10-second head timeout and 60-second body deadline. It also enforces the 256-connection cap (HTTP 503 when full) and skips only per-address unauthenticated slot caps.

## Host names and DNS rebinding

The service that `./crucible setup` and `./crucible start` run accepts only the `Host` names `localhost`, `127.0.0.1`,
`[::1]` and the bind address. This stops DNS rebinding: a web page in your browser cannot reach the server by an
attacker name that resolves to `127.0.0.1`. For a reverse proxy, add its name with `--allowed-host NAME`
(see [Remote access](docs/REMOTE_ACCESS.md)). Without a key, hand starts also use this strict list.
A keyed bind outside loopback accepts any Host unless you set `--allowed-host`.
The Docker image keeps this strict `Host` list by default without an API key (see [Docker](#docker)).

## Request-ID header

The server can copy a request ID from a client header into its log. The names `Authorization`, `Proxy-Authorization`,
`x-api-key`, `Cookie` and `Set-Cookie` carry credentials. The server refuses them as the name of this header.

## Docker

The Docker image sets `CRUCIBLE_CONTAINER_OPEN_BIND=1` so the server can listen on `0.0.0.0` or `::` inside the container with no key. Docker forwards the port to the container address, so the server must listen there.

A published port on all addresses is an open server. Publish the port only to `127.0.0.1`
(`-p 127.0.0.1:8790:8790`), or use a key. Docker rules can bypass the firewall of the host.
Without `--api-key-file`, the server keeps the default loopback `Host` allowlist (`localhost`, `127.0.0.1`, `[::1]`, and any non-wildcard bind address, excluding `0.0.0.0` and `::`).
This allowlist stays active under `CRUCIBLE_CONTAINER_OPEN_BIND=1`.
To allow another hostname without a key, pass `--allowed-host NAME` or set `-e CRUCIBLE_ALLOWED_HOSTS=...`.
A key is optional in the container. See [docs/DOCKER.md](docs/DOCKER.md).

`CRUCIBLE_CONTAINER_OPEN_BIND=1` works only when `/.dockerenv` or `/run/.containerenv` exists.
Do not use `--network host` with no key: the container then opens the network of the host.

## Threat model

This section defines what Crucible defends against and what stays outside its scope.

### In scope (defended by Crucible)

- **Browser DNS rebinding against a local server:** When no API key is configured (including in Docker with `CRUCIBLE_CONTAINER_OPEN_BIND=1`), Crucible validates the `Host` header. It allows only `localhost`, `127.0.0.1`, `[::1]`, and any non-wildcard bind address (excluding `0.0.0.0` and `::`) unless you set `--allowed-host` or `CRUCIBLE_ALLOWED_HOSTS`.
- **Accidental public exposure and connection floods:** Crucible refuses public or wildcard binds without `--api-key-file` (outside Docker). It enforces constant-time API key digest checks, 10-second header timeouts, a concurrent POST upload byte budget, and per-address unauthenticated slot caps.
- **Credential leakage in logs and headers:** Crucible hashes the API key at startup and rejects credential header names for `--client-request-id-header`. Telemetry lines (`crucible_turn`, `crucible_prefill`, `crucible_decode`, `crucible_error`) never log prompt or output text.
- **Malformed or untrusted HTTP, JSON, grammar, and checkpoint inputs:** Crucible rejects any `Transfer-Encoding` header, bare CR, and obs-fold headers. It enforces `--max-body-mib`, `500,000`-node and `48 MiB` JSON caps, and `1 MiB` cumulative grammar spec limits (`MAX_SPEC_BYTES` / `kMaxSpecBytes`). Safetensors limits are `64 MiB` for indexes (`MAX_INDEX_BYTES`) and `100 MiB` for headers (`MAX_SAFETENSORS_HEADER_BYTES`). Pinned downloads and sidecars require matching SHA-256 digests.
- **Symlink traversal, untrusted plugins, and crash corruption:** Crucible opens API keys, sidecars, nested `external_engram/` directories, adapters, state-disk and KLD checkpoints, and write targets through single-FD `O_NOFOLLOW` and `O_NONBLOCK` regular-file checks. Model shards, `config.json`, and chat templates use single-FD `O_NONBLOCK` regular-file (`S_ISREG`) reads without `O_NOFOLLOW` so Hugging Face snapshot symlinks remain readable. All six vision loaders share staging-root confinement and no-symlink `openat` traversal (`engine/runtime/pixel_staging.h`). The plugin loader promotes `RTLD_NOLOAD | RTLD_NODELETE` only after handshake validation and calls `dlclose` on failure. Self-updates and Hugging Face cache pulls use locked atomic stage-swap recovery (`renameat2` `RENAME_EXCHANGE`, `.crucible-update-created.json`, and rollback ordering). Sibling eviction checks `flock`-backed `.lock` ownership (`engine/runtime/state_siblings.h`), and `uninstall` leaves foreign files intact.
- **Cross-mode state leakage inside one server:** Crucible isolates prefix caches with SHA-256 `StateTenant` keys across stock, `-prime`, `--ablate`, router bias, and looped requests.

### Out of scope (operator responsibility)

- **Multi-tenant user isolation:** One API key grants full access to the server's sessions and prefix cache. Do not share one unproxied Crucible instance across mutually untrusted users.
- **Transport encryption (TLS):** Crucible serves plain HTTP. Terminate TLS at a reverse proxy (see [docs/REMOTE_ACCESS.md](docs/REMOTE_ACCESS.md)) before exposing traffic over untrusted networks.
- **Malicious local OS user or compromised local binaries:** Crucible runs as an unprivileged user and blocks malformed safetensors metadata. It does not defend against a local user who already holds shell access or replaces binaries.
- **Tool execution:** Crucible only generates and validates tool-call JSON. It never runs tools on the host; the calling client enforces its own tool sandbox.
