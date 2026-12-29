# Reach the server from other machines

By default the server listens on `127.0.0.1`. Only programs on the same machine can reach it. This is the safe choice.
Keep it, and put a reverse proxy in front of the server. The proxy adds TLS (https) for the other machines.

The server has no TLS code. Without TLS, a person on the network can read your prompts and your API key.

## Step 1: make an API key

```sh
./crucible api-key
```

This makes the file `~/.config/crucible/api-key` (mode 0600, in a folder with mode 0700) and prints its path. The key is in that
file only. The command prints no key, downloads nothing and does not start or stop a server. If the file exists, the command checks it
and does not change it. `--path PATH` names another file. The path must have no symbolic link (a link that only root can
change, such as `/home`, is accepted). `./crucible setup --api-key` has the same rule.

Then give the file to the server. For a server that you start by hand:

```sh
./crucible serve qwen4 --api-key-file ~/.config/crucible/api-key
```

For `./crucible start` and the service, turn the key on in the saved settings:

```sh
./crucible setup --yes --api-key
```

Setup keeps the saved model and downloads nothing new. On a new install with no saved model, this command saves the settings and the
key only. Add `--model ALIAS` to choose a model too. If the server is running, run `./crucible stop` first, so that it restarts with the key.
The key is not in `config.json`, in `serve.sh` or in any argument.

The path must be absolute. The server stops with exit code 78 if the file is a link, is not yours, can be read by other
users, or does not hold one key of 32 to 256 characters. Run `chmod 600` on the file to fix the mode. The server reads
the file once at start. To change the key, run `./crucible api-key --force` and restart the server.

Every request needs the key, except `GET /health`. A client sends the key in one of two ways:

```sh
curl -sS http://127.0.0.1:8790/v1/models -H "Authorization: Bearer $(cat ~/.config/crucible/api-key)"
curl -sS http://127.0.0.1:8790/v1/models -H "x-api-key: $(cat ~/.config/crucible/api-key)"
```

Set the key as the API key of your client. OpenAI clients send `Authorization`. Anthropic clients send `x-api-key`.
A request without the key, or with a wrong key, gets `401`.

## Step 2: use a reverse proxy

Do not use `--host 0.0.0.0` and do not use `--bind 0.0.0.0` when a proxy can do the work. The proxy runs on the same
machine and sends the requests to `127.0.0.1:8790`. The proxy passes the `Authorization` header on, and the server checks it.

Do not add basic authentication in the proxy. It uses the same `Authorization` header as the key.

**Caddy.** Caddy gets a certificate by itself for a public name. Put this in the `Caddyfile`:

```
ai.example.org {
    reverse_proxy 127.0.0.1:8790
}
```

Caddy sends event streams (SSE) at once. For a name that only your LAN knows,
add `tls internal` inside the block. Clients then must trust the Caddy root certificate.

**nginx.** Put this in a `server` block that has your certificate (`ssl_certificate` and `ssl_certificate_key`):

```
location / {
    proxy_pass http://127.0.0.1:8790;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_buffering off;
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
    client_max_body_size 256m;
}
```

`proxy_buffering off` lets tokens arrive as the model generates them. `proxy_read_timeout` keeps a long answer open.
`client_max_body_size 256m` matches the default limit when vision is active (six of eight families enable vision by default; `--max-body-mib` accepts 1 to 1024 MiB).
For text-only servers, `20m` covers the 16 MiB default (`--max-body-mib` accepts 1 to 64 MiB).
The nginx default of 1 MB refuses large prompts and images.

Crucible refuses any `Transfer-Encoding` header (even empty), bare CR, obs-fold, and malformed header lines with HTTP 400.
It requires a single ASCII decimal `Content-Length` (HTTP 411) and `Content-Type: application/json` (HTTP 415).
Keep proxy request buffering enabled so the proxy forwards a fixed `Content-Length` upstream.

## Step 3: tell the server the name of the proxy

On a loopback or unkeyed bind, `./crucible setup` and `./crucible start` accept only `localhost`, `127.0.0.1`, `[::1]`, and the bind address.
This stops DNS rebinding: a browser page cannot reach a local server through an attacker name that resolves to `127.0.0.1`.
On a keyed bind outside loopback, the launcher passes no `Host` list unless you set `--allowed-host`.
The server then accepts any `Host` name until you add `--allowed-host`.

Caddy and nginx (with `proxy_set_header Host $host`) send the name that the client used, for example `ai.example.org`.
On a loopback bind, the server answers `403` for that name and prints the command to add it.
Add the proxy name to the list and restart the server:

```sh
./crucible setup --yes --api-key --allowed-host ai.example.org
```

Pass `--allowed-host` more than once for multiple names. A name can include a port (`ai.example.org:8443`).
Each `setup` run replaces the previous list, so pass every required name each time.

A manual `build/crucible serve` start without an API key enforces the same strict `Host` list.
That list allows `localhost`, `127.0.0.1`, `[::1]`, and any non-wildcard bind address (excluding `0.0.0.0` and `::`).
This list stays active in Docker under `CRUCIBLE_CONTAINER_OPEN_BIND=1` when `--api-key-file` is unset (see [Security](../SECURITY.md)).
A manual start accepts any `Host` name only when `--api-key-file` is set, until you pass `--allowed-host` or `CRUCIBLE_ALLOWED_HOSTS`.

As an alternative for non-browser API clients, set the `Host` header in the proxy to `127.0.0.1:8790` (`proxy_set_header Host 127.0.0.1:8790;` in nginx, `header_up Host 127.0.0.1:8790` inside `reverse_proxy` in Caddy).
Warning: rewriting `Host` breaks browser `POST /v1/requests/{id}/cancel` calls (HTTP 403) because Crucible requires `Origin` to match `Host`.

## Step 4: check

Run these commands on another machine:

```sh
curl -sS https://ai.example.org/health                                   # expect: {"status":"ok","sampling_defaults":...,"active":0,"queued":0,"sessions":N,"context":C}
curl -sS https://ai.example.org/v1/models                                # expect: 401
curl -sS https://ai.example.org/v1/models -H "Authorization: Bearer KEY" # expect: the model list
```

## If you must listen on the network

`./crucible setup --bind 192.168.1.2 --no-api-key` starts without a key on that private address.
Use an address assigned to this machine. Each unkeyed LAN start prints one warning.
Any device that can reach the server can send prompts and fill its sessions. The strict Host check stays on.
Use `./crucible api-key` and then `./crucible setup --api-key` to turn the key on later. `--no-api-key` turns it off without deleting the file.
Add `--yes` for scripts. The installer also accepts these flags after `--setup`, `--model` or `--pack`.

A key is required for a public address, except in the Docker image.
`./crucible setup --bind 0.0.0.0 --api-key` makes the file if it is missing and starts the server on all interfaces.
The wildcards `0.0.0.0` and `::` count as public because they can expose public interfaces.
Without a key, a public or wildcard bind exits with code 2 before the model loads.
Private means loopback, RFC1918, IPv4 or IPv6 link-local, or IPv6 ULA (`fc00::/7`).
Mapped IPv6 and reserved addresses still need a key. See [Docker](DOCKER.md) for its wildcard exception.

The key is the only protection then, and the traffic has no TLS. Add a firewall rule for the port, and use
`--allowed-host` to limit the `Host` names that the server accepts.
