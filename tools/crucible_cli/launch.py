"""The server command. The words are the ones of docs/QUICKSTART.md, step 6."""
import json
import os
import shlex
from pathlib import Path

from . import keyfile, measured
from .release import engine_release

# The Host names that the server accepts on a loopback bind (DNS rebinding: a web page whose name points at 127.0.0.1
# sends its own name in the Host header, and a server that accepts any name answers it).
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "[::1]")


def in_git_tree(path):
    """True when PATH or a parent folder holds a .git entry (a repo, a worktree or a submodule)."""
    p = Path(os.path.realpath(path))
    return any((q / ".git").exists() for q in (p, *p.parents))


def head_choice(own_head_dir):
    """What the own-head record says. Returns (kind, path):
    ("off", None)   no record: the variable CRUCIBLE_MTP_SIDECAR of the parent is left alone (a profile may set it);
    ("stock", None) the record exists and names no usable head: the stock head, so the variable is removed;
    ("head", PATH)  the record names a head file.
    Schema (part 5 design 2.1): <dir>/head.json = {"active": "head-<sha12>.safetensors" | null, "previous": [...]},
    the files in <dir>/heads/. A name with a path part, a missing file or a folder inside any git tree is not usable."""
    if own_head_dir is None:
        return "off", None
    base = Path(own_head_dir)
    try:
        text = (base / "head.json").read_text()
    except OSError:
        return "off", None
    try:
        active = json.loads(text).get("active")
    except (ValueError, AttributeError):
        return "stock", None
    if not isinstance(active, str) or not active or active != os.path.basename(active) or active.startswith("."):
        return "stock", None
    side = base / "heads" / active
    if not side.is_file() or in_git_tree(side):
        return "stock", None
    return "head", os.path.realpath(side)


def head_sidecar(own_head_dir):
    """The path of the head to serve, or None. For the serve script: prints the path, '-' (stock: unset) or nothing."""
    return head_choice(own_head_dir)[1]


def head_word(own_head_dir):
    kind, path = head_choice(own_head_dir)
    return path if kind == "head" else ("-" if kind == "stock" else "")


def own_head_env(s):
    """Hook for part 5 (train your own draft head). The value None means: remove the variable from the process."""
    kind, path = head_choice(s.own_head_dir)
    if kind == "head":
        return {"CRUCIBLE_MTP_SIDECAR": path}
    return {"CRUCIBLE_MTP_SIDECAR": None} if kind == "stock" else {}


def allowed_hosts(s):
    """The comma list for --allowed-host, or None for no list.

    A loopback bind gets the loopback names, the bind address and the names that the user added (a reverse proxy sends
    its own name). A keyed bind outside loopback has no list unless the user added names.
    Without a key, keep the strict list to stop DNS rebinding."""
    if s.api_key_file is not None and not keyfile.is_loopback(s.bind) and not s.allowed_hosts:
        return None
    names = list(LOOPBACK_HOSTS)
    ip = keyfile.address(s.bind)
    if not ip.is_unspecified:
        names.append(f"[{ip}]" if ip.version == 6 else str(ip))
    names += list(s.allowed_hosts)
    return ",".join(dict.fromkeys(name.lower() for name in names))


def _access_flags(s):
    """The API key file (the path only: the key is never in an argument) and the Host list."""
    argv = ["--api-key-file", str(s.api_key_file)] if s.api_key_file is not None else []
    hosts = allowed_hosts(s)
    return argv + (["--allowed-host", hosts] if hosts is not None else [])


def _state_flags(s):
    if s.state_dir is None:
        return []
    argv = ["--state-dir", str(s.state_dir), "--state-disk-gib", str(s.state_disk_gib)]
    if getattr(s, "state_write_gib_day", 300) != 300:   # 300 is the engine default: the default argv stays as it was
        argv += ["--state-disk-write-gib-per-day", str(s.state_write_gib_day)]
    return argv


def server_command(s, python=None, is_plugin_bundle=None):
    """Unified server launch builder for all seven model families.

    Delegates UMA auto-fit (--streams, --ctx, --prefill, --conversation-cache-mib, --host-reserve-mib),
    auto-vision, --clamp-max-tokens (default on), and --max-body-mib (256 MiB vision / >=16 MiB text)
    to `crucible serve`. Passes --default-thinking on consistently across every family and --ablate on the CLI.
    Flash-Next overlays (measured.ENV, --ngram16, own_head_dir, YaRN short slots, legacy --engine) stay strictly additive."""
    env = {}
    if s.flashnext:
        env.update(measured.ENV)
        env.update(s.spec.extra_env)
        env.update(own_head_env(s))
        if getattr(s, "ngram16", False):
            env["CRUCIBLE_PLE_BF16"] = os.fspath(s.ngram16_file)   # --ngram16 (uses CRUCIBLE_PLE_HOST=1 from measured.ENV)
    if getattr(s, "runtime_lib", None) is not None:
        env["LD_LIBRARY_PATH"] = os.fspath(s.runtime_lib)   # private ROCm runtime (process_env prepends it)
    crucible_bin = getattr(s, "crucible_bin", None)
    if crucible_bin is None:
        crucible_bin = s.server
    target = s.ckpt or s.model
    argv = [str(crucible_bin), "serve", str(target)]
    if s.flashnext:
        # An explicit --engine disables per-family plugin discovery; use it only for legacy standalone builds.
        if is_plugin_bundle is None:
            record = engine_release(s.repo)
            is_plugin_bundle = bool(
                (record and record["format"] == 2)
                or (s.plugin is not None and s.plugin.is_file())
            )
        if not is_plugin_bundle:
            argv += ["--engine", str(s.engine)]
    argv += ["--host", s.bind, "--port", str(s.port)]
    if s.streams is not None:
        argv += ["--streams", str(s.streams)]
    if s.ctx is not None:
        argv += ["--ctx", str(s.ctx)]
    if s.flashnext and getattr(s, "short_streams", 0):
        argv += ["--short-streams", str(s.short_streams), "--short-ctx", str(s.short_ctx)]
    if getattr(s, "abliterated", False):
        argv += ["--ablate", str(s.ablation_file)]   # request mode: the stock model stays the default
    if getattr(s, "full_trunk", False):
        argv += ["--trunk", str(s.trunk_dir)]
    argv += _access_flags(s) + _state_flags(s)
    argv += ["--default-thinking", "on"]
    return env, argv


def advertised_models(host, s):
    """The model IDs of GET /v1/models, or () when the server gives no usable list."""
    code, body = host.http.get(f"{s.base_url}/v1/models", key_file=s.api_key_file)
    try:
        ids = [entry["id"] for entry in json.loads(body)["data"]] if code == 200 else []
    except (ValueError, KeyError, TypeError):
        return ()
    return tuple(x for x in ids if isinstance(x, str) and x and x.isprintable())


def process_env(base, env):
    """The environment of the server: `base` plus `env`. A measured word (tools/crucible_cli/measured.py) is a default: a
    word that `base` already holds, also an empty one, stays as the user set it."""
    merged = dict(base)
    for key, value in env.items():
        if value is None:
            merged.pop(key, None)
        elif key == "LD_LIBRARY_PATH" and base.get(key):
            merged[key] = f"{value}:{base[key]}"
        elif key not in measured.ENV or key not in base:
            merged[key] = value
    return merged


def serve_script(s, python, is_plugin_bundle=None):
    """The script resolves the own head each time it runs, so a head installed later is used at the next start."""
    env, argv = server_command(s, python, is_plugin_bundle=is_plugin_bundle)
    env.pop("CRUCIBLE_MTP_SIDECAR", None)  # resolved below, at each start
    lib = env.pop("LD_LIBRARY_PATH", None)  # the private runtime goes before the library path of the caller
    libline = f"LD_LIBRARY_PATH={shlex.quote(lib)}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\nexport LD_LIBRARY_PATH\n" if lib else ""
    # A measured word is a default: the script sets it only when the caller's environment does not hold it (also empty).
    defaults = "".join(f'[ -n "${{{k}+x}}" ] || {k}={shlex.quote(v)}\nexport {k}\n' for k, v in env.items() if k in measured.ENV)
    words = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items() if k not in measured.ENV)
    run = f"env {words} " if words else ""
    cmd = " ".join(shlex.quote(a) for a in argv)
    q = shlex.quote
    head = ""
    if s.flashnext and s.own_head_dir is not None:
        look = ("import sys; sys.path.insert(0, sys.argv[1]); from crucible_cli.launch import head_word; "
                "print(head_word(sys.argv[2]))")
        head = (f"HEAD=$({q(os.fspath(python))} -I -c {q(look)} {q(os.fspath(Path(s.repo) / 'tools'))} {q(os.fspath(s.own_head_dir))} 2>/dev/null)\n"
                'case "$HEAD" in\n  "") ;;\n  -) unset CRUCIBLE_MTP_SIDECAR ;;\n  *) export CRUCIBLE_MTP_SIDECAR="$HEAD" ;;\nesac\n')
    return (f"#!/bin/sh\n# Written by ./crucible setup. The server command of this machine.\n"
            f"cd {q(os.fspath(s.repo))} || exit 1\n{libline}{defaults}{head}exec {run}{cmd} \"$@\"\n")
