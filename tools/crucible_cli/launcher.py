"""The entry of ./crucible. It forwards serve, pull, list and fetch-mtp to the engine binary without the modules of the
other commands, which take most of the start time. Every other command goes to cli.main.

Keep the imports of this module and of rocm.py, runner.py and commands.py small: they run before each forwarded command.
"""
import errno
import os
import sys
from pathlib import Path

from . import rocm
from .commands import output_text
from .runner import Runner

FORWARDED_COMMANDS = ("serve", "pull", "list", "fetch-mtp")


class ForwardHost:
    """The five parts of host.Host that a forwarded command uses, with the values of Host.real()."""

    def __init__(self, uid=None, env=None, rocm_dir=Path("/opt/rocm"), runner=None, out=print):
        self.uid = os.geteuid() if uid is None else uid
        self.env = dict(os.environ) if env is None else env
        self.rocm = rocm_dir
        self.runner = runner or Runner()
        self.out = out


_EXEC_NOEXEC_ERRNOS = frozenset({errno.EACCES, errno.ENOEXEC, errno.EISDIR, errno.ETXTBSY})


def _resolve_crucible_bin(repo):
    """Return build/crucible (or rust/target/release/crucible fallback) when present, else None."""
    root = Path(repo)
    for candidate in (root / "build" / "crucible", root / "rust" / "target" / "release" / "crucible"):
        if candidate.is_file():
            return candidate
    return None


def _private_runtime_lib(host, repo):
    """Return <repo>/.crucible/rocm-runtime/lib when no supported system/env ROCm runtime is present, else None."""
    if rocm.detect(host).state in ("current", "tested"):
        return None
    rt = rocm.private(Path(repo) / ".crucible")
    return rt.lib if rt is not None else None


def _prepend_ld_library_path(env, lib_dir):
    """Return a copy of ENV with LIB_DIR prepended to LD_LIBRARY_PATH unless already present or unsafe."""
    merged = dict(env)
    lib_str = os.path.abspath(os.fspath(lib_dir))
    if not lib_str or ":" in lib_str:
        return merged
    existing = merged.get("LD_LIBRARY_PATH", "")
    if lib_str in (os.path.normpath(entry) for entry in existing.split(":") if entry):
        return merged
    merged["LD_LIBRARY_PATH"] = f"{lib_str}:{existing}" if existing else lib_str
    return merged


def _wants_help(args):
    """True only when the first argument after the subcommand is -h or --help."""
    return bool(args) and args[0] in ("-h", "--help")


def forward_binary(argv, host, repo):
    """Forward serve, pull, list, or fetch-mtp to build/crucible with private ROCm LD_LIBRARY_PATH when installed."""
    cmd = argv[0]
    read_only = cmd == "list" or _wants_help(argv[1:])
    if host.uid == 0 and not read_only:
        host.out("Run ./crucible without sudo. The server runs as your user.")
        return 2
    binary = _resolve_crucible_bin(repo)
    if binary is None:
        expected = Path(repo) / "build" / "crucible"
        host.out(f"No Crucible binary found at {expected}. Run ./crucible setup or make crucible first.")
        return 1
    env = dict(host.env)
    if host.uid == 0:
        env.setdefault("CRUCIBLE_NO_UPDATE_CHECK", "1")
    rt_lib = _private_runtime_lib(host, repo)
    if rt_lib is not None:
        env = _prepend_ld_library_path(env, rt_lib)
    full_argv = [os.path.abspath(os.fspath(binary)), *argv]
    try:
        return host.runner.exec(full_argv, env=env)
    except OSError as exc:
        host.out(f"Failed to run {binary}: {exc}")
        return 126 if exc.errno in _EXEC_NOEXEC_ERRNOS else 127


def forwarded_argv(argv):
    """The arguments of a forwarded command (without a leading --), or None for a command of this tool."""
    if argv[:1] == ["--"] and len(argv) >= 2 and argv[1] in FORWARDED_COMMANDS:
        argv = argv[1:]
    return argv if argv and argv[0] in FORWARDED_COMMANDS else None


def forward(argv, repo, host=None):
    """Run a forwarded command. HOST: a host.Host (tests); default: this machine."""
    host = host or ForwardHost()
    emit = host.out
    return forward_binary(argv, ForwardHost(host.uid, host.env, host.rocm, host.runner,
                                            lambda text: emit(output_text(repo, text))), repo)


def main(argv=None, repo=None):
    repo = Path(repo) if repo else Path(__file__).resolve().parents[2]
    argv = list(sys.argv[1:] if argv is None else argv)
    forwarded = forwarded_argv(argv)
    if forwarded:
        return forward(forwarded, repo)
    from . import cli
    return cli.main(argv, repo=repo)
