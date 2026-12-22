"""./crucible api-key: make, check or rotate the API key file. No model, no build, no download and no service.

crucible api-key in rust/crucible-server/src/cli/api_key_file.rs is the same command: the same rules and the same text
(tests/test_api_key_command.py runs both). This copy works in a checkout before the build."""
import os
import shlex
from pathlib import Path

from . import keyfile

HELP = """Make the API key file for --api-key-file: one random key, mode 0600, in a folder with mode 0700.
A valid file stays as it is. The command prints the path and never the key."""


def add_parser(sub):
    p = sub.add_parser("api-key", help="make the API key file, or make a new key with --force", description=HELP)
    p.add_argument("--path", default=None, metavar="PATH",
                   help="the key file (default: $XDG_CONFIG_HOME/crucible/api-key or ~/.config/crucible/api-key)")
    p.add_argument("--force", action="store_true", help="replace the key in an existing file with a new one")


def _absolute(text):
    """TEXT with no "." or ".." name. keyfile refuses links, so the text rule is safe."""
    return Path("/" + os.path.abspath(text).lstrip("/"))


def report(path, outcome, is_default):
    first = {"made": f"Made the API key file {path} (mode 0600). The key is in that file only.",
             "kept": f"The API key file {path} is valid. It did not change.",
             "rotated": f"Made a new key in the API key file {path} (mode 0600). Restart the server: it reads the file "
                        "at start."}[outcome]
    lines = [first, f"Use it with: ./crucible serve MODEL --api-key-file {shlex.quote(str(path))}"]
    if is_default:
        lines.append("For ./crucible start and the service: ./crucible setup --api-key")
    return "\n".join(lines)


def run(host, given, force):
    if given is not None and (not given or given.endswith("/")):
        host.out("crucible api-key: --path needs a file path")
        return 2
    default = _absolute(str(keyfile.default_path(host)))
    path = default if given is None else _absolute(given)
    try:
        outcome = keyfile.make_or_check(path, force=force, private_folder=path == default)
    except keyfile.KeyFileError as problem:
        host.out(f"crucible api-key: {problem}")
        return 1
    host.out(report(path, outcome, path == default))
    return 0
