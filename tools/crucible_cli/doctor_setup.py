"""The doctor checks of what setup made (the Python environment, the model, its optional files, the API key) and of the port."""
import os
import shlex

from . import keyfile, settings as settings_mod, sidecars
from .doctor_base import CheckResult


def _port_check(host, s, add, live):
    """The port of the server. LIVE: the Crucible server runs and holds it."""
    if live:
        add("port", f"Port {s.port} is free", "pass", "used by the Crucible server (started by this tool, or the service)")
    elif host.port_free(s.bind, s.port):
        add("port", f"Port {s.port} is free", "pass", f"{s.bind}:{s.port}")
    else:
        add("port", f"Port {s.port} is free", "fail", f"{s.bind}:{s.port} is in use",
            "Stop the program that uses the port, or choose another one: ./crucible setup --port 8791", ("start",))


def _venv_check(s, add):
    """The Python environment of setup."""
    if s.venv_python.exists():
        add("venv", "Python environment", "pass", str(s.venv))
    else:
        add("venv", "Python environment", "skip", "not made yet: ./crucible setup makes it" if s.needs_venv else
            "not needed for these settings")


def _model_check(s, add, state, detail):
    title = f"Model {s.model} is complete"
    if state == "ok":
        add("pack", title, "pass", str(s.ckpt))
    elif state == "missing":
        add("pack", title, "skip", "not downloaded yet: ./crucible setup downloads it")
    else:
        add("pack", title, "fail", detail, "Run ./crucible setup again: a stopped download continues.")


def ablation_results(s):
    """The check of the sidecar of the abliterated mode (--abliterated). Missing after setup: the start fails."""
    if not getattr(s, "abliterated", False):
        return []
    title = "Sidecar of the abliterated mode"
    if settings_mod.ablation_ready(s):
        return [CheckResult("abliterated", title, "pass", str(s.ablation_file))]
    if not (s.work / "config.json").exists():
        return [CheckResult("abliterated", title, "skip", "not downloaded yet: ./crucible setup downloads it")]
    return [CheckResult("abliterated", title, "fail", f"{s.ablation_file} is missing or has another sha256",
                        "Run ./crucible setup again: it downloads the sidecar again. Or turn it off: "
                        "./crucible setup --abliterated no", ("start",))]


def trunk_results(s):
    """The check of the full-k54 trunk (--nemo-trunk). The engine hashes the weights at its start, so this check reads
    their size only."""
    if not getattr(s, "full_trunk", False):
        return []
    title = "full-k54 trunk"
    if sidecars.complete(sidecars.TRUNK, s.trunk_dir, quick=True):
        return [CheckResult("nemo-trunk", title, "pass", str(s.trunk_dir))]
    if not (s.work / "config.json").exists():
        return [CheckResult("nemo-trunk", title, "skip", "not downloaded yet: ./crucible setup downloads it")]
    return [CheckResult("nemo-trunk", title, "fail", f"{s.trunk_dir} is missing or incomplete",
                        "Run ./crucible setup again: it downloads the files again. Or use the stock trunk: "
                        "./crucible setup --nemo-trunk stock", ("start",))]


def ngram16_results(s):
    """The check of the 16-bit table (--ngram16). Missing after setup: the start fails (the engine needs the file)."""
    if not getattr(s, "ngram16", False):
        return []
    title = "16-bit n-gram table"
    if settings_mod.ngram16_ready(s):
        return [CheckResult("ngram16", title, "pass", str(s.ngram16_file))]
    if not (s.work / "config.json").exists():
        return [CheckResult("ngram16", title, "skip", "not built yet: ./crucible setup builds it")]
    return [CheckResult("ngram16", title, "fail", f"{s.ngram16_file} is missing or incomplete",
                        "Run ./crucible setup again: it continues the build. Or turn it off: ./crucible setup --ngram16 no",
                        ("start",))]


def key_file_results(s):
    """The key-file check alone (setup asks it again after the config step has made the key)."""
    out = []
    _key_file_check(s, lambda id_, title, status, detail="", fix="", blocks=(): out.append(CheckResult(id_, title, status, detail, fix, tuple(blocks))))
    return out


def _key_file_check(s, add):
    """The API key file (service design s3). Never shows the key. A bad file stops the server with exit 78."""
    title = "API key file"
    if s.api_key_file is None:
        add("key-file", title, "skip", "no key: private addresses only (./crucible setup --api-key adds one)")
        return
    problem = keyfile.check_key_file(s.api_key_file)
    path = f" --path {shlex.quote(str(s.api_key_file))}"
    if problem is None:
        add("key-file", title, "pass", str(s.api_key_file))
    elif not os.path.lexists(s.api_key_file) and not (s.work / "config.json").exists():
        add("key-file", title, "skip", f"{s.api_key_file} is not made yet: ./crucible setup makes it")
    elif not os.path.lexists(s.api_key_file):
        add("key-file", title, "fail", f"{s.api_key_file} does not exist",
            f"Make the key: ./crucible api-key{path}",
            ("start",))
    else:
        if "chmod 600" in problem:
            fix = f"chmod 600 {s.api_key_file}"
        elif os.path.islink(s.api_key_file):  # --force refuses a link
            fix = f"Remove the link, then make the key: rm {shlex.quote(str(s.api_key_file))} && ./crucible api-key{path}"
        else:
            fix = f"Make a new key: ./crucible api-key{path} --force"
        add("key-file", title, "fail", problem.split(" Run:")[0], fix, ("start",))
