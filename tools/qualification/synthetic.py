"""Use repository test targets where available. Run synthetic IDs through the selected library otherwise."""
import contextlib
import io
import os
import subprocess
from pathlib import Path

from tools.qualification.runtime import SYNTH
from tools.qualification.wire import require
from tools.release_perf_canary import MODELS, check_spills

PROGRAMS = {
    "deepseekv41": "test_deepseekv41_e2e_synthetic",
    "glm5next": "test_glm5next_e2e_synthetic",
    "hy4flash": "test_hy4flash_e2e_gpu",
    "muse_glimmer": "test_muse_glimmer_gpu_parity",
    "inkling2": "inkling2_plugin_abi_test",
    "nemochonk": "nemochonk_plugin_test",
}


def command(build, family, plugin, folder):
    name = PROGRAMS.get(family, f"test_{family}_e2e_synthetic")
    binary = next((d/name for d in (build/"bin", build) if (d/name).is_file()), None)
    if not binary:
        return None
    argv = [binary, plugin]
    if family == "hy4flash":
        argv.extend([Path(__file__).resolve().parents[2] / "tests/hy4flash/config.json", folder])
    if family == "inkling2":
        argv.append("--gpu")
    return argv


def exercise(run):
    build = run.args.build_dir
    if not build:
        run.note(SYNTH, "Supply --build-dir for spill and synthetic checks.", skip=True)
        return
    with run.test("all plugin spills", SYNTH):
        plugins = {}
        for family in MODELS:
            matches = list(build.rglob(f"libcrucible_{family}.so"))
            require(len(matches) == 1, f"Expected one {family} library")
            plugins[family] = matches[0]
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                check_spills(plugins.values())
        except ValueError as exc:
            raise ValueError(f"{exc}: {output.getvalue()[-600:]}") from exc
    with run.test("synthetic plugin", SYNTH):
        plugin = plugins[run.family].resolve()
        argv = command(build, run.family, plugin, run.folder)
        if argv:
            proc = subprocess.run(argv, timeout=run.args.timeout, capture_output=True, text=True,
                                  errors="replace", env=dict(os.environ, TMPDIR=str(run.folder)))
            require(proc.returncode == 0, f"Synthetic exit {proc.returncode}: {(proc.stdout + proc.stderr)[-600:]}")
            run.note(SYNTH, f"Passed {argv[0].name}.")
        # Nano's target checks only the ABI. The Qwen builds have no dedicated synthetic E2E target.
        if not argv or run.family == "nemochonk":
            require("checkpoint" in run.pack, "Supply --checkpoint for a synthetic prompt with this plugin")
            with run.server("synthetic", plugin=plugin) as c:
                row = c.complete(c.prompt(128, 101), 8)
                require(row["ids"] == c.complete(c.prompt(128, 101), 8)["ids"], "Synthetic token mismatch")
            run.note(SYNTH, "Verified synthetic prompt IDs with the build plugin and the supplied checkpoint.")
