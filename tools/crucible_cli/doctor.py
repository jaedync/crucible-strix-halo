"""./crucible doctor: every check with one PASS/FAIL/WARN/SKIP line and, for a failure, the fix as text.

The doctor only reads. It never changes the machine. A fix is a text for the user to apply.

The checks are in the doctor_*.py modules, one for each domain, and this module gives all their names. The engine check
and the runs stay here: tests and tools replace release_engine, run_checks and start_failures on this module, and
their callers must see the replacement.
"""
import json
import os
import time
from pathlib import Path

from . import hostcheck, machine
from .doctor_base import (  # noqa: F401
    GB, GIB, GTT_MIN_BYTES, GTT_PARAMS, MIB, CheckResult, _cards, _gb, _int, _meminfo, _mount_for_path, _proc_mounts,
    _read, _server_alive, _unescape_mount_path, _vram_total,
)
from .doctor_fixes import (  # noqa: F401
    CMA_FIX, KERNEL_FIX, ROCM_FIX, boot_loader_lines, build_tools_fix, cma_fix, gpu_access_fix, kernel_fix,
    max_map_count_fix, python_fix, rocm_runtime_fix,
)
from .doctor_hardware import (  # noqa: F401
    NOT_NEEDED, PY_MIN, ROCM_VERSION, STEPS_ALL, TEMP_ENV_VARS, _build_tools_check, _gpu_access_check,
    _gpu_arch_check, _rocm_check, _safe_temp_value, _system_check, _temp_env_check,
)
from .doctor_memory import (  # noqa: F401
    CMA_WARN_KB, GPU_BUSY_BYTES, MEMORY_WARNINGS, MEM_MIN_KB, _gpu_free_check, _gtt_check, _host_memory_check,
    _layout_text, _memory_check,
)
from .doctor_nvme import (  # noqa: F401
    NVME_PERCENT_USED_WARN, NVME_READ_CHUNK_BYTES, NVME_READ_FLOOR_MBPS, NVME_READ_MIN_FILE_BYTES,
    NVME_READ_SAMPLE_BYTES, NVME_TEMP_WARN_C, _NVME_DEV_RE, measure_nvme_read_rate, _clean_sysfs_text,
    _find_readable_sample_file, _kelvin_or_celsius, _nvme_controllers_for_paths, _nvme_ctrl_from_block,
    _nvme_health_check, _nvme_read_rate_check, _nvme_smart_tool, _nvme_sysfs_temps, _safe_nonneg_int,
)
from .doctor_setup import (  # noqa: F401
    ablation_results, key_file_results, ngram16_results, trunk_results, _key_file_check, _model_check, _port_check,
    _venv_check,
)
from .doctor_storage import (  # noqa: F401
    CONTENT_CODES, MEASURE_FILE, SLOW_READ_MBPS, SLOW_WRITE_MBPS, STATE_100K_GB, _disk_model_check,
    _disk_ngram16_check, _disk_speed, _engram_check, _same_disk, _state_dir_check, _state_usage,
)
from .doctor_traps import (  # noqa: F401
    DEV_SHM_MIN_BYTES, TMPFS_TMP_WARN_BYTES, UMA_WARN_BYTES, ZFS_ARC_WARN_BYTES, _gfx_pipe1_check, _is_container,
    _strix_halo_host_traps,
)
from .files import Sandbox


def release_engine(repo):
    """The record of a verified release engine in REPO, or None (also when release.py is not there)."""
    try:
        from .release import engine_release
    except ImportError:
        return None
    return engine_release(repo)


def _release_record_damaged(repo, rel=None):
    """True when build/engine/release.json exists (including a broken symlink) but does not verify."""
    from . import release as release_mod
    rel = release_engine(repo) if rel is None else rel
    return rel is None and os.path.lexists(Path(repo) / release_mod.RECORD)


def _damaged_release_result(s):
    from . import release as release_mod
    rec = s.repo / release_mod.RECORD
    fix = (plugin_fix(s) if s.entry is not None else
           "Reinstall the release with install.sh, or remove build/engine/release.json and run ./crucible setup.")
    return [CheckResult("engine", "Engine is built", "fail",
                        f"{rec} is damaged or does not match the installed files", fix, ("start",))]


def engine_ready(s, rel=None):
    """True when the server can load an engine for the model: a verified release, a local build of the family plugin,
    or (for legacy Flash-Next builds) the standalone engine binary. A damaged release record fails closed."""
    rel = release_engine(s.repo) if rel is None else rel
    if _release_record_damaged(s.repo, rel):
        return False
    if s.entry is None:
        return bool(rel) or s.server.is_file()
    if s.server.is_file() and s.plugin.is_file():
        return True
    if s.flashnext:
        return bool(rel) or (s.server.is_file() and s.engine.is_file())
    return False


def missing_engine(s):
    """The file that the server misses: the server first, because it loads the plugin."""
    if s.server.is_file() and s.plugin is not None:
        return f"the engine plugin {s.plugin}"
    return f"the server binary {s.server}"


def plugin_fix(s):
    if s.family is None or s.plugin is None:
        return (f"The server binary {s.server} is missing. Choose one path:\n"
                "  1. Release files (recommended): install a release with install.sh, then run "
                "./crucible setup --private-runtime yes for the isolated ROCm runtime.\n"
                "  2. Local source build: choose a model and run ./crucible setup (or make crucible with cargo).")
    return (f"The server loads the {s.family} engine from {s.plugin}. Choose one path:\n"
            "  1. Release files (recommended): install a release with install.sh, then run "
            "./crucible setup --private-runtime yes for the isolated ROCm runtime.\n"
            f"  2. Local source build: run ./crucible setup (or make crucible build/lib/libcrucible_{s.family}.so with hipcc and cmake).")


def _plugin_results(s, rel):
    title = "Engine is built"
    if _release_record_damaged(s.repo, rel):
        return _damaged_release_result(s)
    if engine_ready(s, rel):
        found = f"release engine {rel['tag']}" if rel else (str(s.plugin) if s.plugin.is_file() else str(s.engine))
        return [CheckResult("engine", title, "pass", found)]
    missing = s.plugin if s.server.is_file() else s.server
    if (s.work / "config.json").exists():
        return [CheckResult("engine", title, "fail", f"{missing} is missing", plugin_fix(s), ("start",))]
    return [CheckResult("engine", title, "skip", f"{missing} is not there yet", plugin_fix(s))]


def engine_results(s, rel=None):
    """Accept a verified plugin release, a built family plugin, or a legacy standalone Flash-Next build."""
    rel = release_engine(s.repo) if rel is None else rel
    if _release_record_damaged(s.repo, rel):
        return _damaged_release_result(s)
    if s.entry is None:
        if engine_ready(s, rel):
            detail = f"release engine {rel['tag']}" if rel else str(s.server)
            return [CheckResult("engine", "Engine is built", "pass", detail)]
        return [CheckResult("engine", "Engine is built", "skip",
                            f"no engine file at {s.server}: install a release with install.sh, or choose a model and let setup build it")]
    return _plugin_results(s, rel)


def run_checks(host, s, measure=False, offer_private_runtime=True, nvme_read_check=False):
    out = []
    rel = release_engine(s.repo)  # a verified release engine needs no compiler and no make

    def add(id_, title, status, detail="", fix="", blocks=()):
        out.append(CheckResult(id_, title, status, detail, fix, tuple(blocks)))

    distro = hostcheck.detect_distro(host)
    _system_check(host, add, distro)
    _temp_env_check(host, add)
    _rocm_check(host, s, add, rel, distro, offer_private_runtime)
    _gpu_arch_check(host, add)
    _gpu_access_check(host, add, distro)
    _build_tools_check(host, add, rel, distro)

    total = _meminfo(host, "MemTotal")
    fit = machine.fit(total)
    _memory_check(host, s, add, total, fit)
    _host_memory_check(host, s, add, distro)
    gtt = _gtt_check(host, add, total, distro)
    live = _server_alive(host, s)
    _gpu_free_check(host, add, live)
    _strix_halo_host_traps(host, s, add, total, fit, distro, gtt)
    _gfx_pipe1_check(host, add)

    state, detail = s.model_state() if s.entry else ("ok", "")
    if s.entry:
        _disk_model_check(host, s, add, state)
    _disk_ngram16_check(host, s, add, state)
    _state_dir_check(host, s, add, measure)
    _engram_check(host, s, add, measure or nvme_read_check)
    _nvme_health_check(host, s, add, _proc_mounts(host))
    _nvme_read_rate_check(host, s, add, measure, nvme_read_check)
    _port_check(host, s, add, live)

    _venv_check(s, add)
    out.extend(engine_results(s, rel=rel))
    if s.entry:
        _model_check(s, add, state, detail)
    _key_file_check(s, add)
    out.extend(ngram16_results(s))
    out.extend(ablation_results(s))
    out.extend(trunk_results(s))
    return out


def format_text(results):
    lines = []
    seen = {}
    for r in results:
        lines.append(f"{r.status.upper():<4}  {r.id:<13} {r.title}" + (f": {r.detail}" if r.detail else ""))
        if r.status in ("fail", "warn") and r.fix:
            if r.fix in seen:
                lines.append(f"      fix: the same as for {seen[r.fix]}")
                continue
            seen[r.fix] = r.id
            fix = r.fix.split("\n")
            lines.append("      fix: " + fix[0])
            lines.extend("           " + x for x in fix[1:])
    counts = {k: sum(1 for r in results if r.status == k) for k in ("pass", "fail", "warn", "skip")}
    lines.append(f"{counts['pass']} passed, {counts['fail']} failed, {counts['warn']} warnings, {counts['skip']} skipped")
    return "\n".join(lines)


def main(host, s, as_json=False, measure=True, nvme_read_check=False):
    results = run_checks(host, s, measure=measure, nvme_read_check=nvme_read_check)
    if as_json:
        host.out(json.dumps({"checks": [r.as_dict() for r in results],
                             "ok": not any(r.status == "fail" for r in results)}, indent=2))
    else:
        host.out(format_text(results))
    return 1 if any(r.status == "fail" for r in results) else 0


# ./crucible doctor --for start -------------------------------------------------------------------------------------
EX_TEMPFAIL = 75   # a condition that may pass soon (GPU memory in use, port busy, /dev/kfd not ready at boot)
EX_CONFIG = 78     # a bad setting: waiting does not help
TRANSIENT = frozenset({"gpu-free", "port", "gpu-kfd"})
START_WAIT_SECONDS = 120.0
START_WAIT_INTERVAL = 5.0
CHECK_FILE = "last-start-check.json"
NO_MODEL_FIX = "Choose a model: ./crucible setup --model ALIAS (./crucible models lists them), or run ./crucible serve ALIAS."


def start_failures(host, s):
    """The failed checks that stop a start. Build-only checks (compiler, make) do not count. The files that a start reads count."""
    checks = run_checks(host, s)
    results = [r for r in checks if r.id not in ("venv", "engine", "pack")]
    fails = [r for r in results if r.status == "fail" and "start" in r.blocks and "build" not in r.blocks]
    fix = "Run ./crucible setup again: it repairs what is missing."
    if s.entry is None:
        fails.append(CheckResult("model", "Model", "fail", "no model is selected", NO_MODEL_FIX, ("start",)))
        return fails
    engine_checks = [r for r in checks if r.id == "engine"]
    if not any(r.status == "pass" for r in engine_checks):
        failed = next((r for r in engine_checks if r.status == "fail"), None)
        fails.append(failed or CheckResult("engine", "Engine is built", "fail", missing_engine(s) + " is missing",
                                           plugin_fix(s), ("start",)))
    state, detail = s.model_state()
    if state != "ok":
        what = "is missing" if state == "missing" else "is incomplete (" + detail + ")"
        name, folder = f"Model {s.model}", f"the model folder {s.ckpt or s.model_folder}"
        fails.append(CheckResult("pack", name, "fail", f"{folder} {what}", fix, ("start",)))
    return fails


def for_start(host, s, quiet=False, as_json=False, check_file=None):
    """Exit 0: ready to start. 75: try again later. 78: a bad setting. Writes the result in last-start-check.json."""
    t0 = host.clock()
    while True:
        fails = start_failures(host, s)
        hard = [f for f in fails if f.id not in TRANSIENT]
        if not fails or hard or host.clock() - t0 >= START_WAIT_SECONDS:
            break
        host.sleep(START_WAIT_INTERVAL)
    code = 0 if not fails else (EX_CONFIG if hard else EX_TEMPFAIL)
    fails = hard + [f for f in fails if f.id in TRANSIENT]  # a bad setting first: status shows the first one, and a busy port may pass soon
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(host.clock())), "ok": not fails, "code": code,
              "failed": [{"id": f.id, "detail": f.detail, "fix": f.fix} for f in fails]}
    path = Path(check_file) if check_file else s.work / CHECK_FILE
    try:
        Sandbox([path.parent]).write_json(path, record)
    except (OSError, ValueError):
        pass  # a check file that cannot be written must not hide the result
    warnings = [r for r in run_checks(host, s) if r.status == "warn" and r.id in MEMORY_WARNINGS]
    if as_json:
        host.out(json.dumps({"checks": [f.as_dict() for f in fails + warnings], "ok": not fails, "code": code}, indent=2))
    elif quiet:
        for f in fails:
            host.out(f"{f.id}: {f.detail}")
        if warnings:
            host.out(format_text(warnings))
    elif fails or warnings:
        host.out(format_text(fails + warnings))
    else:
        host.out("Ready to start.")
    return code
