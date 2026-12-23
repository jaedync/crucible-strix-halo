"""./crucible setup: resumable steps. Each step checks its own result on the disk, so a re-run continues."""
import json
import time
from dataclasses import replace
from pathlib import Path

from . import doctor, kernelparams, keyfile, launch, logcause, options, private_dir, rocm, runtime as runtime_mod, service, settings as settings_mod, sidecars
from .files import Sandbox
from .launch import process_env

ORDER = ("check", "build", "download", "config", "start", "test")
NEEDS = {"download": ("build",), "ngram16": ("venv", "download"), "abliterated": ("venv", "download"),
         "trunk": ("download",), "start": ("build", "download", "ngram16", "abliterated", "trunk", "config"),
         "test": ("start",), "service": ("test",)}
WHAT = {
    "runtime": "download the private ROCm runtime into .crucible (no root, no system change)",
    "check": "check the machine",
    "venv": "make the Python environment in .venv (for --ngram16 and --abliterated)",
    "download": "download the model with crucible pull (skipped when it is on the disk)",
    "ngram16": "download the source and build the 16-bit n-gram table (--ngram16)",
    "abliterated": "download the pinned sidecar of the abliterated mode (--abliterated)",
    "trunk": "download the full-k54 trunk of nemochonk (--nemo-trunk)",
    "build": "get the engine (the release engine, or a build with make)",
    "config": "write the configuration in .crucible",
    "start": "start the server",
    "test": "send a test request",
    "service": "install the systemd user service (starts at boot, restarts after a fault)",
}
IMPORTS = "import numpy, tokenizers, huggingface_hub, jinja2, PIL"


HINT = "To run it as a service: ./crucible service install"

# Item 10: a failed machine check stops the model download (up to 330 GB) before it starts. These checks do not stop it: a busy
# GPU or port passes when the other program stops, setup makes the key file itself, and the disk check blocks the download already.
DOWNLOAD_GOES_ON = frozenset({"gpu-free", "port", "key-file", "disk-models", "pack", "engine"})
ANYWAY_QUESTION = "These checks failed, so the server cannot start yet. Download the pack anyway? (y/N)"


# Setup makes these files in the same run, so a missing one is not a failure yet. The step itself reports a failure.
MADE_BY_SETUP = frozenset({"ngram16", "abliterated", "nemo-trunk"})


def run_checks(host, s, **kw):
    """The doctor checks at the start of a setup run."""
    return [replace(r, status="skip", detail="setup makes it in this run", fix="", blocks=())
            if r.status == "fail" and r.id in MADE_BY_SETUP else r for r in doctor.run_checks(host, s, **kw)]


def download_stoppers(results):
    """The failed checks that stop the pack download: each one blocks the start or the build."""
    return [r for r in results if r.status == "fail" and r.id not in DOWNLOAD_GOES_ON
            and ({"start", "build"} & set(r.blocks))]


class StepFailed(Exception):
    pass


class Setup:
    def __init__(self, host, s, smoke=False, start_timeout=3600, service="no", hint=False, runtime="", kernel_ask=None,
                 download_anyway=False, measure_disk=False):
        self.measure_disk = measure_disk  # item 8: the check step measures the disk of the state folder one time
        self.download_anyway = download_anyway  # --download-anyway: a failed machine check does not stop the pack download
        self.config_changed = False  # step_config sets it: the settings on the disk differ from the ones of the last run
        self.host, self.s, self.smoke, self.start_timeout = host, s, smoke, start_timeout
        self.service, self.hint = service, hint
        self.kernel_ask = kernel_ask  # the prompt for the kernel-parameter change; None: print the change and stop
        self.runtime = runtime  # "yes": download the private ROCm runtime first; "offer": a dry run would offer it; "" or "no": not
        roots = [s.work, s.models_dir] + ([s.state_dir] if s.state_dir else [])
        if s.api_key_file is not None:
            roots.append(s.api_key_file.parent)  # the folder of the key file, and nothing else outside the repo
        if getattr(s, "abliterated", False) and s.ablation_dir is not None:
            roots.append(s.ablation_dir)  # the sidecar of the abliterated mode
        if getattr(s, "full_trunk", False):
            roots.append(s.trunk_root)
        self.box = Sandbox(roots)
        self.state_file = s.work / "setup-state.json"
        self.state = self._load()
        self.say = host.out
        self.proc = None
        self.models = ()  # the model IDs of the server, from the test step
        self.blocked = {}
        self.gated = {}  # the steps that the download gate stopped; a later _block keeps them

    # state ------------------------------------------------------------------------------------------
    def _load(self):
        try:
            data = json.loads(self.state_file.read_text())
            if isinstance(data.get("steps"), dict):
                return data
        except (OSError, ValueError):
            pass
        return {"version": 1, "steps": {}}

    def _record(self, step, status, seconds=0.0, detail=""):
        self.state["steps"][step] = {"status": status, "seconds": round(seconds, 1), "detail": detail,
                                     "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.host.clock()))}
        self.state["model"], self.state["pack"] = self.s.model, self.s.pack
        self.box.write_json(self.state_file, self.state)

    def _log(self, name):
        return self.box.open_log(self.s.work / name)

    # driver -----------------------------------------------------------------------------------------
    @property
    def order(self):
        if self.s.entry is None:
            return ("check", "config")
        wanted = (("venv", self.s.needs_venv), ("ngram16", self.s.ngram16), ("abliterated", self.s.abliterated),
                  ("trunk", self.s.full_trunk))
        extra = tuple(name for name, on in wanted if on)
        order = ORDER + (("service",) if self.service == "yes" else ())
        i = order.index("download") + 1
        return order[:i] + extra + order[i:]

    def headline(self):
        """The first line of a run and of a dry run."""
        s = self.s
        if s.entry is None:
            return f"No model is selected. Setup writes the settings for {s.base_url} in {s.work} and downloads no model."
        e = s.entry
        return f"Model: {s.model} ({e.display_name} {e.bpw}, {e.repo_display}), license {e.license}, server on {s.base_url}, work folder {s.work}"

    def plan(self):
        self.say("Setup plan:")
        if self.runtime in ("yes", "offer"):
            self.say(f"  {'runtime':<9} {WHAT['runtime']}")
        for step in self.order:
            self.say(f"  {step:<9} {WHAT[step]}")

    def run(self):
        h, s = self.host, self.s
        t_all = h.clock()
        done_before = [k for k in ("build", "download", "venv") if self.state["steps"].get(k, {}).get("status") == "done"]
        if done_before:
            self.say("Resuming: " + ", ".join(done_before) + " finished in an earlier run; each is checked again and skipped when complete.")
        self.say(self.headline())
        if s.state_dir is not None:
            self.say(settings_mod.write_limit_line(s))
        elif s.state_off_yarn:
            self.say(settings_mod.memory_only_line(s))
        results = []
        failed = []
        if self.runtime == "yes":
            self._runtime_step()
        for step in self.order:
            deps = [d for d in NEEDS.get(step, ()) if d in failed or d in self.blocked]
            if step in self.blocked:
                self._record(step, "blocked", detail=self.blocked[step])
                failed.append(step)
                self.say(f"[{step}] blocked: {self.blocked[step]}")
                continue
            if deps:
                self._record(step, "skipped", detail="needs " + ", ".join(deps))
                failed.append(step)
                self.say(f"[{step}] skipped: needs {', '.join(deps)}")
                continue
            self.say(f"[{step}] {WHAT[step]} ...")
            t0 = h.clock()
            try:
                note = getattr(self, "step_" + step)(results)
            except StepFailed as exc:
                self._record(step, "failed", h.clock() - t0, str(exc))
                self.say(f"[{step}] FAILED: {exc}")
                failed.append(step)
                continue
            self._record(step, "done", h.clock() - t0, note or "")
            self.say(f"[{step}] done" + (f": {note}" if note else ""))
            if step == "check":
                self._block(results)
                self._kernel_step(results)
                self._download_gate(results)
        total = h.clock() - t_all
        if failed:
            self._report_failures(results, failed)
            self.say("Run ./crucible setup again after the fix. Finished steps are not repeated.")
            return 1
        if s.entry is None:
            self._final_no_model(results)
            return 0
        self._final(total)
        return 0

    def _runtime_step(self):
        """The private ROCm runtime. A failure is told here and the run goes on: the check then fails with the usual fix."""
        h = self.host
        self.say(f"[runtime] {WHAT['runtime']} ...")
        t0 = h.clock()
        try:
            note = runtime_mod.install(h, self.s, say=self.say)
        except runtime_mod.RuntimeFailed as exc:
            self._record("runtime", "failed", h.clock() - t0, str(exc))
            self.say(f"[runtime] FAILED: {exc}")
            return
        rt = rocm.private(self.s.work)
        self.s.runtime_lib = rt.lib if rt else None
        self._record("runtime", "done", h.clock() - t0, note)
        self.say(f"[runtime] done: {note}")

    def _kernel_step(self, results):
        """The kernel parameters. Prints the exact change when the GPU memory check failed. Applies it only when this run
        has a prompt and the answer is the word yes. A failure is told and the run goes on. Nothing restarts the machine."""
        if not any(r.id == "gtt" and r.status == "fail" for r in results):
            return
        h = self.host
        p = kernelparams.plan(h)
        if p is None:
            self.say("[kernel] The two parameters are on the kernel command line already. Restart the machine, "
                     "then run ./crucible setup again.")
            return
        self.say("[kernel] The kernel command line needs a change.")
        for line in kernelparams.describe(p, h):
            self.say("  " + line)
        if not p.can_apply or self.kernel_ask is None:
            return
        answer = self.kernel_ask("Apply this change now with sudo? Type yes to apply. Any other answer changes nothing", "")
        if answer.strip().lower() != "yes":
            self.say("[kernel] Nothing was changed.")
            return
        try:
            kernelparams.apply(h, p, self.s.work, self.say)
        except kernelparams.Failed as exc:
            self.say(f"[kernel] FAILED: {exc}")
        except OSError as exc:
            self.say(f"[kernel] FAILED: {exc}")

    def _download_gate(self, results):
        """Item 10: stop the pack download when a machine check failed, or ask on a terminal (Enter means no)."""
        bad = download_stoppers(results)
        if not bad or "download" in self.blocked or self.download_anyway or self.s.entry is None \
                or self.s.model_state()[0] == "ok":
            return
        ids = ", ".join(r.id for r in bad)
        self.say(f"[check] {len(bad)} check(s) failed before the download of about {self.s.spec.download_gb} GB: {ids}.")
        if self.kernel_ask is not None:
            answer = self.kernel_ask(ANYWAY_QUESTION, "n")
            if answer.strip().lower() in ("y", "yes"):
                return
        why = (f"check failed: {ids}. Fix it, then run setup again; or add --download-anyway to download first")
        self.gated["download"] = why
        if getattr(self.s, "ngram16", False) and not settings_mod.ngram16_ready(self.s):
            self.gated["ngram16"] = why
        self.blocked = {**self.gated, **self.blocked}

    def _block(self, results):
        steps = {}
        for r in results:
            if r.status == "fail":
                for step in r.blocks:
                    steps.setdefault(step, []).append(r.id)
        self.blocked = {**{k: "check failed: " + ", ".join(v) for k, v in steps.items()}, **self.gated}

    def _final_no_model(self, results):
        if any(r.status == "fail" and r.blocks for r in results):
            self._report_failures(results, [])
        self.say("")
        self.say(f"The settings are in {self.s.work}. " + doctor.NO_MODEL_FIX)

    def _report_failures(self, results, failed):
        fails = [r for r in results if r.status == "fail" and r.blocks]
        if fails:
            self.say("")
            self.say("What to fix:")
            shown = set()
            for r in fails:
                self.say(f"- {r.title}: {r.detail}")
                if r.fix in shown:
                    self.say("    fix: the same as above")
                    continue
                shown.add(r.fix)
                for line in r.fix.split("\n"):
                    self.say("    " + line)
        if failed:
            self.say("")
            self.say("Steps not finished: " + ", ".join(failed))

    def _final(self, total):
        s = self.s
        self.say("")
        if self.smoke:
            self.say(f"Smoke run finished in {total:.0f} s. The server was stopped.")
            return
        self.say("Crucible is ready.")
        self.say(f"  Base URL: {s.base_url}/v1")
        if self.models:
            self.say("  Models: " + ", ".join(self.models))
        self.say(f'  {keyfile.client_words(s)}')
        if getattr(s, "abliterated", False):
            self.say("  Abliterated mode: " + options.ABL_SELECT)
        service_step = self.state["steps"].get("service", {}).get("status") == "done"
        if service_step or service.installed(self.host):
            self.say("  Service: ./crucible service status     Logs: ./crucible service logs -f")
            self.say("  Stop: ./crucible stop     Start: ./crucible start     Remove the service: ./crucible service uninstall")
            self.say("  Server log: ./crucible service logs")
        else:
            self.say("  Stop the server: ./crucible stop     Start it again: ./crucible start")
            self.say(f"  Server log: {s.work / 'server.log'}")
            if self.hint:
                self.say(HINT)
        self.say(f"  Setup took {total:.0f} s in this run.")

    # steps ------------------------------------------------------------------------------------------
    def step_check(self, results):
        results.extend(run_checks(self.host, self.s, measure=self.measure_disk,
                                  offer_private_runtime=self.runtime != "no"))
        bad = [r for r in results if r.status == "fail"]
        for r in results:
            if r.status in ("fail", "warn"):
                self.say(f"  {r.status.upper()}  {r.id}: {r.detail}")
                if r.status == "warn" and r.id in doctor.MEMORY_WARNINGS:
                    self.say(f"      {r.fix}")
        return f"{len(results) - len(bad)} of {len(results)} checks without a failure" + (f"; {len(bad)} failed" if bad else "")

    def _venv_ready(self):
        s = self.s
        return s.venv_python.exists() and self.host.runner.run([str(s.venv_python), "-c", IMPORTS]).rc == 0

    def step_venv(self, results):
        h, s = self.host, self.s
        if self._venv_ready():
            return "already complete"
        log = self._log("venv.log")
        if not s.venv_python.exists():
            res = h.runner.run([h.python_exe, "-m", "venv", str(s.venv)], cwd=s.repo, log=log)
            if res.rc != 0:
                raise StepFailed("python -m venv failed. On Debian or Ubuntu install the package python3-venv. Output: "
                                 + res.out[-300:])
        req = s.repo / "requirements-cpu.txt"
        for argv in ([str(s.venv_python), "-m", "pip", "install", "-r", str(req)],
                     [str(s.venv_python), "-m", "pip", "install", "-U", "huggingface_hub"]):
            res = h.runner.run(argv, cwd=s.repo, log=log)
            if res.rc != 0:
                raise StepFailed(f"pip failed (log: {s.work / 'venv.log'}). Check the network, then run setup again. "
                                 + res.out[-300:])
        return "made .venv"

    def step_download(self, results):
        """crucible pull puts the model in the Hugging Face cache (or in --models-dir) and prints its folder. The binary is
        there after the build step, so the download needs no Python packages."""
        h, s = self.host, self.s
        if s.model_state()[0] == "ok":
            s.model_path = self._snapshot_word(s.ckpt)
            return "the pack is on the disk" if s.flashnext else "the model is on the disk"
        if not s.server.is_file():
            raise StepFailed(f"the server binary {s.server} is missing, and it does the download. Install a release with "
                             "install.sh, or run make crucible.")
        old = s.pack_folder
        if old is not None and old.is_dir():
            self.say(f"  {old} is an incomplete download of an earlier release. Setup does not use it and does not remove it.")
        env = {}
        if s.custom_models_dir:
            self.box.mkdir(s.models_dir)
            env["HF_HUB_CACHE"] = str(s.models_dir)
        if s.runtime_lib is not None:
            env["LD_LIBRARY_PATH"] = str(s.runtime_lib)
        self.say(f"  Downloading about {s.spec.download_gb} GB to {s.model_folder} (crucible pull {s.model}). A stopped "
                 "download continues when you run setup again.")
        res = h.runner.run([str(s.server), "pull", s.model], cwd=s.repo, env=process_env(h.env, env),
                           log=self._log("download.log"), echo=True)
        if res.rc != 0:
            raise StepFailed(f"the download stopped (log: {s.work / 'download.log'}). Run setup again: it continues. "
                             + res.out[-200:])
        folder = next((x.strip() for x in reversed(res.out.splitlines()) if x.startswith("/")), None)
        s.model_path = folder
        state, detail = s.model_state()
        if state != "ok":
            raise StepFailed(detail + ". Run setup again: it continues.")
        return f"downloaded to {s.ckpt}"

    def _snapshot_word(self, folder):
        """The folder for config.json. An older pack folder in the models folder needs no word: ckpt finds it."""
        return None if folder == self.s.pack_folder else str(folder)

    def step_ngram16(self, results):
        """--ngram16: tools/ngram16/fetch.py downloads the source (each file checked by sha256), builds the table, checks
        it, and deletes the download. A stopped run continues. The disk check (disk-ngram16) ran before this step."""
        h, s = self.host, self.s
        if settings_mod.ngram16_ready(s):
            note = "already built"
        else:
            if doctor._server_alive(h, s):
                raise StepFailed("the server runs, and the build needs about 16 GB of free memory. Stop it with "
                                 "./crucible stop, then run setup again.")
            self.box.mkdir(s.ngram16_dir)
            self.say(f"  Building the 16-bit n-gram table in {s.ngram16_dir} (a download of 104.3 GB, then the build). "
                     "A stopped run continues when you run setup again.")
            argv = [str(s.venv_python), str(s.repo / "tools/ngram16/fetch.py"), "--out", str(s.ngram16_dir), "--delete-source"]
            res = h.runner.run(argv, cwd=s.repo, log=self._log("ngram16.log"), echo=True)
            if res.rc != 0 or not settings_mod.ngram16_ready(s):
                raise StepFailed(f"the 16-bit n-gram table is not built (log: {s.work / 'ngram16.log'}). Run setup again "
                                 "to continue, or use --ngram16 no. " + res.out[-300:])
            note = f"built {s.ngram16_file}"
        results[:] = [r for r in results if r.id != "ngram16"] + doctor.ngram16_results(s)
        self._block(results)
        return note

    def step_abliterated(self, results):
        """--abliterated: the pinned public sidecar (docs/ABLITERATED.md), checked by sha256; for the 4.05 pack the copy
        of tools/ablation_pack.py repackage. The engine checks the sha256 again at its start (kAblationPins)."""
        h, s = self.host, self.s
        if settings_mod.ablation_ready(s):
            note = f"in place: {s.ablation_file}"
        elif s.model in sidecars.ABLATIONS:
            if s.needs_venv:
                self.say(f"  Making {s.ablation_file.name}. This can take a few minutes.")
            try:
                sidecars.install_ablation(h, s, self.box, lambda: self._log("abliterated.log"))
            except sidecars.SidecarFailed as exc:
                raise StepFailed(f"{exc} To go on without it, use --abliterated no.") from None
            note = f"checked by sha256: {s.ablation_file}"
        else:
            src_dir = s.ablation_dir / options.ABL_SOURCE_FOLDER
            src = src_dir / options.ABL_FILE
            if not settings_mod.ablation_ready(s, src, "3.05"):
                self.box.mkdir(src_dir)
                argv = [str(s.venv / "bin" / "hf"), "download", options.ABL_REPO, options.ABL_FILE,
                        options.ABL_LICENSE_FILE, "--revision", options.ABL_REVISION, "--local-dir", str(src_dir)]
                res = h.runner.run(argv, cwd=s.repo, log=self._log("abliterated.log"))
                if res.rc != 0:
                    raise StepFailed(f"the download of the sidecar stopped (log: {s.work / 'abliterated.log'}). "
                                     "Run setup again, or use --abliterated no. " + res.out[-200:])
                if not settings_mod.ablation_ready(s, src, "3.05"):
                    if src.exists() and not src.is_symlink():
                        self.box.remove(src)
                    raise StepFailed(f"the sidecar from {options.ABL_REPO} does not have the pinned sha256 "
                                     f"{options.ABL_SHA256['3.05'][:16]}... The file was removed. Use --abliterated no.")
            lic = src_dir / options.ABL_LICENSE_FILE
            if not _sha_ok(lic, options.ABL_LICENSE_SHA256):
                if lic.exists() and not lic.is_symlink():
                    self.box.remove(lic)
                raise StepFailed(f"the LICENSE file of {options.ABL_REPO} is missing or does not have the pinned sha256 "
                                 f"{options.ABL_LICENSE_SHA256[:16]}... (the {options.ABL_LICENSE}). Use --abliterated no.")
            if s.pack == "4.05":
                out = s.ablation_file.parent
                self.box.mkdir(out)
                argv = [str(s.venv_python), str(s.repo / "tools/ablation_pack.py"), "repackage", str(src), str(out),
                        "--pack", "405"]
                res = h.runner.run(argv, cwd=s.repo, log=self._log("abliterated.log"))
                if res.rc != 0 or not settings_mod.ablation_ready(s):
                    raise StepFailed(f"the copy for the 4.05 pack failed (log: {s.work / 'abliterated.log'}). "
                                     + res.out[-200:])
                self.box.copyfile(lic, out / options.ABL_LICENSE_FILE)
            note = f"checked by sha256: {s.ablation_file}"
        results[:] = [r for r in results if r.id != "abliterated"] + doctor.ablation_results(s)
        self._block(results)
        return note

    def step_trunk(self, results):
        """--nemo-trunk full-k54: the pinned trunk files, each checked by sha256."""
        s = self.s
        size = f"{sidecars.TRUNK.size / 1e9:.2f} GB"
        if not sidecars.complete(sidecars.TRUNK, s.trunk_dir, quick=True):
            self.say(f"  Downloading {size} to {s.trunk_dir}.")
        try:
            made = sidecars.fetch(self.host, self.box, sidecars.TRUNK, s.trunk_dir)
        except sidecars.SidecarFailed as exc:
            raise StepFailed(f"{exc} To go on without it, use --nemo-trunk stock.") from None
        results[:] = [r for r in results if r.id != "nemo-trunk"] + doctor.trunk_results(s)
        self._block(results)
        return f"checked by sha256: {s.trunk_dir}" if made else f"in place: {s.trunk_dir}"

    def _make_words(self):
        """The make program and its environment."""
        h = self.host
        rocm_path = h.env.get("ROCM_PATH")
        return h.which("make") or "make", process_env(h.env, {"ROCM_PATH": rocm_path}) if rocm_path else None

    def _family_build(self, results):
        """The engine of another family is a plugin of the release files. make builds the server when it is missing."""
        h, s = self.host, self.s
        rel = doctor.release_engine(s.repo)
        if not s.server.is_file():
            make, env = self._make_words()
            self.say(f"  Building the server (make crucible). Log: {s.work / 'build.log'}")
            res = h.runner.run([make, f"-j{s.jobs}", "crucible"], cwd=s.repo, env=env, log=self._log("build.log"))
            if res.rc != 0 or not s.server.is_file():
                raise StepFailed(f"make failed to build build/crucible (log: {s.work / 'build.log'}). Last lines: "
                                 + res.out[-400:])
        if not s.plugin.is_file():
            raise StepFailed(f"{doctor.missing_engine(s)} is missing.\n" + doctor.plugin_fix(s))
        results[:] = [r for r in results if r.id != "engine"] + doctor.engine_results(s)
        self._block(results)
        return f"release engine {rel['tag']} (verified)" if rel else f"{s.server} and {s.plugin}"

    def step_build(self, results):
        h, s = self.host, self.s
        srv_bin = s.repo / "build/crucible"
        if not s.flashnext:
            return self._family_build(results)
        if s.engine.is_file() and srv_bin.is_file() and self.state["steps"].get("build", {}).get("status") == "done":
            return "already built (delete build/ to build again)"
        rel = doctor.release_engine(s.repo)
        if rel:
            return f"release engine {rel['tag']} (verified)"
        make, env = self._make_words()
        log = self._log("build.log")
        if s.jobs <= 1:
            self.say("  Building with 1 compile job with the ROCm 10.2+ compiler. "
                     f"More jobs are faster: --jobs N (each job needs its own memory). Log: {s.work / 'build.log'}")
        else:
            self.say(f"  Building with {s.jobs} compile jobs; with 8 jobs a first build took 4 to 6 minutes on our "
                     f"build machine. Each job needs its own memory: lower --jobs if the machine runs out of memory. "
                     f"Log: {s.work / 'build.log'}")
        argv = [make, f"-j{s.jobs}", "engine", "crucible"]
        res = h.runner.run(argv, cwd=s.repo, env=env, log=log)
        if res.rc != 0 and "argument facts drift" in res.out:
            self.say("  The build stopped with 'argument facts drift' (another ROCm build). Building again with SPLIT=0 (slower).")
            res = h.runner.run(argv + ["SPLIT=0"], cwd=s.repo, env=env, log=log)
        if res.rc != 0 or s.engine.is_symlink() or not s.engine.is_file() or srv_bin.is_symlink() or not srv_bin.is_file():
            raise StepFailed(
                f"make failed to build build/engine/crucible and build/crucible (log: {s.work / 'build.log'}). "
                "Last lines: " + res.out[-400:]
            )
        results[:] = [r for r in results if r.id != "engine"] + doctor.engine_results(s)
        self._block(results)
        return "built build/engine/crucible and build/crucible"

    def step_config(self, results):
        s = self.s
        if s.state_dir is not None:
            problem = settings_mod.state_folder_problem(s.state_dir, owned=settings_mod.state_owned(s.repo, s.state_dir))
            if problem:
                raise StepFailed(f"the state folder is not accepted: {problem} Use a new or empty folder (--state-dir) "
                                 "or --no-state-dir.")
            try:
                self.box.mkdir_private(s.state_dir)
            except private_dir.Refused as exc:
                raise StepFailed(f"the state folder is not accepted: {exc} Use a new or empty folder (--state-dir) "
                                 "or --no-state-dir.") from None
        self.box.mkdir(s.work)
        if s.state_dir is not None:
            self.box.write_text(settings_mod.state_marker_path(s.repo), settings_mod.state_marker_text(s.state_dir))
        if s.api_key_file is not None:
            try:
                made = keyfile.make_or_check(s.api_key_file, private_folder=s.api_key_file == keyfile.default_path(self.host))
            except keyfile.KeyFileError as problem:
                raise StepFailed(str(problem)) from None
            if made == "made":
                self.say(f"  Made the API key file {s.api_key_file}. The key is in that file only.")
            # step_check ran before the key existed: ask the key-file check again, so that a key made now does not block the start.
            results[:] = [r for r in results if r.id != "key-file"] + doctor.key_file_results(s)
            self._block(results)
        config = s.to_json()
        serve = launch.serve_script(s, s.launch_python) if s.entry else None
        old = self._read(s.work / "config.json"), self._read(s.work / "serve.sh")
        changed = old != (json.dumps(config, indent=2, sort_keys=True) + "\n", serve)
        self.config_changed = changed
        if changed and any(old) and not self.state.get(service.PENDING_KEY):
            # A running server keeps the settings that it started with. Write the flag before the files: a run that stops
            # before the restart (a download, for example) must not lose it. step_start clears it after a good restart.
            self.state[service.PENDING_KEY] = True
            self.box.write_json(self.state_file, self.state)
        self.box.write_json(s.work / "config.json", config)
        if serve is None:
            self.box.remove(s.work / "serve.sh")  # it starts the model of an earlier setup
            return f"{s.work}/config.json"
        self.box.write_text(s.work / "serve.sh", serve, executable=True)
        return f"{s.work}/config.json and serve.sh"

    @staticmethod
    def _read(path):
        try:
            return Path(path).read_text()
        except OSError:
            return None

    def _pid(self):
        try:
            return int((self.s.work / "server.pid").read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def _save_state(self):
        self.box.write_json(self.state_file, self.state)

    def _settings_applied(self):
        """The server runs with the files on the disk now: forget the restart flag."""
        if self.state.pop(service.PENDING_KEY, None) is not None:
            self._save_state()

    def step_start(self, results):
        h, s = self.host, self.s
        if service.active(h, service.KILN_UNIT):
            raise StepFailed(f"Kiln runs this engine in {service.KILN_UNIT}, so setup starts no second server (the GPU "
                             "memory holds one). Stop it with: kiln stop, then run setup again; or let Kiln start it: "
                             "kiln switch crucible")
        if service.installed(h):
            pending = self.config_changed or bool(self.state.get(service.PENDING_KEY))
            restart = pending and service.up(h)
            if restart:
                self.say("  The settings changed and the service runs: restarting it with systemd (it loads the weights again).")
            else:
                self.say("  The service is installed: starting it with systemd.")
            if service.start(h, s, restart=restart) != 0:
                raise StepFailed("the service did not start. See: ./crucible service logs")
            self._settings_applied()
            return f"ready at {s.base_url} (service)"
        pid = self._pid()
        proc = None
        t_spawn = h.clock()
        if pid is not None and h.runner.alive(pid) and (self.config_changed or self.state.get(service.PENDING_KEY)):
            self.say(f"  The settings changed and the server from an earlier run runs (process {pid}): restarting it "
                     "with the new settings (it loads the weights again).")
            if not h.runner.terminate(pid):
                raise StepFailed(f"the server (process {pid}) did not stop yet. Wait, then run setup again.")
            self.box.remove(s.work / "server.pid")
            pid = None
        if pid is not None and h.runner.alive(pid):
            self.say(f"  The server from an earlier run is still running (process {pid}).")
        else:
            if not doctor.engine_ready(s):
                if s.flashnext:
                    raise StepFailed(f"the engine binary {s.engine} is missing.\n" + doctor.engine_missing_fix(s))
                raise StepFailed(f"{doctor.missing_engine(s)} is missing.\n" + doctor.plugin_fix(s))
            causes = logcause.last_stop(s.work / "server.log")
            if causes:
                self.say(f"  The last server stopped. From {s.work / 'server.log'}:")
                for line in causes:
                    self.say("    " + line)
            env, argv = launch.server_command(s)
            proc = h.runner.spawn(argv, cwd=s.repo, env=process_env(h.env, env), log=self._log("server.log"))
            pid = proc.pid
            self.box.write_text(s.work / "server.pid", f"{pid} {int(h.clock())}\n")
            self.say(f"  Server process {pid} started. The first start loads the weights; this can take a few minutes.")
            self._settings_applied()
        deadline = h.clock() + self.start_timeout
        last_note = h.clock()
        while True:
            if proc is not None and proc.poll() is not None:
                self.box.remove(s.work / "server.pid")
                raise StepFailed(f"the server stopped at start. Last lines of {s.work / 'server.log'}:\n{self._tail('server.log')}")
            code, _ = h.http.get(f"{s.base_url}/health")
            if code == 200:
                if proc is not None:
                    self.state["load_seconds"] = round(h.clock() - t_spawn, 1)
                return f"ready at {s.base_url}"
            if proc is None and not h.runner.alive(pid):
                self.box.remove(s.work / "server.pid")
                raise StepFailed(f"the server stopped. See {s.work / 'server.log'}")
            if h.clock() > deadline:
                raise StepFailed(f"the server is not ready after {self.start_timeout} s. See {s.work / 'server.log'}")
            if h.clock() - last_note >= 30:
                self.say("  still loading ...")
                last_note = h.clock()
            h.sleep(2)

    def step_service(self, results):
        code = service.install(self.host, self.s)
        if code != 0:
            raise StepFailed(f"the service did not install (exit code {code}). The server may still run. "
                             "Try again with: ./crucible service install")
        return "installed and running"

    def _tail(self, name, n=15):
        try:
            return "\n".join(self.s.work.joinpath(name).read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "(no log)"

    def step_test(self, results):
        h, s = self.host, self.s
        body = {"model": "crucible", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 2048,
                "temperature": 0, "stream": True}
        res = h.http.chat_stream(f"{s.base_url}/v1/chat/completions", body, key_file=s.api_key_file)
        if not res.get("ok"):
            raise StepFailed("the test request got no token: " + str(res.get("error", "")))
        text = " ".join(res["text"].split())[:80]
        note = f"first token after {res['first_token_s']:.2f} s, {res['tokens']} tokens in {res['total_s']:.2f} s"
        self.say(f"  Reply: {text!r}")
        self.models = launch.advertised_models(h, s)
        if self.smoke:
            pid = self._pid()
            if pid is not None:
                h.runner.terminate(pid)
                self.box.remove(s.work / "server.pid")
        return note


def _sha_ok(path, want):
    """True when PATH is a plain file with the sha256 WANT."""
    try:
        return not path.is_symlink() and path.is_file() and settings_mod.file_sha256(path) == want
    except OSError:
        return False


def stop(host, s):
    if service.installed(host):
        return service.stop(host, s)
    return stop_pidfile(host, s)


def stop_pidfile(host, s):
    box = Sandbox([s.work])
    try:
        pid = int((s.work / "server.pid").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        from .processes import remaining_server
        if message := remaining_server(host, s):
            host.out(message)
            return 1
        host.out("No server is recorded in .crucible/server.pid. No other Crucible server was found for this user.")
        return 0
    if not host.runner.alive(pid):
        box.remove(s.work / "server.pid")
        host.out(f"The recorded process {pid} is not running. Removed the record.")
        from .processes import remaining_server
        if message := remaining_server(host, s):
            host.out(message)
            return 1
        return 0
    host.out(f"Stopping the server (process {pid}). " + settings_mod.stop_note(s))
    if host.runner.terminate(pid):
        box.remove(s.work / "server.pid")
        host.out("Stopped.")
        return 0
    host.out(f"The server (process {pid}) did not stop yet. Wait, then run ./crucible stop again.")
    return 1
