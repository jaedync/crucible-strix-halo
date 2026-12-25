"""Tests of the pinned sidecars of ./crucible setup: --abliterated for NemoChonk and Qwen4, --nemo-trunk full-k54, the
verified download, and the Models line. No GPU, no network."""
import hashlib
import http.server
import io
import json
import re
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from crucible_cli_fakes import ROOT, FakeHttp, FakePrompt, FakeRunner, add_engine, make_snapshot, hub_of
from test_setup_models import FAMILIES, HOSTS, Case

from crucible_cli import cli, doctor, launch, options, packs, sidecars  # noqa: E402
from crucible_cli import settings as settings_mod  # noqa: E402
from crucible_cli.files import Sandbox  # noqa: E402
from crucible_cli.host import Result  # noqa: E402
from crucible_cli.http import Http  # noqa: E402

BODY = {"abliteration_edit.safetensors": b"nemochonk edit", "LICENSE.md": b"mistral terms", "LICENSE": b"apache terms",
        "delta/qwen4-35b-a3b-heretic-delta.safetensors": b"qwen4 delta",
        "trunk.safetensors": b"trunk weights " * 9, "trunk.safetensors.index.json": b'{"weight_map": {}}'}
BASE = b"t" * 2 * 2 * 1  # one base tensor of the shape (2, 1)
MADE = {"408": b"sidecar 4.08", "505": b"sidecar 5.05"}
REAL_TRUNK = sidecars.TRUNK
REAL_HEADER = sidecars.qwen4_base_header()
IDS = ["nemochonk-nano-95b-a7b-preview", "nemochonk-nano-95b-a7b-preview-prime"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def small(source):
    """SOURCE with the size and the sha256 of the test bytes."""
    return replace(source, files=tuple(sidecars.PinnedFile(f.path, len(BODY[f.path]), sha(BODY[f.path])) for f in source.files))


class HubHttp(FakeHttp):
    """Serves BODY for the pinned URLs. CHANGE: other bytes for a file. STATUS: another status for a file."""

    def __init__(self, change=None, status=None, ids=IDS):
        super().__init__()
        self.change, self.status, self.ids = change or {}, status or {}, ids
        self.downloads, self.ranges = [], []

    def download(self, url, out, start=None, end=None, timeout=600, limit=None, rate=None):
        self.downloads.append(url)
        assert rate == 60_000_000 and limit is not None, "each sidecar download has the rate and the size limit"
        path = re.fullmatch(r"https://[^/]+/[^/]+/[^/]+/resolve/[0-9a-f]{40}/(.+)", url).group(1)
        self.ranges.append((path, start, end))
        if path in self.status:
            return self.status[path], 0
        if start is not None:
            data = self.change.get("base", BASE)
            out.write(data)
            return 206, len(data)
        data = self.change.get(path, BODY[path])
        if len(data) > limit:
            return 413, 0
        out.write(data)
        return 200, len(data)

    def get(self, url, timeout=5, key_file=None):
        code, body = super().get(url, timeout, key_file)
        return (code, json.dumps({"data": [{"id": x} for x in self.ids]})) if url.endswith("/v1/models") else (code, body)


class HereticRunner(FakeRunner):
    """tools/qwen4_heretic_sidecar.py convert as a fake that writes the sidecar of the pack."""

    def __init__(self, made=None):
        super().__init__()
        self.made = made or MADE
        self.tool = []

    def run(self, argv, cwd=None, env=None, log=None, echo=False):
        argv = [str(a) for a in argv]
        if len(argv) < 2 or not argv[1].endswith("tools/qwen4_heretic_sidecar.py"):
            return super().run(argv, cwd=cwd, env=env, log=log, echo=echo)
        self.tool.append(argv[2:])
        pack = argv[argv.index("--pack") + 1]
        name = {"408": "exl3-4.08bpw-hq", "505": "exl3-5.05bpw"}[pack]
        (Path(argv[5]) / f"qwen4-heretic-davetha-{name}.safetensors").write_bytes(self.made[pack])
        return Result(0, "ok")


class Sidecars(Case):
    """Setup with small pinned files."""

    def setUp(self):
        super().setUp()
        add_engine(self.repo, *FAMILIES)
        nemo, qwen = small(sidecars.NEMOCHONK_ABL), small(sidecars.QWEN4_DELTA)
        real = sidecars.ABLATIONS
        for name, value in (
                ("ABLATIONS", {"nemochonk": replace(real["nemochonk"], source=nemo, sha256=nemo.files[0].sha256),
                               "qwen4": replace(real["qwen4"], source=qwen, sha256=sha(MADE["408"])),
                               "qwen4-5.05": replace(real["qwen4-5.05"], source=qwen, sha256=sha(MADE["505"]))}),
                ("TRUNK", small(sidecars.TRUNK)), ("QWEN4_BASE_SHAPE", (2, 1)),
                ("QWEN4_BASE_SHA256", None)):
            patcher = mock.patch.object(sidecars, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # The cleanup of the patcher above restores the real pin.
        sidecars.QWEN4_BASE_SHA256 = sha(sidecars.qwen4_base_header() + BASE * len(sidecars.QWEN4_BASE_TENSORS))
        self.data = self.t / "home/.local/share/crucible"

    def host(self, kb=HOSTS["128 GB"], **kw):
        kw.setdefault("runner", HereticRunner())
        kw.setdefault("http", HubHttp())
        return super().host(kb, **kw)

    def setup(self, *argv, host=None, **kw):
        host = host or self.host(**kw)
        code = self.main(host, "setup", *argv)
        return code, host, "\n".join(host.lines)

    def ask(self, *argv, prompt, **kw):
        host = self.host(prompt=prompt, **kw)
        host.is_tty = True
        return self.setup(*argv, "--service", "no", host=host)

    def leftovers(self):
        return [p for p in self.data.rglob("*") if p.name.endswith(".part")]


class AbliteratedModelsTest(Sidecars):
    def test_nemochonk_downloads_with_the_standard_library_only(self):
        code, host, out = self.setup("--yes", "--model", "nemochonk", "--abliterated", "yes")
        self.assertEqual(code, 0, out)
        source = sidecars.ABLATIONS["nemochonk"].source
        trunk = sidecars.TRUNK
        self.assertEqual(host.http.downloads, [
            *[f"https://huggingface.co/{source.repo}/resolve/{source.revision}/{f.path}" for f in source.files],
            *[f"https://huggingface.co/{trunk.repo}/resolve/{trunk.revision}/{f.path}" for f in trunk.files],
        ])
        self.assertFalse((self.repo / ".venv").exists())
        file = self.data / "ablation" / source.folder / "abliteration_edit.safetensors"
        self.assertEqual(file.read_bytes(), BODY[file.name])
        self.assertEqual((file.parent / "LICENSE.md").read_bytes(), BODY["LICENSE.md"])
        argv = host.runner.spawned[0]["argv"]
        self.assertEqual(argv[argv.index("--ablate") + 1], str(file))
        self.assertNotIn("--ablate-mode", argv)  # the default of the server: stock for every other request
        self.assertIn(f"--ablate {file}", self.serve())
        self.assertIn("--trunk", self.serve())
        self.assertTrue(self.config()["abliterated"])
        self.assertEqual(self.config()["nemo_trunk"], "full-k54")
        self.assertEqual(self.leftovers(), [])

    def test_each_qwen4_pack_gets_its_own_converted_file(self):
        for alias, pack in (("qwen4", "408"), ("qwen4-5.05", "505")):
            with self.subTest(alias=alias):
                code, host, out = self.setup("--yes", "--model", alias, "--abliterated", "yes")
                self.assertEqual(code, 0, out)
                self.assertTrue((self.repo / ".venv").exists())
                abl = sidecars.ABLATIONS[alias]
                folder = self.data / "ablation" / abl.source.folder
                self.assertEqual(host.runner.tool[-1], [
                    "convert", str(folder / "qwen4-35b-a3b-heretic-delta.safetensors"),
                    str(folder / sidecars.QWEN4_BASE_FILE), str(folder), "--pack", pack, "--sidecar-only"])
                self.assertEqual((folder / abl.file).read_bytes(), MADE[pack])
                self.assertIn(f"--ablate {folder / abl.file}", self.serve())
                self.assertEqual([c[0] for c in host.runner.tool], ["convert"])
        self.assertEqual(host.http.downloads, [], "the second pack uses the same downloads")

    def test_off_by_default_and_a_second_run_keeps_the_choice(self):
        for alias in ("nemochonk", "qwen4", "qwen4-5.05"):
            code, host, out = self.setup("--yes", "--model", alias)
            want_dl = (
                [f"https://huggingface.co/{sidecars.TRUNK.repo}/resolve/{sidecars.TRUNK.revision}/{f.path}"
                 for f in sidecars.TRUNK.files]
                if alias == "nemochonk"
                else []
            )
            self.assertEqual((code, host.http.downloads), (0, want_dl), out)
            self.assertNotIn("--ablate", self.serve())
        self.assertEqual(self.setup("--yes", "--model", "nemochonk", "--abliterated", "yes")[0], 0)
        code, host, out = self.setup("--yes")
        self.assertEqual((code, host.http.downloads), (0, []), out)
        self.assertIn("--ablate", self.serve())
        code, host, out = self.setup("--yes", "--abliterated", "no")
        self.assertEqual(code, 0, out)
        self.assertNotIn("--ablate", self.serve())
        code, host, out = self.setup("--yes", "--model", "qwen4")
        self.assertNotIn("--ablate", self.serve())

    def test_other_models_refuse_the_mode_before_any_change(self):
        supported = set(sidecars.ABLITERATED_MODELS)
        self.assertEqual(supported, {"nemochonk", "qwen4", "qwen4-5.05", "flash-next", "flash-next-96g"})
        for alias in [a for a in packs.CATALOG_BY_ALIAS if a not in supported] + ["none"]:
            with self.subTest(alias=alias):
                host = self.host()
                with self.assertRaises(SystemExit) as stop:
                    self.main(host, "setup", "--yes", "--model", alias, "--abliterated", "yes")
                self.assertEqual(stop.exception.code, 2)
                out = "\n".join(host.lines)
                self.assertIn(f"not for {alias}.", out)
                self.assertIn("docs/ABLITERATED.md", out)
                self.assertEqual((host.runner.pulls, host.http.downloads), ([], []))
        self.assertFalse((self.repo / ".crucible/config.json").exists())

    def test_a_saved_yes_does_not_reach_a_flash_next_pack_with_no_sidecar(self):
        (self.repo / ".crucible").mkdir()
        (self.repo / ".crucible/config.json").write_text(json.dumps({"model": "flash-next", "pack": "4.05", "abliterated": True}))
        self.assertTrue(self.build(model="flash-next-96g").abliterated)
        self.assertFalse(self.build(model="flash-next-4.18").abliterated)

    def test_a_conversion_with_another_sha256_stops_the_setup(self):
        for kw in ({"http": HubHttp(change={"base": b"xxxx"})}, {"runner": HereticRunner(made={"408": b"other"})}):
            code, host, out = self.setup("--yes", "--model", "qwen4", "--abliterated", "yes", **kw)
            self.assertEqual((code, host.runner.spawned), (1, []), out)
            self.assertIn("pinned sha256", out)
            self.assertIn("--abliterated no", out)
            self.assertEqual([p for p in self.data.rglob("*.safetensors") if p.read_bytes() == b"other"], [])

    def test_the_doctor_checks_the_file_of_each_model(self):
        for alias in ("nemochonk", "qwen4", "qwen4-5.05"):
            with self.subTest(alias=alias):
                self.assertEqual(self.setup("--yes", "--model", alias, "--abliterated", "yes")[0], 0)
                host = self.host()
                s = self.build(host)
                self.assertEqual([r.status for r in doctor.ablation_results(s)], ["pass"])
                s.ablation_file.write_bytes(b"changed")
                self.assertIn("abliterated", {f.id for f in doctor.start_failures(host, s)})
                code, host, out = self.setup("--yes")
                self.assertEqual(code, 0, out)
                self.assertTrue(settings_mod.ablation_ready(s), "setup repairs the file")

    def test_a_sidecar_that_setup_will_make_does_not_stop_the_model_download(self):
        self.assertEqual(self.setup("--yes", "--model", "nemochonk", "--abliterated", "yes")[0], 0)
        code, host, out = self.setup("--yes", "--model", "qwen4", "--abliterated", "yes")
        self.assertEqual((code, [p[0] for p in host.runner.pulls]), (0, ["qwen4"]), out)
        self.assertNotIn("FAIL", out)

    def test_the_question_names_the_cost_and_enter_means_no(self):
        for alias, words in (("nemochonk", ("1.03 MB", "18 of 20", "94.12", "Mistral 5")), ("qwen4", ("17.6 MB", "0.0707", "Apache-2.0")),
                             ("qwen4-5.05", ("0.0431",))):
            with self.subTest(alias=alias):
                prompt = FakePrompt()
                code, host, out = self.ask("--model", alias, prompt=prompt)
                self.assertEqual(code, 0, out)
                self.assertIn(options.ABL_QUESTION, prompt.asked)
                self.assertNotIn("crucible-abliterated", out)
                for word in (*words, "Responsibility", "default no", "<model>-ablit"):
                    self.assertIn(word, out)
                self.assertFalse(self.config()["abliterated"])
                prompt = FakePrompt()
                self.assertEqual(self.ask("--model", alias, prompt=prompt)[0], 0)
                self.assertNotIn(options.ABL_QUESTION, prompt.asked, "one answer holds")

    def test_a_config_of_an_older_release_gets_the_question(self):
        make_snapshot(hub_of({"HOME": str(self.t / "home")}), "qwen4")
        (self.repo / ".crucible").mkdir()
        (self.repo / ".crucible/config.json").write_text(json.dumps({"model": "qwen4", "abliterated": False}))
        prompt = FakePrompt()
        self.ask("--model", "qwen4", prompt=prompt)
        self.assertIn(options.ABL_QUESTION, prompt.asked)

    def test_a_terminal_run_asks_for_the_model_of_the_abliterated_mode(self):
        prompt = FakePrompt(["qwen4"])
        code, host, out = self.ask("--abliterated", "yes", prompt=prompt)
        self.assertEqual(code, 0, out)
        self.assertEqual((self.config()["model"], self.config()["abliterated"]), ("qwen4", True))

    def test_models_with_no_sidecar_get_no_question(self):
        for alias in ("glm5", "inkling2", "deepseek", "qwen4-4.5"):
            prompt = FakePrompt()
            self.ask("--model", alias, "--dry-run", prompt=prompt)
            self.assertFalse([q for q in prompt.asked if q in (options.ABL_QUESTION, options.TRUNK_QUESTION)], alias)

    def test_the_rows_are_rows_of_the_guide(self):
        guide = (ROOT / "docs/ABLITERATED.md").read_text()
        for row in (*options.NEMOCHONK_ABL_ROWS, *(r for rows in options.QWEN4_ABL_ROWS.values() for r in rows)):
            for number in re.findall(r"\d[\d.,]*%?", row):
                self.assertIn(number.rstrip(".,"), guide, row)

    def test_sidecar_prompt_copy_is_concise_and_links_docs(self):
        for alias in ("nemochonk", "qwen4", "qwen4-5.05", "flash-next"):
            text = options.ablation_text(alias)
            lines = text.splitlines()
            self.assertLessEqual(len(lines), 8, (alias, text))
            for line in lines:
                self.assertLessEqual(len(line), 80, f"{alias} line exceeds 80 cols ({len(line)}): {line!r}")
            self.assertIn("docs/ABLITERATED.md", text, alias)
            self.assertNotIn("October 2026", text, alias)
        self.assertIn("10,721", options.ablation_text("flash-next"))
        self.assertIn("draft acceptance", options.ablation_text("nemochonk"))
        for label, text, max_lines in (("ngram16", options.NGRAM16_TEXT, 5), ("trunk", options.TRUNK_TEXT, 4)):
            lines = text.splitlines()
            self.assertLessEqual(len(lines), max_lines, (label, text))
            for line in lines:
                self.assertLessEqual(len(line), 80, f"{label} line exceeds 80 cols ({len(line)}): {line!r}")
        self.assertIn("docs/NGRAM16.md", options.NGRAM16_TEXT)
        self.assertNotIn("Not measured:", options.NGRAM16_TEXT)
        self.assertIn("docs/models/nemochonk.md", options.TRUNK_TEXT)


class TrunkTest(Sidecars):
    def test_full_k54_downloads_the_files_and_reaches_the_server(self):
        code, host, out = self.setup("--yes", "--nemo-trunk", "full-k54")
        self.assertEqual(code, 0, out)
        folder = self.data / "trunk" / sidecars.TRUNK.folder
        self.assertEqual({p.name for p in folder.iterdir()}, {f.name for f in sidecars.TRUNK.files})
        argv = host.runner.spawned[0]["argv"]
        self.assertEqual(argv[argv.index("--trunk") + 1], str(folder))
        self.assertIn(f"--trunk {folder}", self.serve())
        self.assertEqual((self.config()["model"], self.config()["nemo_trunk"]), ("nemochonk", "full-k54"))
        self.assertFalse((self.repo / ".venv").exists())
        code, host, out = self.setup("--yes")
        self.assertEqual((code, host.http.downloads), (0, []), out)
        self.assertIn("--trunk", self.serve())
        self.assertEqual(self.setup("--yes", "--nemo-trunk", "stock")[0], 0)
        self.assertNotIn("--trunk", self.serve())

    def test_the_trunk_and_the_abliterated_mode_go_together(self):
        code, host, out = self.setup("--yes", "--model", "nemochonk", "--nemo-trunk", "full-k54", "--abliterated", "yes")
        self.assertEqual(code, 0, out)
        for flag in ("--trunk", "--ablate"):
            self.assertIn(flag, self.serve())

    def test_full_k54_is_the_default_and_another_model_refuses_full_k54(self):
        code, host, out = self.setup("--yes", "--model", "nemochonk")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.config()["nemo_trunk"], "full-k54")
        self.assertIn("--trunk", self.serve())
        self.assertEqual(self.setup("--yes", "--model", "nemochonk", "--nemo-trunk", "stock")[0], 0)
        self.assertEqual(self.config()["nemo_trunk"], "stock")
        self.assertNotIn("--trunk", self.serve())
        self.assertEqual(self.setup("--yes")[0], 0)
        self.assertEqual(self.config()["nemo_trunk"], "stock")
        self.assertNotIn("--trunk", self.serve())
        for alias in ("qwen4", "flash-next", "none"):
            with self.assertRaises(ValueError) as caught:
                self.build(model=alias, nemo_trunk="full-k54")
            self.assertIn("nemochonk only", str(caught.exception))
            self.assertEqual(self.build(model=alias, nemo_trunk="stock").nemo_trunk, "stock")
        self.setup("--yes", "--model", "nemochonk", "--nemo-trunk", "full-k54")
        self.assertEqual(self.build(model="qwen4").nemo_trunk, "stock")
        self.assertEqual(self.setup("--yes", "--model", "none")[0], 0)
        self.assertEqual(self.config()["nemo_trunk"], "stock")
        self.assertEqual(self.build(model="nemochonk").nemo_trunk, "full-k54")

    def test_the_question_is_for_nemochonk_and_repeats_until_it_has_an_answer(self):
        class Keyed(FakePrompt):
            answers_ = ["yes", "stock"]

            def __call__(self, question, default=""):
                self.asked.append(question)
                return self.answers_.pop(0) if question == options.TRUNK_QUESTION else default
        prompt = Keyed()
        code, host, out = self.ask("--model", "nemochonk", prompt=prompt)
        self.assertEqual(code, 0, out)
        self.assertEqual(prompt.asked.count(options.TRUNK_QUESTION), 2)
        for word in ("default full-k54", "GB", "8.5%", "27%", "Mistral 5"):
            self.assertIn(word, out)
        self.assertEqual(self.config()["nemo_trunk"], "stock")
        prompt = FakePrompt()
        self.ask("--model", "nemochonk", prompt=prompt)
        self.assertNotIn(options.TRUNK_QUESTION, prompt.asked)
        self.assertEqual(self.config()["nemo_trunk"], "stock")

    def test_interactive_enter_selects_full_k54_default(self):
        prompt = FakePrompt()
        code, host, out = self.ask("--model", "nemochonk", prompt=prompt)
        self.assertEqual(code, 0, out)
        self.assertIn(options.TRUNK_QUESTION, prompt.asked)
        self.assertEqual(self.config()["nemo_trunk"], "full-k54")
        self.assertIn("--trunk", self.serve())

    def test_legacy_nemochonk_config_without_nemo_trunk_preserves_stock(self):
        # Fresh install defaults to full-k54.
        self.assertEqual(self.build(model="nemochonk").nemo_trunk, "full-k54")

        # Legacy v0.52.0..v0.54.0 config.json saved {"model": "nemochonk"} without a nemo_trunk key.
        make_snapshot(hub_of({"HOME": str(self.t / "home")}), "nemochonk")
        (self.repo / ".crucible").mkdir(exist_ok=True)
        (self.repo / ".crucible/config.json").write_text(json.dumps({"model": "nemochonk", "no_state_dir": True}))
        host = self.host()
        s = self.build(host)
        self.assertEqual(s.nemo_trunk, "stock")
        self.assertFalse(s.full_trunk)
        self.assertEqual(doctor.start_failures(host, s), [])
        self.assertEqual(doctor.for_start(host, s, check_file=self.t / "legacy-check.json"), 0)
        _, argv = launch.server_command(s)
        self.assertNotIn("--trunk", argv)

        # Interactive setup on the legacy config still prompts with default full-k54.
        prompt = FakePrompt()
        code, _, out = self.ask("--model", "nemochonk", prompt=prompt)
        self.assertEqual(code, 0, out)
        self.assertIn(options.TRUNK_QUESTION, prompt.asked)
        self.assertEqual(self.config()["nemo_trunk"], "full-k54")

        # Switching from "none" to "nemochonk" still defaults to full-k54.
        (self.repo / ".crucible/config.json").write_text(json.dumps({"model": "none", "nemo_trunk": "stock"}))
        self.assertEqual(self.build(model="nemochonk").nemo_trunk, "full-k54")

    def test_the_doctor_names_a_missing_or_short_trunk(self):
        self.assertEqual(self.setup("--yes", "--nemo-trunk", "full-k54")[0], 0)
        host = self.host()
        s = self.build(host)
        self.assertEqual([r.status for r in doctor.trunk_results(s)], ["pass"])
        (s.trunk_dir / "trunk.safetensors").write_bytes(b"short")
        fails = {f.id: f for f in doctor.start_failures(host, s)}
        self.assertIn("--nemo-trunk stock", fails["nemo-trunk"].fix)

    def test_a_failed_download_blocks_the_start(self):
        code, host, out = self.setup("--yes", "--nemo-trunk", "full-k54", http=HubHttp(status={"trunk.safetensors": 503}))
        self.assertEqual((code, host.runner.spawned), (1, []), out)
        self.assertIn("HTTP 503", out)
        self.assertIn("--nemo-trunk stock", out)


class FetchTest(Sidecars):
    """The verified download: each failure leaves no file at the final name and no temporary file."""

    def fetch(self, http=None, free=10**12, env=None):
        host = self.host(http=http or HubHttp(), free=free)
        host.env.update(env or {})
        self.folder = self.data / "trunk/x"
        return sidecars.fetch(host, Sandbox([self.data / "trunk"]), sidecars.TRUNK, self.folder), host

    def refused(self, words, **kw):
        with self.assertRaises(sidecars.SidecarFailed) as caught:
            self.fetch(**kw)
        self.assertIn(words, str(caught.exception))
        self.assertEqual(self.leftovers(), [])
        return str(caught.exception)

    def test_each_failure_leaves_no_file(self):
        weights = BODY["trunk.safetensors"]
        name = "trunk.safetensors"
        for http, words in ((HubHttp(change={name: b"x" * len(weights)}), "pinned sha256"),
                            (HubHttp(change={name: weights[:-1]}), "of"), (HubHttp(change={name: weights + b"x"}), "HTTP 413"),
                            (HubHttp(status={name: 404}), "HTTP 404"), (HubHttp(status={name: 0}), "0 of")):
            self.refused(words, http=http)
            self.assertFalse((self.folder / name).exists())
        self.refused("free disk", free=1_000_000_000)

    def test_a_stopped_run_keeps_the_checked_files_and_removes_its_temporary_file(self):
        class Stop(HubHttp):
            def download(self, url, out, *args, **kw):
                if url.endswith("index.json"):
                    out.write(b"part")
                    raise KeyboardInterrupt
                return super().download(url, out, *args, **kw)
        with self.assertRaises(KeyboardInterrupt):
            self.fetch(http=Stop())
        self.assertEqual([p.name for p in self.folder.iterdir()], ["trunk.safetensors"])
        made, host = self.fetch()
        self.assertTrue(made)
        self.assertEqual(len(host.http.downloads), 2, "the checked weights stay")
        self.assertFalse(self.fetch()[0])

    def test_links_are_replaced_or_refused_and_never_followed(self):
        victim = self.t / "victim"
        victim.write_bytes(b"mine")
        self.folder = self.data / "trunk/x"
        self.folder.mkdir(parents=True)
        (self.folder / "trunk.safetensors").symlink_to(victim)
        self.fetch()
        self.assertFalse((self.folder / "trunk.safetensors").is_symlink())
        self.assertEqual(victim.read_bytes(), b"mine")
        good = self.t / "good"
        good.write_bytes(BODY["trunk.safetensors"])
        (self.folder / "trunk.safetensors").unlink()
        (self.folder / "trunk.safetensors").symlink_to(good)
        self.assertFalse(sidecars.complete(sidecars.TRUNK, self.folder))
        self.assertFalse(sidecars.complete(sidecars.TRUNK, self.folder, quick=True))
        outside = self.t / "outside"
        self.folder.rename(outside)
        self.folder.symlink_to(outside)
        self.refused("symbolic link")
        self.assertFalse(sidecars.complete(sidecars.TRUNK, self.folder, quick=True))

    def test_the_mirror_must_use_https_and_its_password_is_not_shown(self):
        login = "user:hunter2" + "@"
        for bad in (f"http://{login}mirror.example", f"https://{login}mirror.example/", "http://mirror.example", "https://",
                    "https://mirror.example/?token=hunter2", "https://[bad", "mirror.example"):
            http = HubHttp()
            self.assertNotIn("hunter2", self.refused("no password", env={"HF_ENDPOINT": bad}, http=http))
            self.assertEqual(http.downloads, [])
        _, host = self.fetch(env={"HF_ENDPOINT": "https://mirror.example/"})
        self.assertTrue(all(u.startswith("https://mirror.example/jaedynch/") for u in host.http.downloads))

    def test_the_pins_are_full_and_the_licenses_are_there(self):
        for source in (sidecars.NEMOCHONK_ABL, sidecars.QWEN4_DELTA, REAL_TRUNK, options.flashnext_source()):
            self.assertRegex(source.revision, r"^[0-9a-f]{40}$")
            self.assertTrue(any(f.name.startswith("LICENSE") for f in source.files))
            for f in source.files:
                self.assertRegex(f.sha256, r"^[0-9a-f]{64}$")


class Qwen4BaseTest(Sidecars):
    """The base tensors of the Qwen4 conversion: the same download rules as each other sidecar file."""

    def base(self, http=None, env=None):
        host = self.host(http=http or HubHttp())
        host.env.update(env or {})
        self.path = self.data / "ablation/x" / sidecars.QWEN4_BASE_FILE
        sidecars.fetch_qwen4_base(host, Sandbox([self.data / "ablation"]), self.path)
        return host

    def test_each_tensor_is_one_range_of_the_pinned_size(self):
        host = self.base()
        self.assertEqual(host.http.ranges, [
            (f"model-{shard:05d}-of-00033.safetensors", start, start + len(BASE) - 1)
            for _, shard, start in sidecars.QWEN4_BASE_TENSORS])
        self.assertEqual([p.name for p in self.path.parent.iterdir()], [self.path.name])
        self.assertEqual(self.base().http.downloads, [])

    def test_a_bad_mirror_is_refused_when_the_delta_is_there(self):
        self.assertEqual(self.setup("--yes", "--model", "qwen4", "--abliterated", "yes")[0], 0)
        folder = self.build(model="qwen4").ablation_file.parent
        self.build(model="qwen4").ablation_file.unlink()
        (folder / sidecars.QWEN4_BASE_FILE).unlink()
        host = self.host()
        host.env["HF_ENDPOINT"] = "http://user:hunter2" + "@127.0.0.1:9"
        code, host, out = self.setup("--yes", host=host)
        self.assertEqual((code, host.http.downloads, host.runner.tool), (1, [], []), out)
        self.assertIn("HF_ENDPOINT", out)
        self.assertNotIn("hunter2", out)

    def test_a_failure_leaves_no_file_and_a_link_is_replaced(self):
        shard = "model-00032-of-00033.safetensors"
        for http in (HubHttp(change={"base": b"xxxx"}), HubHttp(change={"base": b"x"}), HubHttp(status={shard: 200})):
            with self.assertRaises(sidecars.SidecarFailed):
                self.base(http=http)
            self.assertEqual(list(self.path.parent.iterdir()), [])
        victim = self.t / "victim"
        victim.write_bytes(b"mine")
        self.path.symlink_to(victim)
        self.base()
        self.assertFalse(self.path.is_symlink())
        self.assertEqual(victim.read_bytes(), b"mine")


class PinsTest(unittest.TestCase):
    def test_the_base_header_is_the_header_of_the_tool(self):
        # The base file of 2026-12-05 (sha256 9ef82be7...) has 23,070,323 bytes: this header and 11 tensors.
        self.assertEqual(len(REAL_HEADER) + 11 * 2 * 2048 * 512, 23_070_323)
        self.assertIn(b"layers.20.mlp.shared_expert.down_proj.weight", REAL_HEADER)

    def test_the_pins_are_the_pins_of_the_engine_the_tool_and_the_guide(self):
        guide = (ROOT / "docs/ABLITERATED.md").read_text()
        tool = (ROOT / "tools/qwen4_heretic_sidecar.py").read_text()
        engine = (ROOT / "engine/layers/ablation.h").read_text() + (ROOT / "engine/model/nemochonk/ablation.h").read_text()
        for alias, abl in sidecars.ABLATIONS.items():
            for text in (guide, engine):
                self.assertIn(abl.sha256, text, alias)
            self.assertIn(abl.source.revision, guide)
        for word in (sidecars.QWEN4_BASE_SHA256, sidecars.QWEN4_DELTA.files[0].sha256, sidecars.QWEN4_DELTA.revision):
            self.assertIn(word, tool)


class HttpDownloadTest(unittest.TestCase):
    """Http.download against a local server."""

    def setUp(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "3000000")
                self.end_headers()
                self.wfile.write(b"x" * (1000 if self.path == "/short" else 3_000_000))

            def log_message(self, *args):
                pass
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_the_limit_the_rate_and_a_short_body(self):
        out = io.BytesIO()
        self.assertEqual(Http().download(self.url + "/", out, limit=3_000_000), (200, 3_000_000))
        out = io.BytesIO()
        status, written = Http().download(self.url + "/", out, limit=2_000_000)
        self.assertEqual(status, 413)
        self.assertLessEqual(len(out.getvalue()), 2_000_000)
        began = time.monotonic()
        Http().download(self.url + "/", io.BytesIO(), rate=10_000_000)
        self.assertGreaterEqual(time.monotonic() - began, 0.29)
        status, written = Http().download(self.url + "/short", io.BytesIO())
        self.assertLess(written, 3_000_000)


class ModelsLineTest(Sidecars):
    def test_setup_and_start_print_the_models_of_the_server(self):
        code, host, out = self.setup("--yes", "--model", "nemochonk", "--api-key")
        self.assertEqual(code, 0, out)
        self.assertIn("  Models: " + ", ".join(IDS), host.lines)
        base = next(i for i, x in enumerate(host.lines) if x.startswith("  Base URL:"))
        self.assertTrue(host.lines[base + 1].startswith("  Models:"))
        key = (self.t / "home/.config/crucible/api-key").read_text().strip()
        self.assertNotIn(key, out)
        host = self.host()
        self.assertEqual(self.main(host, "start"), 0, "\n".join(host.lines))
        self.assertIn("Models: " + ", ".join(IDS), host.lines)

    def test_an_unusable_answer_prints_no_line(self):
        s = self.build(model="nemochonk")
        host = self.host()
        for body in ("", "{", "[]", '{"data": 3}', '{"data": [3]}', '{"data": [{}]}', '{"data": [{"id": 3}, {"id": ""}, {"id": "a\\nb"}]}'):
            host.http.get = lambda *a, body=body, **k: (200, body)
            self.assertEqual(launch.advertised_models(host, s), (), body)
        host.http.get = lambda *a, **k: (401, '{"data": [{"id": "x"}]}')
        self.assertEqual(launch.advertised_models(host, s), ())


if __name__ == "__main__":
    unittest.main()
