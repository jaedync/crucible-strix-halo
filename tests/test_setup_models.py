"""./crucible setup and doctor for every catalog model: the 64, 96 and 128 GB machines, the server command of each family,
the download through crucible pull, and no Flash-Next setting in the command of another family. No GPU, no network."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from crucible_cli_fakes import ROOT, FakeHttp, FakePrompt, FakeRunner, NoPrompt, add_engine, hub_of, make_repo, make_snapshot, wire

from crucible_cli import cli, doctor, launch, machine, measured, packs, service, sidecars, snapshots  # noqa: E402
from crucible_cli import settings as settings_mod  # noqa: E402
import hashlib
from dataclasses import replace

GIB_KB = 1024 * 1024
HOSTS = {"64 GB": 61 * GIB_KB, "96 GB": 93 * GIB_KB, "128 GB": 125 * GIB_KB}
OTHER = [m for m in packs.CATALOG if m.family != "flashnext"]
FAMILIES = sorted({m.family for m in packs.CATALOG})
# The words that belong to the Flash-Next command only (when not explicitly requested).
FLASHNEXT_FLAGS = ("--engine", "--ctx", "--streams", "--conversation-cache-mib", "--host-reserve-mib", "--prefill", "--vision",
                   "--clamp-max-tokens", "--short-streams")
RUST = (ROOT / "rust/crucible-server/src/cli/catalog.rs").read_text()


def gtt_for(kb):
    return machine.fit(kb).gtt_min_bytes + 1


def _small_trunk():
    files = {"trunk.safetensors": b"trunk weights", "trunk.safetensors.index.json": b'{"weight_map":{}}', "LICENSE.md": b"terms"}
    return files, replace(
        sidecars.TRUNK,
        files=tuple(sidecars.PinnedFile(f.path, len(files[f.path]), hashlib.sha256(files[f.path]).hexdigest()) for f in sidecars.TRUNK.files),
    )


class _TrunkHttp(FakeHttp):
    def __init__(self, bodies):
        super().__init__()
        self.bodies = bodies

    def download(self, url, out, start=None, end=None, timeout=600, limit=None, rate=None):
        name = url.rsplit("/", 1)[-1]
        data = self.bodies[name]
        out.write(data)
        return 200, len(data)


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name).resolve()
        self.repo = make_repo(self.t)

    def host(self, kb=HOSTS["128 GB"], **kw):
        kw.setdefault("gtt", gtt_for(kb))
        host = wire(self.t, mem_total_kb=kb, **kw)
        return host

    def main(self, host, *args):
        return cli.main(list(args), host=host, repo=self.repo)

    def config(self):
        return json.loads((self.repo / ".crucible/config.json").read_text())

    def serve(self):
        return (self.repo / ".crucible/serve.sh").read_text()

    def build(self, host=None, **kw):
        return settings_mod.build(self.repo, host or self.host(), **kw)


class SnapshotVerifyTest(Case):
    """The file rules of check_snapshot in rust/crucible-server/src/cli/hf_hub.rs."""

    def state(self, folder, words=""):
        state, detail = snapshots.verify(folder)
        self.assertIn(words, detail)
        return state

    def test_each_file_of_a_nemochonk_snapshot_is_needed(self):
        snap = make_snapshot(self.t, "nemochonk")
        self.assertEqual(self.state(snap), "ok")
        for path in sorted(snap.iterdir()):
            text = path.read_text()
            for damage in (path.unlink, lambda: path.write_text("")):
                with self.subTest(name=path.name):
                    damage()
                    self.assertEqual(self.state(snap, path.name), "incomplete")
                    path.write_text(text)
        self.assertEqual(self.state(snap), "ok")

    def test_the_first_files_of_a_nemochonk_download_are_not_a_model(self):
        for names in (("params.json",), ("params.json", "consolidated-00001-of-00004.safetensors"),
                      ("consolidated-00001-of-00004.safetensors",), ("tekken.json",)):
            folder = self.t / "-".join(names)
            folder.mkdir()
            for name in names:
                (folder / name).write_text("{}")
            self.assertEqual(self.state(folder), "incomplete", names)

    def test_numbered_shards_need_the_index(self):
        snap = make_snapshot(self.t, "qwen4")
        (snap / "model.safetensors.index.json").unlink()
        self.assertEqual(self.state(snap, "model.safetensors.index.json"), "incomplete")

    def test_one_file_with_no_index_is_a_model_and_a_sidecar_is_not(self):
        folder = self.t / "one"
        folder.mkdir()
        for name in ("config.json", "tokenizer.json"):
            (folder / name).write_text("{}")
        for name in ("mtp.safetensors", "vision_k6.safetensors", "ngram_embedding.safetensors", "engram-1.safetensors"):
            (folder / name).write_text("x")
        self.assertEqual(self.state(folder, "*.safetensors"), "incomplete")
        (folder / "model.safetensors").write_text("")
        self.assertEqual(self.state(folder, "*.safetensors"), "incomplete")
        (folder / "model.safetensors").write_text("x")
        self.assertEqual(self.state(folder), "ok")

    def test_an_empty_file_or_a_bad_index_is_incomplete(self):
        for alias in ("qwen4", "flash-next"):
            verify = packs.verify if alias == "flash-next" else snapshots.verify
            snap = make_snapshot(self.t / alias, alias)
            self.assertEqual(verify(snap)[0], "ok")
            index = snap / "model.safetensors.index.json"
            good = index.read_text()
            for text in ("", "{", "[]", "{}", '{"weight_map": {}}', '{"weight_map": []}', '{"weight_map": {"a": 1}}',
                         '{"weight_map": {"a": "../x.safetensors"}}', '{"weight_map": {"a": "/x.safetensors"}}'):
                with self.subTest(alias=alias, text=text):
                    index.write_text(text)
                    self.assertEqual(verify(snap)[0], "incomplete")
            index.write_text(good)
            (snap / "model-00001-of-00001.safetensors").write_text("")
            self.assertEqual(verify(snap)[0], "incomplete")

    def test_the_tokenizer_is_needed(self):
        snap = make_snapshot(self.t, "qwen4")
        (snap / "tokenizer.json").unlink()
        self.assertEqual(self.state(snap, "tokenizer.json"), "incomplete")
        for name in ("vocab.tiktoken", "tiktoken.model", "tokenizer-compat/tokenizer.json"):
            path = snap / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("x")
            self.assertEqual(self.state(snap, "tokenizer.json"), "incomplete", "only Qwen4 reads this file")
            (snap / "config.json").write_text('{"model_type": "qwen4"}')
            self.assertEqual(self.state(snap), "ok")
            (snap / "config.json").write_text("{}")
            path.unlink()

    def test_deepseek_accepts_compat_tokenizer_only_when_nonempty(self):
        snap = make_snapshot(self.t, "deepseek")
        (snap / "tokenizer.json").unlink()
        compat = snap / "tokenizer-compat" / "tokenizer.json"
        compat.parent.mkdir(exist_ok=True)

        for model_type in ("deepseek_v41", "deepseek_v41_text"):
            (snap / "config.json").write_text(json.dumps({"model_type": model_type, "engram_layer_ids": []}))
            self.assertEqual(self.state(snap, "tokenizer.json"), "incomplete")
            compat.write_text("")
            self.assertEqual(self.state(snap, "tokenizer.json"), "incomplete")
            compat.write_text("{}")
            self.assertEqual(self.state(snap), "ok")
            compat.unlink()

        # DeepSeek does not accept a standalone .tiktoken vocabulary, and GLM does not accept compat JSON.
        tiktoken = snap / "vocab.tiktoken"
        tiktoken.write_text("x")
        (snap / "config.json").write_text('{"model_type": "deepseek_v41", "engram_layer_ids": []}')
        self.assertEqual(self.state(snap, "tokenizer.json"), "incomplete")
        tiktoken.unlink()

        compat.write_text("{}")
        (snap / "config.json").write_text('{"model_type": "glm5_next"}')
        self.assertEqual(self.state(snap, "tokenizer.json"), "incomplete")

    def test_hy4flash_requires_a_table_or_four_distinct_external_engram_shards(self):
        snap = make_snapshot(self.t, "hy4flash")
        self.assertEqual(self.state(snap), "ok")
        table = snap / "ngram_embedding.safetensors"
        table.write_bytes(b"")
        self.assertEqual(self.state(snap, table.name), "incomplete")
        weights = {f"model.layers.{n}.engram_layer.multi_head_embedding.embedding.weight": f"engram-{n}.safetensors"
                   for n in (1, 11, 21, 31)}
        manifest = snap / "external_engram.json"
        manifest.write_text(json.dumps({"weight_map": weights}))
        self.assertEqual(self.state(snap, "engram-1.safetensors"), "incomplete")
        external = snap / "external_engram"
        external.mkdir()
        for shard in weights.values():
            (external / shard).write_bytes(b"x")
        self.assertEqual(self.state(snap), "ok")
        # A broken manifest takes precedence even if a local table exists.
        table.write_bytes(b"x")
        weights[next(iter(weights))] = "engram-11.safetensors"
        manifest.write_text(json.dumps({"weight_map": weights}))
        self.assertEqual(self.state(snap, manifest.name), "incomplete")

    def test_legacy_hy4_and_k4mc_do_not_need_hy4flash_engram(self):
        snap = make_snapshot(self.t, "hy4flash-xylo")
        (snap / "ngram_embedding.safetensors").write_bytes(b"")
        (snap / "crucible_pack.json").write_text('{"format":"hy4-exl3-mc"}')
        self.assertEqual(self.state(snap), "ok")
        (snap / "crucible_pack.json").write_text("{}")
        (snap / "config.json").write_text('{"model_type":"hy_v4_flash"}')
        self.assertEqual(self.state(snap), "ok")

    def test_deepseek_needs_its_engram_table(self):
        snap = make_snapshot(self.t, "deepseek")
        for text in ('{"model_type": "deepseek_v41"}', '{"model_type": "deepseek_v41", "text_config": {"engram_layer_ids": [1]}}'):
            (snap / "config.json").write_text(text)
            self.assertEqual(self.state(snap, "ngram_embedding.safetensors"), "incomplete")
        (snap / "ngram_embedding.safetensors").write_text("x")
        self.assertEqual(self.state(snap), "ok")
        (snap / "ngram_embedding.safetensors").unlink()
        (snap / "config.json").write_text('{"model_type": "deepseek_v41", "engram_layer_ids": []}')
        self.assertEqual(self.state(snap), "ok")
        (snap / "config.json").write_text('{"model_type": "deepseek_v41", "engram_layer_ids": [1]}')
        shard = "model-00001-of-00001.safetensors"
        index = {"weight_map": {"layers.1.engram.embed.weight": shard}}
        (snap / "model.safetensors.index.json").write_text(json.dumps(index))
        self.assertEqual(self.state(snap, "layers.1.engram.embed.scale"), "incomplete")
        index["weight_map"]["layers.1.engram.embed.scale"] = shard
        (snap / "model.safetensors.index.json").write_text(json.dumps(index))
        self.assertEqual(self.state(snap), "ok")
        # External Engram manifest (external_engram.json with shards under external_engram/ or root).
        (snap / "config.json").write_text('{"model_type": "deepseek_v41"}')
        (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"embed.weight": shard}}))
        ext = {
            "source": "DeepSeek-V4.1-Flash-1214",
            "weight_map": {
                "layers.1.engram.embed.weight": "model-00047-of-00048.safetensors",
                "layers.1.engram.embed.scale": "model-00047-of-00048.safetensors",
                "layers.14.engram.embed.weight": "model-00048-of-00048.safetensors",
                "layers.14.engram.embed.scale": "model-00048-of-00048.safetensors",
            },
        }
        (snap / "external_engram.json").write_text(json.dumps(ext))
        ext_dir = snap / "external_engram"
        ext_dir.mkdir()
        (ext_dir / "model-00047-of-00048.safetensors").write_text("x")
        (snap / "ngram_embedding.safetensors").write_text("stale")
        self.assertEqual(self.state(snap, "model-00048-of-00048.safetensors"), "incomplete")
        (snap / "ngram_embedding.safetensors").unlink()
        (ext_dir / "model-00048-of-00048.safetensors").write_text("x")
        self.assertEqual(self.state(snap), "ok")
        (ext_dir / "model-00047-of-00048.safetensors").rename(snap / "model-00047-of-00048.safetensors")
        (ext_dir / "model-00048-of-00048.safetensors").rename(snap / "model-00048-of-00048.safetensors")
        self.assertEqual(self.state(snap), "ok")
        bad_ext = dict(ext, weight_map=dict(ext["weight_map"], **{"layers.1.engram.embed.weight": "../x.safetensors"}))
        (snap / "external_engram.json").write_text(json.dumps(bad_ext))
        self.assertEqual(self.state(snap, "external_engram.json"), "incomplete")
        # Parity with formats.rs: num_hidden_layers=40 and null engram_layer_ids default to [1, 14]; invalid/duplicate lists fail closed.
        (snap / "external_engram.json").unlink()
        for cfg_text, expected_word in (
            ('{"model_type": "deepseek_v41", "num_hidden_layers": 40}', "ngram_embedding.safetensors"),
            ('{"model_type": "deepseek_v41", "engram_layer_ids": null}', "ngram_embedding.safetensors"),
            ('{"model_type": "deepseek_v41", "text_config": {}}', "ngram_embedding.safetensors"),
            ('{"model_type": "deepseek_v41", "engram_layer_ids": 1}', "engram_layer_ids"),
            ('{"model_type": "deepseek_v41", "engram_layer_ids": [1, 1]}', "engram_layer_ids"),
            ('{"model_type": "deepseek_v41", "num_hidden_layers": 40, "engram_layer_ids": [40]}', "engram_layer_ids"),
        ):
            with self.subTest(cfg=cfg_text):
                (snap / "config.json").write_text(cfg_text)
                self.assertEqual(self.state(snap, expected_word), "incomplete")
        (snap / "config.json").write_text('{"model_type": "deepseek_v41", "num_hidden_layers": 43}')
        self.assertEqual(self.state(snap), "ok")

    def test_setup_downloads_the_rest_of_a_partial_snapshot(self):
        add_engine(self.repo, *FAMILIES)
        bodies, trunk = _small_trunk()
        with mock.patch.object(sidecars, "TRUNK", trunk):
            host = self.host(http=_TrunkHttp(bodies))
            make_snapshot(hub_of({"HOME": str(self.t / "home")}), "nemochonk", partial=True)
            self.assertEqual(self.main(host, "setup", "--yes", "--model", "nemochonk"), 0, "\n".join(host.lines))
        self.assertEqual([p[0] for p in host.runner.pulls], ["nemochonk"])


class SetupKeyTest(Case):
    """setup --api-key makes the key file with the rules of ./crucible api-key."""

    def setUp(self):
        super().setUp()
        self.key = self.t / "home/.config/crucible/api-key"

    def none(self, *args):
        host = self.host()
        return self.main(host, "setup", "--yes", "--model", "none", "--api-key", *args), "\n".join(host.lines)

    def test_a_link_in_the_folder_path_is_refused(self):
        (self.t / "evil").mkdir(mode=0o755)
        self.key.parent.parent.mkdir(parents=True)
        self.key.parent.symlink_to(self.t / "evil")
        code, out = self.none()
        self.assertEqual(code, 1, out)
        self.assertIn("symbolic link", out)
        self.assertEqual(list((self.t / "evil").iterdir()), [])
        self.assertFalse((self.repo / ".crucible/config.json").exists())

    def test_the_default_folder_gets_mode_0700(self):
        self.key.parent.mkdir(parents=True)
        self.key.parent.chmod(0o755)
        code, out = self.none()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.key.parent.stat().st_mode & 0o7777, 0o700)

    def test_a_bad_key_file_fails_the_setup_and_stays(self):
        self.key.parent.mkdir(parents=True)
        for text, mode, words in (("short\n", 0o600, "valid key"), ("a" * 40 + "\n", 0o644, "chmod 600"), (None, 0, "symbolic link")):
            with self.subTest(words=words):
                self.key.unlink(missing_ok=True)
                if text is None:
                    self.key.symlink_to(self.t / "nothing")
                else:
                    self.key.write_text(text)
                    self.key.chmod(mode)
                code, out = self.none()
                self.assertEqual(code, 1, out)
                self.assertIn(words, out)
                self.assertFalse((self.repo / ".crucible/config.json").exists())
                self.assertEqual(self.key.is_symlink() or self.key.read_text() == text, True)

    def test_service_install_names_a_bad_key_file_with_no_traceback(self):
        add_engine(self.repo, *FAMILIES)
        self.assertEqual(self.main(self.host(), "setup", "--yes", "--model", "qwen4", "--api-key"), 0)
        self.key.chmod(0o644)
        host = self.host()
        with mock.patch.object(service, "manager_ok", return_value=True):
            self.assertEqual(service.install(host, self.build(host)), 2)
        self.assertEqual([c for c in host.runner.calls if "enable" in c], [])
        self.assertIn("chmod 600", "\n".join(host.lines))

    def test_api_key_on_a_fresh_install_downloads_no_model(self):
        add_engine(self.repo, *FAMILIES)
        for name, kb in HOSTS.items():
            host = self.host(kb)
            self.assertEqual(self.main(host, "setup", "--yes", "--api-key"), 0, "\n".join(host.lines))
            self.assertEqual((host.runner.pulls, host.runner.spawned, self.config()["model"]), ([], [], "none"), name)
            self.assertIn("--model ALIAS", "\n".join(host.lines))
            (self.repo / ".crucible/config.json").unlink()
        host = self.host()
        self.assertEqual(self.main(host, "setup", "--yes", "--api-key", "--model", "qwen4"), 0, "\n".join(host.lines))
        self.assertEqual([p[0] for p in host.runner.pulls], ["qwen4"])

    def test_the_doctor_fix_for_a_link_works(self):
        self.key.parent.mkdir(parents=True)
        self.key.symlink_to(self.t / "nothing")
        host = self.host()
        check = {r.id: r for r in doctor.run_checks(host, self.build(host, model="qwen4", api_key=True))}["key-file"]
        self.assertEqual(check.status, "fail")
        self.assertIn(f"rm {self.key}", check.fix)
        self.assertNotIn("--force", check.fix)

    def test_a_missing_server_file_is_named(self):
        add_engine(self.repo, *FAMILIES)
        host = self.host()
        s = self.build(host, model="qwen4")
        s.server.unlink()
        detail = {f.id: f.detail for f in doctor.start_failures(host, s)}["engine"]
        self.assertIn(f"{s.server} is missing", detail)
        self.assertNotIn(".so", detail)
        s.server.write_text("x")
        s.plugin.unlink()
        self.assertIn(f"{s.plugin} is missing", {f.id: f.detail for f in doctor.start_failures(host, s)}["engine"])


class CatalogTierTest(Case):
    def test_the_three_classes(self):
        for name, kb in HOSTS.items():
            fit = machine.fit(kb)
            self.assertEqual((fit.name, fit.supported), (name, True))
        self.assertTrue(machine.fit(56 * GIB_KB).supported)
        self.assertFalse(machine.fit(56 * GIB_KB - 1).supported)
        self.assertIn("64 GB, 96 GB or 128 GB", machine.refusal(40 * GIB_KB))

    def test_the_small_models_have_the_64_gb_tier(self):
        low = [m.alias for m in packs.CATALOG if m.min_ram_gb == 64]
        self.assertEqual(low, ["qwen4", "qwen4-4.5", "qwen4-5.05", "inkling2", "inkling2-5.10", "muse-glimmer"])
        self.assertEqual({packs.CATALOG_BY_ALIAS[a].ram_tier for a in low}, {"64 to 128 GB"})

    def test_the_picks_are_the_rust_picks_and_fit(self):
        for name, kb in HOSTS.items():
            size = name.split()[0]
            block = re.search(rf"pub const PICKS_{size}: &\[&str\] =\s*&\[(.*?)\];", RUST, re.S).group(1)
            self.assertEqual(list(packs.PICKS[name]), re.findall(r'"([^"]+)"', block))
            fitting = {m.alias for m in packs.CATALOG if packs.fits(m, machine.fit(kb))}
            self.assertEqual(set(packs.PICKS[name]), fitting)
        self.assertEqual(packs.PICKS["64 GB"][0], "qwen4")
        self.assertEqual(packs.PICKS["96 GB"][:2], ("nemochonk", "qwen4"))
        self.assertEqual(packs.PICKS["128 GB"][:2], ("nemochonk", "qwen4"))

    def test_models_lists_the_fit_of_each_class(self):
        for name, kb in HOSTS.items():
            host = self.host(kb)
            self.assertEqual(self.main(host, "models", "--json"), 0)
            data = json.loads("\n".join(host.lines))
            self.assertEqual({m["alias"] for m in data["models"] if m["fits"] == "yes"}, set(packs.PICKS[name]))


class ServerCommandTest(Case):
    def test_other_families_get_no_flash_next_word(self):
        for m in OTHER:
            with self.subTest(alias=m.alias):
                snap = make_snapshot(hub_of({"HOME": str(self.t / "home")}), m.alias)
                s = self.build(model=m.alias)
                env, argv = launch.server_command(s)
                self.assertEqual(env, {})
                expected = [str(self.repo / "build/crucible"), "serve", str(snap), "--host", "127.0.0.1", "--port", "8790"]
                if m.alias == sidecars.TRUNK_MODEL:
                    expected += ["--trunk", str(s.trunk_dir)]
                expected += ["--allowed-host", "localhost,127.0.0.1,[::1]"]
                if m.paged_kv:
                    expected += ["--state-dir", str(self.t / "home/.cache/crucible/states"), "--state-disk-gib", "200"]
                    self.assertEqual(s.state_dir, self.t / "home/.cache/crucible/states")
                else:
                    self.assertIsNone(s.state_dir)
                expected += ["--default-thinking", "on"]
                self.assertEqual(argv, expected)
                script = launch.serve_script(s, s.launch_python)
                for word in (*measured.ENV, "CRUCIBLE_", "head_word", *FLASHNEXT_FLAGS):
                    self.assertNotIn(word, script)

    def test_requested_flags_reach_the_command(self):
        s = self.build(model="qwen4", streams=2, ctx=400000, state_dir=self.t / "home/states", state_disk_gib=20,
                       state_write_gib_day=50, bind="0.0.0.0", port=9000, allowed_hosts=("llm.example.org",))
        env, argv = launch.server_command(s)
        self.assertEqual(env, {})
        words = " ".join(argv)
        for want in ("--streams 2", "--ctx 400000", f"--state-dir {self.t / 'home/states'}", "--state-disk-gib 20",
                     "--state-disk-write-gib-per-day 50", "--host 0.0.0.0", "--port 9000", "--api-key-file ", "llm.example.org"):
            self.assertIn(want, words)

    def test_the_alias_is_the_model_word_before_the_download(self):
        _, argv = launch.server_command(self.build(model="nemochonk"))
        self.assertEqual(argv[2], "nemochonk")

    def test_flash_next_keeps_the_measured_command(self):
        for pack, alias in packs.PACK_ALIASES.items():
            by_pack, by_model = self.build(pack=pack), self.build(model=alias)
            self.assertEqual(launch.server_command(by_pack), launch.server_command(by_model))
            env, argv = launch.server_command(by_model)
            for word, value in measured.ENV.items():
                self.assertEqual(env[word], value)
            for flag in ("--default-thinking", "--state-dir"):
                self.assertIn(flag, argv)
            for auto_flag in ("--streams", "--ctx", "--conversation-cache-mib", "--host-reserve-mib", "--prefill", "--vision"):
                self.assertNotIn(auto_flag, argv)

    def test_the_private_runtime_reaches_every_family(self):
        s = self.build(model="glm5")
        s.runtime_lib = Path("/rt/lib")
        self.assertEqual(launch.server_command(s)[0], {"LD_LIBRARY_PATH": "/rt/lib"})
        self.assertIn("LD_LIBRARY_PATH=/rt/lib", launch.serve_script(s, "python3"))


class SettingsModelTest(Case):
    def save(self, **kw):
        (self.repo / ".crucible").mkdir(exist_ok=True)
        (self.repo / ".crucible/config.json").write_text(json.dumps(kw))

    def test_nothing_chosen_is_no_model(self):
        s = self.build()
        self.assertEqual((s.model, s.family, s.entry, s.state_dir), ("none", None, None, None))

    def test_an_old_config_is_its_flash_next_pack(self):
        self.save(pack="3.05", streams=2, ctx=131072, port=9001)
        s = self.build()
        self.assertEqual((s.model, s.pack, s.streams, s.ctx, s.port), ("flash-next-96g", "3.05", 2, 131072, 9001))

    def test_a_model_change_drops_the_flash_next_choices(self):
        self.save(model="flash-next", pack="4.05", streams=3, ctx=524288, layout="long", short_streams=2, short_ctx=1024,
                  state_dir="/x/y", ngram16=True, abliterated=True, port=9001, bind="0.0.0.0", model_path="/old")
        s = self.build(model="qwen4")
        self.assertEqual((s.streams, s.ctx, s.short_streams, s.ngram16, s.abliterated, s.model_path),
                         (None, None, 0, False, False, None))
        # qwen4 is paged_kv=True so it gets the default SSD state folder (not the old custom /x/y).
        self.assertEqual(s.state_dir, self.t / "home/.cache/crucible/states")
        self.assertEqual((s.port, s.bind), (9001, "0.0.0.0"))
        for alias in ("inkling2", "inkling2-5.10", "muse-glimmer"):
            with self.subTest(model=alias):
                self.assertEqual(self.build(model=alias).state_dir, s.state_dir)

    def test_back_to_flash_next_gets_its_defaults(self):
        self.save(**{**self.build(model="qwen4").to_json(), "port": 9001})
        s = self.build(model="flash-next")
        self.assertEqual((s.streams, s.ctx, s.port, s.pack), (None, None, 9001, "4.05"))
        self.assertIsNotNone(s.state_dir)

    def test_flash_next_options_are_refused_for_another_model(self):
        for kw in ({"layout": "long"}, {"ngram16": True}, {"pack": "4.05"}):
            with self.subTest(kw=kw), self.assertRaises(ValueError) as caught:
                self.build(model="qwen4", **kw)
            self.assertIn("--", str(caught.exception))
        self.build(model="flash-next", pack="4.05")
        self.build(model="qwen4", ngram16=False, abliterated=False)

    def test_the_yarn_rule_is_for_flash_next_only(self):
        folder = self.t / "home/states"
        with self.assertRaises(ValueError):
            self.build(model="flash-next", ctx=524288, state_dir=folder)
        self.assertEqual(self.build(model="qwen4", ctx=524288, state_dir=folder).state_dir, folder)

    def test_the_saved_config_round_trips(self):
        for alias in ("qwen4", "flash-next", "none"):
            first = self.build(model=alias, port=9100)
            self.save(**first.to_json())
            self.assertEqual(self.build().to_json(), first.to_json())


class SetupFlowTest(Case):
    def setUp(self):
        super().setUp()
        self._trunk_bodies, small_trunk = _small_trunk()
        patcher = mock.patch.object(sidecars, "TRUNK", small_trunk)
        patcher.start()
        self.addCleanup(patcher.stop)

    def host(self, kb=HOSTS["128 GB"], **kw):
        kw.setdefault("http", _TrunkHttp(self._trunk_bodies))
        return super().host(kb, **kw)

    def test_yes_takes_the_first_pick_and_downloads_with_the_native_binary(self):
        for name, alias in (("64 GB", "qwen4"), ("96 GB", "nemochonk"), ("128 GB", "nemochonk")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                self.t = Path(tmp).resolve()
                self.repo = make_repo(self.t)
                add_engine(self.repo, *FAMILIES)
                host = self.host(HOSTS[name])
                self.assertEqual(self.main(host, "setup", "--yes"), 0, "\n".join(host.lines))
                self.assertEqual([p[0] for p in host.runner.pulls], [alias])
                self.assertFalse((self.repo / ".venv").exists())
                names = [Path(c[0]).name for c in host.runner.calls]
                self.assertNotIn("hf", names)
                self.assertNotIn("make", names)
                spawned = host.runner.spawned[0]
                self.assertEqual(spawned["argv"][2], self.config()["model_path"])
                self.assertFalse([k for k in spawned["env"] if k.startswith("CRUCIBLE_")])
                text = "\n".join(host.lines)
                self.assertIn(alias, text)
                self.assertIn(packs.CATALOG_BY_ALIAS[alias].license, text)

    def test_every_model_sets_up_on_its_class(self):
        for m in packs.CATALOG:
            with self.subTest(alias=m.alias), tempfile.TemporaryDirectory() as tmp:
                self.t = Path(tmp).resolve()
                self.repo = make_repo(self.t)
                add_engine(self.repo, *FAMILIES)
                (self.repo / "build/engine").mkdir()
                (self.repo / "build/engine/crucible").write_text("x")
                kb = HOSTS[f"{m.min_ram_gb} GB"]
                host = self.host(kb)
                self.assertEqual(self.main(host, "setup", "--yes", "--model", m.alias), 0, "\n".join(host.lines))
                self.assertEqual(self.config()["model"], m.alias)
                self.assertFalse((self.repo / ".venv").exists())
                measure = [w for w in host.lines if "2 GiB" in w]
                self.assertTrue(m.family == "flashnext" or not measure, measure)
                again = self.host(kb, runner=FakeRunner())
                self.assertEqual(self.main(again, "setup", "--yes"), 0, "\n".join(again.lines))
                self.assertEqual(again.runner.pulls, [], "a complete model is not downloaded again")

    def test_a_model_above_the_class_stops_before_the_download(self):
        add_engine(self.repo, *FAMILIES)
        for name, alias in (("64 GB", "nemochonk"), ("64 GB", "flash-next-96g"), ("96 GB", "glm5"), ("96 GB", "flash-next")):
            host = self.host(HOSTS[name])
            self.assertEqual(self.main(host, "setup", "--yes", "--model", alias), 1)
            self.assertEqual(host.runner.pulls, [])
            self.assertIn(f"needs a {packs.CATALOG_BY_ALIAS[alias].min_ram_gb} GB machine", "\n".join(host.lines))

    def test_none_writes_the_config_only(self):
        host = self.host()
        self.assertEqual(self.main(host, "setup", "--yes", "--model", "none", "--api-key"), 0, "\n".join(host.lines))
        self.assertEqual((host.runner.pulls, host.runner.spawned), ([], []))
        self.assertFalse((self.repo / ".crucible/serve.sh").exists())
        self.assertEqual(self.config()["model"], "none")
        self.assertTrue((self.t / "home/.config/crucible/api-key").is_file())
        again = self.host()
        self.assertEqual(self.main(again, "setup", "--yes"), 0)
        self.assertEqual(again.runner.pulls, [])
        self.assertEqual(self.main(again, "start"), 1)
        self.assertIn("--model", again.lines[-1])
        self.assertEqual(service.install(again, self.build(again)), 2)

    def test_none_can_get_the_private_runtime_for_serve(self):
        # docs/QUICKSTART.md, "No ROCm on the machine": the runtime without a model.
        add_engine(self.repo, "qwen4")
        host = self.host()
        with mock.patch("crucible_cli.cli.rocm.detect", return_value=mock.Mock(state="none", version=None, source="")), \
                mock.patch("crucible_cli.steps.runtime_mod.install", return_value="installed") as install:
            self.main(host, "setup", "--yes", "--model", "none", "--private-runtime", "yes")
        self.assertEqual(install.call_count, 1, "\n".join(host.lines))
        self.assertEqual(host.runner.pulls, [])
        self.assertEqual(self.config()["model"], "none")

    def test_api_key_on_a_ready_install_downloads_nothing(self):
        add_engine(self.repo, *FAMILIES)
        self.assertEqual(self.main(self.host(), "setup", "--yes", "--model", "qwen4"), 0)
        host = self.host()
        self.assertEqual(self.main(host, "setup", "--yes", "--api-key"), 0, "\n".join(host.lines))
        self.assertEqual(host.runner.pulls, [])
        self.assertIn("--api-key-file", self.serve())

    def test_models_dir_is_the_hub_cache_of_the_pull(self):
        add_engine(self.repo, *FAMILIES)
        host = self.host()
        self.assertEqual(self.main(host, "setup", "--yes", "--model", "qwen4", "--models-dir", str(self.t / "big")), 0, "\n".join(host.lines))
        self.assertEqual(host.runner.pulls[0][1]["HF_HUB_CACHE"], str(self.t / "big"))
        self.assertTrue(self.config()["model_path"].startswith(str(self.t / "big/models--")))

    def test_the_models_folder_of_the_repo_is_used_when_the_user_names_it(self):
        add_engine(self.repo, *FAMILIES)
        host = self.host()
        folder = self.repo / "models"
        self.assertEqual(self.main(host, "setup", "--yes", "--model", "qwen4", "--models-dir", str(folder)), 0, "\n".join(host.lines))
        self.assertEqual(host.runner.pulls[0][1]["HF_HUB_CACHE"], str(folder))

    def test_a_stopped_or_partial_download_is_a_failure_that_resumes(self):
        add_engine(self.repo, *FAMILIES)
        host = self.host(runner=FakeRunner(fail=("download",)))
        self.assertEqual(self.main(host, "setup", "--yes", "--model", "qwen4"), 1)
        self.assertEqual(host.runner.spawned, [])
        host.runner.pull_partial = True
        self.assertEqual(self.main(host, "setup", "--yes"), 1)
        self.assertEqual(host.runner.pulls[-1][0], "qwen4", "the run without a model name continues with the same model")
        host.runner.pull_partial = False
        self.assertEqual(self.main(host, "setup", "--yes"), 0, "\n".join(host.lines))

    def test_a_missing_plugin_stops_before_the_download(self):
        host = self.host(runner=FakeRunner(fail=("make",)))
        self.assertEqual(self.main(host, "setup", "--yes", "--model", "qwen4"), 1)
        self.assertEqual(host.runner.pulls, [])
        self.assertIn("libcrucible_qwen4.so", "\n".join(host.lines))
        make = [c for c in host.runner.calls if Path(c[0]).name == "make"]
        self.assertTrue(make and "crucible" in make[0] and "build/lib/libcrucible_qwen4.so" in make[0], make)

    def test_a_complete_old_pack_folder_is_used(self):
        add_engine(self.repo, *FAMILIES)
        (self.repo / "build/engine").mkdir()
        (self.repo / "build/engine/crucible").write_text("x")
        old = self.repo / "models" / packs.PACKS["4.05"].folder
        old.parent.mkdir()
        make_snapshot(self.t / "x", "flash-next").rename(old)
        host = self.host()
        self.assertEqual(self.main(host, "setup", "--yes", "--pack", "4.05"), 0, "\n".join(host.lines))
        self.assertEqual(host.runner.pulls, [])
        self.assertIn(str(old), self.serve())

    def test_the_picker(self):
        add_engine(self.repo, *FAMILIES)
        for name, answers, want in (("64 GB", ["2"], "inkling2"), ("96 GB", ["glm5", "qwen4"], "qwen4"), ("128 GB", ["9 9", "99", "NemoChonk"], "nemochonk"),
                                    ("96 GB", ["3.05"], "flash-next-96g"), ("128 GB", [], "nemochonk"), ("128 GB", ["none"], "none")):
            with self.subTest(name=name, answers=answers):
                host = self.host(HOSTS[name], prompt=FakePrompt(answers))
                host.is_tty = True
                code = self.main(host, "setup", "--dry-run", "--service", "no")
                text = "\n".join(host.lines)
                self.assertEqual(code, 0, text)
                self.assertIn(f"Model: {want}" if want != "none" else "No model is selected", text)
                picker_lines = [x for line in host.lines for x in line.splitlines()]
                for idx, alias in enumerate(packs.PICKS[name], 1):
                    entry = packs.CATALOG_BY_ALIAS[alias]
                    pos = next(i for i, x in enumerate(picker_lines) if re.match(rf"\s*{idx}\) {re.escape(alias)} ", x))
                    block = picker_lines[pos]
                    if entry.default_pick and pos + 1 < len(picker_lines):
                        block += "\n" + picker_lines[pos + 1]
                    self.assertIn(f"{entry.disk_gb} GB", block)
                    self.assertIn(entry.ram_tier, block)
                    self.assertIn(entry.license, block)
                asked = " ".join(host.prompt.asked)
                want_entry = packs.CATALOG_BY_ALIAS.get(want)
                self.assertEqual("conversation cache" in asked, bool(want_entry and want_entry.paged_kv))
                self.assertEqual("n-gram" in asked, want.startswith("flash-next"))

    def test_picker_fits_80_columns_and_groups_recommended_first(self):
        for name, kb in HOSTS.items():
            with self.subTest(name=name):
                fit = machine.fit(kb)
                text = cli._picker_text(fit)
                lines = text.splitlines()
                for line in lines:
                    self.assertLessEqual(len(line), 80, f"line exceeds 80 cols ({len(line)}): {line!r}")
                self.assertIn("Recommended:", lines)
                self.assertIn("Other variants:", lines)
                rec_idx = lines.index("Recommended:")
                other_idx = lines.index("Other variants:")
                self.assertLess(rec_idx, other_idx)
                for idx, alias in enumerate(packs.PICKS[name], 1):
                    entry = packs.CATALOG_BY_ALIAS[alias]
                    pos = next(i for i, x in enumerate(lines) if re.match(rf"\s*{idx}\) {re.escape(alias)} ", x))
                    if entry.default_pick:
                        self.assertTrue(rec_idx < pos < other_idx, alias)
                    else:
                        self.assertGreater(pos, other_idx, alias)

    def test_interactive_no_other_machines_skips_listen_address(self):
        add_engine(self.repo, *FAMILIES)
        prompt = FakePrompt()
        host = self.host(HOSTS["64 GB"], prompt=prompt)
        host.is_tty = True
        code = self.main(host, "setup", "--dry-run", "--model", "qwen4", "--service", "no")
        self.assertEqual(code, 0, "\n".join(host.lines))
        self.assertIn("Will other machines use this server?", prompt.asked)
        self.assertNotIn("Listen address", prompt.asked)

    def test_interactive_yes_other_machines_prompts_listen_address_and_api_key(self):
        add_engine(self.repo, *FAMILIES)

        class NetPrompt(FakePrompt):
            def __init__(self):
                super().__init__()
                self.bind_answers = ["not-an-ip", "169.254.1.2"]

            def __call__(self, question, default=""):
                self.asked.append(question)
                if question == "Will other machines use this server?":
                    return "yes"
                if question == "Listen address":
                    return self.bind_answers.pop(0)
                if question == "Use an API key?":
                    return "no"
                return default

        prompt = NetPrompt()
        host = self.host(HOSTS["64 GB"], prompt=prompt)
        host.is_tty = True
        code = self.main(host, "setup", "--dry-run", "--model", "qwen4", "--service", "no")
        self.assertEqual(code, 0, "\n".join(host.lines))
        self.assertEqual(prompt.asked.count("Listen address"), 2)
        self.assertIn("Use an API key?", prompt.asked)
        self.assertIn("http://169.254.1.2:8790", "\n".join(host.lines))

    def test_interactive_saved_lan_bind_defaults_to_yes_and_keeps_address(self):
        add_engine(self.repo, *FAMILIES)
        self.assertEqual(self.main(self.host(HOSTS["64 GB"]), "setup", "--yes", "--model", "qwen4", "--bind", "169.254.1.2"), 0)
        prompt = FakePrompt()
        host = self.host(HOSTS["64 GB"], prompt=prompt)
        host.is_tty = True
        code = self.main(host, "setup", "--dry-run", "--model", "qwen4", "--service", "no")
        self.assertEqual(code, 0, "\n".join(host.lines))
        self.assertIn("Listen address", prompt.asked)
        self.assertIn("http://169.254.1.2:8790", "\n".join(host.lines))

    def test_interactive_saved_lan_bind_with_api_key_preserves_auth_on_enter(self):
        add_engine(self.repo, *FAMILIES)
        self.assertEqual(
            self.main(self.host(HOSTS["64 GB"]), "setup", "--yes", "--model", "qwen4", "--bind", "169.254.1.2", "--api-key"),
            0,
        )
        prompt = FakePrompt()
        host = self.host(HOSTS["64 GB"], prompt=prompt)
        host.is_tty = True
        code = self.main(host, "setup", "--model", "qwen4", "--service", "no")
        self.assertEqual(code, 0, "\n".join(host.lines))
        self.assertIn("Use an API key?", prompt.asked)
        self.assertIsNotNone(self.config()["api_key_file"])
        self.assertIn("--api-key-file", self.serve())

    def test_interactive_saved_ipv6_loopback_preserved_on_enter(self):
        add_engine(self.repo, *FAMILIES)
        self.assertEqual(self.main(self.host(HOSTS["64 GB"]), "setup", "--yes", "--model", "qwen4", "--bind", "::1"), 0)
        prompt = FakePrompt()
        host = self.host(HOSTS["64 GB"], prompt=prompt)
        host.is_tty = True
        code = self.main(host, "setup", "--dry-run", "--model", "qwen4", "--service", "no")
        self.assertEqual(code, 0, "\n".join(host.lines))
        self.assertNotIn("Listen address", prompt.asked)
        self.assertIn("http://[::1]:8790", "\n".join(host.lines))

    def test_interactive_asks_sidecars_before_folders_port_and_network(self):
        add_engine(self.repo, *FAMILIES)
        for alias, sidecar_q in (("nemochonk", "Turn on the abliterated mode"),
                                  ("qwen4", "Turn on the abliterated mode"),
                                  ("flash-next", "Build the 16-bit n-gram table")):
            with self.subTest(alias=alias):
                prompt = FakePrompt()
                host = self.host(HOSTS["128 GB"], prompt=prompt)
                host.is_tty = True
                code = self.main(host, "setup", "--dry-run", "--model", alias, "--service", "no")
                self.assertEqual(code, 0, "\n".join(host.lines))
                sidecar_pos = next(i for i, q in enumerate(prompt.asked) if q.startswith(sidecar_q))
                port_pos = prompt.asked.index("Server port")
                net_pos = prompt.asked.index("Will other machines use this server?")
                self.assertLess(sidecar_pos, port_pos, prompt.asked)
                self.assertLess(sidecar_pos, net_pos, prompt.asked)
                folder_positions = [i for i, q in enumerate(prompt.asked) if q.startswith("Folder for the model files")]
                if folder_positions:
                    self.assertLess(sidecar_pos, folder_positions[0], prompt.asked)

    def test_bad_combinations_exit_2(self):
        for args in (("--model", "qwen4", "--pack", "4.05"), ("--model", "qwen4", "--layout", "long"), ("--model", "nope"),
                     ("--model", "none", "--service", "yes"), ("--model", "none", "--smoke")):
            with self.subTest(args=args):
                host = self.host()
                try:
                    code = self.main(host, "setup", "--yes", *args)
                except SystemExit as stop:
                    code = stop.code
                self.assertEqual(code, 2)
                self.assertFalse((self.repo / ".crucible").exists())


class DoctorModelTest(Case):
    def ids(self, host, *args):
        self.main(host, "doctor", "--json", *args)
        return {c["id"]: c for c in json.loads("\n".join(host.lines))["checks"]}

    def test_no_model_has_no_model_check_and_passes_on_each_class(self):
        for name, kb in HOSTS.items():
            checks = self.ids(self.host(kb))
            self.assertEqual(checks["memory"]["status"], "pass", name)
            self.assertIn(name, checks["memory"]["detail"])
            self.assertNotIn("pack", checks)
            self.assertNotIn("disk-models", checks)
        self.assertEqual(self.ids(self.host(40 * GIB_KB))["memory"]["status"], "fail")

    def test_a_model_is_checked_against_the_class(self):
        for name, kb in HOSTS.items():
            for m in packs.CATALOG:
                checks = self.ids(self.host(kb), "--model", m.alias)
                want = "pass" if m.alias in packs.PICKS[name] else "fail"
                self.assertEqual(checks["memory"]["status"], want, (name, m.alias))
                self.assertNotIn("2 GiB", json.dumps(checks.get("disk-speed", {})) if m.family != "flashnext" else "")

    def test_disk_space_is_the_size_of_the_model(self):
        checks = self.ids(self.host(free=200_000_000_000), "--model", "deepseek")
        self.assertEqual(checks["disk-models"]["status"], "fail")
        self.assertIn("328 GB", checks["disk-models"]["detail"])
        self.assertEqual(self.ids(self.host(free=200_000_000_000), "--model", "qwen4")["disk-models"]["status"], "pass")

    def test_a_start_needs_the_model_and_no_venv(self):
        add_engine(self.repo, *FAMILIES)
        host = self.host()
        self.assertEqual(self.main(host, "setup", "--yes", "--model", "qwen4", "--smoke"), 0, "\n".join(host.lines))
        self.assertEqual(self.main(host, "doctor", "--for", "start"), 0, "\n".join(host.lines[-5:]))
        next(Path(self.config()["model_path"]).glob("model-0*.safetensors")).unlink()
        self.assertEqual(self.main(host, "doctor", "--for", "start"), doctor.EX_CONFIG)


if __name__ == "__main__":
    unittest.main()
