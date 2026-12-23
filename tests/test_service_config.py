"""The service (./crucible start) serves the configuration that the public README speed table measured (v0.34.0, Track R).

The words below are the README words. tools/crucible_cli/measured.py is the one table that the service and the Docker
run line read. These tests pin the table, the service and docs/DOCKER.md to the README words, so that none of them drifts.
No GPU, no network."""
import os
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from crucible_cli_fakes import ROOT  # noqa: E402

from crucible_cli import launch, measured, packs  # noqa: E402
from crucible_cli import settings as settings_mod  # noqa: E402

# The measured words (README, "Every row ..." paragraph).
README_ENV = {
    "CRUCIBLE_PLE_HOST": "1",
    "CRUCIBLE_COMPACT_STATE": "1",
    "CRUCIBLE_PLE_FETCH": "1",
    "CRUCIBLE_DRAFT_HEAD": "q2",
    "CRUCIBLE_DRAFT_CHAIN": "hc8,lead",
    "CRUCIBLE_PF_LAUNCH_ROWS": "16384+128",
    "CRUCIBLE_EXACT_RESUME": "1",
    "CRUCIBLE_TWIN": "1",
}
# 4 sessions send one new prompt (the README row): the twin rule (CRUCIBLE_TWIN) needs exact resume.
ROW7_ENV = {"CRUCIBLE_EXACT_RESUME": "1", "CRUCIBLE_TWIN": "1"}
README_FLAGS = {"--streams": "4", "--ctx": "262144", "--prefill": "4096", "--conversation-cache-mib": "9700",
                "--host-reserve-mib": "11264"}


def service_command(pack):
    s = settings_mod.Settings(repo=Path("/r"), pack=pack, models_dir=Path("/m"), state_dir=Path("/h/s"))
    return launch.server_command(s, "py")


def flag_values(argv):
    return {a: argv[i + 1] for i, a in enumerate(argv[:-1]) if a.startswith("--")}


def docker_run_words():
    text = (ROOT / "docs/DOCKER.md").read_text()
    block = re.search(r"## Run\n.*?```sh\n(.*?)```", text, re.S).group(1)
    words = shlex.split(block.replace("\\\n", " "))
    env = dict(w.split("=", 1) for i, w in enumerate(words) if i and words[i - 1] == "-e")
    return env, words[words.index("/models/pack"):]


class MeasuredTableTest(unittest.TestCase):
    def test_the_table_holds_the_readme_words(self):
        self.assertEqual(dict(measured.ENV), README_ENV)
        self.assertEqual(dict(measured.SERVER_FLAGS), README_FLAGS)

    def test_the_conversation_cache_value_is_one_number(self):
        self.assertEqual(measured.SERVER_FLAGS["--conversation-cache-mib"], "9700")


class ServiceMatchesReadmeTest(unittest.TestCase):
    def test_both_packs_get_every_readme_word(self):
        for pack in packs.PACKS:
            env, argv = service_command(pack)
            for key, value in README_ENV.items():
                self.assertEqual(env.get(key), value, f"{pack} {key}")

    def test_no_pack_pins_the_launch_rows(self):
        for spec in packs.PACKS.values():
            self.assertNotIn("CRUCIBLE_PF_LAUNCH_ROWS", spec.extra_env, spec.bpw)

    def test_the_service_argv_delegates_auto_fit_and_sets_consistent_policy(self):
        for pack in packs.PACKS:
            env, argv = service_command(pack)
            for flag in README_FLAGS:
                self.assertNotIn(flag, argv, f"{pack} delegates {flag} to crucible serve")
            self.assertNotIn("--vision", argv)
            self.assertEqual(argv[argv.index("--default-thinking") + 1], "on")
            self.assertIn("--state-dir", argv)

    def test_the_service_sets_no_other_engine_word(self):
        env, argv = service_command("4.05")
        self.assertEqual(set(env), set(README_ENV))


class DockerRunMatchesServiceTest(unittest.TestCase):
    def test_the_docker_run_line_sets_the_readme_words(self):
        env, args = docker_run_words()
        self.assertEqual(env, README_ENV)
        values = flag_values(args)
        for flag, value in README_FLAGS.items():
            self.assertEqual(values.get(flag), value, flag)
        self.assertIn("--vision", args)

    def test_the_docker_page_names_the_service(self):
        text = (ROOT / "docs/DOCKER.md").read_text()
        self.assertIn("./crucible start", text)


class ConversationCacheNoticeTest(unittest.TestCase):
    def test_off_cache_notice_names_the_flag_and_the_legacy_default(self):
        run_rs = (ROOT / "rust/crucible-server/src/cli/run.rs").read_text()
        self.assertIn("pub fn conversation_cache_notice(", run_rs)
        self.assertIn("--conversation-cache-mib {CONVERSATION_CACHE_MIB_DEFAULT}", run_rs)
        self.assertIn("--host-reserve-mib", run_rs)
        self.assertIn("{HOST_RESERVE_MIB_DEFAULT}", run_rs)


class RawServerDefaultsTest(unittest.TestCase):
    """The measured service passes an explicit cache budget instead of the legacy fallback."""

    def test_the_server_and_engine_agree_on_the_legacy_cache(self):
        run_rs = (ROOT / "rust/crucible-server/src/cli/run.rs").read_text()
        ctx = int(re.search(r"pub const CTX_DEFAULT:\s*i64\s*=\s*(\d+);", run_rs)[1])
        cache = int(re.search(r"pub const CONVERSATION_CACHE_MIB_DEFAULT:\s*i64\s*=\s*(\d+);", run_rs)[1])
        reserve = int(re.search(r"pub const HOST_RESERVE_MIB_DEFAULT:\s*i64\s*=\s*(\d+);", run_rs)[1])
        self.assertEqual(str(ctx), measured.SERVER_FLAGS["--ctx"])
        self.assertEqual(ctx, measured.PLAIN_CTX)  # the highest context without YaRN
        settings = (ROOT / "engine/serve/serve_settings.h").read_text()
        self.assertEqual(cache, 2048)
        self.assertEqual(int(re.search(r"kLegacyCacheMib\s*=\s*(\d+);", settings)[1]), cache)
        self.assertEqual(str(reserve), measured.SERVER_FLAGS["--host-reserve-mib"])

    def test_the_service_delegates_auto_fit_and_clamp_defaults(self):
        for pack in packs.PACKS:
            _, argv = service_command(pack)
            for flag in ("--ctx", "--conversation-cache-mib", "--host-reserve-mib", "--clamp-max-tokens"):
                self.assertNotIn(flag, argv, flag)
            self.assertEqual(argv[argv.index("--default-thinking") + 1], "on")



class Row7ReleaseStartTest(unittest.TestCase):
    """A release start (./crucible start, the service, the Docker run line) prefills one new prompt of 4 sessions once.

    Twin prompts act only with exact resume (engine/serve/batch_session.h TwinDonor), so both words are in the table. The
    engine defaults stay 0 (engine/switches.h): a direct engine run and the gates that leave the words unset keep their path."""

    def test_the_service_of_each_pack_sets_twin_and_exact_resume(self):
        for pack in packs.PACKS:
            env, _ = service_command(pack)
            for key, value in ROW7_ENV.items():
                self.assertEqual(env.get(key), value, f"{pack} {key}")

    def test_serve_sh_sets_them_when_unset(self):
        got = UserEnvWinsTest().run_script({})
        for key, value in ROW7_ENV.items():
            self.assertEqual(got.get(key), value, key)

    def test_the_docker_run_line_sets_them(self):
        env, _ = docker_run_words()
        for key, value in ROW7_ENV.items():
            self.assertEqual(env.get(key), value, key)

    def test_the_server_passes_them_to_the_engine(self):
        backend_rs = (ROOT / "rust/crucible-server/src/sched/backend.rs").read_text()
        keep_match = re.search(r"pub const ENGINE_KEEP_SWITCHES:\s*\[&str;\s*\d+\]\s*=\s*\[([^\]]+)\];", backend_rs, re.S)
        self.assertIsNotNone(keep_match)
        kept = set(re.findall(r'"(CRUCIBLE_[A-Z0-9_]+)"', keep_match.group(1)))
        for key in ROW7_ENV:
            self.assertIn(key, kept)

    def test_the_engine_defaults_stay_off(self):
        text = (ROOT / "engine/switches.h").read_text()
        for key in ROW7_ENV:
            row = re.search(r'\{"' + key + r'", K::\w+, "([^"]*)"', text)
            self.assertIsNotNone(row, key)
            self.assertEqual(row.group(1), "0", key)

    def test_a_user_word_turns_them_off(self):
        env, _ = service_command("4.05")
        merged = launch.process_env({"CRUCIBLE_TWIN": "0", "CRUCIBLE_EXACT_RESUME": "0"}, env)
        self.assertEqual((merged["CRUCIBLE_TWIN"], merged["CRUCIBLE_EXACT_RESUME"]), ("0", "0"))


class UserEnvWinsTest(unittest.TestCase):
    """A word that the user sets in the environment beats the measured default (direct start and serve.sh)."""

    USER = {"CRUCIBLE_DRAFT_HEAD": "q4", "CRUCIBLE_DRAFT_CHAIN": "hc8", "CRUCIBLE_PLE_HOST": "0",
            "CRUCIBLE_COMPACT_STATE": "0", "CRUCIBLE_PLE_FETCH": "0", "CRUCIBLE_PF_LAUNCH_ROWS": "8192+128"}

    def settings(self, pack="4.05"):
        return settings_mod.Settings(repo=Path("/r"), pack=pack, models_dir=Path("/m"), state_dir=Path("/h/s"))

    def test_process_env_keeps_every_user_word(self):
        env, _ = launch.server_command(self.settings(), "py")
        merged = launch.process_env(dict(self.USER, PATH="/bin"), env)
        for key, value in self.USER.items():
            self.assertEqual(merged[key], value, key)

    def test_process_env_fills_the_words_that_are_unset(self):
        env, _ = launch.server_command(self.settings(), "py")
        merged = launch.process_env({"PATH": "/bin", "CRUCIBLE_DRAFT_HEAD": "exl3"}, env)
        self.assertEqual(merged["CRUCIBLE_DRAFT_HEAD"], "exl3")
        for key, value in README_ENV.items():
            if key != "CRUCIBLE_DRAFT_HEAD":
                self.assertEqual(merged[key], value, key)

    def test_an_empty_user_word_counts_as_set(self):
        env, _ = launch.server_command(self.settings(), "py")
        self.assertEqual(launch.process_env({"CRUCIBLE_DRAFT_CHAIN": ""}, env)["CRUCIBLE_DRAFT_CHAIN"], "")

    def test_the_sidecar_removal_still_works(self):
        self.assertNotIn("CRUCIBLE_MTP_SIDECAR", launch.process_env({"CRUCIBLE_MTP_SIDECAR": "/x"}, {"CRUCIBLE_MTP_SIDECAR": None}))

    def run_script(self, user):
        """Run serve.sh with a stand-in for the crucible binary that prints the CRUCIBLE_ environment, and return it."""
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "build" / "crucible"
            fake.parent.mkdir(parents=True)
            fake.write_text("#!/bin/sh\nenv | grep '^CRUCIBLE_' | sort\n")
            fake.chmod(0o755)
            s = self.settings()
            s.repo = Path(tmp)
            script = Path(tmp) / "serve.sh"
            script.write_text(launch.serve_script(s, str(fake)))
            script.chmod(0o755)
            base = {k: v for k, v in os.environ.items() if not k.startswith("CRUCIBLE_")}
            out = subprocess.run([str(script)], env=dict(base, **user), capture_output=True, text=True, check=True).stdout
        return dict(line.split("=", 1) for line in out.splitlines())

    def test_serve_script_keeps_every_user_word(self):
        got = self.run_script(self.USER)
        for key, value in self.USER.items():
            self.assertEqual(got[key], value, key)

    def test_the_lenient_fields_word_of_the_caller_reaches_the_server(self):
        # CHANGELOG and docs/OPENAI_CLIENTS.md: the launcher has no lenient option, so the word of the caller (a shell
        # for ./crucible start, a unit drop-in for serve.sh) must reach the server on both paths.
        env, argv = launch.server_command(self.settings(), "py")
        self.assertNotIn("--lenient-fields", argv)
        self.assertNotIn("CRUCIBLE_LENIENT_FIELDS", env)
        self.assertEqual(launch.process_env({"CRUCIBLE_LENIENT_FIELDS": "1"}, env)["CRUCIBLE_LENIENT_FIELDS"], "1")
        self.assertEqual(self.run_script({"CRUCIBLE_LENIENT_FIELDS": "1"})["CRUCIBLE_LENIENT_FIELDS"], "1")

    def test_serve_script_sets_the_measured_words_when_unset(self):
        got = self.run_script({})
        for key, value in README_ENV.items():
            self.assertEqual(got[key], value, key)


if __name__ == "__main__":
    unittest.main()
