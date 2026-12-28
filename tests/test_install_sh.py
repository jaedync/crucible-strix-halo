"""Tests of install.sh against a local fake release folder and a local git repo. No network, no real sudo, no GPU.

The release folder has the archive and SHA256SUMS.
The source repo is a local git repo with one tag. PATH shims log every call of sudo, git and the other tools.
Every run uses its own session, so no run can read a real terminal: the answers come from CRUCIBLE_TTY (a file).
"""
import atexit
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from bundle_fakes import FIVE_FAMILIES, FIVE_PLUGINS, FOUR_FAMILIES, FOUR_PLUGINS, SIX_FAMILIES, SIX_PLUGINS, STEM as ASSET_STEM, bundle_source, write_bundle

ROOT = Path(__file__).resolve().parents[1]
INSTALL = ROOT / "install.sh"
TAG = "v9.9.9"
STEM = ASSET_STEM.format(tag=TAG)
PACK_FOLDER = "Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6"   # a pack folder that setup makes (tests/test_sec_install.py compares the list in install.sh)
CANARY = "ENGINE-WAS-RUN"
REAL_GIT = shutil.which("git")
REAL_LDCONFIG = shutil.which("ldconfig") or "/sbin/ldconfig"
LOGGED = ("sudo", "curl", "git", "gzip", "tar", "python3", "pacman", "apt-get", "dnf", "su", "systemctl")

STUB_CRUCIBLE = """#!/bin/sh
# Test stand-in for ./crucible: records how it was called.
printf '%s\\n' "$*" > "$PWD/handover.args"
printf '%s\\n' "$*" >> "$PWD/handover.log"
cat > "$PWD/handover.stdin" 2>/dev/null
case "$1" in
  doctor) exit "${FAKE_DOCTOR_RC:-0}" ;;
  pull) exit "${FAKE_PULL_RC:-0}" ;;
esac
exit "${FAKE_SETUP_RC:-0}"
"""

HOST_TOOLS = ["bash", "sh", "env", "sed", "awk", "grep", "sort", "head", "tail", "tr", "cut", "uname", "getconf", "id", "mkdir", "mv",
              "cp", "rm", "cat", "ls", "du", "df", "date", "dirname", "basename", "mktemp", "chmod", "ln", "readlink", "realpath", "wc",
              "tee", "stat", "find", "touch", "printf", "true", "false", "test", "sleep", "xargs", "cmp", "uniq", "od", "hostname"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


_TEMPLATE_REPO: tuple[Path, str] | None = None
_DEFAULT_RELEASE_CACHE: dict[str, tuple[str, bytes, str]] = {}
_ELF_CACHE: dict[str | None, bytes] = {}


def _template_repo() -> tuple[Path, str]:
    """Build the default 1-commit local git repo once per worker process and copy it per test."""
    global _TEMPLATE_REPO
    if _TEMPLATE_REPO is not None and _TEMPLATE_REPO[0].is_dir():
        return _TEMPLATE_REPO
    td = tempfile.TemporaryDirectory(prefix="crucible-install-src-")
    atexit.register(td.cleanup)
    src = Path(td.name) / "src"
    src.mkdir()
    git_env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    g = lambda *a: run([REAL_GIT, "-C", str(src), *a], env=git_env)
    g("init", "-q", "-b", "main")
    g("config", "user.email", "test-user")
    g("config", "user.name", "t")
    (src / "crucible").write_text(STUB_CRUCIBLE)
    (src / "crucible").chmod(0o755)
    (src / "VERSION").write_text("9.9.9\n")
    (src / "tools").mkdir()
    (src / "tools" / "update.sh").write_text('#!/bin/sh\nprintf "update.sh %s make=%s\\n" "$*" "$CRUCIBLE_MAKE" > "$PWD/update.args"\n')
    (src / "tools" / "update.sh").chmod(0o755)
    g("add", "-A")
    g("commit", "-q", "-m", "release")
    g("tag", TAG)
    commit = g("rev-parse", "HEAD").stdout.strip()
    _TEMPLATE_REPO = (src, commit)
    return _TEMPLATE_REPO


class Env:
    """One test world: a home folder, a fake release folder, a local source repo and PATH shims."""

    def __init__(self, test):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        self.home = self.t / "home"
        self.home.mkdir()
        self.release = self.t / "release"
        self.release.mkdir()
        self.shims = self.t / "shims"
        self.shims.mkdir()
        self.log = self.t / "shim.log"
        self.log.write_text("")
        self.tty = self.t / "tty"
        self.tty.write_text("")
        self.dir = self.home / "crucible"
        self.ld_hide = self.t / "ld.hide"
        self.ld_hide.write_text("")
        self.ld_add = self.t / "ld.add"
        self.ld_add.write_text("")
        self.os_release = self.t / "os-release"
        self.os_release.write_text('ID=ubuntu\nID_LIKE=debian\nVERSION_ID="24.04"\n')
        self.run_dir = self.t / "run"   # an OSTree host has the file ostree-booted here
        self.run_dir.mkdir()
        self.df_avail = self.t / "df.avail"   # free KiB that the df shim reports (item 3: the disk checks)
        self.df_avail.write_text(str(2 * 1024 ** 3))
        self.make_machine()
        self.make_shims()
        self.make_repo()
        self.make_release()

    # world ------------------------------------------------------------------------------------------------------
    def make_shims(self):
        for name in LOGGED:
            real = REAL_GIT if name == "git" else None
            body = f'#!/bin/sh\nprintf "%s %s\\n" {name} "$*" >> "{self.log}"\n'
            if name == "git":
                body += f'exec "{real}" "$@"\n'
            elif name == "sudo":
                # "installs" what the add file lists: the next ldconfig call shows it
                body += f'[ -n "$SHIM_INSTALL" ] && printf "\\t%s (libc6,x86-64) => /usr/lib/%s\\n" "$SHIM_INSTALL" "$SHIM_INSTALL" >> "{self.ld_add}"\nexit 0\n'
            elif name in ("curl", "gzip", "tar"):
                body += f'exec "$(PATH="$SHIM_REAL_PATH" command -v {name})" "$@"\n'
            elif name == "python3":
                body += 'exec "$(PATH="$SHIM_REAL_PATH" command -v python3)" "$@"\n'
            else:
                body += "exit 99\n"
            p = self.shims / name
            p.write_text(body)
            p.chmod(0o755)
        df = self.shims / "df"
        df.write_text(f'#!/bin/sh\nprintf "Filesystem 1024-blocks Used Available Capacity Mounted on\\n"\n'
                      f'printf "fake 9999999999 0 %s 1%% /\\n" "$(cat "{self.df_avail}")"\n')
        df.chmod(0o755)
        ld = self.shims / "ldconfig"
        ld.write_text(f'#!/bin/sh\n"{REAL_LDCONFIG}" -p | grep -v -F -f "{self.ld_hide}"\ncat "{self.ld_add}"\n')
        ld.chmod(0o755)

    def make_machine(self, mem_kb=130_000_000, gfx_version="110501", gtt=133_000_000_000, kfd=True):
        """A Strix Halo machine for the read-only checks of install.sh (CRUCIBLE_PROC, CRUCIBLE_SYS)."""
        self.proc = self.t / "machine/proc"
        self.sys = self.t / "machine/sys"
        shutil.rmtree(self.t / "machine", ignore_errors=True)
        self.proc.mkdir(parents=True)
        (self.proc / "meminfo").write_text(f"MemTotal:       {mem_kb} kB\nMemAvailable:   {mem_kb // 2} kB\n")
        card = self.sys / "class/drm/card0/device"
        card.mkdir(parents=True)
        (card / "mem_info_gtt_total").write_text(f"{gtt}\n")
        if kfd:
            node = self.sys / "class/kfd/kfd/topology/nodes/1"
            node.mkdir(parents=True)
            (node / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {gfx_version}\n")

    def make_repo(self):
        tmpl_src, commit = _template_repo()
        self.src = self.t / "src"
        shutil.copytree(tmpl_src, self.src)
        self.commit = commit
        self.repo_url = f"file://{self.src}"

    def make_release(self, engine=None, glibc_min="2.1", glibcxx_min="3.4", needs=(), commit=None, **kwargs):
        is_default = (
            engine is None and glibc_min == "2.1" and glibcxx_min == "3.4"
            and not needs and commit is None and not kwargs
        )
        if is_default:
            cached = _DEFAULT_RELEASE_CACHE.get(self.commit)
            if cached is None:
                raw = f"#!/bin/sh\necho {CANARY} > \"$HOME/engine.ran\"\n".encode()
                engine_sha = hashlib.sha256(raw).hexdigest()
                write_bundle(self.release, TAG, self.commit, raw, glibc_floor=glibc_min,
                             glibcxx_floor=glibcxx_min, needs_extra=needs)
                gz_bytes = (self.release / f"{STEM}.gz").read_bytes()
                sums_text = (self.release / "SHA256SUMS").read_text()
                _DEFAULT_RELEASE_CACHE[self.commit] = (engine_sha, gz_bytes, sums_text)
                self.engine_sha = engine_sha
            else:
                self.engine_sha, gz_bytes, sums_text = cached
                (self.release / f"{STEM}.gz").write_bytes(gz_bytes)
                (self.release / "SHA256SUMS").write_text(sums_text)
            return
        engine = engine if engine is not None else f"#!/bin/sh\necho {CANARY} > \"$HOME/engine.ran\"\n".encode()
        raw = engine if isinstance(engine, bytes) else engine.encode()
        self.engine_sha = hashlib.sha256(raw).hexdigest()
        write_bundle(self.release, TAG, commit or self.commit, raw, glibc_floor=glibc_min,
                     glibcxx_floor=glibcxx_min, needs_extra=needs, **kwargs)

    # run --------------------------------------------------------------------------------------------------------
    def env(self, **extra):
        e = {
            "TMPDIR": str(self.t), "HOME": str(self.home), "PATH": f"{self.shims}:{os.environ['PATH']}", "SHIM_REAL_PATH": os.environ["PATH"],
            "CRUCIBLE_RELEASE_BASE": f"file://{self.release}", "CRUCIBLE_REPO_URL": self.repo_url, "CRUCIBLE_TAG": TAG,
            "CRUCIBLE_DIR": str(self.dir), "CRUCIBLE_TTY": str(self.tty), "CRUCIBLE_OS_RELEASE": str(self.os_release),
            "CRUCIBLE_PROC": str(self.proc), "CRUCIBLE_SYS": str(self.sys), "CRUCIBLE_RUN": str(self.run_dir),
            "XDG_STATE_HOME": str(self.home / ".state"), "TERM": "dumb", "LC_ALL": "C",
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
        }
        e.update(extra)
        return e

    def install(self, *args, answers="", via_pipe=False, script=INSTALL, **extra):
        self.tty.write_text(answers)
        if via_pipe:
            return subprocess.run(["bash", "-s", "--", *args], input=script.read_text(), capture_output=True, text=True,
                                  env=self.env(**extra), start_new_session=True, cwd=self.t, timeout=120)
        return subprocess.run(["bash", str(script), *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              env=self.env(**extra), start_new_session=True, cwd=self.t, timeout=120)

    def calls(self, name=None):
        lines = self.log.read_text().splitlines()
        return [ln for ln in lines if name is None or ln.split(" ", 1)[0] == name]


class InstallTestCase(unittest.TestCase):
    def setUp(self):
        self.w = Env(self)

    def out(self, r):
        return r.stdout + r.stderr


class GoodDownloadTest(InstallTestCase):
    def test_published_five_plugin_release_installs_and_rechecks_without_download(self):
        tag = "v0.45.1"
        run([REAL_GIT, "-C", str(self.w.src), "tag", tag], check=True)
        write_bundle(self.w.release, tag, self.w.commit, plugins=FIVE_PLUGINS)
        pin = sha256(self.w.release / "SHA256SUMS")
        for _ in range(2):
            result = self.w.install("--yes", "--tag", tag, via_pipe=True, CRUCIBLE_SUMS_SHA256=pin)
            self.assertEqual(result.returncode, 0, self.out(result))
        self.assertEqual(len(self.w.calls("curl")), 2)
        build = self.w.dir / "build"
        self.assertEqual({p.name for p in (build / "lib").iterdir()}, set(FIVE_PLUGINS))
        self.assertIn(f"release engine {tag} (sha256 checked)", self.w.install("status").stdout)
        (build / "lib" / FIVE_PLUGINS[0]).write_bytes(b"corrupt")
        self.assertNotIn("sha256 checked", self.w.install("status").stdout)

    def test_new_release_cannot_omit_nemochonk_even_with_matching_hashes(self):
        self.w.make_release(plugins=FIVE_PLUGINS)
        r = self.w.install("--yes", via_pipe=True, CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 4, self.out(r))
        self.assertFalse(self.w.dir.exists())

    def test_published_six_plugin_release_installs_and_new_release_requires_muse_glimmer(self):
        tag = "v0.54.0"
        run([REAL_GIT, "-C", str(self.w.src), "tag", tag], check=True)
        write_bundle(self.w.release, tag, self.w.commit, plugins=SIX_PLUGINS)
        pin = sha256(self.w.release / "SHA256SUMS")
        result = self.w.install("--yes", "--tag", tag, via_pipe=True, CRUCIBLE_SUMS_SHA256=pin)
        self.assertEqual(result.returncode, 0, self.out(result))
        self.assertEqual({p.name for p in (self.w.dir / "build/lib").iterdir()}, set(SIX_PLUGINS))
        # A new release tag cannot omit libcrucible_muse_glimmer.so.
        self.w.make_release(plugins=SIX_PLUGINS)
        r = self.w.install("--yes", via_pipe=True, CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 4, self.out(r))

    def test_tag_flag_overrides_environment_and_is_not_passed_to_setup(self):
        for option in ("--tag", "--version", "--tag=", "--version="):
            args = [option + TAG] if option.endswith("=") else [option, TAG]
            with self.subTest(option=option):
                r = self.w.install("--setup", "--yes", *args, CRUCIBLE_TAG="v8.8.8")
                self.assertEqual(r.returncode, 0, self.out(r))
                self.assertEqual((self.w.dir / "handover.args").read_text().strip(), "setup --yes")
                self.assertEqual(json.loads((self.w.dir / "build/engine/release.json").read_text())["tag"], TAG)

    def test_tag_flag_needs_a_release_name(self):
        for args in (("--tag",), ("--version",), ("--tag=",), ("--tag", "latest"), ("--tag", ""), ("--version", "")):
            with self.subTest(args=args):
                r = self.w.install(*args)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertFalse(self.w.dir.exists())
                if args[0] in ("--tag", "--version") and args[1:] in ((), ("",)):
                    self.assertIn(f"{args[0]} needs a release name, such as v0.37.2.", self.out(r))

    def test_update_keeps_the_tag_flag_for_the_launcher(self):
        self.assertEqual(self.w.install("--yes").returncode, 0)
        cli = self.w.dir / "tools/crucible_cli"
        cli.mkdir(parents=True)
        (cli / "update.py").write_text("# use the launcher updater\n")
        shutil.copy2(ROOT / "tools/crucible_cli/bundle.py", cli / "bundle.py")
        r = self.w.install("update", "--tag", TAG)
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual((self.w.dir / "handover.args").read_text().strip(), f"update --tag {TAG}")

    def test_good_release_installs_and_hands_over(self):
        r = self.w.install("--setup", "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        d = self.w.dir
        engine = d / "build/crucible"
        self.assertTrue(engine.is_file() and os.access(engine, os.X_OK))
        self.assertEqual(sha256(engine), self.w.engine_sha)
        info = json.loads((d / "build/engine/release.json").read_text())
        self.assertEqual(info["tag"], TAG)
        self.assertEqual(info["commit"], self.w.commit)
        self.assertEqual(info["members"]["crucible"]["sha256"], self.w.engine_sha)
        self.assertEqual(info["format"], 2)
        self.assertEqual((d / "handover.args").read_text().strip(), "setup --yes")
        self.assertEqual(run([REAL_GIT, "-C", str(d), "rev-parse", "HEAD"]).stdout.strip(), self.w.commit)
        self.assertEqual(self.w.calls("sudo"), [])
        self.assertFalse((self.w.home / "engine.ran").exists(), "the installer must never run the engine")

    def test_steps_are_numbered_and_the_log_path_is_shown(self):
        r = self.w.install("--setup", "--yes")
        text = self.out(r)
        for n in range(1, 8):
            self.assertIn(f"[{n}/7]", text)
        log = self.w.home / ".state/crucible/install.log"
        self.assertTrue(log.is_file())
        self.assertIn(str(log), text)
        self.assertIn(f"Run {self.w.dir}/crucible setup", text)
        self.assertNotIn("./crucible", text)

    def test_pipe_install_gives_setup_the_terminal(self):
        r = self.w.install("--setup", "--yes", via_pipe=True, answers="from-the-terminal\n")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual((self.w.dir / "handover.stdin").read_text(), "from-the-terminal\n")

    def test_setup_failure_code_is_returned(self):
        r = self.w.install("--setup", "--yes", FAKE_SETUP_RC="7")
        self.assertEqual(r.returncode, 7, self.out(r))

    def test_own_flags_are_not_passed_to_setup(self):
        r = self.w.install("--dir", str(self.w.home / "elsewhere"), "--pack", "3.05", "--state-dir", "x")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual((self.w.home / "elsewhere/handover.args").read_text().strip(), "setup --pack 3.05 --state-dir x")

    def test_rerun_finishes_offline_when_the_install_is_complete(self):
        self.assertEqual(self.w.install("--yes").returncode, 0)
        shutil.rmtree(self.w.release)
        self.w.log.write_text("")
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.w.calls("curl"), [])
        self.assertIn("already installed", self.out(r))

    def test_rerun_downloads_again_when_the_engine_was_changed(self):
        self.assertEqual(self.w.install("--yes").returncode, 0)
        (self.w.dir / "build/crucible").write_text("#!/bin/sh\n# rebuilt\n")
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(sha256(self.w.dir / "build/crucible"), self.w.engine_sha)


class NoModelByDefaultTest(InstallTestCase):
    """The default install: the program files, a read-only check, the model list and the next commands. No model file."""

    def runs(self):
        log = self.w.dir / "handover.log"
        return log.read_text().splitlines() if log.exists() else []

    def script_without_model(self):
        """install.sh as it is when the pinned release has no setup --model (pre-v0.52.0)."""
        text = INSTALL.read_text()
        path = self.w.t / "install-no-model.sh"
        path.write_text(re.sub(r'^--model [^\n]*\n', "", text, count=1, flags=re.M))
        return path

    def script_with_sidecars(self):
        """install.sh as it is when the pinned release has setup --nemo-trunk."""
        path = self.w.t / "install-sidecars.sh"
        text = re.sub(r"^--nemo-trunk .*\n", "", INSTALL.read_text(), count=1, flags=re.M)
        path.write_text(re.sub(r"^(--abliterated choice:yes,no\n)", r"\1--nemo-trunk choice:stock,full-k54\n", text,
                               count=1, flags=re.M))
        return path

    @staticmethod
    def packs():
        sys.path.insert(0, str(ROOT / "tools"))
        from crucible_cli import packs
        return packs

    def test_the_default_install_checks_lists_and_stops(self):
        for args in ((), ("--yes",)):
            with self.subTest(args=args):
                r = self.w.install(*args)
                self.assertEqual(r.returncode, 0, self.out(r))
                self.assertEqual(self.runs(), ["doctor --no-disk-check --no-state-dir", "models"])
                shutil.rmtree(self.w.dir)
        for text in ("[7/7]", "serve nemochonk", "serve qwen4", "/crucible setup"):
            self.assertIn(text, r.stdout)
        self.assertIn("No model was downloaded", r.stdout)

    def test_a_machine_without_rocm_gets_the_private_runtime_command_first(self):
        out = self.w.install(ROCM_PATH=str(self.w.t / "no-rocm")).stdout
        self.assertLess(out.index("setup --private-runtime yes   run this first"), out.index("crucible serve nemochonk"))
        shutil.rmtree(self.w.dir)
        rocm = self.w.t / "rocm-10.2"
        (rocm / ".info").mkdir(parents=True)
        (rocm / ".info/version").write_text("10.2.0\n")
        self.assertNotIn("run this first", self.w.install(ROCM_PATH=str(rocm)).stdout)

    def test_a_failed_doctor_does_not_fail_the_install(self):
        r = self.w.install(FAKE_DOCTOR_RC="1")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("FAIL line", r.stdout)
        self.assertEqual(self.runs()[-1], "models")

    def test_the_api_key_command_is_named_when_the_release_has_it(self):
        self.assertNotIn("api-key", self.w.install().stdout)
        shutil.rmtree(self.w.dir)
        module = self.w.src / "tools/crucible_cli/api_key_cmd.py"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("")
        for words in (("add", "-A"), ("commit", "-q", "-m", "api-key"), ("tag", "-f", TAG)):
            run([REAL_GIT, "-C", str(self.w.src), *words], env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"})
        self.w.commit = run([REAL_GIT, "-C", str(self.w.src), "rev-parse", "HEAD"]).stdout.strip()
        self.w.make_release()
        self.assertIn("/crucible api-key", self.w.install().stdout)

    def test_setup_runs_only_when_an_option_asks_for_it(self):
        for args, want in ((("--setup",), "setup"), (("--setup", "--yes", "--no-state-dir"), "setup --yes --no-state-dir"),
                           (("--pack", "3.05"), "setup --pack 3.05"), (("--pack=4.18", "--yes"), "setup --pack=4.18 --yes")):
            with self.subTest(args=args):
                r = self.w.install(*args)
                self.assertEqual(r.returncode, 0, self.out(r))
                self.assertEqual(self.runs(), [want])
                shutil.rmtree(self.w.dir)

    def test_legacy_model_flag_translates_to_pack_without_setup_model(self):
        old = self.script_without_model()
        for args, want in ((("--model", "flash-next", "--yes"), "setup --yes --pack 4.05"),
                           (("--model", "flash-next", "--pack", "4.05"), "setup --pack 4.05"),
                           (("--model=Flash-Next-96g",), "setup --pack 3.05")):
            with self.subTest(legacy=args):
                r = self.w.install(*args, script=old)
                self.assertEqual(r.returncode, 0, self.out(r))
                self.assertEqual(self.runs(), [want])
                shutil.rmtree(self.w.dir)

    def test_a_release_with_setup_model_gets_the_alias(self):
        for args, want in ((("--model", "qwen4", "--yes", "--port", "9000"), "setup --yes --port 9000 --model qwen4"),
                           (("--model", "flash-next"), "setup --model flash-next"),
                           (("--model", "flash-next", "--pack", "4.05"), "setup --pack 4.05"),
                           (("--model=Flash-Next-96g",), "setup --model flash-next-96g")):
            with self.subTest(args=args):
                r = self.w.install(*args)
                self.assertEqual(r.returncode, 0, self.out(r))
                self.assertEqual(self.runs(), [want])
                shutil.rmtree(self.w.dir)

    def test_a_release_without_setup_model_downloads_with_pull(self):
        old = self.script_without_model()
        r = self.w.install("--model", "qwen4", "--yes", script=old)
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.runs(), ["pull qwen4"])
        self.assertIn("/crucible serve qwen4", r.stdout)
        shutil.rmtree(self.w.dir)
        r = self.w.install("--model", "qwen4", FAKE_PULL_RC="1", script=old)
        self.assertEqual(r.returncode, 4, self.out(r))
        self.assertIn("/crucible pull qwen4", self.out(r))

    def test_the_yarn_refusal_is_for_flash_next_only(self):
        long = ("--ctx", "524288", "--state-dir", "x")
        r = self.w.install("--dry-run", "--model", "qwen4", *long)
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("setup --ctx 524288 --state-dir x --model qwen4", r.stdout)
        r = self.w.install("--dry-run", "--setup", *long)
        self.assertEqual(r.returncode, 0, "setup asks for the model, and it checks the context: " + self.out(r))
        for args in (("--model", "flash-next", *long), ("--pack", "3.05", *long), ("--setup", "--layout", "long", "--state-dir", "x")):
            with self.subTest(args=args):
                r = self.w.install("--dry-run", *args)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertIn("because the engine then uses YaRN", self.out(r))

    def test_flash_next_options_stop_for_another_model_before_any_download(self):
        for model in ("qwen4", "nemochonk", "none"):
            for flag in (("--layout", "long"), ("--layout=default",), ("--ngram16", "yes")):
                with self.subTest(model=model, flag=flag):
                    r = self.w.install("--model", model, *flag)
                    self.assertEqual(r.returncode, 2, self.out(r))
                    self.assertIn("for the Flash-Next models only", self.out(r))
                    self.assertEqual(self.w.calls("curl"), [])
        for args in (("--model", "qwen4", "--ngram16", "no"), ("--model", "flash-next", "--layout", "long")):
            r = self.w.install("--dry-run", *args)
            self.assertEqual(r.returncode, 0, self.out(r))

    def test_the_sidecar_options_stop_for_a_model_that_has_none(self):
        script = self.script_with_sidecars()
        abliterated, trunk = ("--abliterated", "yes"), ("--nemo-trunk", "full-k54")
        for model, flag, words in (("glm5", abliterated, "not for glm5"), ("qwen4-4.5", abliterated, "not for qwen4-4.5"),
                                   ("flash-next-4.18", abliterated, "not for flash-next-4.18"),
                                   ("none", abliterated, "not for none"), ("qwen4", trunk, "for nemochonk only"),
                                   ("qwen4", ("--ngram16", "yes"), "for the Flash-Next models only")):
            with self.subTest(model=model, flag=flag):
                r = self.w.install("--model", model, *flag, script=script)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertIn(words, self.out(r))
                self.assertEqual(self.w.calls("curl"), [])
        for args in (("--pack", "4.18", *abliterated), ("--pack", "4.05", *trunk), ("--setup", "--pack", "4.05", *trunk)):
            with self.subTest(args=args):
                r = self.w.install(*args, script=script)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertEqual(self.w.calls("curl"), [])
        for model, flags in (("nemochonk", abliterated + trunk), ("qwen4", abliterated), ("qwen4-5.05", abliterated),
                             ("flash-next", abliterated), ("glm5", ("--abliterated", "no", "--nemo-trunk", "stock"))):
            with self.subTest(model=model, flags=flags):
                r = self.w.install("--dry-run", "--model", model, *flags, script=script)
                self.assertEqual(r.returncode, 0, self.out(r))
        r = self.w.install("--model", "nemochonk", "--nemo-trunk", "full-k54", "--yes", script=script)
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.runs(), ["setup --nemo-trunk full-k54 --yes --model nemochonk"])

    def test_the_sidecar_models_are_the_models_of_setup(self):
        self.packs()
        from crucible_cli import sidecars
        listed = re.search(r'^ABLITERATED_MODELS="([^"]+)"$', INSTALL.read_text(), re.M).group(1)
        self.assertEqual(tuple(listed.split()), sidecars.ABLITERATED_MODELS)

    def test_model_none_saves_the_settings_only(self):
        old = self.script_without_model()
        for args, want in ((("--model", "none", "--private-runtime", "yes"), "setup --private-runtime yes --model none"),
                           (("--model=None", "--yes"), "setup --yes --model none")):
            with self.subTest(args=args):
                r = self.w.install(*args)
                self.assertEqual(r.returncode, 0, self.out(r))
                self.assertEqual(self.runs(), [want])
                self.assertNotIn("disk for the model", r.stdout)
                shutil.rmtree(self.w.dir)
        r = self.w.install("--model", "none", "--pack", "4.05")
        self.assertEqual(r.returncode, 2, self.out(r))
        r = self.w.install("--model", "none", "--yes", script=old)
        self.assertEqual(r.returncode, 0, "a release with no setup --model: the install with no model is the same: " + self.out(r))
        self.assertEqual(self.runs(), ["doctor --no-disk-check --no-state-dir", "models"])
        shutil.rmtree(self.w.dir)
        r = self.w.install("--model", "none", "--private-runtime", "yes", script=old)
        self.assertEqual(r.returncode, 2, self.out(r))
        self.assertIn("has no --model none. Use --model none without --private-runtime.", self.out(r))

    def test_bad_model_words_stop_before_any_download(self):
        old = self.script_without_model()
        for args, words in ((("--model", "nope"), "nope"), (("--model",), "--model needs"), (("--model", "qwen4", "--pack", "4.05"), "--pack 4.05"),
                            (("--state-dir", "/x/y"), "--setup"), (("--api-key", "--yes"), "--setup")):
            with self.subTest(args=args):
                r = self.w.install(*args)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertIn(words, self.out(r))
                self.assertFalse(self.w.dir.exists())
                self.assertEqual(self.w.calls("curl"), [])
        r = self.w.install("--model", "qwen4", "--port", "9000", script=old)
        self.assertEqual(r.returncode, 2, self.out(r))
        self.assertIn("--port", self.out(r))
        self.assertFalse(self.w.dir.exists())
        self.assertEqual(self.w.calls("curl"), [])

    def test_hy4flash_model_choices_follow_the_installed_release(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import setup_options
        # Preserve the old pin even when a future release updates the live option table.
        old = self.w.t / "install-v0.58.2.sh"
        record = (ROOT / "tests/data/setup_options/v0.58.2.txt").read_text()
        text = setup_options.PIN_TAG_RE.sub('PIN_TAG="v0.58.2"', INSTALL.read_text())
        old.write_text(setup_options.BLOCK_RE.sub(lambda m: f'SETUP_OPTIONS="\n{record}"\n', text, count=1))
        for alias in ("hy4flash", "hy4flash-xylo"):
            with self.subTest(alias=alias):
                result = self.w.install("--tag", "v0.58.2", "--model", alias, "--yes", script=old)
                self.assertEqual(result.returncode, 2, self.out(result))
                self.assertIn("Nothing was downloaded.", self.out(result))
                self.assertEqual(self.w.calls("curl"), [])
                result = self.w.install("--tag", "v0.58.3", "--model", alias, "--dry-run")
                self.assertEqual(result.returncode, 0, self.out(result))
                self.assertIn(f"setup --model {alias}", result.stdout)
                self.assertIn("disk for the conversation cache", result.stdout)

    def test_the_model_table_is_the_catalog(self):
        text = INSTALL.read_text()
        block = re.search(r'^MODEL_TABLE="\n(.*?)\n"$', text, re.S | re.M).group(1)
        packs = self.packs()
        want = [f"{m.alias} {m.min_ram_gb} {m.disk_gb} {m.bpw if m.family == packs.FLASHNEXT else '-'}" for m in packs.CATALOG]
        self.assertEqual(block.splitlines(), want)
        paged = re.search(r'^PAGED_KV_MODELS="([^"]+)"$', text, re.M).group(1).split()
        self.assertEqual(paged, [m.alias for m in packs.CATALOG if m.paged_kv])

    def test_the_dry_run_names_what_comes_next(self):
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("no model is downloaded", r.stdout)
        self.assertNotIn("disk for", r.stdout)
        self.assertFalse(self.w.dir.exists())
        r = self.w.install("--dry-run", "--pack", "4.05")
        self.assertIn("/crucible setup --pack 4.05", r.stdout)
        self.assertIn("disk for the model", r.stdout)

    def test_each_memory_class_can_install(self):
        for gib, name in ((61, "64 GB"), (93, "96 GB"), (125, "128 GB")):
            self.w.make_machine(mem_kb=gib * 1048576, gtt=min(gib - 1, 124) * 1073741824)
            r = self.w.install("--dry-run")
            self.assertEqual(r.returncode, 0, self.out(r))
            self.assertRegex(r.stdout, rf"PASS  memory: {gib} GiB")
            self.assertEqual("serve nemochonk" in r.stdout, gib > 88, r.stdout)
        self.w.make_machine(mem_kb=61 * 1048576, gtt=60 * 1073741824)
        for args in (("--model", "nemochonk"), ("--pack", "3.05")):
            r = self.w.install("--dry-run", *args)
            self.assertEqual(r.returncode, 6, self.out(r))
            self.assertIn("needs a 96 GB machine", r.stdout)
        self.assertEqual(self.w.install("--dry-run", "--model", "qwen4").returncode, 0)
        self.w.make_machine(mem_kb=40 * 1048576, gtt=39 * 1073741824)
        r = self.w.install()
        self.assertEqual(r.returncode, 6, self.out(r))
        self.assertIn("64 GB, 96 GB or 128 GB machine", r.stdout)


class SumsPinTest(InstallTestCase):
    """The SHA256SUMS pin: an empty pin gives a WARN line and the install goes on; a pin that is present
    and does not match stops the install before any file runs. The built-in pin is for PIN_TAG only."""

    def pinned(self, pin_tag, pin):
        text = INSTALL.read_text()
        text = re.sub(r'^PIN_TAG="[^"]*"', f'PIN_TAG="{pin_tag}"', text, count=1, flags=re.M)
        text = re.sub(r'^PIN_SUMS_SHA256="[^"]*"', f'PIN_SUMS_SHA256="{pin}"', text, count=1, flags=re.M)
        path = self.w.t / "pinned-install.sh"
        path.write_text(text)
        return path

    def run_script(self, path, *args, **extra):
        self.w.tty.write_text("")
        return subprocess.run(["bash", str(path), *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              env=self.w.env(**extra), start_new_session=True, cwd=self.w.t, timeout=120)

    def nothing_ran(self, r):
        self.assertNotEqual(r.returncode, 0, self.out(r))
        self.assertFalse(self.w.dir.exists(), "no install folder after a pin mismatch")
        self.assertFalse((self.w.home / "engine.ran").exists())

    def warn_lines(self, r):
        return [ln for ln in self.out(r).splitlines() if ln.startswith("WARN") and "SHA256SUMS" in ln]

    def test_an_empty_pin_warns_once_and_installs(self):
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        warn = self.warn_lines(r)
        self.assertEqual(len(warn), 1, self.out(r))
        self.assertIn("replaced", warn[0])

    def test_a_built_in_pin_that_matches_installs_with_no_warning(self):
        r = self.run_script(self.pinned(TAG, sha256(self.w.release / "SHA256SUMS")), "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.warn_lines(r), [])

    def test_a_built_in_pin_that_does_not_match_stops_before_any_file_runs(self):
        r = self.run_script(self.pinned(TAG, "0" * 64), "--yes")
        self.nothing_ran(r)
        self.assertEqual(r.returncode, 4, self.out(r))
        self.assertIn("pinned", self.out(r))

    def test_the_built_in_pin_is_only_for_its_own_tag(self):
        r = self.run_script(self.pinned("v1.2.3", "0" * 64), "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(len(self.warn_lines(r)), 1, self.out(r))

    def test_the_pin_of_the_environment_wins(self):
        r = self.run_script(self.pinned(TAG, "0" * 64), "--yes", CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 0, self.out(r))

    def test_the_dry_run_names_the_pin_state(self):
        r = self.w.install("--dry-run")
        self.assertIn("SHA256SUMS pin: none", self.out(r))
        r = self.run_script(self.pinned(TAG, "a" * 64), "--dry-run")
        self.assertIn("SHA256SUMS pin: " + "a" * 16, self.out(r))

    def test_the_scope_line_is_honest(self):
        text = INSTALL.read_text()
        self.assertIn("makes a replaced release file visible as a commit on main", text)
        self.assertIn("does not protect against a person who can push to main", text)


class BadDownloadTest(InstallTestCase):
    def nothing_ran(self, r):
        self.assertNotEqual(r.returncode, 0, self.out(r))
        self.assertFalse(self.w.dir.exists(), "no install folder after a bad download")
        self.assertFalse((self.w.home / "engine.ran").exists())
        self.assertEqual(self.w.calls("sudo"), [])
        self.assertEqual([c for c in self.w.calls("git") if " clone" in c], [], "no clone before the checks pass")
        self.assertEqual(list(self.w.home.glob("crucible*")), [])

    def test_bad_sha_runs_nothing(self):
        gz = self.w.release / f"{STEM}.gz"
        data = bytearray(gz.read_bytes())
        data[len(data) // 2] ^= 0xFF
        gz.write_bytes(bytes(data))
        r = self.w.install("--yes")
        self.nothing_ran(r)
        self.assertIn("sha256", self.out(r))
        self.assertIn(f"{STEM}.gz", self.out(r))

    def test_partial_file_runs_nothing(self):
        gz = self.w.release / f"{STEM}.gz"
        gz.write_bytes(gz.read_bytes()[:20])
        self.nothing_ran(self.w.install("--yes"))

    def test_missing_asset_runs_nothing(self):
        (self.w.release / f"{STEM}.gz").unlink()
        self.nothing_ran(self.w.install("--yes"))

    def test_missing_sums_runs_nothing(self):
        (self.w.release / "SHA256SUMS").unlink()
        self.nothing_ran(self.w.install("--yes"))

    def test_asset_not_listed_in_sums_runs_nothing(self):
        (self.w.release / "SHA256SUMS").write_text("")
        r = self.w.install("--yes")
        self.nothing_ran(r)
        self.assertIn("SHA256SUMS", self.out(r))

    def test_manifest_changed_after_sums_runs_nothing(self):
        sums = self.w.release / "SHA256SUMS"
        previous = sums.read_bytes()
        self.w.make_release(needs=["libother.so.1"])
        sums.write_bytes(previous)
        self.nothing_ran(self.w.install("--yes"))

    def test_sums_pin_mismatch_runs_nothing(self):
        r = self.w.install("--yes", CRUCIBLE_SUMS_SHA256="0" * 64)
        self.nothing_ran(r)
        self.assertIn("SHA256SUMS", self.out(r))

    def test_sums_pin_match_passes(self):
        r = self.w.install("--yes", CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 0, self.out(r))

    def test_manifest_for_another_tag_runs_nothing(self):
        self.w.make_release(change=lambda entries, m: m.update(tag="v0.0.1"))
        self.nothing_ran(self.w.install("--yes"))

    def test_engine_hash_in_manifest_must_match_the_unpacked_file(self):
        self.w.make_release(change=lambda entries, m: m["members"]["crucible"].update(sha256="1" * 64))
        self.nothing_ran(self.w.install("--yes"))

    def test_source_commit_must_match_the_manifest(self):
        self.w.make_release(commit="2" * 40)
        r = self.w.install("--yes")
        self.assertNotEqual(r.returncode, 0, self.out(r))
        self.assertIn("commit", self.out(r))
        self.assertFalse(self.w.dir.exists())
        self.assertFalse((self.w.home / "engine.ran").exists())

    def test_clone_failure_leaves_no_folder(self):
        r = self.w.install("--yes", CRUCIBLE_REPO_URL=f"file://{self.w.t}/nope")
        self.assertNotEqual(r.returncode, 0, self.out(r))
        self.assertFalse(self.w.dir.exists())

    def test_release_url_must_be_https_or_file(self):
        r = self.w.install("--yes", CRUCIBLE_RELEASE_BASE="http://example.invalid/x")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.w.calls("curl"), [])


def cut_points(text):
    """Every line start, every byte of the first word of each line and the byte after it (in UTF-8 byte offsets)."""
    data = text.encode("utf-8")
    points, pos = set(), 0
    for line in text.splitlines(keepends=True):
        word = re.match(r"[ \t]*[^\s;(){}|&<>]*", line)
        word_bytes = len(line[:word.end()].encode("utf-8"))
        points.update(range(pos, pos + word_bytes + 1))
        pos += len(line.encode("utf-8"))
    return sorted(p for p in points if p < len(data))


def _brace_guarded_cut_points(text):
    """For a script wrapped in one top-level `{ ... }` group, return (points, guarded_boundary) in UTF-8 byte offsets:
    - every cut point before and on the opening `{` line (catches any command placed before `{`),
    - every single `}` character in (first_code, last_code) with zero regex masking (a `{ ... }` group
      cannot close early without parsing a `}` token; any premature closure exits 0 at that cut),
    - every byte of the line before the final `}` up through the byte right before the final `}`,
    - periodic interior line starts.
    Returns (None, None) if TEXT is not wrapped in `{ ... }` (caller runs exhaustive cut_points(text))."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return None, None
    offsets = []
    pos = 0
    for ln in lines:
        ln_bytes = len(ln.encode("utf-8"))
        offsets.append((pos, pos + ln_bytes, ln))
        pos += ln_bytes
    first_code = next((idx for idx, (_, _, ln) in enumerate(offsets) if ln.strip() and not ln.lstrip().startswith("#")), None)
    last_code = next((idx for idx in range(len(offsets) - 1, -1, -1) if offsets[idx][2].strip()), None)
    if first_code is None or last_code is None:
        return None, None
    if offsets[first_code][2].strip() != "{" or offsets[last_code][2].strip() != "}":
        return None, None

    guarded_boundary = offsets[first_code][1]
    last_brace_pos = offsets[last_code][0]
    pts = set()
    # 1. Every cut point up through the opening `{` line (catches any command placed before `{`).
    for idx in range(first_code + 1):
        start, end, ln = offsets[idx]
        word = re.match(r"[ \t]*[^\s;(){}|&<>]*", ln)
        word_bytes = len(ln[:word.end()].encode("utf-8"))
        pts.update(range(start, start + word_bytes + 1))
        pts.add(end)
    # 2. Every single `}` character in the body before the final closing `}` (zero regex masking, UTF-8 byte offsets).
    for idx in range(first_code + 1, last_code):
        start, _, ln = offsets[idx]
        if "}" in ln:
            search = 0
            while True:
                hit = ln.find("}", search)
                if hit < 0:
                    break
                pts.add(start + len(ln[:hit + 1].encode("utf-8")))
                search = hit + 1
        elif (idx - first_code) % 50 == 0:
            pts.add(start)
    # 3. Every byte of the line before the final `}` up through the byte right before the final `}`.
    tail_start = offsets[max(0, last_code - 1)][0]
    pts.update(range(tail_start, last_brace_pos + 1))
    return sorted(p for p in pts if p <= last_brace_pos), guarded_boundary


def quiet_line(line):
    """A bash line for a cut script that ran nothing: it stopped at the end of the text (a syntax error)."""
    if re.search(r"line \d+: `.*'$", line):   # bash shows the text of the line of a syntax error
        return True
    return any(w in line for w in ("syntax error", "unexpected end of file", "unexpected EOF", "unexpected token", "here-document"))


def cuts_that_run(text, workdir):
    """The cuts of TEXT after which bash ran a line (or closed an outer `{ ... }` group early).
    PATH is an empty folder, so any executed external command prints 'command not found'."""
    empty = Path(workdir) / "empty-path"
    empty.mkdir(exist_ok=True)
    env = {"PATH": str(empty), "HOME": str(empty), "LC_ALL": "C"}
    data = text.encode()
    points, guarded_boundary = _brace_guarded_cut_points(text)
    if points is None:
        points = cut_points(text)

    def one(n):
        r = subprocess.run(["/bin/bash", "-s", "--", "--yes"], input=data[:n], capture_output=True, env=env, cwd=empty,
                           timeout=60)
        err = [ln for ln in r.stderr.decode(errors="replace").splitlines() if ln.strip()]
        if guarded_boundary is not None and n >= guarded_boundary:
            # Strictly inside an unclosed outer `{ ... }` group: bash MUST fail to parse at EOF (never exit 0).
            eof_quote_err = r.returncode == 1 and any("unexpected EOF while looking for matching" in ln for ln in err)
            safe = (not r.stdout) and bool(err) and all(map(quiet_line, err)) and (r.returncode == 2 or eof_quote_err)
            ran = not safe
        else:
            ran = r.stdout or not ((r.returncode == 0 and not err) or (r.returncode == 2 and err and all(map(quiet_line, err))))
        return (n, data[max(0, n - 24):n].decode(errors="replace"), r.returncode, err[-2:]) if ran else None

    with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
        return [x for x in pool.map(one, points) if x]


class TruncatedScriptTest(InstallTestCase):
    """A download that stops anywhere must run nothing: the whole script is functions and one last call."""

    def test_every_cut_runs_nothing(self):
        text = INSTALL.read_text()
        cuts = sorted(set(list(range(0, len(text), max(1, len(text) // 150))) + [len(text) - 2, len(text) - 3, len(text) - 12]))
        shim_dir = self.w.t / "cutshims"
        shim_dir.mkdir()
        for name in ("curl", "git", "sudo", "rm", "mkdir", "mv", "cp", "tar", "gzip", "python3", "touch", "tee", "ln", "chmod", "sha256sum"):
            p = shim_dir / name
            p.write_text(f'#!/bin/sh\nprintf "%s\\n" "{name} $*" >> "{self.w.log}"\nexit 99\n')
            p.chmod(0o755)
        env = self.w.env()
        env["PATH"] = f"{shim_dir}:{os.environ['PATH']}"
        before = sorted(p.name for p in self.w.home.rglob("*"))

        def check_cut(n):
            r = subprocess.run(["bash", "-s", "--", "--yes"], input=text[:n], capture_output=True, text=True, env=env,
                               start_new_session=True, cwd=self.w.t, timeout=60)
            return n, r.stdout + r.stderr

        with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            for n, out in pool.map(check_cut, cuts):
                self.assertNotIn("[1/", out, f"cut at {n}")
        self.assertEqual(self.w.calls(), [], "a cut ran a tool")
        self.assertEqual(before, sorted(p.name for p in self.w.home.rglob("*")))

    def test_all_but_the_last_line_runs_nothing(self):
        # The body is one { ... } group (bash reads the whole group before it runs a line); its last line closes it.
        lines = INSTALL.read_text().splitlines()
        self.assertEqual(lines[-1], "}")
        self.assertTrue(lines[-2].startswith("if ") and lines[-2].rstrip().endswith("fi") and 'main "$@"' in lines[-2])
        body = self.w.t / "body.sh"
        body.write_text("\n".join(lines[:-1]) + "\n")
        r = run(["bash", str(body), "--yes"], env=self.w.env(), cwd=self.w.t, stdin=subprocess.DEVNULL)
        self.assertEqual((r.returncode, r.stdout), (2, ""), r.stderr)
        self.assertTrue(r.stderr.strip() and all(quiet_line(ln) for ln in r.stderr.splitlines() if ln.strip()), r.stderr)
        self.assertEqual(self.w.calls(), [])

    def test_a_cut_at_any_line_start_or_inside_a_first_word_runs_nothing(self):
        # A cut can end on the first letters of a name ("top" of top_name, "su" of sums_hash), which is also a
        # command. Inside a single { ... } group, bash cannot execute anything until a matching `}` closes it.
        bad = cuts_that_run(INSTALL.read_text(), self.w.t)
        self.assertEqual(bad[:5], [], f"{len(bad)} cuts run something")

    def test_cuts_that_run_catches_code_before_brace_early_close_and_unwrapped_words(self):
        """Canary: prove the brace-guarded cut checker still fails red on every unsafe truncation pattern."""
        for label, sample in (
            ("code before {", "#!/usr/bin/env bash\necho oops\n{\n:\n}\n"),
            ("early close with command", "#!/usr/bin/env bash\n{\necho oops\n}\n{\n:\n}\n"),
            ("early close + comment + var", "#!/usr/bin/env bash\n{\nf() { :; }\n}\n# comment\nsums_hash=1\n{\n:\n}\n"),
            ("early close + blank + var + fn", "#!/usr/bin/env bash\n{\nf() { :; }\n}\n\nsums_hash=1\ng() {\n  :\n}\n"),
            ("early close after quoted ${x", "#!/usr/bin/env bash\n{\nf() { :; }\n: '${x'; }\nsums_hash=1\n{\n:\n}\n"),
            (
                "early close after multibyte UTF-8",
                "#!/usr/bin/env bash\n{\n# " + ("\u00e9" * 20) + "\nf() { :; }\n}\nsums_hash=1\n{\n# " + ("x" * 60) + "\n:\n}\n",
            ),
            ("unwrapped first word", "#!/usr/bin/env bash\nsums_hash=1\n"),
            ("unwrapped first word after multibyte UTF-8", "#!/usr/bin/env bash\n# " + ("\u00e9" * 16) + "\nsu=1\n"),
        ):
            with self.subTest(label=label):
                self.assertTrue(cuts_that_run(sample, self.w.t), f"missed unsafe truncation: {label}")
        clean_utf8 = "#!/usr/bin/env bash\n# caf\u00e9 caf\u00e9 caf\u00e9\n{\nf() { :; }\n}\n"
        self.assertEqual(cuts_that_run(clean_utf8, self.w.t), [], "false positive on clean wrapped UTF-8 script")


class PackageTest(InstallTestCase):
    def need_missing(self, lib="libnuma.so.1", os_id="ubuntu"):
        self.w.make_release(needs=[lib])
        self.w.ld_hide.write_text(lib + "\n")
        self.w.os_release.write_text(f"ID={os_id}\n")

    def test_missing_library_shows_the_exact_command_and_asks_once(self):
        self.need_missing()
        r = self.w.install("--yes", answers="y\n", SHIM_INSTALL="libnuma.so.1")
        self.assertEqual(r.returncode, 0, self.out(r))
        text = self.out(r)
        self.assertIn("sudo apt-get install -y libnuma1", text)
        self.assertEqual(text.count("(y/N)"), 1)
        self.assertEqual(self.w.calls("sudo"), ["sudo apt-get update", "sudo apt-get install -y libnuma1"])
        self.assertTrue((self.w.dir / "build/engine/release.json").is_file())

    def test_command_text_per_system(self):
        want = {"arch": "sudo pacman -S --needed --noconfirm numactl", "fedora": "sudo dnf install -y numactl-libs", "debian": "sudo apt-get install -y libnuma1"}
        for os_id, cmd in want.items():
            with self.subTest(os_id):
                w = Env(self)
                w.make_release(needs=["libnuma.so.1"])
                w.ld_hide.write_text("libnuma.so.1\n")
                w.os_release.write_text(f"ID={os_id}\n")
                r = w.install("--yes", answers="n\n")
                self.assertIn(cmd, self.out(r))
                self.assertEqual(w.calls("sudo"), [])

    def test_shown_command_is_the_run_command_and_never_asks_again(self):
        # stdin of the run is closed, so a second question inside the package tool would have no defined answer
        flag = {"arch": "--noconfirm", "fedora": "-y", "debian": "-y"}
        for os_id, noninteractive in flag.items():
            with self.subTest(os_id):
                w = Env(self)
                w.make_release(needs=["libnuma.so.1"])
                w.ld_hide.write_text("libnuma.so.1\n")
                w.os_release.write_text(f"ID={os_id}\n")
                r = w.install("--yes", answers="y\n", SHIM_INSTALL="libnuma.so.1")
                self.assertEqual(r.returncode, 0, self.out(r))
                shown = [ln.strip() for ln in self.out(r).splitlines() if ln.startswith("  sudo ")]
                self.assertEqual(shown, w.calls("sudo"))
                self.assertIn(noninteractive, w.calls("sudo")[-1].split())

    def test_answer_no_stops_before_sudo_and_changes_nothing(self):
        self.need_missing()
        r = self.w.install("--yes", answers="n\n")
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])
        self.assertFalse(self.w.dir.exists())

    def test_empty_answer_is_no(self):
        self.need_missing()
        r = self.w.install("--yes", answers="\n")
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])

    def test_no_terminal_never_calls_sudo(self):
        self.need_missing()
        r = self.w.install("--yes", CRUCIBLE_TTY=str(self.w.t / "no-such-tty"))
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertIn("sudo apt-get install -y libnuma1", self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])

    def test_yes_flag_does_not_answer_the_sudo_question(self):
        self.need_missing()
        r = self.w.install("--yes", CRUCIBLE_TTY=str(self.w.t / "no-such-tty"))
        self.assertEqual(self.w.calls("sudo"), [])
        self.assertEqual(r.returncode, 3)

    def test_unknown_library_has_no_package_and_stops(self):
        self.need_missing(lib="libfmt.so.99")
        r = self.w.install("--yes", answers="y\n")
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertIn("libfmt.so.99", self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])

    def test_library_still_missing_after_the_install_stops(self):
        self.need_missing()
        r = self.w.install("--yes", answers="y\n")  # the sudo shim does not add the library
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertEqual(len(self.w.calls("sudo")), 2)

    def test_libraries_present_means_no_question(self):
        self.w.make_release(needs=["libm.so.6"])
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertNotIn("(y/N)", self.out(r))

    def test_only_one_sudo_call_site_and_the_printed_command_is_the_run_command(self):
        text = INSTALL.read_text()
        code = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
        runs = [ln for ln in code if "${sudo_cmd[@]}" in ln and "say " not in ln]
        self.assertEqual(len(runs), 2, runs)  # the package list update and the package install, in one function
        self.assertEqual([ln.strip() for ln in code if "sudo_cmd=(sudo)" in ln], ["sudo_cmd=(sudo)"])


class TargetRocmTest(InstallTestCase):
    """The ROCm of the target decides what its libraries need. The real ldd of the engine, after the unpack, is the check.

    Found on a real Ubuntu 24.04 with the ROCm of AMD (Nov 6): the manifest named the libraries that the ROCm of the BUILD host
    needed (libfmt.so.12, libglog.so.2), and install.sh stopped with exit 3 on a system whose ROCm needs neither."""

    def setUp(self):
        super().setUp()
        self.rocm = self.w.t / "rocm"
        (self.rocm / "lib").mkdir(parents=True)
        self.cc_dir = self.w.t / "cc"
        self.cc_dir.mkdir()

    def elf(self, soname=None):
        """A real engine file. With a soname, it needs that library, which exists nowhere (ldd says: not found)."""
        if soname in _ELF_CACHE:
            return _ELF_CACHE[soname]
        if not shutil.which("cc"):
            self.skipTest("needs a C compiler")
        main = self.cc_dir / "main.c"
        out = self.cc_dir / "engine"
        if soname is None:
            main.write_text("int main(void){return 0;}\n")
            self.assertEqual(run(["cc", str(main), "-o", str(out)]).returncode, 0)
        else:
            lib = self.cc_dir / "libx.c"
            lib.write_text("int xf(void){return 1;}\n")
            so = self.cc_dir / soname
            self.assertEqual(run(["cc", "-shared", "-fPIC", f"-Wl,-soname,{soname}", str(lib), "-o", str(so)]).returncode, 0)
            main.write_text("int xf(void); int main(void){return xf()>9;}\n")
            self.assertEqual(run(["cc", str(main), "-L", str(self.cc_dir), f"-l:{soname}", "-Wl,--no-as-needed", "-o", str(out)]).returncode, 0)
            so.unlink()
        data = out.read_bytes()
        _ELF_CACHE[soname] = data
        return data

    def release(self, engine, needs=(), extra=()):
        self.w.make_release(engine=engine, needs=needs, rocm_needs=extra)

    def test_a_library_that_only_the_build_host_rocm_needed_does_not_stop_the_install(self):
        self.release(self.elf(), extra=["libfmt.so.12", "libglog.so.2"])
        self.w.ld_hide.write_text("libfmt.so.12\nlibglog.so.2\n")
        self.w.os_release.write_text("ID=ubuntu\n")
        r = self.w.install("--yes", ROCM_PATH=str(self.rocm))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])
        self.assertNotIn("(y/N)", self.out(r))

    def test_the_real_ldd_decides_after_the_unpack_not_the_manifest(self):
        # an older manifest that lists libfmt.so.12 as "need": the engine on this machine does not need it
        self.release(self.elf(), needs=["libfmt.so.12"])
        self.w.ld_hide.write_text("libfmt.so.12\n")
        self.w.os_release.write_text("ID=ubuntu\n")
        r = self.w.install("--yes", ROCM_PATH=str(self.rocm))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])

    def test_without_rocm_on_the_machine_the_manifest_list_is_still_checked(self):
        self.release(self.elf(), needs=["libfmt.so.12"])
        self.w.ld_hide.write_text("libfmt.so.12\n")
        self.w.os_release.write_text("ID=ubuntu\n")
        r = self.w.install("--yes", ROCM_PATH=str(self.w.t / "no-rocm"), answers="n\n")
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertIn("libfmt.so.12", self.out(r))

    def test_a_library_that_ldd_misses_and_that_has_a_package_gets_the_package_message(self):
        if "libfmt.so.12" in run(["ldconfig", "-p"]).stdout:
            self.skipTest("libfmt.so.12 is installed here")
        self.release(self.elf("libfmt.so.12"))
        self.w.os_release.write_text("ID=arch\n")
        r = self.w.install("--yes", ROCM_PATH=str(self.rocm), answers="n\n")
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertIn("Missing: libfmt.so.12", self.out(r))
        self.assertIn("sudo pacman -S --needed --noconfirm fmt", self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])

    def test_a_library_that_ldd_misses_and_that_has_no_package_stops_with_the_name(self):
        self.release(self.elf("libfmt.so.99"))
        r = self.w.install("--yes", ROCM_PATH=str(self.rocm))
        self.assertEqual(r.returncode, 3, self.out(r))
        self.assertIn("No package is known on this system for: libfmt.so.99", self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])

    def test_a_rocm_library_that_ldd_misses_is_not_a_package(self):
        self.release(self.elf("libamdhip64.so.7"))
        r = self.w.install("--yes", ROCM_PATH=str(self.rocm))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])

    # The HIP runtime note: ROCm 10.2+ gives no warning; older versions guide to --private-runtime yes or ROCm 10.2+.
    def note(self, version=None, lib=None, rocm=True):
        self.release(self.elf())
        if version is not None:
            (self.rocm / ".info").mkdir()
            (self.rocm / ".info/version").write_text(version + "\n")
        if lib is not None:
            (self.rocm / "lib" / lib).write_text("")
        path = self.rocm if rocm else self.w.t / "no-rocm"
        r = self.w.install("--yes", ROCM_PATH=str(path))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.w.calls("sudo"), [])
        return self.out(r)

    def test_rocm_10_2_is_current_and_gives_no_warning(self):
        text = self.note("10.2.0")
        self.assertIn("HIP runtime: ROCm 10.2.0 (current)", text)
        self.assertNotIn("only 7.2", text.lower())
        self.assertNotIn("older version", text.lower())

    def test_a_later_major_version_is_current(self):
        self.assertIn("HIP runtime: ROCm 11.0.2 (current)", self.note("11.0.2"))

    def test_rocm_7_2_4_guides_to_private_runtime_or_10_2_plus(self):
        text = self.note("7.2.4")
        self.assertIn("HIP runtime: ROCm 7.2.4", text)
        self.assertIn("Requires ROCm 10.2+", text)
        self.assertIn("--private-runtime yes", text)

    def test_the_library_name_names_the_version_when_there_is_no_version_file(self):
        self.assertIn("HIP runtime: ROCm 10.2 (current)", self.note(lib="libamdhip64.so.7.17.26434"))

    def test_older_10_1_library_name_is_identified_as_requiring_10_2_plus(self):
        text = self.note(lib="libamdhip64.so.7.16.26385")
        self.assertIn("HIP runtime: ROCm 10.1", text)
        self.assertIn("Requires ROCm 10.2+", text)

    def test_another_version_is_named_with_10_2_plus_guidance(self):
        text = self.note("7.1.0")
        self.assertIn("HIP runtime: ROCm 7.1.0", text)
        self.assertIn("Requires ROCm 10.2+", text)
        self.assertIn("--private-runtime yes", text)

    def test_no_runtime_says_what_setup_can_do_and_does_not_stop(self):
        text = self.note(rocm=False)
        self.assertIn("HIP runtime: none found", text)
        self.assertIn("current ROCm (10.2+ tested)", text)

    def test_glog_package_names_match_the_soname_of_the_distribution(self):
        text = INSTALL.read_text()
        func = re.search(r"^pkg_for\(\) \{\n.*?^\}\n", text, re.S | re.M).group(0)

        def pkg(family, name):
            return run(["bash", "-c", func + '\npkg_for "$1" "$2"', "x", family, name]).stdout.strip()
        # Ubuntu 24.04 (glog 0.6) ships libglog.so.1 in libgoogle-glog0v6t64 and has no package for libglog.so.2
        self.assertEqual(pkg("debian", "libglog.so.1"), "libgoogle-glog0v6t64")
        self.assertEqual(pkg("debian", "libglog.so.2"), "")
        self.assertEqual(pkg("arch", "libglog.so.2"), "google-glog")


class FallbackTest(InstallTestCase):
    def test_unverified_libc_does_not_install_the_bundle(self):
        shim = self.w.shims / "getconf"
        shim.write_text("#!/bin/sh\nexit 1\n")
        shim.chmod(0o755)
        result = self.w.install("--yes")
        self.assertEqual(result.returncode, 0, self.out(result))
        self.assertFalse((self.w.dir / "build/crucible").exists())

    def test_glibcxx_floor_still_applies_without_an_ldconfig_cache(self):
        (self.w.shims / "ldconfig").write_text("#!/bin/sh\nexit 1\n")
        self.w.make_release(glibcxx_min="3.4.999")
        result = self.w.install("--yes")
        self.assertEqual(result.returncode, 0, self.out(result))
        self.assertFalse((self.w.dir / "build/crucible").exists())

    def test_old_glibc_falls_back_to_the_source_build(self):
        self.w.make_release(glibc_min="99.0")
        r = self.w.install("--setup", "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("build the engine from source", self.out(r))
        self.assertFalse((self.w.dir / "build/engine/release.json").exists())
        self.assertFalse((self.w.dir / "build/crucible").exists())
        self.assertEqual((self.w.dir / "handover.args").read_text().strip(), "setup --yes")

    def test_old_libstdcxx_falls_back(self):
        self.w.make_release(glibcxx_min="3.4.999")
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertFalse((self.w.dir / "build/engine/release.json").exists())

    def test_source_build_checks_the_archive_but_installs_no_binary(self):
        r = self.w.install("--yes", "--source-build")
        self.assertEqual(r.returncode, 0, self.out(r))
        # the manifest and the list are fetched: they pin the source to the commit of the release
        self.assertEqual(len(self.w.calls("curl")), 2, self.w.calls("curl"))
        self.assertTrue([c for c in self.w.calls("curl") if c.endswith(".tar.gz")])
        self.assertFalse((self.w.dir / "build/engine").exists())
        self.assertTrue((self.w.dir / "handover.args").exists())

    def test_download_failure_does_not_fall_back_by_itself_and_names_the_flag(self):
        for p in self.w.release.iterdir():
            p.unlink()
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 4, self.out(r))
        self.assertIn("--source-build", self.out(r))
        self.assertFalse(self.w.dir.exists())


class MachineCheckTest(InstallTestCase):
    """Item 3: the dry run and step 1 run the read-only checks, and a bad setup option stops before any download."""

    def no_download(self, r):
        self.assertEqual(self.w.calls("curl"), [], self.out(r))
        self.assertEqual([c for c in self.w.calls("git") if " clone" in c], [])
        self.assertFalse(self.w.dir.exists())

    def test_dry_run_on_a_good_machine_says_it_can_run(self):
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("This machine can run Crucible", self.out(r))
        for word in ("gfx1151", "memory", "GPU memory limit"):
            self.assertIn(word, self.out(r))
        self.no_download(r)

    def test_dry_run_on_a_small_machine_says_plainly_that_it_cannot_run(self):
        self.w.make_machine(mem_kb=40_000_000)
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 6, self.out(r))
        self.assertIn("cannot run Crucible", self.out(r))
        self.assertIn("memory", self.out(r))
        self.no_download(r)

    def test_dry_run_without_the_gpu_or_with_another_gpu_cannot_run(self):
        for machine in (dict(kfd=False), dict(gfx_version="110000")):
            with self.subTest(machine=machine):
                self.w.make_machine(**machine)
                r = self.w.install("--dry-run")
                self.assertEqual(r.returncode, 6, self.out(r))
                self.assertIn("gfx1151", self.out(r))

    def test_a_96_gb_machine_can_run_the_3_05_pack(self):
        self.w.make_machine(mem_kb=97_602_320, gtt=94208 * 2 ** 20)
        r = self.w.install("--dry-run", "--pack", "3.05")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("93 GiB (a 96 GB machine)", self.out(r))
        self.assertIn("This machine can run Crucible", self.out(r))
        self.no_download(r)

    def test_the_96_gb_line_promises_no_layout(self):
        # Review L2: at the bottom of the class the engine can start fewer sessions. ./crucible doctor gives the layout.
        self.w.make_machine(mem_kb=92_400_000, gtt=94208 * 2 ** 20)
        r = self.w.install("--dry-run")
        self.assertIn("88 GiB (a 96 GB machine)", self.out(r))
        self.assertNotIn("sessions", self.out(r))
        self.assertNotIn("UMA frame buffer", self.out(r))

    def test_the_96_gb_line_gives_the_uma_advice_when_the_vram_is_large(self):
        # Review L1: a 128 GB machine with a 16 GiB UMA frame buffer looks like a 96 GB machine.
        self.w.make_machine(mem_kb=114_000_000, gtt=94208 * 2 ** 20)
        (self.w.sys / "class/drm/card0/device/mem_info_vram_total").write_text(f"{16 * 2 ** 30}\n")
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("16 GiB of dedicated memory (UMA frame buffer)", self.out(r))
        self.assertIn("512 MB", self.out(r))

    def test_a_96_gb_machine_refuses_the_4_05_pack(self):
        self.w.make_machine(mem_kb=97_602_320, gtt=94208 * 2 ** 20)
        r = self.w.install("--dry-run", "--pack", "4.05")
        self.assertEqual(r.returncode, 6, self.out(r))
        self.assertIn("--pack 3.05", self.out(r))

    def tree_setup_script(self):
        """install.sh with the option table of this tree's setup, as the release record writes it for a pin that has
        the 4.18 pack. A pin before v0.38.0 has no 4.18 choice, so its option check stops a 4.18 install first."""
        sys.path.insert(0, str(ROOT / "tools"))
        import setup_options
        script = self.w.t / "install-tree-options.sh"
        table = setup_options.text(setup_options.table())
        script.write_text(setup_options.BLOCK_RE.sub(lambda m: f'SETUP_OPTIONS="\n{table}"\n', INSTALL.read_text(),
                                                     count=1))
        self.assertIn("4.18", setup_options.install_table(script.read_text())["--pack"])
        return script

    def test_a_96_gb_machine_refuses_the_4_18_pack(self):
        self.w.make_machine(mem_kb=97_602_320, gtt=94208 * 2 ** 20)
        r = self.w.install("--dry-run", "--pack", "4.18", script=self.tree_setup_script())
        self.assertEqual(r.returncode, 6, self.out(r))
        self.assertIn("flash-next-4.18 needs a 128 GB machine", self.out(r))
        self.assertIn("--pack 3.05", self.out(r))

    def test_a_96_gb_machine_names_its_own_gtt_value(self):
        self.w.make_machine(mem_kb=97_602_320, gtt=48 * 2 ** 30)
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("94208 MiB on this 96 GB machine", self.out(r))
        self.assertIn("kernel parameters", self.out(r))

    def test_a_64_gb_machine_can_run_and_names_its_own_gtt_value(self):
        self.w.make_machine(mem_kb=64_047_888, gtt=30 * 2 ** 30)
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("61 GiB (a 64 GB machine)", self.out(r))
        self.assertIn("61440 MiB on this 64 GB machine", self.out(r))
        self.no_download(r)

    def test_a_fixable_problem_is_a_fix_line_not_a_stop(self):
        self.w.make_machine(gtt=60_000_000_000)
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("after the fixes", self.out(r))
        self.assertIn("kernel parameters", self.out(r))

    def test_small_disk_for_the_pack_is_named_with_the_size(self):
        self.w.df_avail.write_text(str(50 * 1024 ** 2))
        r = self.w.install("--dry-run", "--pack", "4.05")
        self.assertIn("110 GB", self.out(r))
        self.assertIn("--models-dir", self.out(r))

    def test_the_418_pack_needs_its_own_disk_size(self):
        # 115 GB free: enough for 4.05 (110 GB), not for 4.18 (125 GB).
        self.w.df_avail.write_text(str(115_000_000_000 // 1024))
        r = self.w.install("--dry-run", "--pack", "4.18", script=self.tree_setup_script())
        self.assertIn("flash-next-4.18 needs about 125 GB", self.out(r))

    def test_the_real_install_stops_before_any_download_when_the_machine_cannot_run(self):
        self.w.make_machine(mem_kb=40_000_000)
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 6, self.out(r))
        self.no_download(r)

    def test_bad_setup_options_stop_before_any_download(self):
        for args, word in ((("--pack", "9.99"), "--pack"), (("--streams", "17"), "--streams"), (("--port", "x"), "--port"),
                           (("--no-such-flag",), "--no-such-flag"), (("--service",), "--service"),
                           (("--service=maybe",), "--service"), (("--smoke=1",), "--smoke")):
            for mode in ((), ("--dry-run",)):
                with self.subTest(args=args, mode=mode):
                    r = self.w.install(*mode, *args)
                    self.assertEqual(r.returncode, 2, self.out(r))
                    self.assertIn(word, self.out(r))
                    self.no_download(r)

    def test_good_setup_options_pass_in_both_forms(self):
        r = self.w.install("--dry-run", "--pack=3.05", "--streams", "2", "--service", "no", "--state-dir", "x", "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn("setup --pack=3.05 --streams 2 --service no --state-dir x --yes", self.out(r))

    def test_state_dir_with_a_yarn_context_stops_before_any_download(self):
        # Issue 17 review L3: the same refusal as setup, before the disk check and before any download.
        sys.path.insert(0, str(ROOT / "tools"))
        from crucible_cli import settings as settings_mod
        for args in (("--layout", "long"), ("--layout=two-long",), ("--ctx", "524288"), ("--ctx=262145",)):
            for mode in ((), ("--dry-run",)):
                with self.subTest(args=args, mode=mode):
                    r = self.w.install(*mode, "--model", "flash-next", "--yes", "--state-dir", "x", *args)
                    self.assertEqual(r.returncode, 2, self.out(r))
                    self.assertIn(settings_mod.STATE_DIR_YARN_REFUSAL + " Nothing was downloaded.", self.out(r))
                    self.assertNotIn("disk for the conversation cache", self.out(r))
                    self.no_download(r)
        for args in (("--ctx", "262144"), ("--ctx", "000000000000000000000262144"), ("--layout", "default"),
                     ("--layout", "long", "--no-state-dir")):
            with self.subTest(args=args):
                r = self.w.install("--dry-run", "--setup", "--yes", "--state-dir", "x", *args)
                self.assertEqual(r.returncode, 0, self.out(r))

    def test_a_context_too_large_for_the_shell_gets_the_refusal_and_no_shell_error(self):
        # Issue 17 review L1: a --ctx above 2^63-1 made the shell compare fail ("integer expected"), so install.sh did
        # not refuse and went on to the download.
        sys.path.insert(0, str(ROOT / "tools"))
        from crucible_cli import settings as settings_mod
        for ctx in ("9223372036854775808", "99999999999999999999", "0000000000000000000000000000262145"):
            for mode in ((), ("--dry-run",)):
                with self.subTest(ctx=ctx, mode=mode):
                    r = self.w.install(*mode, "--model", "flash-next", "--yes", "--state-dir", "x", "--ctx", ctx)
                    self.assertEqual(r.returncode, 2, self.out(r))
                    self.assertIn(settings_mod.STATE_DIR_YARN_REFUSAL + " Nothing was downloaded.", self.out(r))
                    self.assertNotIn("integer expected", self.out(r))
                    self.assertNotIn("disk for the conversation cache", self.out(r))
                    self.no_download(r)

    def test_a_ranged_number_too_large_for_the_shell_gets_the_range_message(self):
        for args, text in ((("--streams", "99999999999999999999"), "--streams must be from 1 to 16, not 99999999999999999999."),
                           (("--state-write-gib-day=9223372036854775808",),
                            "--state-write-gib-day must be from 0 to 65536, not 9223372036854775808.")):
            with self.subTest(args=args):
                r = self.w.install("--dry-run", "--yes", *args)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertIn(text + " Nothing was downloaded.", self.out(r))
                self.assertNotIn("integer expected", self.out(r))
                self.no_download(r)
        r = self.w.install("--dry-run", "--setup", "--yes", "--streams", "0008")
        self.assertEqual(r.returncode, 0, self.out(r))

    def test_a_state_disk_limit_with_leading_zeros_or_too_large_for_the_shell_gets_a_clean_line(self):
        # The shell reads 08 as a bad octal number, and a limit above 2^63 / 2^20 wraps in the shell arithmetic.
        for gib, line in (("08", "PASS  disk for the conversation cache: 2048 GiB free, limit 08 GiB"),
                          ("99999999999999999999", "WARN  disk for the conversation cache: 2048 GiB free, "
                                                   "limit 99999999999999999999 GiB. Lower the limit")):
            with self.subTest(gib=gib):
                r = self.w.install("--dry-run", "--pack", "4.05", "--yes", "--state-disk-gib", gib)
                self.assertEqual(r.returncode, 0, self.out(r))
                self.assertIn(line, self.out(r))
                self.assertNotIn("install.sh: line", self.out(r))

    def test_the_state_dir_refusal_and_the_yarn_layouts_are_the_ones_of_setup(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from crucible_cli import measured
        from crucible_cli import settings as settings_mod
        text = INSTALL.read_text()
        self.assertIn(f'STATE_DIR_YARN_REFUSAL="{settings_mod.STATE_DIR_YARN_REFUSAL}"\n', text)
        self.assertIn(f"PLAIN_CTX={measured.PLAIN_CTX}\n", text)
        yarn = " ".join(name for name, value in measured.LAYOUTS.items() if value[1] > measured.PLAIN_CTX)
        self.assertIn(f'YARN_LAYOUTS="{yarn}"\n', text)

    def test_the_sizes_are_the_ones_of_setup(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from crucible_cli import doctor
        text = INSTALL.read_text()
        self.assertIn(f"MEM_MIN_KB={doctor.MEM_MIN_KB}\n", text)
        self.assertIn(f"GTT_MIN_BYTES={doctor.GTT_MIN_BYTES}\n", text)
        from crucible_cli import machine
        self.assertIn(f"MEM_MID_KB={machine.MID_MIN_KB}\n", text)
        self.assertIn(f"MEM_LOW_KB={machine.LOW_MIN_KB}\n", text)

    def test_the_option_table_is_the_setup_parser_of_the_pinned_release(self):
        # install.sh installs PIN_TAG, so it checks the options of that setup, not the parser of this tree (an option
        # that the pinned setup lacks would pass the check and stop the install after the downloads).
        sys.path.insert(0, str(ROOT / "tools"))
        import setup_options
        text = INSTALL.read_text()
        record = ROOT / "tests/data/setup_options" / f"{setup_options.pin_tag(text)}.txt"
        self.assertTrue(record.is_file(), "no option table of the pinned release: run tools/setup_options.py record")
        self.assertEqual(setup_options.install_table(text), setup_options.parse(record.read_text()))

    def test_an_option_that_the_pinned_setup_lacks_stops_before_any_download(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import setup_options
        # A fixed older pin: install.sh with the option table of v0.37.3. After a release record, the table of the
        # real pin can equal this tree, and the loop would check nothing.
        old = self.w.t / "install-v0.37.3.sh"
        older = (ROOT / "tests/data/setup_options/v0.37.3.txt").read_text()
        old.write_text(setup_options.BLOCK_RE.sub(lambda m: f'SETUP_OPTIONS="\n{older}"\n', INSTALL.read_text(), count=1))
        pinned = setup_options.install_table(old.read_text())
        options = setup_options.table()
        newer = [name for name in options if name not in pinned and name != "--model"]  # install.sh reads --model itself
        self.assertGreaterEqual(len(newer), 2, "the v0.37.3 table must lack options of this setup")
        for name in newer[:2]:
            kind = options[name]
            args = [name] if kind == "flag" else [name, kind.split(":", 1)[1].split(",")[0].split("-")[0]] \
                if ":" in kind else [name, "1"]
            with self.subTest(option=name):
                r = self.w.install("--dry-run", "--yes", *args, script=old)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertIn(f"{name} is not an option of ", self.out(r))
                self.assertIn("Nothing was downloaded.", self.out(r))
                self.assertEqual([x for x in self.w.calls("curl")], [])

class InCloneTest(InstallTestCase):
    """Item 7c: install.sh run from inside a clone uses that clone. It never clones again."""

    def clone(self, later=False):
        c = self.w.home / "src/crucible-strix-halo"
        c.parent.mkdir(parents=True)
        run([REAL_GIT, "-c", "advice.detachedHead=false", "clone", "-q", "--branch", TAG, self.w.repo_url, str(c)],
            env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"})
        if later:
            g = [REAL_GIT, "-C", str(c), "-c", "user.email=test-user", "-c", "user.name=t"]
            run([*g, "commit", "-q", "--allow-empty", "-m", "later"])
        shutil.copy(INSTALL, c / "install.sh")
        return c

    def run_in(self, c, *args):
        return subprocess.run(["bash", str(c / "install.sh"), *args], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, env=self.w.env(CRUCIBLE_DIR=""), start_new_session=True, cwd=c, timeout=120)

    def test_a_clone_at_the_tag_is_used_in_place(self):
        c = self.clone()
        r = self.run_in(c, "--setup", "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual([x for x in self.w.calls("git") if " clone" in x], [])
        self.assertFalse((self.w.home / "crucible").exists())
        self.assertEqual((c / "handover.args").read_text().strip(), "setup --yes")
        self.assertEqual(sha256(c / "build/crucible"), self.w.engine_sha)
        self.assertFalse((c / ".git/crucible-install").exists(), "uninstall must never remove a clone of the user")
        self.assertIn(str(c), self.out(r))

    def test_a_clone_with_source_build_installs_no_binary(self):
        c = self.clone()
        r = self.run_in(c, "--yes", "--source-build")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertTrue([c for c in self.w.calls("curl") if c.endswith(".tar.gz")])
        self.assertFalse((c / "build/crucible").exists())
        self.assertTrue((c / "handover.args").exists())

    def test_a_clone_that_is_not_at_the_tag_builds_from_its_source_with_no_download(self):
        c = self.clone(later=True)
        r = self.run_in(c, "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual(self.w.calls("curl"), [])
        self.assertEqual([x for x in self.w.calls("git") if " clone" in x], [])
        self.assertFalse((c / "build/crucible").exists())
        self.assertTrue((c / "handover.args").exists())
        self.assertIn("a build of this source", self.out(r))
        command = re.search(r"^  (make .*?)  ", self.out(r), re.M)
        self.assertIsNotNone(command, self.out(r))
        self.assertEqual(command[1], "make crucible build/lib/libcrucible_qwen4.so")
        dry = run([*command[1].replace("make", "make -n", 1).split(), "HIPCC=true"], cwd=ROOT)
        self.assertEqual(dry.returncode, 0, dry.stderr)

    def test_a_worktree_of_a_clone_is_a_clone(self):
        c = self.clone(later=True)
        tree = self.w.home / "src/tree"
        run([REAL_GIT, "-C", str(c), "worktree", "add", "-q", "--detach", str(tree)])
        shutil.copy(INSTALL, tree / "install.sh")
        self.assertTrue((tree / ".git").is_file())
        r = self.run_in(tree, "--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn(f"source:         this clone ({tree})", self.out(r))

    def test_the_dry_run_in_a_clone_names_the_clone(self):
        c = self.clone()
        r = self.run_in(c, "--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn(f"source:         this clone ({c})", self.out(r))

    def test_dir_still_wins_over_the_clone(self):
        c = self.clone()
        other = self.w.home / "other"
        r = subprocess.run(["bash", str(c / "install.sh"), "--yes", "--dir", str(other)], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, env=self.w.env(CRUCIBLE_DIR=""), start_new_session=True,
                           cwd=c, timeout=120)
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertTrue((other / "handover.args").exists())

    def test_a_pipe_run_inside_a_clone_folder_installs_as_before(self):
        c = self.clone()
        self.w.tty.write_text("")
        r = subprocess.run(["bash", "-s", "--", "--yes"], input=INSTALL.read_text(), capture_output=True, text=True,
                           env=self.w.env(CRUCIBLE_DIR=""), start_new_session=True, cwd=c, timeout=120)
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertTrue((self.w.home / "crucible/handover.args").exists())
        self.assertFalse((c / "handover.args").exists())


class FolderTest(InstallTestCase):
    def test_folder_with_other_files_is_refused(self):
        self.w.dir.mkdir()
        (self.w.dir / "mine.txt").write_text("keep")
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 2, self.out(r))
        self.assertEqual((self.w.dir / "mine.txt").read_text(), "keep")
        self.assertEqual(self.w.calls("curl"), [])

    def test_empty_folder_is_used(self):
        self.w.dir.mkdir()
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 0, self.out(r))

    def test_other_tag_in_the_folder_points_to_update(self):
        self.assertEqual(self.w.install("--yes").returncode, 0)
        git = [REAL_GIT, "-C", str(self.w.dir), "-c", "user.email=test-user", "-c", "user.name=t"]
        run([*git, "-c", "advice.detachedHead=false", "commit", "-q", "--allow-empty", "-m", "later"])
        run([*git, "tag", "v8.0.0"])
        r = self.w.install("--yes")
        self.assertEqual(r.returncode, 2, self.out(r))
        self.assertIn("update", self.out(r))

    def test_dir_must_not_be_home_or_root(self):
        for d in (str(self.w.home), "/", "/usr"):
            r = self.w.install("--yes", "--dir", d)
            self.assertEqual(r.returncode, 2, d + self.out(r))


class EntryPointsTest(InstallTestCase):
    def installed(self):
        self.assertEqual(self.w.install("--yes").returncode, 0)

    def test_dry_run_changes_nothing_and_uses_no_network(self):
        r = self.w.install("--dry-run")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertFalse(self.w.dir.exists())
        self.assertEqual(self.w.calls("curl"), [])
        self.assertIn(TAG, self.out(r))
        self.assertIn(str(self.w.dir), self.out(r))

    def test_help(self):
        r = self.w.install("--help")
        self.assertEqual(r.returncode, 0)
        for word in ("status", "update", "uninstall", "--dir", "--source-build", "--dry-run"):
            self.assertIn(word, r.stdout)
        self.assertNotIn("\u2014", r.stdout)

    def test_status_before_and_after(self):
        r = self.w.install("status")
        self.assertEqual(r.returncode, 1, self.out(r))
        self.assertIn("not installed", self.out(r))
        self.installed()
        r = self.w.install("status")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertIn(TAG, r.stdout)
        self.assertIn("release engine", r.stdout)
        self.assertIn("install.log", r.stdout)

    def test_status_notices_a_rebuilt_engine(self):
        self.installed()
        (self.w.dir / "build/crucible").write_text("#!/bin/sh\n# own build\n")
        r = self.w.install("status")
        self.assertIn("source build", r.stdout)

    def test_update_uses_update_sh_with_the_release_make(self):
        self.installed()
        r = self.w.install("update")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual((self.w.dir / "update.args").read_text().strip(), "update.sh  make=tools/release_make.sh")

    def test_update_prefers_crucible_update_when_it_exists(self):
        self.installed()
        (self.w.dir / "tools/crucible_cli").mkdir(parents=True)
        (self.w.dir / "tools/crucible_cli/update.py").write_text("")
        shutil.copy2(ROOT / "tools/crucible_cli/bundle.py", self.w.dir / "tools/crucible_cli/bundle.py")
        r = self.w.install("update", "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual((self.w.dir / "handover.args").read_text().strip(), "update --yes")

    def test_piped_update_attaches_tty_stdin_to_local_crucible_update(self):
        self.installed()
        (self.w.dir / "tools/crucible_cli").mkdir(parents=True)
        (self.w.dir / "tools/crucible_cli/update.py").write_text("")
        shutil.copy2(ROOT / "tools/crucible_cli/bundle.py", self.w.dir / "tools/crucible_cli/bundle.py")
        (self.w.dir / "crucible").write_text('#!/bin/sh\nIFS= read -r line; printf "%s\\n" "$line" > "$PWD/stdin.txt"\n')
        (self.w.dir / "crucible").chmod(0o755)
        r = self.w.install("update", via_pipe=True, answers="y\n")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertEqual((self.w.dir / "stdin.txt").read_text().strip(), "y")

    def test_update_passes_rollback_on_to_crucible_update_when_it_exists(self):
        # ./crucible update answers --rollback itself (exit 2, one message); install.sh must not swallow it
        self.installed()
        (self.w.dir / "tools/crucible_cli").mkdir(parents=True)
        (self.w.dir / "tools/crucible_cli/update.py").write_text("")
        self.w.install("update", "--rollback")
        self.assertEqual((self.w.dir / "handover.args").read_text().strip(), "update --rollback")

    def test_update_with_a_tag_on_an_old_install_refuses_with_a_message(self):
        """r373 secrev L3: an install with no update.py hands over to tools/update.sh, which has no --tag. The tag must not
        be dropped with no message (the update would go to the newest release, not the asked one)."""
        self.installed()
        for argv in (("update", "--tag", "v0.37.2"), ("update", "--version=v0.37.2")):
            with self.subTest(argv=argv):
                args = self.w.dir / "update.args"
                if args.exists():
                    args.unlink()
                r = self.w.install(*argv)
                self.assertEqual(r.returncode, 2, self.out(r))
                self.assertIn("v0.37.2", self.out(r))
                self.assertIn("--tag", self.out(r))
                self.assertFalse(args.exists(), "tools/update.sh ran and dropped the tag")

    def test_update_without_install_says_so(self):
        r = self.w.install("update")
        self.assertEqual(r.returncode, 1)
        self.assertIn("not installed", self.out(r))

    def test_uninstall_removes_the_folder_and_keeps_the_pack(self):
        self.installed()
        models = self.w.home / "models-keep"
        (models / "pack").mkdir(parents=True)
        (models / "pack/weights.bin").write_text("x")
        cfg = self.w.dir / ".crucible"
        cfg.mkdir()
        (cfg / "config.json").write_text(json.dumps({"models_dir": str(models), "state_dir": None}))
        key = self.w.home / ".config/crucible/api-key"
        key.parent.mkdir(parents=True)
        key.write_text("crucible-secret\n")
        r = self.w.install("uninstall", "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertFalse(self.w.dir.exists())
        self.assertTrue((models / "pack/weights.bin").exists())
        self.assertTrue(key.exists())
        self.assertIn(str(models), self.out(r))

    def test_uninstall_can_remove_the_pack(self):
        # --remove-models removes the pack folders that setup makes, not the whole models folder (finding 1 of the review)
        self.installed()
        models = self.w.home / "models-del"
        (models / PACK_FOLDER).mkdir(parents=True)
        (models / "other.gguf").write_text("mine")
        (self.w.dir / ".crucible").mkdir()
        (self.w.dir / ".crucible/config.json").write_text(json.dumps({"models_dir": str(models)}))
        r = self.w.install("uninstall", "--yes", "--remove-models")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertFalse((models / PACK_FOLDER).exists())
        self.assertTrue((models / "other.gguf").exists())

    def test_uninstall_asks_once_and_no_keeps_everything(self):
        self.installed()
        r = self.w.install("uninstall", answers="n\n")
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertTrue(self.w.dir.exists())
        self.assertEqual(self.out(r).count("(y/N)"), 1)

    def test_uninstall_refuses_a_folder_that_is_not_an_install(self):
        d = self.w.home / "docs"
        d.mkdir()
        (d / "a.txt").write_text("keep")
        r = self.w.install("uninstall", "--yes", "--dir", str(d))
        self.assertNotEqual(r.returncode, 0, self.out(r))
        self.assertTrue((d / "a.txt").exists())

    def test_uninstall_refuses_a_models_dir_outside_home(self):
        self.installed()
        (self.w.dir / ".crucible").mkdir()
        (self.w.dir / ".crucible/config.json").write_text(json.dumps({"models_dir": "/usr/share"}))
        r = self.w.install("uninstall", "--yes", "--remove-models")
        self.assertTrue(Path("/usr/share").exists())
        self.assertIn("/usr/share", self.out(r))

    def test_uninstall_stops_the_service_through_crucible_when_it_can(self):
        self.installed()
        (self.w.dir / "crucible").write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$HOME/crucible.calls"\n')
        run(["chmod", "+x", str(self.w.dir / "crucible")])
        r = self.w.install("uninstall", "--yes")
        self.assertEqual(r.returncode, 0, self.out(r))
        calls = (self.w.home / "crucible.calls").read_text().split("\n")
        self.assertIn("service uninstall", calls)
        self.assertIn("stop", calls)


class LegacyUpdateBridgeTest(InstallTestCase):
    """install.sh | bash -s -- update bridges every pre-bundle and incompatible layout without running the old updater."""

    def _prepare_legacy_repo(self, *, old_bundle=None, old_update="# legacy\n"):
        env = self.w
        old_tag, new_tag = "v0.1.0", "v0.2.0"
        cli_dir = env.src / "tools/crucible_cli"
        cli_dir.mkdir(parents=True, exist_ok=True)
        # Make old ./crucible fail loudly if cmd_update ever falls through to old `./crucible update`.
        (env.src / "crucible").write_text(
            '#!/bin/sh\nif [ "$1" = "update" ]; then echo "OLD_UPDATER_CALLED" >&2; exit 99; fi\n'
            'printf "%s\\n" "$*" > "$PWD/handover.args"\nexit 0\n'
        )
        (env.src / "crucible").chmod(0o755)
        (env.src / "VERSION").write_text("0.1.0\n")
        (cli_dir / "update.py").write_text(old_update)
        if old_bundle is not None:
            (cli_dir / "bundle.py").write_text(old_bundle)
        g = lambda *a: run([REAL_GIT, "-C", str(env.src), *a], env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null",
                                                                    "GIT_CONFIG_SYSTEM": "/dev/null",
                                                                    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@invalid",
                                                                    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@invalid"})
        g("add", "-A")
        g("commit", "-q", "-m", "old legacy")
        g("tag", old_tag)
        old_commit = g("rev-parse", "HEAD").stdout.strip()
        run([REAL_GIT, "-c", "advice.detachedHead=false", "clone", "-q", "--branch", old_tag, str(env.src), str(env.dir)],
            env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"})
        (env.dir / ".git/crucible-install").write_text(f"installed by install.sh, tag {old_tag}\n")

        shutil.copytree(ROOT / "tools/crucible_cli", cli_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        (env.src / "VERSION").write_text("0.2.0\n")
        g("add", "-A")
        g("commit", "-q", "-m", "new bundle")
        g("tag", new_tag)
        new_commit = g("rev-parse", "HEAD").stdout.strip()
        write_bundle(env.release, new_tag, new_commit)
        return old_tag, old_commit, new_tag, new_commit

    def test_piped_update_bridges_pretty_printed_format1_release_json(self):
        self._check_piped_format1_upgrade()

    def test_piped_update_bridges_format1_with_default_python_and_current_bundle(self):
        # With bundle.py and stage delegation present, only the format check can select the new updater.
        cli = ROOT / "tools/crucible_cli"
        self._check_piped_format1_upgrade(old_bundle=(cli / "bundle.py").read_text(),
                                          old_update=(cli / "update.py").read_text())

    def _check_piped_format1_upgrade(self, **legacy):
        old_tag, old_commit, new_tag, _ = self._prepare_legacy_repo(**legacy)
        engine = self.w.dir / "build/engine/crucible"
        engine.parent.mkdir(parents=True)
        engine.write_bytes(b"legacy")
        # format is the last key on its own line before "\n}", so no trailing comma or brace on that line.
        pretty = json.dumps({
            "tag": old_tag, "commit": old_commit, "arch": "gfx1151", "rocm": "10.2",
            "asset": "old.gz", "engine_sha256": sha256(engine), "format": 1,
        }, indent=2) + "\n"
        (engine.parent / "release.json").write_text(pretty)
        r = self.w.install("update", "--yes", "--tag", new_tag, via_pipe=True,
                           CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertNotIn("OLD_UPDATER_CALLED", self.out(r))
        self.assertEqual(json.loads((self.w.dir / "build/engine/release.json").read_text())["tag"], new_tag)
        self.assertFalse(engine.exists())

    def test_piped_update_bridges_pre_bundle_install_with_missing_release_json(self):
        _, _, new_tag, _ = self._prepare_legacy_repo()
        self.assertFalse((self.w.dir / "build/engine/release.json").exists())
        r = self.w.install("update", "--yes", "--tag", new_tag, via_pipe=True,
                           CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertNotIn("OLD_UPDATER_CALLED", self.out(r))
        self.assertEqual(json.loads((self.w.dir / "build/engine/release.json").read_text())["tag"], new_tag)
        self.assertTrue((self.w.dir / "build/crucible").is_file())

    def test_piped_update_bridges_pre_bundle_install_with_corrupt_release_json(self):
        _, _, new_tag, _ = self._prepare_legacy_repo()
        rec = self.w.dir / "build/engine/release.json"
        rec.parent.mkdir(parents=True)
        rec.write_text("{}\n")
        r = self.w.install("update", "--yes", "--tag", new_tag, via_pipe=True,
                           CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertNotIn("OLD_UPDATER_CALLED", self.out(r))
        self.assertEqual(json.loads(rec.read_text())["tag"], new_tag)

    def _install_prior_build(self, tag, commit, plugins):
        build = self.w.dir / "build"
        (build / "lib").mkdir(parents=True, exist_ok=True)
        (build / "engine").mkdir(parents=True, exist_ok=True)
        members = {}
        srv = build / "crucible"
        srv.write_bytes(b"old-plugin-server\n")
        srv.chmod(0o755)
        members["crucible"] = {"size": srv.stat().st_size, "sha256": sha256(srv)}
        for name in plugins:
            p = build / "lib" / name
            p.write_bytes(f"old-{name}\n".encode())
            p.chmod(0o755)
            members[name] = {"size": p.stat().st_size, "sha256": sha256(p)}
        record = {
            "schema_version": 2,
            "format": 2,
            "tag": tag,
            "commit": commit,
            "arch": "gfx1151",
            "rocm_series": "10.2",
            "asset": f"crucible-{tag}-linux-x86_64-gfx1151.tar.gz",
            "glibc_floor": "",
            "glibcxx_floor": "",
            "needs_extra": [],
            "rocm_needs": ["libamdhip64.so.7"],
            "build_info": {
                "commit": commit,
                "dirty": "0",
                "binary_sha256": members["libcrucible_flashnext.so"]["sha256"],
            },
            "members": members,
        }
        (build / "engine/release.json").write_text(json.dumps(record) + "\n")

    def test_piped_update_bridges_stale_four_plugin_bundle(self):
        self._check_piped_plugin_upgrade(FOUR_FAMILIES, FOUR_PLUGINS)

    def test_piped_update_bridges_stale_five_plugin_bundle(self):
        self._check_piped_plugin_upgrade(FIVE_FAMILIES, FIVE_PLUGINS)

    def _check_piped_plugin_upgrade(self, families, plugins):
        old_tag, old_commit, new_tag, _ = self._prepare_legacy_repo(
            old_bundle=bundle_source(families), old_update="# updater without stage delegation\n",
        )
        self._install_prior_build(old_tag, old_commit, plugins)
        st = self.w.install("status")
        self.assertEqual(st.returncode, 0, self.out(st))
        self.assertIn(f"release engine {old_tag} (sha256 checked)", st.stdout)
        r = self.w.install("update", "--yes", "--tag", new_tag, via_pipe=True,
                           CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertEqual(r.returncode, 0, self.out(r))
        self.assertNotIn("OLD_UPDATER_CALLED", self.out(r))
        self.assertNotIn("Building the engine from source", self.out(r))
        self.assertTrue((self.w.dir / "build/lib/libcrucible_deepseekv41.so").is_file())
        record = json.loads((self.w.dir / "build/engine/release.json").read_text())
        self.assertEqual(record["tag"], new_tag)
        self.assertIn("libcrucible_deepseekv41.so", record["members"])
        self.assertTrue((self.w.dir / "build/lib/libcrucible_nemochonk.so").is_file())
        self.assertIn("libcrucible_nemochonk.so", record["members"])

    def test_piped_update_keeps_source_build_when_four_plugin_binary_is_tampered(self):
        old_tag, old_commit, new_tag, _ = self._prepare_legacy_repo(
            old_bundle=bundle_source(FOUR_FAMILIES), old_update="# v0.44.25 updater without stage delegation\n",
        )
        self._install_prior_build(old_tag, old_commit, FOUR_PLUGINS)
        (self.w.dir / "build/crucible").write_bytes(b"locally-rebuilt-server\n")
        r = self.w.install("update", "--yes", "--tag", new_tag, via_pipe=True,
                           CRUCIBLE_SUMS_SHA256=sha256(self.w.release / "SHA256SUMS"))
        self.assertNotEqual(r.returncode, 0, self.out(r))
        self.assertNotIn("OLD_UPDATER_CALLED", self.out(r))
        self.assertIn("Building the engine from source", self.out(r))
        self.assertFalse((self.w.dir / "build/lib/libcrucible_deepseekv41.so").exists())


class StaticTest(unittest.TestCase):
    text = INSTALL.read_text() if INSTALL.exists() else ""

    def test_script_exists_and_is_executable(self):
        self.assertTrue(INSTALL.is_file())
        self.assertTrue(INSTALL.stat().st_mode & stat.S_IXUSR)
        self.assertTrue(self.text.startswith("#!/usr/bin/env bash\n"))

    def test_never_touches_boot_settings(self):
        banned = r"efibootmgr|grub-mkconfig|update-grub|bootctl|mkinitcpio|dracut|sbctl|kernel-install|/boot/|/etc/default/grub|cmdline|amdgpu\.gttsize|loader\.conf|tpm2"
        code = [ln for ln in self.text.splitlines() if not ln.strip().startswith("#")]
        self.assertEqual([ln for ln in code if re.search(banned, ln)], [])

    def test_no_system_path_is_written(self):
        code = "\n".join(ln for ln in self.text.splitlines() if not ln.strip().startswith("#"))
        self.assertIsNone(re.search(r">\s*/(etc|usr|boot|opt|var|lib)/", code))

    def test_pinned_tag_is_a_release_tag(self):
        m = re.search(r'^PIN_TAG="([^"]*)"', self.text, re.M)
        self.assertIsNotNone(m)
        self.assertRegex(m.group(1), r"^v\d+\.\d+\.\d+$")

    def test_text_has_no_em_dash(self):
        self.assertNotIn("\u2014", self.text)
        self.assertNotIn("\u2013", self.text)

    def test_no_eval_and_no_curl_pipe_inside(self):
        code = [ln for ln in self.text.splitlines() if not ln.strip().startswith("#")]
        self.assertEqual([ln for ln in code if re.search(r"\beval\b|\|\s*(ba)?sh\b", ln)], [])

    @unittest.skipUnless(shutil.which("shellcheck"), "shellcheck is not installed (uvx shellcheck-py)")
    def test_shellcheck_is_clean(self):
        self._assert_shellcheck_clean(["shellcheck"])

    def test_shellcheck_is_clean_under_the_ci_version(self):
        # The public CI (ubuntu-24.04 image, apt shellcheck 0.9.0-1) flags notes that 0.11.0 does not
        # (SC2015 on install.sh, v0.37.3). Run that exact version from the uv cache, offline, when it is there.
        cmd = ci_shellcheck()
        if cmd is None:
            self.skipTest(f"shellcheck {CI_SHELLCHECK} is not runnable (set CRUCIBLE_SHELLCHECK_CI, see Makefile)")
        try:
            r = run([*cmd, "--version"], timeout=60)
        except OSError as e:
            self.fail(f"CRUCIBLE_SHELLCHECK_CI does not run: {e}")
        self.assertRegex(r.stdout, rf"(?m)^version: {re.escape(CI_SHELLCHECK)}$", r.stdout + r.stderr)
        self._assert_shellcheck_clean(cmd)

    def test_ci_shellcheck_env_var_is_used_and_never_skipped(self):
        # make test-fast sets CRUCIBLE_SHELLCHECK_CI when the pinned binary exists: a broken path must fail, not skip.
        with unittest.mock.patch.dict(os.environ, {"CRUCIBLE_SHELLCHECK_CI": "/nonexistent/shellcheck"}):
            self.assertEqual(ci_shellcheck(), ["/nonexistent/shellcheck"])

    def _assert_shellcheck_clean(self, cmd):
        for path in (INSTALL, ROOT / "tools/release_make.sh"):
            if path.exists():
                with self.subTest(path=path.name):
                    r = run([*cmd, "-x", "-S", "style", str(path)], timeout=120)
                    self.assertEqual(r.returncode, 0, r.stdout)


CI_SHELLCHECK = "0.9.0"
CI_SHELLCHECK_PY = "shellcheck-py==0.9.0.6"


def ci_shellcheck():
    """The command that runs the CI's shellcheck version, or None. A local binary on PATH that has
    the version wins; else uvx from its cache (no network, so the test stays fast and offline).
    CRUCIBLE_SHELLCHECK_CI (set by make test-fast when the pinned binary exists) wins over both and is never skipped."""
    forced = os.environ.get("CRUCIBLE_SHELLCHECK_CI")
    if forced:
        return [forced]
    candidates = []
    if shutil.which("shellcheck"):
        candidates.append(["shellcheck"])
    uvx = shutil.which("uvx")
    if uvx:
        candidates.append([uvx, "--offline", "--from", CI_SHELLCHECK_PY, "shellcheck"])
    for cmd in candidates:
        try:
            r = run([*cmd, "--version"], timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and re.search(rf"^version: {re.escape(CI_SHELLCHECK)}$", r.stdout, re.M):
            return cmd
    return None


if __name__ == "__main__":
    unittest.main()
