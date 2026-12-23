"""./crucible update and ./crucible uninstall.

`update` fetches new code and runs it, so every step is a check first and a change last.

  1. Name the release once. The tag comes from --tag or from the newest `vX.Y.Z` tag of the repository list. The commit of
     that tag is read at the same time and pinned: the clone and the release manifest must show the same commit.
  2. Clone the tag next to the install folder. Check its commit and history before staging any release files.
  3. For a release install, check SHA256SUMS and verify the archive and all bundle files in private staging.
     For a source install, run make in the staging folder. The live tree is not touched.
  4. Only then stop the server. A journal file records what must be undone. The folders that are not in git (the work folder,
     the venv, the models, your own files) move to the staging tree, and one atomic exchange (renameat2 RENAME_EXCHANGE)
     puts the new tree in place. The old tree is then in the staging folder.
  5. The new code writes the service unit (`service install --no-start`), the service starts, /health answers, and one
     small request returns a token. Any failure puts the old tree, the old unit and the old files back and starts the old
     release (exit 4, or exit 5 when that fails too). A kill at any point leaves the journal; the next run puts the old
     release back first.

The tool never runs sudo, never touches the model files and never changes the boot settings.

Exit codes of update: 0 updated or up to date, 1 failed before any change, 2 usage, 4 rolled back, 5 rollback failed.
Exit codes of uninstall: 0 done or nothing removed, 1 the service did not stop (nothing removed), 2 usage or not an install.
"""
import ctypes
import errno
import fcntl
import hashlib
import http.client
import importlib.util
import io
import json
import os
import re
import shlex
import signal
import urllib.error
import urllib.request
from pathlib import Path

from . import bundle, launch, packs, release, rocm, service, settings as settings_mod, state_root, steps
from .files import SYSTEM_PREFIXES, OutsideRoots, Sandbox

REPO_URL_DEFAULT = "https://github.com/jaedync/crucible-strix-halo.git"
RELEASE_BASE_DEFAULT = "https://github.com/jaedync/crucible-strix-halo/releases/download"
INSTALL_SH_URL = "https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh"
TAG_RE = re.compile(r"^v[0-9]+\.[0-9]+\.[0-9]+\Z")
HEX40 = re.compile(r"^[0-9a-f]{40}\Z")
MAX_DOWNLOAD_BYTES = 3 << 30
MIN_FREE_BYTES = 2 << 30
FLUSH_SECONDS = 85               # the longest save of conversation states at a stop
KEEP_OUT = frozenset({".git", "build", "__pycache__"})   # top-level names that never move to the new tree
CACHE_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})   # made by tools; never yours
GENERATED_PATHS = ("ref/fixtures/",   # made by ref/make_fixtures.py, listed in .gitignore, made again on demand; never yours
                   "rust/target/",    # Cargo release/dev build directory; made again on demand
                   "rust/target-asan/",   # Cargo ASan/UBSan build directory; made again on demand
                   "/tools/rival/q2/tokenizer.json")   # a staged copy of a public tokenizer file (private tree only, not exported)
PIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]*\])?==[A-Za-z0-9._+!-]+$")
WORK_PREFIX = ".{name}-update-"
JOURNAL = ".{name}.update.json"
HOLD = ".crucible/update-hold"
# the unit of the opt-in update timer (deploy/user-systemd/crucible-update.service)
TIMER_UNIT = "crucible-update.service"
# every value that detect_mode() can give; the journal records one, and read_journal() accepts exactly these
MODES = ("kiln-active", "kiln-stopped", "service-active", "service-stopped", "pidfile", "none")
PIP_BEFORE = ".crucible/update-pip-before.txt"
SMOKE = {"model": "crucible", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 8, "temperature": 0,
         "stream": True}

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_ROLLED_BACK, EXIT_ROLLBACK_FAILED = 0, 1, 2, 4, 5


class CheckFailed(Exception):
    """A check failed before any change. The text goes to the user."""


class Usage(Exception):
    pass


class RestoreFailed(Exception):
    pass


def crash_point(name):
    """A seam for the tests: they raise here to simulate a kill. It does nothing in a real run."""


def vkey(tag):
    return tuple(int(x) for x in tag[1:].split("."))


# release list and sums -----------------------------------------------------------------------------------------------
def parse_tags(text):
    """From `git ls-remote --tags`: {"tags": {tag: commit}, "newest": tag or None}. A peeled line (^{}) names the commit."""
    tags = {}
    for line in text.splitlines():
        sha, _, ref = line.partition("\t")
        if not HEX40.match(sha) or not ref.startswith("refs/tags/"):
            continue
        name = ref[len("refs/tags/"):]
        peeled = name.endswith("^{}")
        name = name[:-3] if peeled else name
        if not TAG_RE.match(name):
            continue
        if peeled or name not in tags:
            tags[name] = sha
    newest = max(tags, key=vkey) if tags else None
    return {"tags": tags, "newest": newest}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise urllib.error.URLError("a redirect to an address that is not https was refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HttpsOnlyRedirect)


def fetch(url, dest, max_bytes, box, timeout=60):
    """Download URL to DEST through DEST.part. A short or too large file is an error and leaves no DEST."""
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    try:
        with _OPENER.open(url, timeout=timeout) as resp:
            expected = resp.headers.get("Content-Length")
            total = 0
            with box.open_out(part, "wb") as f:
                for block in iter(lambda: resp.read(1 << 20), b""):
                    total += len(block)
                    if total > max_bytes:
                        raise OSError(f"the file is larger than {max_bytes} bytes")
                    f.write(block)
            if expected is not None and expected.isdigit() and int(expected) != total:
                raise OSError("the download stopped early")
    except (OSError, http.client.HTTPException) as exc:
        box.unlink(part, missing_ok=True)
        raise CheckFailed(f"The download of {url} failed ({exc}).") from None
    box.replace(part, dest)


# swap of two folders -------------------------------------------------------------------------------------------------
def exchange(a, b):
    """Swap two paths in one atomic step (renameat2 with RENAME_EXCHANGE). Raises OSError when the system cannot."""
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        fn = libc.renameat2
    except AttributeError:
        raise OSError(errno.ENOSYS, "renameat2 is not available") from None
    if fn(-100, os.fsencode(a), -100, os.fsencode(b), 2) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


NO_EXCHANGE = (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP)


def swap_tmp(b):
    b = Path(b)
    return b.with_name(b.name + ".swap")


def _box_for(*paths):
    return Sandbox([os.path.dirname(os.path.realpath(p)) for p in paths])


def swap_dirs(a, b, box=None):
    """Put B where A was and A where B was. One atomic exchange when the file system has it, else three renames (A, B, tmp)."""
    box = box or _box_for(a, b)
    try:
        exchange(a, b)
        return
    except OSError as exc:
        if exc.errno not in NO_EXCHANGE:
            raise
    tmp = swap_tmp(b)
    box.rename(a, tmp)
    crash_point("swap:1")
    box.rename(b, a)
    crash_point("swap:2")
    box.rename(tmp, b)


def heal_swap(a, b, box=None):
    """Finish or undo the three-rename swap that a kill stopped, so that A and B are folders again."""
    box = box or _box_for(a, b)
    tmp = swap_tmp(b)
    if not tmp.exists():
        return
    if not Path(a).exists():
        box.rename(tmp, a)     # killed after the first rename: the old tree goes back to A
    else:
        box.rename(tmp, b)     # killed after the second rename: the old tree goes to B


def _ident(path):
    st = os.stat(path)
    return [st.st_dev, st.st_ino]


# git -----------------------------------------------------------------------------------------------------------------
def top_level_names(text):
    return {n for n in text.split("\0") if n}


class Update:
    def __init__(self, host, repo, args, ask):
        self.host, self.args, self.ask = host, args, ask
        self.real = Path(os.path.realpath(repo))
        self.parent = self.real.parent
        self.name = self.real.name
        self.say = host.out
        self.journal_path = self.parent / JOURNAL.format(name=self.name)
        self.env = {**host.env, "GIT_TERMINAL_PROMPT": "0"}
        self.repo_url = host.env.get("CRUCIBLE_REPO_URL") or REPO_URL_DEFAULT
        self.sums_pin = host.env.get("CRUCIBLE_SUMS_SHA256") or ""
        self.base_override = host.env.get("CRUCIBLE_RELEASE_BASE") or ""
        self.s = None
        try:
            self.box = Sandbox([self.parent, service.unit_dir(host)])
        except ValueError:
            self.box = None

    # helpers ----------------------------------------------------------------------------------------------------
    def git(self, *argv, cwd=None):
        return self.host.runner.run(["git", *argv], cwd=str(cwd or self.real), env=self.env)

    def run_new(self, *argv, echo=False):
        """Run the ./crucible command of the folder that is now in place."""
        return self.host.runner.run([self.host.python_exe, str(self.real / "crucible"), *argv], cwd=str(self.real),
                                    env=dict(self.env), echo=echo)

    def read(self, rel):
        try:
            return (self.real / rel).read_text().strip()
        except OSError:
            return ""

    # entry ------------------------------------------------------------------------------------------------------
    def run(self):
        host = self.host
        if host.uid == 0 and not self.args.check:
            self.say("Run ./crucible without sudo. The server runs as your user.")
            return EXIT_USAGE
        if self.box is None:
            self.say(f"{self.real} is inside a system folder. Update does not change files there. Nothing was changed.")
            return EXIT_FAILED
        if not self.repo_url.startswith(("https://", "file://")):
            raise Usage("CRUCIBLE_REPO_URL must start with https:// or file://.")
        if self.base_override and not self.base_override.startswith(("https://", "file://")):
            raise Usage("CRUCIBLE_RELEASE_BASE must start with https:// or file://.")
        if not self.args.yes and not self.args.check and self.ask is None:
            self.say("Update asks one question, and no terminal is attached. Add --yes to update without the question.")
            return EXIT_USAGE
        try:
            lock = os.open(self.parent, os.O_RDONLY | os.O_DIRECTORY)
        except OSError as exc:
            self.say(f"Cannot open {self.parent}: {exc}. Nothing was changed.")
            return EXIT_FAILED
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self.say("Another update is running. Nothing was changed.")
                return EXIT_FAILED
            return self._locked()
        finally:
            os.close(lock)

    def _locked(self):
        if (getattr(self.args, "unattended", False) or in_timer_unit(self.host)) and service.installed(self.host, service.KILN_UNIT):
            # Policy: only an update that the user runs by hand stops and restarts the Kiln unit. This holds for --check
            # too: recover() runs before the check and can stop and restart the Kiln unit.
            self.say("Kiln runs this engine; run ./crucible update by hand. The unattended update changed nothing.")
            return EXIT_OK
        try:
            if self.args.check:
                # Read-only, also as root (cli.py allows it): no restore of a cut update and no cleanup here.
                if self.journal_path.exists():
                    self.say("An earlier update was stopped before it finished. Run ./crucible update without sudo "
                             "and without --check to put the old release back. Nothing was changed.")
                    return EXIT_FAILED
            else:
                code = self.recover()
                if code is not None:
                    return code
            if not ((self.real / ".git").is_dir() and (self.real / "crucible").is_file()):
                self.say(f"{self.real} is not a git checkout of Crucible. Nothing was changed. "
                         "To get a normal install, run the installer again (see the README).")
                return EXIT_FAILED
            if not self.args.check:
                self.clean_stale()
            return self.update()
        except CheckFailed as exc:
            self.say(f"{exc} Nothing was changed.")
            return EXIT_FAILED

    # update -----------------------------------------------------------------------------------------------------
    def update(self):
        host, args, say = self.host, self.args, self.say
        self.s = settings_mod.build(self.real, host)
        if self.git("status", "--porcelain", "--untracked-files=no").out.strip():
            raise CheckFailed("You have local changes in tracked files. Commit them or undo them, then run this again.")
        head = self.git("rev-parse", "HEAD")
        if head.rc != 0 or not HEX40.match(head.out.strip()):
            raise CheckFailed("This folder has no commit to update from.")
        old_commit = head.out.strip()
        old_tag = self.current_tag()
        target, target_commit = self.resolve()
        crash_point("resolved")
        shown = old_tag or old_commit[:12]
        if old_commit == target_commit:
            say(f"Crucible is up to date ({shown}).")
            return EXIT_OK
        if not args.tag and self.read(HOLD) == target:
            say(f"Release {target} is on hold because it did not start on this machine, and the update went back. "
                f"To try it again, run: ./crucible update --tag {target}")
            return EXIT_OK
        if args.check:
            say(f"Update available: {shown} to {target}. Run ./crucible update to install it.")
            return EXIT_OK
        self.refuse_own_files()
        free = host.disk_free(self.parent)
        if free < MIN_FREE_BYTES:
            raise CheckFailed(f"There is not enough disk space next to the install folder ({free >> 20} MiB free, "
                              f"{MIN_FREE_BYTES >> 20} MiB needed).")
        if not os.access(self.parent, os.W_OK | os.X_OK):
            raise CheckFailed(f"Cannot write next to the install folder: {self.parent}. The new release is staged there.")
        has_local_build = (
            (self.real / "build/engine/crucible").exists()
            or (self.real / "build/crucible").exists()
        )
        release_mode = (not args.source_build) and (
            release.engine_release(self.real, allow_prior_bundle=True) is not None
            or not has_local_build
        )
        work = self.box.mkdtemp(WORK_PREFIX.format(name=self.name), self.parent)
        self.box.chmod(work, 0o700)
        keep_work = False
        try:
            stage = work / "new"
            self.clone(stage, target, target_commit)
            verdict = self.relation(stage, old_commit, target)
            if verdict:
                say(verdict)
                return EXIT_OK
            carry = self.carry_list(stage, target)
            if release_mode:
                self.stage_release(work, stage, target, target_commit)
            else:
                self.build(stage, work)
            pip_req = self.python_change(stage)
            crash_point("staged")
            if not args.yes:
                if not self.confirm(shown, target, release_mode, pip_req is not None):
                    say("Nothing was changed.")
                    return EXIT_OK
            self.refuse_own_files()
            keep_work = True
            return self.swap_in(work, stage, carry, target, shown, pip_req, release_mode=release_mode)
        finally:
            if not keep_work or not self.journal_path.exists():
                self.box.rmtree(work, ignore_errors=True)

    def own_files(self):
        """Paths of your files (not in git, ignored or not) inside the folders that git tracks. The swap deletes them with the
        old tree. Files at the top level are carried to the new tree and are not listed. Tool caches and GENERATED_PATHS are not listed."""
        tree = self.git("ls-tree", "-d", "--name-only", "-z", "HEAD").out
        folders = [n for n in tree.split("\0") if n and n not in KEEP_OUT]
        if not folders:
            return []
        res = self.git("--literal-pathspecs", "ls-files", "-z", "--others", "--", *folders)
        if res.rc != 0:
            raise CheckFailed("Could not list your own files in the install folder, so the update cannot tell what it would delete.")
        mine = []
        for path in res.out.split("\0"):
            parts = path.split("/")
            if path and not (CACHE_NAMES & set(parts)) and not path.endswith((".pyc", ".pyo")) and not path.startswith(GENERATED_PATHS):
                mine.append(path)
        return sorted(mine)

    def refuse_own_files(self):
        mine = self.own_files()
        if mine:
            shown = ", ".join(mine[:8]) + (f" and {len(mine) - 8} more" if len(mine) > 8 else "")
            raise CheckFailed(f"You have {len(mine)} file(s) of your own inside the folders that the update replaces ({shown}). "
                              "The update would delete them. Move them out of the install folder, or commit them, then run this again.")

    def current_tag(self):
        res = self.git("tag", "--points-at", "HEAD", "--list", "v[0-9]*")
        tags = [t for t in res.out.split() if TAG_RE.match(t)]
        return max(tags, key=vkey) if tags else ""

    def resolve(self):
        """The target tag and its commit, read once. Everything after this uses the pair."""
        res = self.git("ls-remote", "--tags", self.repo_url)
        if res.rc != 0:
            raise CheckFailed(f"Could not read the release list from {self.repo_url}. Check the network and try again.")
        found = parse_tags(res.out)
        tag = self.args.tag or found["newest"]
        if not tag or tag not in found["tags"]:
            raise CheckFailed(f"No release {tag or ''} was found in the release list.".replace("release  ", "release "))
        return tag, found["tags"][tag]

    # download and checks ----------------------------------------------------------------------------------------
    def release_base(self, tag):
        return (self.base_override or f"{RELEASE_BASE_DEFAULT}/{tag}").rstrip("/")

    def _bridge_command(self):
        return f"curl -fsSL {INSTALL_SH_URL} | bash -s -- update --dir {shlex.quote(str(self.real))}"

    def _load_stage_bundle(self, stage):
        """Load bundle.py from the verified staging clone, or fall back to the local module when absent."""
        cur = stage
        for part in ("tools", "crucible_cli", "bundle.py"):
            cur = cur / part
            if cur.is_symlink():
                raise CheckFailed(f"The release checkout has a linked bundle verifier ({cur.relative_to(stage)}).")
            if not cur.exists():
                return bundle
        if not cur.is_file():
            raise CheckFailed("The release checkout bundle verifier is not a regular file.")
        stage_real = os.path.realpath(stage)
        file_real = os.path.realpath(cur)
        if not file_real.startswith(stage_real + os.sep):
            raise CheckFailed("The release checkout bundle verifier resolves outside the staging folder.")
        spec = importlib.util.spec_from_file_location("_crucible_stage_bundle", cur)
        if spec is None or spec.loader is None:
            raise CheckFailed("Could not load the release bundle verifier from the staging checkout.")
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:  # noqa: BLE001 - report bad target verifier cleanly without traceback
            raise CheckFailed(f"Could not load the release bundle verifier ({type(exc).__name__}: {exc}).") from None
        for attr in ("asset_name", "sums_hash", "verify", "installed_path"):
            if not callable(getattr(mod, attr, None)):
                raise CheckFailed(f"The release bundle verifier lacks required function {attr}.")
        files = getattr(mod, "FILES", None)
        if (not isinstance(files, (tuple, list)) or not files
                or not all(_safe_member_name(n) for n in files)
                or len(set(files)) != len(files)):
            raise CheckFailed("The release bundle verifier has an invalid FILES list.")
        return mod

    def stage_release(self, work, stage, tag, pinned):
        stage_bundle = self._load_stage_bundle(stage)
        dl = work / "dl"
        self.box.mkdir(dl)
        base = self.release_base(tag)
        sums = dl / "SHA256SUMS"

        def open_member(name):
            if not _safe_member_name(name):
                raise ValueError(f"Invalid archive member name: {name!r}.")
            return self.box.open_out(dl / name, "xb")

        try:
            archive_name = stage_bundle.asset_name(tag)
            if not _safe_member_name(archive_name):
                raise CheckFailed(f"Invalid release archive name: {archive_name!r}.")
            archive = dl / archive_name
            self.say(f"Downloading the release files of {tag} ...")
            fetch(f"{base}/SHA256SUMS", sums, 1024, self.box)
            if self.sums_pin and sha256_file(sums) != self.sums_pin:
                raise CheckFailed("SHA256SUMS does not match the hash that you pinned with CRUCIBLE_SUMS_SHA256.")
            digest = stage_bundle.sums_hash(sums.read_bytes(), archive.name)
            fetch(f"{base}/{archive.name}", archive, MAX_DOWNLOAD_BYTES, self.box)
            if sha256_file(archive) != digest:
                raise CheckFailed(f"The SHA-256 of {archive.name} does not match SHA256SUMS.")
            manifest = stage_bundle.verify(archive, tag, pinned, open_member)
            if not isinstance(manifest, dict) or manifest.get("tag") != tag or manifest.get("commit") != pinned:
                raise ValueError("The release manifest does not match the checked tag commit.")
        except (CheckFailed, ValueError, KeyError, TypeError) as exc:
            raise CheckFailed(
                f"{exc} If the release format changed, update once with: {self._bridge_command()}. "
                "To build from source instead, run: ./crucible update --source-build"
            ) from None
        self.check_target(manifest)
        build = stage / "build"
        if build.exists() or build.is_symlink():
            raise CheckFailed("The release checkout already contains a build folder.")
        self.box.mkdir(build / "lib")
        destinations = []
        try:
            for name in stage_bundle.FILES:
                src = dl / name
                if src.is_symlink() or not src.is_file():
                    raise CheckFailed(f"The release archive did not unpack {name}.")
                dst = _safe_install_dest(build, stage_bundle.installed_path(build, name))
                destinations.append((src, dst))
        except (CheckFailed, ValueError, KeyError, TypeError) as exc:
            raise CheckFailed(
                f"{exc} If the release format changed, update once with: {self._bridge_command()}. "
                "To build from source instead, run: ./crucible update --source-build"
            ) from None
        for src, dst in destinations:
            self.box.mkdir(dst.parent)
            self.box.chmod(src, 0o755)
            self.box.replace(src, dst)
        record = {**manifest, "format": 2, "asset": archive.name}
        self.box.write_json(stage / release.RECORD, record)
        plugin_count = sum(1 for n in stage_bundle.FILES if n != "crucible")
        noun = "plugin" if plugin_count == 1 else "plugins"
        self.say(f"  Verified {archive.name} (server and {plugin_count} {noun}).")

    def check_target(self, manifest):
        """The libraries and the C library that the engine needs. The engine file is never run; ldd is not used."""
        try:
            libc = os.confstr("CS_GNU_LIBC_VERSION") or ""
        except (ValueError, OSError):
            libc = ""
        m = re.match(r"glibc ([0-9]+(?:\.[0-9]+)*)", libc)
        floor = manifest["glibc_floor"]
        if floor and not m:
            raise CheckFailed(f"Cannot verify glibc on this system. The release needs glibc {floor} or newer.")
        if floor and tuple(map(int, m.group(1).split("."))) < tuple(map(int, floor.split("."))):
            raise CheckFailed(f"This system has glibc {m.group(1)}. The release engine needs glibc {floor} or newer. "
                              "To build the engine from source instead, run: ./crucible update --source-build")
        listing = self.library_list()
        floor = manifest["glibcxx_floor"]
        if floor:
            path = self.find_library("libstdc++.so.6", listing)
            if not path or b"GLIBCXX_" + floor.encode() + b"\0" not in path.read_bytes():
                raise CheckFailed(f"The release needs libstdc++ with GLIBCXX_{floor}. Install a newer libstdc++.")
        missing = [lib for lib in manifest["needs_extra"] if not self.find_library(lib, listing)]
        if missing:
            raise CheckFailed(f"These libraries are missing: {' '.join(missing)}. Install the packages that hold them "
                              "(the install page of your system lists them), then run this again.")

    def library_list(self):
        # Runner.out contains only the last 400 lines. A normal ldconfig cache can have thousands.
        for exe in (self.host.which("ldconfig"), "/sbin/ldconfig", "/usr/sbin/ldconfig"):
            if exe and os.path.exists(exe):
                log = io.BytesIO()
                result = self.host.runner.run([exe, "-p"], env=dict(self.env), log=log)
                if result.rc == 0:
                    return log.getvalue().decode(errors="replace")
        return ""

    def find_library(self, name, listing):
        hit = re.search(r"(?m)^\s*" + re.escape(name) + r"\s+\(.*?\) => (.+)$", listing)
        if hit and Path(hit[1]).is_file():
            return Path(hit[1])
        rocm_root = Path(self.host.env.get("ROCM_PATH") or self.host.rocm)
        dirs = [rocm_root / "lib", rocm_root / "lib64"]
        if not listing:
            dirs += [Path(p) for p in ("/usr/lib", "/usr/lib64", "/lib64", "/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu")]
        return next((d / name for d in dirs if (d / name).is_file()), None)

    # staging ----------------------------------------------------------------------------------------------------
    def clone(self, stage, tag, pinned):
        self.say(f"Getting the source of {tag} ...")
        res = self.host.runner.run(["git", "-c", "advice.detachedHead=false", "clone", "--quiet", "--branch", tag, "--",
                                    self.repo_url, str(stage)], env=self.env)
        if res.rc != 0:
            raise CheckFailed(f"git clone of {tag} failed. Check the network and try again.")
        got = self.git("rev-parse", f"refs/tags/{tag}^{{commit}}", cwd=stage).out.strip()
        if got != pinned:
            raise CheckFailed(f"The tag {tag} moved while the update ran (it was {pinned}, it is now {got}). "
                              "Run the update again.")
        head = self.git("rev-parse", "HEAD", cwd=stage).out.strip()
        if head != pinned:
            raise CheckFailed(f"The files that were checked out are not the commit of tag {tag} (a branch with the same name?). "
                              "Run the update again later.")
        if not (stage / "crucible").is_file():
            raise CheckFailed(f"The source of {tag} has no ./crucible command.")
        marker = self.real / ".git/crucible-install"
        text = marker.read_text() if marker.is_file() else f"installed by crucible update, tag {tag}\n"
        self.box.write_text(stage / ".git/crucible-install", text)

    def relation(self, stage, old_commit, target):
        """None when the update may go on, else the sentence that ends it with no change.

        The history of the live checkout is read into the staging clone (objects only; the live repository is not touched)."""
        res = self.host.runner.run(["git", "-c", "protocol.file.allow=always", "fetch", "--quiet", "--no-tags", str(self.real), "HEAD"],
                                   cwd=str(stage), env=self.env)
        if res.rc != 0 or self.git("cat-file", "-e", f"{old_commit}^{{commit}}", cwd=stage).rc != 0:
            raise CheckFailed("The history of this checkout could not be read, so the tool cannot tell how it relates to the release.")
        target_commit = self.git("rev-parse", "HEAD", cwd=stage).out.strip()
        if self.git("merge-base", "--is-ancestor", target_commit, old_commit, cwd=stage).rc == 0 and not self.args.tag:
            return f"This checkout is ahead of the newest release ({target}). Nothing to update."
        if self.git("merge-base", "--is-ancestor", old_commit, target_commit, cwd=stage).rc != 0:
            contains = self.git("tag", "--contains", old_commit, "--list", "v[0-9]*", cwd=stage).out.split()
            if not (self.args.tag and contains):
                raise CheckFailed("This checkout is not on a release line: it has commits that the release does not have.")
        return None

    def carry_list(self, stage, tag):
        """Top-level names of the live tree that are not in git. They move to the new tree at the swap."""
        old_tracked = top_level_names(self.git("ls-tree", "--name-only", "-z", "HEAD").out)
        new_tracked = top_level_names(self.git("ls-tree", "--name-only", "-z", "HEAD", cwd=stage).out)
        carry = sorted(n for n in os.listdir(self.real) if n not in old_tracked and n not in KEEP_OUT)
        clash = sorted(n for n in carry if n in new_tracked or (stage / n).exists() or os.sep in n or n in (".", ".."))
        if clash:
            raise CheckFailed(f"Release {tag} has files named {', '.join(clash)}, and you have your own files with the "
                              "same names. Move your files away, then run this again.")
        return carry

    def build(self, stage, work):
        """Source build install: make in the staging folder. The live tree and the running server are not touched."""
        h, say = self.host, self.say
        make = h.env.get("CRUCIBLE_MAKE") or h.which("make") or "make"
        use_plugin = self.s.entry is not None
        targets = ["crucible", f"build/lib/libcrucible_{self.s.family}.so"] if use_plugin else ["crucible"]
        argv = [make, f"-j{self.s.jobs}", *targets]
        if h.which("nice"):
            argv = ["nice", "-n", "19", *argv]
        if h.which("systemd-run") and service.manager_ok(h):
            argv = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=4G", *argv]
        env = dict(self.env)
        say("Building the engine from source in the staging folder with the ROCm 10.2+ compiler. "
            "The server keeps running.")
        with self.box.open_log(work / "build.log") as log:
            res = h.runner.run(argv, cwd=str(stage), env=env, log=log)
        srv_bin = stage / "build/crucible"
        eng_bin = stage / f"build/lib/libcrucible_{self.s.family}.so" if use_plugin else None
        if (
            res.rc != 0
            or srv_bin.is_symlink() or not srv_bin.is_file()
            or (eng_bin is not None and (eng_bin.is_symlink() or not eng_bin.is_file()))
        ):
            raise CheckFailed("The build of the new release failed. " + res.out[-300:].strip())

    def python_change(self, stage):
        """The path of the new requirements file when the Python packages must change, else None. It changes nothing."""
        new_req, old_req = stage / "requirements-cpu.txt", self.real / "requirements-cpu.txt"
        if not new_req.is_file() or not self.s.venv_python.exists():
            return None
        if old_req.is_file() and sha256_file(old_req) == sha256_file(new_req):
            return None
        return new_req

    def pip_freeze(self, work, venv_python=None):
        """The exact pins of the venv (lines name==version), with pip, setuptools and wheel (--all). Nothing is changed."""
        log_path = work / "freeze.txt"
        with self.box.open_log(log_path) as log:
            res = self.host.runner.run([str(venv_python or self.s.venv_python), "-m", "pip", "freeze", "--all",
                                        "--disable-pip-version-check"],
                                       cwd=str(self.real), env=dict(self.env), log=log)
        if res.rc != 0:
            raise CheckFailed("pip could not list the installed Python packages, so the update cannot undo a change to them: "
                              + res.out[-200:].strip())
        lines = log_path.read_text(errors="replace").splitlines()
        return "\n".join(sorted(ln.strip() for ln in lines if PIN_RE.match(ln.strip()))) + "\n"

    def pip_install(self, req, work, name):
        with self.box.open_log(work / name) as log:
            return self.host.runner.run([str(self.s.venv_python), "-m", "pip", "install", "-r", str(req)],
                                        cwd=str(work), env=dict(self.env), log=log)

    def pip_extra(self, freeze, venv_python):
        """The names of the installed packages that the record does not hold (the new requirements added them). Returns a
        list, or a string with the reason when pip cannot list the packages."""
        def norm(name):
            return re.sub(r"[-_.]+", "-", name.split("[")[0]).lower()
        want = {norm(ln.split("==")[0]) for ln in freeze.splitlines() if ln.strip()}
        work = self.real / ".crucible"
        self.box.unlink(work / "freeze.txt", missing_ok=True)
        try:
            now = self.pip_freeze(work, venv_python)
        except CheckFailed as exc:
            return str(exc)
        finally:
            self.box.unlink(work / "freeze.txt", missing_ok=True)
        return sorted({norm(ln.split("==")[0]) for ln in now.splitlines() if ln.strip()} - want)

    def pip_put_back(self, freeze, venv_python):
        """Install the recorded pins again (--no-deps: the list is complete). Returns "" or the reason it failed. On a
        failure the list stays in .crucible/update-pip-before.txt, so that the user can run the shown command."""
        if not freeze or not freeze.strip() or not Path(venv_python).exists():
            return ""
        path = self.real / PIP_BEFORE
        self.box.write_text(path, freeze)
        extra = self.pip_extra(freeze, venv_python)
        if isinstance(extra, str):
            return extra
        if extra:
            with self.box.open_log(path.with_suffix(".log")) as log:
                res = self.host.runner.run([str(venv_python), "-m", "pip", "uninstall", "--yes", *extra],
                                           cwd=str(self.real), env=dict(self.env), log=log)
            if res.rc != 0:
                return res.out[-200:].strip() or "pip could not remove the packages that the update added"
        with self.box.open_log(path.with_suffix(".log")) as log:
            res = self.host.runner.run([str(venv_python), "-m", "pip", "install", "--no-deps", "-r", str(path)],
                                       cwd=str(self.real), env=dict(self.env), log=log)
        if res.rc != 0:
            return res.out[-200:].strip() or "pip failed"
        self.box.unlink(path, missing_ok=True)
        self.box.unlink(path.with_suffix(".log"), missing_ok=True)
        return ""

    def confirm(self, shown, target, release_mode, python_changes=False):
        load = 120
        try:
            load = float(json.loads((self.s.work / "setup-state.json").read_text()).get("load_seconds") or load)
        except (OSError, ValueError, AttributeError):
            pass
        self.say(f"Ready: {target} is downloaded and checked. Your models and settings stay as they are.")
        if python_changes:
            self.say("The Python packages in .venv change after your yes. The update records the old versions and puts them "
                     "back if it rolls back.")
        answer = self.ask(f"Update {shown} to {target} now? The server stops for about {int(FLUSH_SECONDS + load)} s at most", "y")
        return answer.strip().lower() in ("y", "yes")

    # journal ----------------------------------------------------------------------------------------------------
    def write_journal(self, data):
        tmp = self.journal_path.with_name(self.journal_path.name + ".tmp")
        with self.box.open_out(tmp, "w") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        self.box.replace(tmp, self.journal_path)
        fd = os.open(self.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def read_journal(self):
        try:
            data = json.loads(self.journal_path.read_text())
            ok = (isinstance(data, dict) and data.get("format") == 1 and data.get("dir") == str(self.real)
                  and isinstance(data.get("work"), str) and isinstance(data.get("carry"), list)
                  and isinstance(data.get("ident"), list) and len(data["ident"]) == 2
                  and data.get("mode") in MODES
                  and all(isinstance(n, str) and n and os.sep not in n and n not in (".", "..") for n in data["carry"])
                  and isinstance(data.get("files"), dict) and isinstance(data.get("pip_freeze"), (str, type(None))))
            work = Path(data["work"]) if ok else None
            if not ok or work.parent != self.parent or not work.name.startswith(WORK_PREFIX.format(name=self.name)):
                raise ValueError("bad fields")
        except (OSError, ValueError, KeyError):
            raise CheckFailed(f"The update journal {self.journal_path} cannot be read, so the tool cannot tell how to undo "
                              "an earlier update. Look at the folders next to the install folder, "
                              "or install again with the installer.") from None
        return data

    # recovery and rollback --------------------------------------------------------------------------------------
    def recover(self):
        """None when no earlier update was cut. Else put the old release back and return the exit code."""
        if not self.journal_path.exists():
            return None
        j = self.read_journal()
        self.say("An earlier update was stopped before it finished. Putting the old release back first.")
        ok = self.restore(j, hold=None)
        if ok:
            self.say("The old release runs again. To try the update again, run: ./crucible update")
            return EXIT_ROLLED_BACK
        return EXIT_ROLLBACK_FAILED

    def clean_stale(self):
        prefix = WORK_PREFIX.format(name=self.name)
        for p in self.parent.iterdir():
            if p.name.startswith(prefix) and p.is_dir() and not p.is_symlink() and p.stat().st_uid == os.getuid():
                self.box.rmtree(p, ignore_errors=True)

    def restore(self, j, hold):
        """Put the old tree, the old unit and the old files back, and start the old release as it was. Returns True when it runs.

        HOLD is the tag to hold (a new release that failed), or None."""
        host, say = self.host, self.say
        stage = Path(j["work"]) / "new"
        try:
            self.stop_all(j)
            heal_swap(self.real, stage, self.box)
            old_root, new_root = self.roots(j, stage)
            for name in j["carry"]:
                if not (old_root / name).exists() and not (old_root / name).is_symlink() and (new_root / name).exists():
                    self.box.rename(new_root / name, old_root / name)
                elif not (old_root / name).exists() and (new_root / name).is_symlink():
                    self.box.rename(new_root / name, old_root / name)
            if old_root != self.real:
                swap_dirs(self.real, stage, self.box)
            self.restore_files(j)
            pip_error = self.restore_pip(j)
            if hold:
                self.box.write_text(self.real / HOLD, hold + "\n")
        except (OSError, RestoreFailed, CheckFailed) as exc:
            say(f"The old release could not be put back: {exc}. The journal {self.journal_path} stays. "
                "Run ./crucible update again to try again.")
            return False
        s = settings_mod.build(self.real, host)
        if pip_error:
            say(f"The old Python packages could not be put back ({pip_error}). To put them back, run: "
                f"{self.real}/.venv/bin/python -m pip install --no-deps -r {self.real}/{PIP_BEFORE}")
        running = self.start_old(j, s)
        self.box.unlink(self.journal_path, missing_ok=True)
        self.box.rmtree(j["work"], ignore_errors=True)
        if not running:
            say("The old release is back, but the server does not run. See: ./crucible service status")
            if j["mode"].startswith("service"):
                service.status(host, s)
            return False
        return True

    def roots(self, j, stage):
        """(old tree, new tree) by identity: the old tree is the folder that has the recorded inode."""
        want = j["ident"]
        for p, other in ((self.real, stage), (stage, self.real)):
            if p.exists() and _ident(p) == want:
                return p, other
        raise RestoreFailed("the old tree was not found")

    def stop_all(self, j):
        host = self.host
        if j["mode"].startswith("service") or service.installed(host):
            service._ctl(host, "stop", service.UNIT)
            service._ctl(host, "reset-failed", service.UNIT)
        if j["mode"] == "kiln-active":
            service._ctl(host, "stop", service.KILN_UNIT)
        pid = self.pid()
        if pid is not None and host.runner.alive(pid):
            host.runner.terminate(pid)

    def pid(self):
        try:
            return int((self.real / ".crucible/server.pid").read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def restore_files(self, j):
        for rel, (text, mode) in j["files"].items():
            path = rel_path(self.real, rel)
            if text is None:
                continue
            if path.is_file() and path.read_text() == text and (path.stat().st_mode & 0o7777) == mode:
                continue
            self.box.write_text(path, text, mode=mode)
        unit = j.get("unit")
        if unit and unit.get("text") is not None:
            path = service.unit_path(self.host)
            if not path.is_file() or path.read_text() != unit["text"]:
                self.box.write_text(path, unit["text"], mode=0o644)
            service._ctl(self.host, "daemon-reload")

    def restore_pip(self, j):
        """Put the Python packages of the old release back (the pins that the journal holds). Returns "" or the reason."""
        return self.pip_put_back(j.get("pip_freeze"), settings_mod.build(self.real, self.host).venv_python)

    def start_old(self, j, s):
        mode = j["mode"]
        if mode == "service-active":
            return service.start(self.host, s, restart=True) == 0
        if mode == "kiln-active":
            return service.start_kiln(self.host, s, restart=True) == 0
        if mode == "pidfile":
            return self.run_new("start", echo=True).rc == 0
        return True

    # quiesce, swap, start, commit -------------------------------------------------------------------------------
    def detect_mode(self):
        """kiln-active: Kiln's unit runs the engine (crucible-server.service, when installed, stays as it is: disabled).
        Then the Crucible service, then a ./crucible start server. kiln-stopped: only the Kiln unit exists."""
        host = self.host
        if service.active(host, service.KILN_UNIT):
            return "kiln-active"
        if service.installed(host):
            res = service._ctl(host, "is-active", service.UNIT)
            return "service-active" if res.rc == 0 and res.out.strip().splitlines()[-1:] == ["active"] else "service-stopped"
        pid = self.pid()
        if pid is not None and host.runner.alive(pid):
            return "pidfile"
        return "kiln-stopped" if service.installed(host, service.KILN_UNIT) else "none"

    def snapshot_files(self):
        out = {}
        for rel in (".crucible/serve.sh", ".crucible/config.json"):
            p = self.real / rel
            try:
                out[rel] = [p.read_text(), p.stat().st_mode & 0o7777]
            except OSError:
                out[rel] = [None, 0]
        return out

    def swap_in(self, work, stage, carry, target, shown, pip_req=None, release_mode=True):
        host, say = self.host, self.say
        mode = self.detect_mode()
        unit = None
        if mode.startswith("service"):
            try:
                unit = {"text": service.unit_path(host).read_text()}
            except OSError:
                unit = {"text": None}
        freeze = self.pip_freeze(work) if pip_req is not None else None
        j = {"format": 1, "dir": str(self.real), "work": str(work), "ident": _ident(self.real), "carry": carry,
             "mode": mode, "files": self.snapshot_files(), "unit": unit, "from": shown, "to": target, "pip_freeze": freeze}
        self.write_journal(j)
        old_term = None
        try:
            old_term = signal.signal(signal.SIGTERM, _raise_interrupt)
        except (ValueError, OSError):
            pass
        reason = ""
        try:
            try:
                if pip_req is not None:
                    say("The Python requirements changed. Installing them in .venv ...")
                    res = self.pip_install(pip_req, work, "pip.log")
                    crash_point("pipped")
                    if res.rc != 0:
                        back = self.pip_put_back(freeze, self.s.venv_python)
                        self.box.unlink(self.journal_path, missing_ok=True)
                        raise CheckFailed("pip could not install the new requirements: " + res.out[-200:].strip()
                                          + (f" The old packages could not be put back either: {back}" if back else ""))
                if mode == "kiln-active":
                    say(f"Stopping {service.KILN_UNIT} (Kiln runs this engine). The update starts it again.")
                    if service._ctl(host, "stop", service.KILN_UNIT).rc != 0:
                        self.box.unlink(self.journal_path, missing_ok=True)
                        raise CheckFailed(f"{service.KILN_UNIT} did not stop. Look at: systemctl --user status {service.KILN_UNIT}")
                elif mode in ("service-active", "pidfile"):
                    code = (service.stop(host, self.s) if mode == "service-active" else steps.stop_pidfile(host, self.s))
                    if code != 0:
                        self.box.unlink(self.journal_path, missing_ok=True)
                        raise CheckFailed("The server did not stop. Wait a minute, or look at ./crucible service status.")
                crash_point("stopped")
                for i, name in enumerate(carry, 1):
                    self.box.rename(self.real / name, stage / name)
                    crash_point(f"carry:{i}")
                crash_point("carried")
                swap_dirs(self.real, stage)
                crash_point("swapped")
                reason = self.start_new(mode, target, release_mode=release_mode)
                if not reason:
                    crash_point("started")
                    return self.commit(work, j, target)
            except CheckFailed:
                raise
            except Exception as exc:  # noqa: BLE001 - every failure after the stop must put the old release back
                reason = f"The update failed: {type(exc).__name__}: {exc}"
            except KeyboardInterrupt:
                reason = "The update was stopped."
        finally:
            if old_term is not None:
                try:
                    signal.signal(signal.SIGTERM, old_term)
                except (ValueError, OSError):
                    pass
        say(reason)
        say(f"Going back to {shown} ...")
        ok = self.restore(j, hold=target)
        if ok:
            say(f"The update to {target} was rolled back. {shown} runs again. "
                f"{target} stays on hold until a newer release exists; to try it anyway, run: ./crucible update --tag {target}")
            say(f"If your shell was inside {self.real}, it still sits in the old folder. Run: cd {self.real}")
            return EXIT_ROLLED_BACK
        say("The rollback failed. Look at: ./crucible service status    and: ./crucible service logs")
        return EXIT_ROLLBACK_FAILED

    def start_new(self, mode, target, release_mode=True):
        """Refresh the unit with the new code, start the server and prove it. Returns "" or the sentence that says what failed."""
        host = self.host
        self.s = settings_mod.build(self.real, host)
        base = self.s.base_url
        refreshed_serve = False
        if mode.startswith("service") and service.installed(host, service.KILN_UNIT):
            # service install refuses next to Kiln's unit; the unit file names only paths that the swap keeps.
            self.say(f"The unit {service.UNIT} stays as it was ({service.KILN_UNIT} exists).")
        elif mode.startswith("service"):
            res = self.run_new("service", "install", "--no-start")
            if res.rc != 0:
                return "The new release could not write its service unit (service install failed): " + res.out[-200:].strip()
            refreshed_serve = True
        serve_path = self.real / ".crucible/serve.sh"
        if not refreshed_serve and self.s.entry is not None and not serve_path.is_symlink() and serve_path.is_file() and (self.real / ".crucible/config.json").is_file():
            # Keep serve.sh aligned with plugin vs standalone layout in non-service and Kiln modes.
            self.box.write_text(serve_path, launch.serve_script(self.s, self.s.launch_python, is_plugin_bundle=None), executable=True)
        crash_point("refreshed")
        if mode == "service-active":
            if service.start(host, self.s, restart=True) != 0:
                return f"The service did not start with {target}, or /health did not answer 200."
        elif mode == "kiln-active":
            if service.start_kiln(host, self.s, restart=True) != 0:
                return f"{service.KILN_UNIT} did not start with {target}, or /health did not answer 200."
            base = service.kiln_base_url(host, self.s)
        elif mode == "pidfile":
            if self.run_new("start", echo=True).rc != 0:
                return f"The server did not start with {target}."
        else:
            return ""
        res = host.http.chat_stream(f"{base}/v1/chat/completions", dict(SMOKE), key_file=self.s.api_key_file)
        if not res.get("ok"):
            return f"The test request got no token with {target}: {res.get('error', '')}"
        return ""

    def commit(self, work, j, target):
        self.box.unlink(self.real / HOLD, missing_ok=True)
        self.box.unlink(self.journal_path, missing_ok=True)
        self.box.rmtree(work, ignore_errors=True)
        mode = j["mode"]
        self.say(f"Updated Crucible {j['from']} to {target}.")
        self.say(f"If your shell was inside {self.real}, it still sits in the old folder. Run: cd {self.real}")
        if mode == "kiln-active":
            self.say(f"The engine in {service.KILN_UNIT} (Kiln) runs the new release and answered a test request.")
        elif mode == "kiln-stopped":
            self.say(f"{service.KILN_UNIT} (Kiln) was not running, so it was not started. Start it with: kiln switch crucible")
        elif mode in ("service-active", "pidfile"):
            self.say("The server runs the new release and answered a test request.")
        else:
            self.say("The server was not running, so it was not started. Start it with: ./crucible start")
        return EXIT_OK


def in_timer_unit(host):
    """True when the update timer's unit runs this process: the last part of a cgroup path in /proc/self/cgroup is exactly
    TIMER_UNIT. A timer from the old template runs `update --yes` with no --unattended. When the file cannot be read or
    holds no cgroup path, the answer is True too: a skipped update costs less than a wrong restart of the Kiln unit."""
    try:
        text = (Path(host.proc) / "self/cgroup").read_text()
    except (OSError, UnicodeDecodeError):
        return True
    paths = [line.split(":", 2)[2] for line in text.splitlines() if line.count(":") >= 2]
    if not any(p.startswith("/") for p in paths):
        return True
    return any(p.split("/")[-1] == TIMER_UNIT for p in paths)


def _safe_member_name(name):
    return (
        isinstance(name, str)
        and bool(name)
        and name not in (".", "..")
        and "/" not in name
        and "\\" not in name
        and "\0" not in name
    )


def _safe_install_dest(build, dest):
    """Validate that DEST is a non-symlink path strictly inside BUILD with no symlinked ancestors under BUILD."""
    build_real = Path(os.path.realpath(build))
    p = Path(dest)
    if not p.is_absolute():
        p = build_real / p
    if ".." in p.parts:
        raise CheckFailed(f"Invalid release install destination: {dest}")
    try:
        rel = p.relative_to(build)
    except ValueError:
        try:
            rel = p.relative_to(build_real)
        except ValueError:
            raise CheckFailed(f"Release install destination leaves build/: {dest}") from None
    if not rel.parts:
        raise CheckFailed(f"Invalid release install destination: {dest}")
    cur = build
    for part in rel.parts:
        if not _safe_member_name(part):
            raise CheckFailed(f"Invalid release install destination: {dest}")
        cur = cur / part
        if cur.is_symlink():
            raise CheckFailed(f"Linked release install destination: {cur}")
    return build / rel


def rel_path(root, rel):
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise RestoreFailed("a bad path in the journal")
    return Path(root) / p


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


ROLLBACK_MESSAGE = ("There is no --rollback. When a new release does not start, the update rolls back by itself and the old "
                    "release runs again. To go back to an older release, name it: ./crucible update --tag vX.Y.Z "
                    "(the release is pinned and checked like a new one, and it rolls back by itself if it does not start). "
                    "Nothing was changed.")


def run_update(host, repo, args, ask):
    if getattr(args, "rollback", False):
        host.out(ROLLBACK_MESSAGE)
        return EXIT_USAGE
    try:
        return Update(host, repo, args, ask).run()
    except Usage as exc:
        host.out(str(exc))
        return EXIT_USAGE


# uninstall -----------------------------------------------------------------------------------------------------------
def _size(path):
    total = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        for n in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, n)).st_size
            except OSError:
                pass
    return f"{total / 1e9:.1f} GB" if total >= 1e8 else f"{total / 1e6:.0f} MB"


def _within(child, parent):
    child, parent = os.path.realpath(child), os.path.realpath(parent)
    return child != parent and child.startswith(parent + os.sep)


def _keep_names(real, items):
    """(names, problem). NAMES: the top-level names of REAL that hold an item to keep, found by real path (a link, or a
    models folder that is the install folder itself, does not hide an item). PROBLEM: a sentence when an item cannot be
    kept because it is the install folder or holds it."""
    real_s = os.path.realpath(real)
    names = set()
    for item in items:
        rp = os.path.realpath(item)
        if rp == real_s or real_s.startswith(rp + os.sep):
            return set(), f"{item} is the install folder or holds it, so it cannot be kept."
        if rp.startswith(real_s + os.sep):
            names.add(rp[len(real_s) + 1:].split(os.sep)[0])
    return names, None


def run_uninstall(host, repo, args, ask):
    say = host.out
    real = Path(os.path.realpath(repo))
    home = Path(os.path.realpath(host.home))
    if not ((real / ".git/crucible-install").is_file() and (real / "crucible").is_file()):
        say(f"{real} is not an install that the installer made, so uninstall leaves it alone.")
        return EXIT_USAGE
    real_s = str(real)
    if (real == home or real == Path("/") or home.is_relative_to(real)
            or any(real_s == p or real_s.startswith(p + "/") for p in SYSTEM_PREFIXES)):
        say(f"Refusing to remove {real}: it is a system folder or your home folder.")
        return EXIT_USAGE
    if not args.yes and ask is None:
        say("Uninstall asks one question, and no terminal is attached. Add --yes.")
        return EXIT_USAGE
    up = Update(host, real, args, ask)
    if up.box is None:
        say(f"{real} is inside a system folder. Uninstall does not remove files there. Nothing was removed.")
        return EXIT_FAILED
    try:
        lock = os.open(up.parent, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as exc:
        say(f"Cannot open {up.parent}: {exc}. Nothing was removed.")
        return EXIT_FAILED
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            say("An update is running. Nothing was removed.")
            return EXIT_FAILED
        try:
            code = up.recover()
        except CheckFailed as exc:
            say(f"{exc} Nothing was removed.")
            return EXIT_FAILED
        if code == EXIT_ROLLBACK_FAILED:
            say("Nothing was removed.")
            return EXIT_FAILED
        return _uninstall(host, real, home, args, ask, up.box)
    finally:
        os.close(lock)


def _uninstall(host, real, home, args, ask, box):
    say = host.out
    s = settings_mod.build(real, host)
    remove_models = args.remove_models
    extra_roots = [home]
    try:
        extra_roots.append(Sandbox([s.models_dir]).roots[0])
    except ValueError:
        pass
    box = Sandbox(list(box.roots) + [str(r) for r in extra_roots])
    pack_dirs = [Path(s.models_dir) / p.folder for p in packs.PACKS.values()]
    pack_dirs = [p for p in pack_dirs if p.exists() or p.is_symlink()]
    state = Path(s.state_dir) if s.state_dir else None
    state_ok = state is not None and (state.exists() or state.is_symlink())
    # --remove-models removes a state folder only when setup made it and it holds only engine files (including kv_pages_v1).
    state_owned = state_ok and settings_mod.state_owned(real, state)
    state_why = _state_remove_problem(home, real, state, check_owned=False) if state_owned else None
    if state_why:
        state_owned = False
    models = Path(s.models_dir)
    removable = pack_dirs + ([state] if state_owned else [])
    foreign_state = [state] if state_ok and not state_owned else []
    # What stays. Without --remove-models: the packs, the models folder when it is inside the install folder, and the state
    # folder. With it: only a state folder that setup did not make.
    keep_items = foreign_state if remove_models else pack_dirs + ([models] if _within(models, real) else []) + ([state] if state_ok else [])
    keep_names, problem = _keep_names(real, keep_items)
    if problem:
        say(f"{problem} Nothing was removed. Move it out of the install folder, then run this again.")
        return EXIT_FAILED
    unit_there = service.installed(host)
    say("Uninstall plan:")
    say(f"  Remove:  {real} ({_size(real)})")
    if unit_there:
        say(f"  Remove:  the service {service.UNIT}")
    private = real / ".crucible" / rocm.PRIVATE_DIR
    if private.is_dir() and not private.is_symlink():
        say(f"  Remove:  the private ROCm runtime {private} ({_size(private)}; inside the install folder)")
    for p in removable:
        verb = "Remove: " if remove_models else "Keep:   "
        extra = "" if remove_models else "; add --remove-models to remove it"
        say(f"  {verb} {p} ({_size(p)}){extra}")
    for p in foreign_state:
        say(f"  Keep:    {p} ({state_why or 'setup did not make this folder, so it is never removed'})")
    key = s.api_key_file
    if key is not None and Path(key).exists():
        say(f"  Keep:    {key} (the API key)")
    if s.entry is not None and s.model_path and Path(s.model_path).is_dir():
        say(f"  Keep:    the model files in the Hugging Face cache {s.model_folder} (other programs can use them): {s.model_path}")
    say("  Keep:    the install log of the installer")
    if not args.yes:
        answer = ask("Remove these now?", "n")
        if answer.strip().lower() not in ("y", "yes"):
            say("Nothing was removed.")
            return EXIT_OK
    if unit_there:
        res = service._ctl(host, "stop", service.UNIT)
        if res.rc != 0 and service._ctl(host, "is-active", service.UNIT).rc == 0:
            say("The service did not stop. Nothing was removed. Look at: ./crucible service status")
            return EXIT_FAILED
        service.uninstall(host, s)
    else:
        if (real / ".crucible/server.pid").exists() and steps.stop_pidfile(host, s) != 0:
            say("The server did not stop. Nothing was removed. Wait a minute, then run this again.")
            return EXIT_FAILED
    removed_outside = []
    kept = set(keep_names)
    if remove_models:
        for p in removable:
            if p == state:
                if _drop_state(home, real, state, say):
                    removed_outside.append(p)
                elif _within(state, real):
                    extra, _ = _keep_names(real, [state])
                    kept.update(extra)
                continue
            _drop(box, p, say)
            removed_outside.append(p)
        if models.is_dir() and not models.is_symlink() and not any(models.iterdir()) and _within(models, real):
            box.rmdir(models)
    entries = sorted(os.listdir(real), key=lambda n: (n in ("crucible", ".git"), n))
    for n in entries:
        if n in kept:
            continue
        _drop(box, real / n, say)
    if kept:
        say(f"Removed the install. Kept inside {real}: {', '.join(sorted(kept))}.")
    else:
        try:
            box.rmdir(real)
        except OSError:
            pass
        say(f"Removed {real}.")
    for p in removed_outside:
        say(f"Removed {p}.")
    say("The systemd linger setting stays on. To turn it off: loginctl disable-linger")
    return EXIT_OK


def _state_remove_problem(home, repo, state, check_owned=True):
    """Reason not to remove STATE (ownership, state root contents, and kv_pages_v1 contents), or None."""
    why = None if (not check_owned or settings_mod.state_owned(repo, state)) else "setup did not make this folder"
    why = why or settings_mod.state_dir_problem(home, repo, state, look_inside=True)
    paged_dir = Path(state) / state_root.PAGED_DIR
    if not why and os.path.lexists(paged_dir):
        why = state_root.paged_dir_problem(paged_dir)
    return why


def _drop_state(home, repo, state, say):
    """Remove the state folder that setup made (inside or outside the home folder): only the names that the engine writes
    there, then the empty folder. Never its parent folder. The check runs again first, so a file that came after the plan
    (or a link, or a parent that other users can now write) keeps the folder. True when the folder is gone."""
    why = _state_remove_problem(home, repo, state)
    if why:
        say(f"Not removed: {state} ({why}). Remove it yourself if you want.")
        return False
    try:
        box = Sandbox([state])
        for name in sorted(os.listdir(state)):
            if name in (state_root.LEDGER, state_root.PAGED_DIR) or state_root.IDENTITY.match(name):
                box.rmtree(Path(state) / name)
        box.rmdir(state)
    except (OSError, ValueError, OutsideRoots) as exc:
        say(f"Not removed: {state} ({exc}). Remove it yourself if you want.")
        return False
    return True


def _drop(box, path, say):
    """Remove a file, a link or a folder through the sandbox. A path outside its roots is reported and left."""
    try:
        box.rmtree(path)
    except OutsideRoots:
        say(f"Not removed: {path} is outside the folders that this tool may change. Remove it yourself if you want.")
