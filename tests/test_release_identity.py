"""Tests that a release server names its commit: the build passes it, the packager and the smoke check require it."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import release_identity  # noqa: E402

BUILD = ROOT / "tools/build_release_server.sh"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def identity(**changes):
    return {"object": "crucible.identity", "schema_version": 1, "version": "9.9.9", "commit": COMMIT,
            "weights": {"manifest_sha256": "f" * 64}, **changes}


class CheckIdentityTest(unittest.TestCase):
    def refused(self, why, **changes):
        with self.assertRaisesRegex(release_identity.IdentityError, why):
            release_identity.check(identity(**changes), "9.9.9", COMMIT)

    def test_the_identity_of_a_release_passes(self):
        release_identity.check(identity(), "9.9.9", COMMIT)

    def test_a_missing_commit_is_refused(self):
        self.refused("commit", commit=None)
        without = {key: value for key, value in identity().items() if key != "commit"}
        with self.assertRaisesRegex(release_identity.IdentityError, "commit"):
            release_identity.check(without, "9.9.9", COMMIT)

    def test_another_commit_or_a_short_one_is_refused(self):
        self.refused("commit", commit="b" * 40)
        self.refused("commit", commit=COMMIT[:9])

    def test_expected_commit_must_be_40_lowercase_hex(self):
        release_identity.check(identity(commit=COMMIT), "9.9.9", COMMIT)
        for bad in (COMMIT[:9], "A" * 40, "g" * 40, COMMIT + "\n", "", None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(release_identity.IdentityError, "commit"):
                    release_identity.check(identity(commit=bad), "9.9.9", bad)

    def test_the_other_fields_are_checked(self):
        self.refused("object", object="other")
        self.refused("schema_version", schema_version=2)
        self.refused("version", version="9.9.8")
        self.refused("manifest_sha256", weights={"manifest_sha256": None})
        self.refused("manifest_sha256", weights=None)

    def test_a_home_path_is_refused(self):
        self.refused("path", model={"id": "/" + "home/someone/model"})


class BuildServerTest(unittest.TestCase):
    def run_it(self, *args, **env):
        return subprocess.run(["bash", str(BUILD), *args], cwd=ROOT, capture_output=True, text=True,
                              env={**os.environ, "CONTAINER_RUNTIME": "podman", **env})

    def test_the_dry_run_passes_the_commit_of_head(self):
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        r = self.run_it("--dry-run", CRUCIBLE_GIT_SHA="f" * 40)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"-e CRUCIBLE_GIT_SHA={head} ", r.stdout)
        self.assertIn("CRUCIBLE_STATIC_CODECS=1", r.stdout)

    def test_bad_arguments_are_refused(self):
        for args in (("--jobs", "0"), ("--jobs",), ("--other",)):
            self.assertEqual(self.run_it(*args, "--dry-run").returncode, 2, args)

    def test_make_release_engine_passes_the_commit(self):
        release = subprocess.run(["make", "-n", "release-engine"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(release.returncode, 0, release.stderr)
        self.assertIn("bash tools/build_release_server.sh --out build/crucible", release.stdout)
        self.assertLess(release.stdout.index("git status --porcelain"), release.stdout.index("build_release_server.sh"))
        env = {key: value for key, value in os.environ.items() if key != "CRUCIBLE_GIT_SHA"}
        local = subprocess.run(["make", "-n", "crucible"], cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertNotIn("CRUCIBLE_GIT_SHA", local.stdout)
        self.assertIn("--locked", local.stdout)

    def test_the_source_image_passes_the_commit(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        self.assertIn("git rev-parse HEAD > .source-commit", dockerfile)
        self.assertIn('CRUCIBLE_GIT_SHA="$(cat .source-commit)" CRUCIBLE_STATIC_CODECS=1 cargo build', dockerfile)


if __name__ == "__main__":
    unittest.main()
