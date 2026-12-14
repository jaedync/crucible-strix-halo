"""VERSION file, engine/cli/version.h, install.sh pin, and Dockerfile tag consistency."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_version_file_is_plain_numbers_without_v():
    text = (ROOT / "VERSION").read_text()
    assert re.fullmatch(r"0\.\d+\.\d+\n?", text), text


def test_engine_version_header_matches_the_version_file():
    header = (ROOT / "engine/cli/version.h").read_text()
    default = re.search(r'#define ENGINE_BUILD_VERSION "([^"]+)"', header)
    assert default and default.group(1) == (ROOT / "VERSION").read_text().strip()


def test_the_engine_build_gets_no_version_flag():
    # A compiler flag reaches the device compile and the part cache keys (tools/devsplit.py).
    assert "ENGINE_BUILD_VERSION" not in (ROOT / "Makefile").read_text()


def test_the_version_files_and_the_installer_pin_name_one_release():
    # A release ships VERSION, the engine --version text, the installer pin and the Docker tag from one number.
    number = (ROOT / "VERSION").read_text().strip()
    header = (ROOT / "engine/cli/version.h").read_text()
    assert f'#define ENGINE_BUILD_VERSION "{number}"' in header
    assert f'PIN_TAG="v{number}"' in (ROOT / "install.sh").read_text()
    assert f"ARG CRUCIBLE_VERSION=v{number}" in (ROOT / "Dockerfile").read_text()


def test_the_version_file_is_not_older_than_the_newest_release_tag():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tags = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", "v*"], capture_output=True,
                          text=True).stdout.split()
    releases = [tuple(map(int, t[1:].split("."))) for t in tags if re.fullmatch(r"v\d+\.\d+\.\d+", t)]
    if not releases:
        pytest.skip("no release tags in this checkout")
    if subprocess.run(["git", "-C", str(ROOT), "tag", "--points-at", "HEAD", "--list", "v*"],
                      capture_output=True, text=True).stdout.strip():
        pytest.skip("a release checkout")
    newest = max(releases)
    version = (ROOT / "VERSION").read_text().strip()
    assert tuple(map(int, version.split("."))) >= newest, \
        f"VERSION is {version}, the newest release is v{'.'.join(map(str, newest))}"


def test_bundled_plugin_families_match_across_release_bundle_and_installer():
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    import release_engine
    from crucible_cli import bundle

    expected = ("deepseekv41", "flashnext", "glm5next", "inkling2", "qwen4")
    assert release_engine.FAMILIES == expected
    assert bundle.FAMILIES == expected
    joined = ", ".join(f'"{family}"' for family in expected)
    assert f"FAMILIES = ({joined})" in (ROOT / "install.sh").read_text()
