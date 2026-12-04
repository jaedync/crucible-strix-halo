"""v0.41.0 release notes: the "## v0.41.0 (2026-12-04)" section is in the house style of v0.40.0 (an intro, topic
sections). v0.41.0 folds public issue 17 (an explicit state folder with a YaRN context) and thanks its reporter,
streamlines Linux onboarding across distros with docs/WHY_CRUCIBLE.md, keeps the two long-prompt resume improvements,
adds sparse attention and batched residual projection speedups, fixes constrained sampling, adds opt-in BF16 recurrent
state storage, runtime addons, and a modular CMake/Ninja build, and refreshes all README benchmark blocks."""

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "CHANGELOG.md").read_text()
HEAD = "## v0.41.0 (2026-12-04)"
# sha256 of the v0.40.0 section (from "## v0.40.0 " to the next "## "): the private and the public CHANGELOG of v0.40.0.
V0400_SHA256 = "e6acf766f53b1faa44f77f352e9faa39af71dc4ed684c76c9ecfca0f2dd8c98c"


def _section(head: str = HEAD) -> str:
    start = TEXT.index(f"{head}\n")
    return TEXT[start : TEXT.index("\n## ", start + 1)]


def _flat(text: str) -> str:
    return " ".join(text.split())


def _topic(head: str) -> str:
    return _flat(_section().split(f"### {head}\n", 1)[1].split("\n### ", 1)[0])


def test_v0410_is_the_newest_release_above_v0400() -> None:
    heads = [line for line in TEXT.splitlines() if line.startswith("## ")]
    releases = [line for line in heads if line != "## Unreleased"]
    assert heads[: len(heads) - len(releases)] in ([], ["## Unreleased"])
    idx = releases.index(HEAD)
    assert releases[idx : idx + 3] == [HEAD, "## v0.40.0 (2026-11-28)", "## v0.39.0 (2026-11-26)"]


def test_the_v0400_section_equals_the_v0400_release_notes() -> None:
    start = TEXT.index("## v0.40.0 ")
    section = TEXT[start : TEXT.index("\n## ", start + 1)]
    assert hashlib.sha256(section.encode()).hexdigest() == V0400_SHA256


def test_the_section_has_an_intro_and_the_topic_sections() -> None:
    section = _section()
    assert section.startswith(f"{HEAD}\n\nRelease v0.41.0 ")
    assert re.findall(r"^### (.+)$", section, re.M) == ["Setup and install", "Engine and build", "README"]


def test_the_intro_names_issue_17_linux_onboarding_and_engine_work() -> None:
    intro = _flat(_section().split("\n\n", 2)[1])
    for words in ("state folder", "YaRN", "Linux", "README"):
        assert words in intro, words


def test_the_setup_lines_name_issue_17_onboarding_and_why_crucible() -> None:
    text = _topic("Setup and install")
    for words in ("`--state-dir`", "262,144 tokens a session (YaRN)", "install.sh", "before it downloads anything",
                  "`--no-state-dir`", "Thanks to @ilikenwf for the report.", "Arch", "Ubuntu", "Fedora", "Bazzite",
                  "docs/WHY_CRUCIBLE.md"):
        assert words in text, words


def test_the_engine_lines_name_resume_kernels_sampling_and_modular_build() -> None:
    text = _topic("Engine and build")
    for words in ("follow-up turn of a long conversation", "130K", "4 sessions", "21.8 s",
                  "default settings of `./crucible start`", "output bytes do not change",
                  "262,144 tokens", "Constrained sampling", "CRUCIBLE_GDN_STATE_BF16=1", "CMake"):
        assert words in text, words


def test_the_readme_lines_correct_v0400_and_refresh_all_blocks() -> None:
    text = _topic("README")
    for words in ("Correction to the v0.40.0 notes", "only the 2 charts by context length", "chart by release",
                  "65.2 tok/s", "68.3 tok/s", "speed table", "charts by context length",
                  "long-context table", "measured numbers of this release"):
        assert words in text, words


def test_no_hy4_and_no_team_labels_and_no_exact_output_headline() -> None:
    section = _section()
    assert not re.search(r"hy4|hunyuan", section, re.I)
    for word in ("review", "owner", "desk", "coordinator", "RED", "wip/", "Kiln", "train", "item", "night", "soak",
                 "scoreboard", "lease", "gate", "gpu-run", "warden", "SplitAtCapture", "SharedFrontierCopy", "P1", "ABAB",
                 "row 6", "row 7"):
        assert not re.search(rf"\b{re.escape(word)}\b", section), word
    assert "\u2014" not in section
    for head in re.findall(r"^#+ .+$", section, re.M):
        assert "exact output" not in head.lower(), head


def test_each_bullet_is_one_change_of_a_few_lines_and_each_line_fits() -> None:
    bullets = re.split(r"\n(?=- )", _section())[1:]
    assert len(bullets) >= 8
    for bullet in bullets:
        body = bullet.split("\n\n", 1)[0]
        assert len(body.splitlines()) <= 4, body
    for line in _section().splitlines():
        assert len(line) <= 120, line
