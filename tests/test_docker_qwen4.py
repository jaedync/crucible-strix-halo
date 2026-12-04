"""The Docker image builds the Qwen4 engine next to the Flash-Next engine, so the server can select
build/engine/crucible-qwen4 for a Qwen4-35B-A3B checkpoint in the container (docs/QWEN4.md), and the Docker guide says
so. The Qwen4 engine comes from the CMake/Ninja modular build, as the release binary does: the single-TU
`make qwen4-engine` binary faults on the first prefill of a Qwen4 EXL3 checkpoint."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_step(dockerfile):
    """The RUN step that runs make, with its continuation lines joined."""
    joined = re.sub(r"\\\n", " ", dockerfile)
    step = re.search(r"^RUN make .*$", joined, re.M)
    assert step, "Dockerfile has no make step"
    return step.group(0)


def test_the_docker_build_makes_the_flash_next_engine():
    step = build_step((ROOT / "Dockerfile").read_text())
    assert re.search(r"\bmake\b[^&]*\bengine\b", step)
    assert "qwen4-engine" not in step


def test_the_docker_build_makes_the_modular_qwen4_engine():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert re.search(r"apt-get install [^\n]*\bcmake\b", dockerfile)
    assert re.search(r"apt-get install [^\n]*\bninja-build\b", dockerfile)
    step = build_step(dockerfile)
    assert re.search(r"cmake -S \. -B (\S+) -G Ninja\b[^&]*-DQWEN4_MODEL_TARGET=ON", step)
    assert re.search(r"ninja -C \S+[^&]* crucible_qwen4\b", step)
    assert re.search(r"cp \S+/bin/crucible-qwen4 build/engine/crucible-qwen4\b", step)


def test_the_docker_guide_names_the_qwen4_engine():
    guide = (ROOT / "docs/DOCKER.md").read_text()
    assert "QWEN4.md" in guide
    assert "CMake" in guide
    assert "make engine qwen4-engine" not in guide
