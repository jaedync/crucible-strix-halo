"""The zero-Python Docker image builds the unified Rust crucible binary (with a Rust >= 1.91 toolchain, the workspace rust-version
and static image codecs) plus per-family engine plugins (libcrucible_qwen4.so and libcrucible_flashnext.so)
with CMake/Ninja, and ships no Python in its runtime stage."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def runtime_stage(dockerfile):
    parts = re.split(r"^FROM\s+", dockerfile, flags=re.M)
    assert len(parts) >= 4, "Dockerfile must separate engine-build, rust-build, and runtime stages"
    return parts[-1]


def test_the_docker_build_makes_unified_binary_and_plugins():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert re.search(r"apt-get install [^\n]*\bcmake\b", dockerfile)
    assert re.search(r"apt-get install [^\n]*\bninja-build\b", dockerfile)
    # crucible-chat uses str::floor_char_boundary (stable in 1.91); keep the image at or above the
    # workspace rust-version.
    assert re.search(r"ARG RUST_IMAGE=docker\.io/library/rust:1\.(?:9[1-9]|\d{3})", dockerfile)
    assert "libjpeg62-turbo-dev" in dockerfile
    assert "zlib1g-dev" in dockerfile
    assert "libwebp-dev" in dockerfile
    assert "-DQWEN4_MODEL_TARGET=ON" in dockerfile
    assert "-DQWEN4_MODEL_TARGET=OFF" in dockerfile
    assert "crucible_plugin" in dockerfile
    assert "crucible_plugin_glm5next" in dockerfile
    assert "crucible_plugin_inkling2" in dockerfile
    assert "crucible_plugin_deepseekv41" in dockerfile
    assert "crucible_plugin_nemochonk" in dockerfile
    assert "crucible_plugin_muse_glimmer" in dockerfile
    assert "crucible_plugin_hy4flash" in dockerfile
    assert "libcrucible_qwen4.so" in dockerfile
    assert "libcrucible_flashnext.so" in dockerfile
    assert "libcrucible_glm5next.so" in dockerfile
    assert "libcrucible_inkling2.so" in dockerfile
    assert "libcrucible_deepseekv41.so" in dockerfile
    assert "cp build/flashnext/lib/libcrucible_nemochonk.so /opt/crucible/lib/crucible/" in dockerfile
    assert "cp build/flashnext/lib/libcrucible_muse_glimmer.so /opt/crucible/lib/crucible/" in dockerfile
    assert "cp build/flashnext/lib/libcrucible_hy4flash.so /opt/crucible/lib/crucible/" in dockerfile
    assert "CRUCIBLE_STATIC_CODECS=1 cargo build --manifest-path rust/Cargo.toml --locked --release -p crucible-server --bin crucible" in dockerfile
    assert re.search(r"apt-get install [^\n]*\bpatchelf\b", dockerfile)
    assert "patchelf --remove-rpath" in dockerfile
    assert "ARG ROCM_RUNTIME_PKG=amdrocm-runtime10.2" in dockerfile
    assert 'apt-get install -y --no-install-recommends "${ROCM_RUNTIME_PKG}"' in dockerfile
    assert 'org.opencontainers.image.description=' in dockerfile
    assert 'org.opencontainers.image.revision="${CRUCIBLE_COMMIT}"' in dockerfile
    assert re.search(
        r"RUN set -eu\s*\\\s*\n\s*&& ldd /opt/crucible/bin/crucible /opt/crucible/lib/crucible/\*\.so >/dev/null\s*\\\s*\n\s*&& ! ldd /opt/crucible/bin/crucible /opt/crucible/lib/crucible/\*\.so \| grep 'not found'",
        dockerfile,
    )


def test_the_docker_runtime_stage_has_no_python():
    stage = runtime_stage((ROOT / "Dockerfile").read_text())
    assert "python3" not in stage
    assert "pip install" not in stage
    assert "requirements-cpu.txt" not in stage
    assert 'ENTRYPOINT ["/opt/crucible/bin/crucible", "serve"]' in stage


def test_the_docker_guide_names_the_qwen4_engine():
    guide = (ROOT / "docs/DOCKER.md").read_text()
    assert "QWEN4.md" in guide
    assert "GLM5.md" in guide
    assert "libcrucible_glm5next.so" in guide
    assert "DEEPSEEK_V41_DESIGN.md" in guide
    assert "libcrucible_deepseekv41.so" in guide
    assert "CMake" in guide
    assert "make engine qwen4-engine" not in guide
