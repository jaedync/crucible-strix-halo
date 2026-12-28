"""The zero-Python Docker image builds the unified Rust crucible binary (with a Rust >= 1.91 toolchain, the workspace rust-version
and static image codecs) plus per-family engine plugins (libcrucible_qwen4.so and libcrucible_flashnext.so)
with CMake/Ninja, and ships no Python in its runtime stage."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def runtime_stage(dockerfile):
    parts = re.split(r"^FROM\s+", dockerfile, flags=re.M)
    assert len(parts) >= 4, "Dockerfile must separate engine-build, rust-build, and runtime stages"
    return parts[-1]


def _extract_arg_validator(dockerfile):
    match = re.search(
        r"printf '%s\\n' \\\n(.*?)\n\s+\| CRUCIBLE_VERSION=",
        dockerfile,
        flags=re.S,
    )
    assert match, "Dockerfile must validate build arguments with inline python3 -I -"
    lines = []
    for raw in match.group(1).splitlines():
        stripped = raw.strip()
        if stripped.endswith("\\"):
            stripped = stripped[:-1].rstrip()
        assert stripped.startswith("'") and stripped.endswith("'"), f"Expected single-quoted line: {stripped!r}"
        lines.append(stripped[1:-1])
    return "\n".join(lines) + "\n"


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


def test_dockerfiles_pin_base_images_harden_git_fetch_verify_gpg_and_ship_dockerignore():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerfile_ghcr = (ROOT / "Dockerfile.ghcr").read_text(encoding="utf-8")

    for name, text, expected_count in (
        ("Dockerfile", dockerfile, 3),
        ("Dockerfile.ghcr", dockerfile_ghcr, 1),
    ):
        image_args = re.findall(r"(?m)^ARG [A-Z0-9_]+_IMAGE=(.+)$", text)
        assert len(image_args) == expected_count, f"{name}: {image_args}"
        for ref in image_args:
            assert re.search(r"@sha256:[0-9a-f]{64}$", ref), f"{name} unpinned base image: {ref}"

    assert "ARG AMD_ROCM_GPG_URL=https://stable.repo.amd.com/rocm/gpg/packages.gpg" in dockerfile
    gpg_sha_src = re.search(r"(?m)^ARG AMD_ROCM_GPG_SHA256=([0-9a-f]{64})$", dockerfile)
    gpg_sha_ghcr = re.search(r"(?m)^ARG AMD_ROCM_GPG_SHA256=([0-9a-f]{64})$", dockerfile_ghcr)
    assert gpg_sha_src and gpg_sha_ghcr and gpg_sha_src.group(1) == gpg_sha_ghcr.group(1)

    assert "git clone" not in dockerfile
    assert "COPY --from=engine-build /etc/apt/keyrings/amdrocm.gpg" not in dockerfile
    assert "COPY --from=engine-build /etc/apt/sources.list.d/rocm.list" not in dockerfile
    assert "git init /opt/crucible" in dockerfile
    assert "-c protocol.ext.allow=never fetch --depth 1 --no-tags --" in dockerfile
    assert '"refs/tags/${CRUCIBLE_VERSION}:refs/tags/${CRUCIBLE_VERSION}"' in dockerfile
    assert 'checkout --detach "refs/tags/${CRUCIBLE_VERSION}^{commit}"' in dockerfile
    assert "git rev-parse HEAD > .source-commit" in dockerfile

    stage = runtime_stage(dockerfile)
    assert "curl --proto '=https' --tlsv1.2 -fsSL" in stage
    assert "sha256sum -c -" in stage
    assert "apt-get purge -y --auto-remove curl" in stage
    assert "URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/" in stage
    assert "Signed-By: /etc/apt/keyrings/amdrocm.asc" in stage

    validator = _extract_arg_validator(dockerfile)
    base_env = {
        **os.environ,
        "CRUCIBLE_VERSION": "v0.62.0",
        "CRUCIBLE_COMMIT": "",
        "CRUCIBLE_REPO": "https://github.com/jaedync/crucible-strix-halo.git",
        "BUILD_JOBS": "2",
    }
    ok_empty = subprocess.run([sys.executable, "-I", "-"], input=validator, env=base_env, capture_output=True, text=True)
    assert ok_empty.returncode == 0, ok_empty.stderr
    ok_sha = subprocess.run(
        [sys.executable, "-I", "-"],
        input=validator,
        env={**base_env, "CRUCIBLE_COMMIT": "a" * 40},
        capture_output=True,
        text=True,
    )
    assert ok_sha.returncode == 0, ok_sha.stderr

    for key, bad_val in (
        ("CRUCIBLE_VERSION", "v0.62.0;id"),
        ("CRUCIBLE_VERSION", "main"),
        ("CRUCIBLE_VERSION", "--upload-pack=evil"),
        ("CRUCIBLE_COMMIT", "A" * 40),
        ("CRUCIBLE_COMMIT", "deadbeef"),
        ("CRUCIBLE_COMMIT", "   "),
        ("CRUCIBLE_REPO", "ext::sh -c id"),
        ("CRUCIBLE_REPO", "file:///etc/passwd"),
        ("CRUCIBLE_REPO", "--config=core.sshCommand=id"),
        ("CRUCIBLE_REPO", "https://example.com/a b"),
        ("CRUCIBLE_REPO", "https://example.com/a\nb"),
        ("BUILD_JOBS", "0"),
        ("BUILD_JOBS", "-1"),
        ("BUILD_JOBS", "1;id"),
    ):
        bad = subprocess.run(
            [sys.executable, "-I", "-"],
            input=validator,
            env={**base_env, key: bad_val},
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0, f"Validator accepted {key}={bad_val!r}"

    dockerignore = ROOT / ".dockerignore"
    assert dockerignore.is_file(), "Missing root .dockerignore"
    ignore_lines = [
        ln.strip()
        for ln in dockerignore.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert ignore_lines == ["*", "!SHA256SUMS", "!crucible-v*-linux-x86_64-gfx1151.tar.gz"]
