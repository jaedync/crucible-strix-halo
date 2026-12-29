# Zero-Python container image of Crucible for gfx1151, built from a pinned release tag.
# The image holds no model. Mount a supported checkpoint as a volume (docs/DOCKER.md).
ARG CRUCIBLE_VERSION=v0.63.0
ARG CRUCIBLE_COMMIT=""
ARG ROCM_IMAGE=docker.io/rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86
ARG RUNTIME_IMAGE=docker.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
ARG RUST_IMAGE=docker.io/library/rust:1.91-slim-bookworm@sha256:8514999d4786ef12efe89239e86b3d0a021b94b9d35108c8efe6c79ca7dc1a65
ARG AMD_ROCM_GPG_URL=https://stable.repo.amd.com/rocm/gpg/packages.gpg
# SHA-256 of AMD's official ROCm APT signing key (RSA-4096 fingerprint D0F004A0025A1145C7807FCD0701EAC4D5E02107, expires 2029-01-25).
ARG AMD_ROCM_GPG_SHA256=090a4bf906822c5eb450ae8024b728b9281f2fccb0304641eb75018e4ec6a6dd
ARG ROCM_RUNTIME_PKG=amdrocm-runtime10.2

FROM ${ROCM_IMAGE} AS engine-build
ARG CRUCIBLE_VERSION
ARG CRUCIBLE_COMMIT
ARG CRUCIBLE_REPO=https://github.com/jaedync/crucible-strix-halo.git
ARG BUILD_JOBS=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends git make cmake ninja-build python3 ca-certificates amdrocm-llvm-dev patchelf \
 && rm -rf /var/lib/apt/lists/*
RUN set -eu \
 && printf '%s\n' \
  'import os, re' \
  'ver = os.environ["CRUCIBLE_VERSION"]' \
  'commit = os.environ.get("CRUCIBLE_COMMIT", "")' \
  'repo = os.environ["CRUCIBLE_REPO"]' \
  'jobs = os.environ["BUILD_JOBS"]' \
  'if not re.fullmatch(r"v0\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", ver):' \
  '    raise SystemExit(f"invalid CRUCIBLE_VERSION: {ver!r}")' \
  'if commit and not re.fullmatch(r"[0-9a-f]{40}", commit):' \
  '    raise SystemExit(f"invalid CRUCIBLE_COMMIT: {commit!r}")' \
  'if not re.fullmatch(r"https://[^\s\x00-\x1f\x7f]+", repo):' \
  '    raise SystemExit(f"invalid CRUCIBLE_REPO: {repo!r}")' \
  'if not re.fullmatch(r"[1-9][0-9]*", jobs):' \
  '    raise SystemExit(f"invalid BUILD_JOBS: {jobs!r}")' \
  | CRUCIBLE_VERSION="${CRUCIBLE_VERSION}" CRUCIBLE_COMMIT="${CRUCIBLE_COMMIT}" CRUCIBLE_REPO="${CRUCIBLE_REPO}" BUILD_JOBS="${BUILD_JOBS}" python3 -I - \
 && git init /opt/crucible \
 && git -C /opt/crucible -c protocol.ext.allow=never fetch --depth 1 --no-tags -- "${CRUCIBLE_REPO}" "refs/tags/${CRUCIBLE_VERSION}:refs/tags/${CRUCIBLE_VERSION}" \
 && git -C /opt/crucible checkout --detach "refs/tags/${CRUCIBLE_VERSION}^{commit}" \
 && actual_commit="$(git -C /opt/crucible rev-parse --verify HEAD)" \
 && if [ -n "${CRUCIBLE_COMMIT}" ] && [ "${actual_commit}" != "${CRUCIBLE_COMMIT}" ]; then echo "CRUCIBLE_COMMIT mismatch: ${actual_commit} != ${CRUCIBLE_COMMIT}" >&2; exit 1; fi \
 && test "$(tr -d '[:space:]' < /opt/crucible/VERSION)" = "${CRUCIBLE_VERSION#v}"
WORKDIR /opt/crucible
# The published five-plugin tags have no NemoChonk target. Require it for all new builds.
RUN cmake -S . -B build/qwen4 -G Ninja -DGPU_ARCH=gfx1151 -DQWEN4_MODEL_TARGET=ON -DCRUCIBLE_EMBED_RPATH=OFF \
 && ninja -C build/qwen4 -j "${BUILD_JOBS}" crucible_plugin \
 && cmake -S . -B build/flashnext -G Ninja -DGPU_ARCH=gfx1151 -DQWEN4_MODEL_TARGET=OFF -DCRUCIBLE_EMBED_RPATH=OFF \
 && ninja -C build/flashnext -j "${BUILD_JOBS}" crucible_plugin crucible_plugin_glm5next crucible_plugin_inkling2 crucible_plugin_deepseekv41 \
 && mkdir -p /opt/crucible/lib/crucible \
 && cp build/qwen4/lib/libcrucible_qwen4.so /opt/crucible/lib/crucible/libcrucible_qwen4.so \
 && cp build/flashnext/lib/libcrucible_flashnext.so /opt/crucible/lib/crucible/libcrucible_flashnext.so \
 && cp build/flashnext/lib/libcrucible_glm5next.so /opt/crucible/lib/crucible/libcrucible_glm5next.so \
 && cp build/flashnext/lib/libcrucible_inkling2.so /opt/crucible/lib/crucible/libcrucible_inkling2.so \
 && cp build/flashnext/lib/libcrucible_deepseekv41.so /opt/crucible/lib/crucible/libcrucible_deepseekv41.so \
 && case "$CRUCIBLE_VERSION" in \
      v0.44.2[7-9]|v0.44.3[0-3]|v0.45.[01]) ;; \
      *) ninja -C build/flashnext -j "${BUILD_JOBS}" crucible_plugin_nemochonk \
         && cp build/flashnext/lib/libcrucible_nemochonk.so /opt/crucible/lib/crucible/ ;; \
    esac \
 && case "$CRUCIBLE_VERSION" in \
      v0.44.2[7-9]|v0.44.3[0-3]|v0.45.[01]|v0.46.[0-8]|v0.47.0|v0.48.[01]|v0.49.0|v0.50.0|v0.51.[0-6]|v0.52.0|v0.53.0|v0.54.0|v0.55.0) ;; \
      *) ninja -C build/flashnext -j "${BUILD_JOBS}" crucible_plugin_muse_glimmer \
         && cp build/flashnext/lib/libcrucible_muse_glimmer.so /opt/crucible/lib/crucible/ ;; \
    esac \
 && case "$CRUCIBLE_VERSION" in \
      v0.44.2[7-9]|v0.44.3[0-3]|v0.45.[01]|v0.46.[0-8]|v0.47.0|v0.48.[01]|v0.49.0|v0.50.0|v0.51.[0-6]|v0.52.0|v0.53.0|v0.54.0|v0.55.0|v0.56.0|v0.57.0|v0.58.[0-2]) ;; \
      *) ninja -C build/flashnext -j "${BUILD_JOBS}" crucible_plugin_hy4flash \
         && cp build/flashnext/lib/libcrucible_hy4flash.so /opt/crucible/lib/crucible/ ;; \
    esac \
 && patchelf --remove-rpath /opt/crucible/lib/crucible/*.so \
 && git rev-parse HEAD > .source-commit \
 && rm -rf build/qwen4 build/flashnext .git

FROM ${RUST_IMAGE} AS rust-build
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ pkg-config libjpeg62-turbo-dev zlib1g-dev libwebp-dev \
 && rm -rf /var/lib/apt/lists/*
COPY --from=engine-build /opt/crucible /opt/crucible
WORKDIR /opt/crucible
# Build the unified zero-Python Rust binary with static image codecs (glibc <= 2.36).
RUN CRUCIBLE_GIT_SHA="$(cat .source-commit)" CRUCIBLE_STATIC_CODECS=1 cargo build --manifest-path rust/Cargo.toml --locked --release -p crucible-server --bin crucible \
 && mkdir -p /opt/crucible/bin \
 && cp rust/target/release/crucible /opt/crucible/bin/crucible \
 && rm -rf rust/target

# The runtime stage holds only the HIP runtime: the -full ROCm image carries the SDK for every GPU target (22.6 GB).
# ROCm 10.x installs to /opt/rocm/core-<x.y> without a loader entry, and the plugins carry no RPATH
# (patchelf --remove-rpath), so link /opt/rocm/lib and /opt/rocm/.info to it (what `crucible setup --check` reads) and
# register /opt/rocm/lib with ldconfig. AMD's repository is HTTPS: enable it after ca-certificates.
FROM ${RUNTIME_IMAGE}
ARG ROCM_RUNTIME_PKG
ARG CRUCIBLE_VERSION
ARG CRUCIBLE_COMMIT
ARG AMD_ROCM_GPG_URL
ARG AMD_ROCM_GPG_SHA256
RUN set -eu \
 && export DEBIAN_FRONTEND=noninteractive \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && install -d -m 0755 /etc/apt/keyrings \
 && curl --proto '=https' --tlsv1.2 -fsSL "${AMD_ROCM_GPG_URL}" -o /etc/apt/keyrings/amdrocm.asc \
 && printf '%s  /etc/apt/keyrings/amdrocm.asc\n' "${AMD_ROCM_GPG_SHA256}" | sha256sum -c - \
 && chmod 0644 /etc/apt/keyrings/amdrocm.asc \
 && apt-get purge -y --auto-remove curl \
 && printf '%s\n' \
      'X-Repo-Id: amdrocm-stable' \
      'Types: deb' \
      'URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/' \
      'Suites: stable' \
      'Components: main' \
      'Architectures: amd64' \
      'Signed-By: /etc/apt/keyrings/amdrocm.asc' \
      'Enabled: yes' \
      > /etc/apt/sources.list.d/amdrocm-stable.sources \
 && apt-get update \
 && apt-get install -y --no-install-recommends "${ROCM_RUNTIME_PKG}" \
 && rm -rf /var/lib/apt/lists/* \
 && hip="$(find /opt/rocm -name 'libamdhip64.so.[0-9]*' -print -quit)" \
 && test -n "${hip}" \
 && core="$(dirname "$(dirname "${hip}")")" \
 && { [ -e /opt/rocm/lib ] || ln -s "${core}/lib" /opt/rocm/lib; } \
 && { [ -e /opt/rocm/.info ] || ln -s "${core}/.info" /opt/rocm/.info; } \
 && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf \
 && ldconfig
ENV ROCM_PATH=/opt/rocm
LABEL org.opencontainers.image.title="crucible" \
      org.opencontainers.image.version="${CRUCIBLE_VERSION}" \
      org.opencontainers.image.source="https://github.com/jaedync/crucible-strix-halo" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.description="Crucible inference runtime for AMD Strix Halo (gfx1151) on ROCm 10.2" \
      org.opencontainers.image.revision="${CRUCIBLE_COMMIT}"
COPY --from=rust-build /opt/crucible/bin/crucible /opt/crucible/bin/crucible
COPY --from=engine-build /opt/crucible/lib/crucible /opt/crucible/lib/crucible
COPY --from=engine-build /opt/crucible/VERSION /opt/crucible/VERSION
# Fail the build if the binary or a plugin has an unresolved library (v0.44.7: libamdhip64.so.7 not found).
RUN set -eu \
 && ldd /opt/crucible/bin/crucible /opt/crucible/lib/crucible/*.so >/dev/null \
 && ! ldd /opt/crucible/bin/crucible /opt/crucible/lib/crucible/*.so | grep 'not found'
WORKDIR /opt/crucible
ENV CRUCIBLE_NO_UPDATE_CHECK=1
# The n-gram table stays in host memory, as in the documented run line (-e CRUCIBLE_PLE_HOST=1).
ENV CRUCIBLE_PLE_HOST=1
# Only this image sets the switch (docs/DOCKER.md). With it, --host 0.0.0.0 or :: starts with no API key.
ENV CRUCIBLE_CONTAINER_OPEN_BIND=1
EXPOSE 8790
# Use the full docker run line in docs/DOCKER.md for the measured configuration.
# Arguments: the checkpoint directory, then the server options.
ENTRYPOINT ["/opt/crucible/bin/crucible", "serve"]
