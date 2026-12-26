# Zero-Python container image of Crucible for gfx1151, built from a pinned release tag.
# The image holds no model. Mount a supported checkpoint as a volume (docs/DOCKER.md).
ARG CRUCIBLE_VERSION=v0.59.0
ARG CRUCIBLE_COMMIT=""
ARG ROCM_IMAGE=docker.io/rocm/dev-ubuntu-24.04:10.2.0-full
ARG RUNTIME_IMAGE=docker.io/library/ubuntu:24.04
ARG RUST_IMAGE=docker.io/library/rust:1.91-slim-bookworm
ARG ROCM_RUNTIME_PKG=amdrocm-runtime10.2

FROM ${ROCM_IMAGE} AS engine-build
ARG CRUCIBLE_VERSION
ARG CRUCIBLE_REPO=https://github.com/jaedync/crucible-strix-halo.git
ARG BUILD_JOBS=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends git make cmake ninja-build python3 ca-certificates amdrocm-llvm-dev patchelf \
 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "${CRUCIBLE_VERSION}" "${CRUCIBLE_REPO}" /opt/crucible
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
COPY --from=engine-build /etc/apt/keyrings/amdrocm.gpg /etc/apt/keyrings/amdrocm.gpg
COPY --from=engine-build /etc/apt/sources.list.d/rocm.list /tmp/rocm.list
RUN set -eu \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && mv /tmp/rocm.list /etc/apt/sources.list.d/rocm.list \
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
