# Zero-Python container image of Crucible for gfx1151, built from a pinned release tag.
# The image holds no model: mount an EXL3 pack or a Qwen4 checkpoint as a volume (docs/DOCKER.md).
ARG CRUCIBLE_VERSION=v0.44.6
ARG ROCM_IMAGE=docker.io/rocm/dev-ubuntu-24.04:10.2.0-full
ARG RUST_IMAGE=docker.io/library/rust:1.91-slim-bookworm

FROM ${ROCM_IMAGE} AS engine-build
ARG CRUCIBLE_VERSION
ARG CRUCIBLE_REPO=https://github.com/jaedync/crucible-strix-halo.git
ARG BUILD_JOBS=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends git make cmake ninja-build python3 ca-certificates amdrocm-llvm-dev \
 && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "${CRUCIBLE_VERSION}" "${CRUCIBLE_REPO}" /opt/crucible
WORKDIR /opt/crucible
# Build the per-family engine plugins (libcrucible_qwen4.so, libcrucible_flashnext.so, libcrucible_glm5next.so) with zero RPATH.
RUN cmake -S . -B build/qwen4 -G Ninja -DGPU_ARCH=gfx1151 -DQWEN4_MODEL_TARGET=ON -DCRUCIBLE_EMBED_RPATH=OFF \
 && ninja -C build/qwen4 -j "${BUILD_JOBS}" crucible_plugin \
 && cmake -S . -B build/flashnext -G Ninja -DGPU_ARCH=gfx1151 -DQWEN4_MODEL_TARGET=OFF -DCRUCIBLE_EMBED_RPATH=OFF \
 && ninja -C build/flashnext -j "${BUILD_JOBS}" crucible_plugin crucible_plugin_glm5next \
 && mkdir -p /opt/crucible/lib/crucible \
 && cp build/qwen4/lib/libcrucible_qwen4.so /opt/crucible/lib/crucible/libcrucible_qwen4.so \
 && cp build/flashnext/lib/libcrucible_flashnext.so /opt/crucible/lib/crucible/libcrucible_flashnext.so \
 && cp build/flashnext/lib/libcrucible_glm5next.so /opt/crucible/lib/crucible/libcrucible_glm5next.so \
 && rm -rf build/qwen4 build/flashnext .git

FROM ${RUST_IMAGE} AS rust-build
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ pkg-config libjpeg62-turbo-dev zlib1g-dev libwebp-dev \
 && rm -rf /var/lib/apt/lists/*
COPY --from=engine-build /opt/crucible /opt/crucible
WORKDIR /opt/crucible
# Build the unified zero-Python Rust binary with static image codecs (glibc <= 2.36).
RUN CRUCIBLE_STATIC_CODECS=1 cargo build --manifest-path rust/Cargo.toml --release -p crucible-server --bin crucible \
 && mkdir -p /opt/crucible/bin \
 && cp rust/target/release/crucible /opt/crucible/bin/crucible \
 && rm -rf rust/target

FROM ${ROCM_IMAGE}
ARG CRUCIBLE_VERSION
LABEL org.opencontainers.image.title="crucible" \
      org.opencontainers.image.version="${CRUCIBLE_VERSION}" \
      org.opencontainers.image.source="https://github.com/jaedync/crucible-strix-halo" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --from=rust-build /opt/crucible/bin/crucible /opt/crucible/bin/crucible
COPY --from=engine-build /opt/crucible/lib/crucible /opt/crucible/lib/crucible
COPY --from=engine-build /opt/crucible/VERSION /opt/crucible/VERSION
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
