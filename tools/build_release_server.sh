#!/usr/bin/env bash
# Build the portable server of a release (glibc <= 2.36, static image codecs) in a Debian 12 container, with the commit
# of HEAD in it, so that GET /v1/identity names the commit on a machine without this checkout.
#
# The container uses the Rust toolchain and the crate cache of this user (RUSTUP_HOME, CARGO_HOME), and runs offline
# after the system packages. Run `cargo fetch --locked --manifest-path rust/Cargo.toml` first on a new machine.
#
# Usage: tools/build_release_server.sh [--out FILE] [--jobs N] [--image IMAGE] [--dry-run]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUT="$ROOT/build/crucible"
JOBS="${BUILD_JOBS:-2}"
IMAGE="${SERVER_IMAGE:-docker.io/library/debian:bookworm-slim}"
DRY_RUN=0

usage() { sed -n '2,8s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }
fail() { echo "error: $2" >&2; exit "$1"; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out|--jobs|--image)
      [ "$#" -ge 2 ] || fail 2 "$1 requires a value"
      case "$1" in --out) OUT="$2" ;; --jobs) JOBS="$2" ;; --image) IMAGE="$2" ;; esac
      shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail 2 "unknown argument: $1" ;;
  esac
done
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || fail 2 "--jobs must be a positive integer (got $JOBS)"

RUNTIME="${CONTAINER_RUNTIME:-$(command -v podman || command -v docker || true)}"
[ -n "$RUNTIME" ] || fail 1 "neither podman nor docker found on PATH"
# version.rs reads this variable at compile time.
SHA="$(git -C "$ROOT" rev-parse HEAD)"
RUST="${RUSTUP_HOME:-$HOME/.rustup}"
CARGO="${CARGO_HOME:-$HOME/.cargo}"

# shellcheck disable=SC2016  # the shell of the container expands these
BUILD='
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
mkdir -p /cargo/registry
cp -a /registry/cache /registry/index /cargo/registry/
apt-get update -qq
apt-get install -y -qq --no-install-recommends build-essential pkg-config libjpeg62-turbo-dev zlib1g-dev libwebp-dev >/dev/null
cargo build --offline --manifest-path /src/rust/Cargo.toml --locked --release -p crucible-server --bin crucible
install -m 755 /tmp/target/release/crucible /out/crucible.tmp
if awk "\$1 == 0 && \$2 == 0 { ok = 1 } END { exit !ok }" /proc/self/uid_map; then chown "$HOST_UID:$HOST_GID" /out/crucible.tmp; fi
'
mkdir_out() { mkdir -p -- "$(dirname -- "$OUT")" && cd -- "$(dirname -- "$OUT")" && pwd -P; }
if [ "$DRY_RUN" = 1 ]; then OUT_DIR="$(dirname -- "$OUT")"; else OUT_DIR="$(mkdir_out)"; fi

COMMAND=("$RUNTIME" run --rm
  -v "$ROOT:/src:ro,z" -v "$OUT_DIR:/out:z"
  -v "$RUST:/rustup:ro" -v "$CARGO/bin:/cargo/bin:ro" -v "$CARGO/registry:/registry:ro"
  -e RUSTUP_HOME=/rustup -e CARGO_HOME=/cargo -e PATH=/cargo/bin:/usr/local/bin:/usr/bin:/bin
  -e "CRUCIBLE_GIT_SHA=$SHA" -e CRUCIBLE_STATIC_CODECS=1 -e "CARGO_BUILD_JOBS=$JOBS" -e CARGO_TARGET_DIR=/tmp/target
  -e "HOST_UID=$(id -u)" -e "HOST_GID=$(id -g)"
  "$IMAGE" bash -c "$BUILD")

if [ "$DRY_RUN" = 1 ]; then
  echo "DRY RUN: ${COMMAND[*]}"
  exit 0
fi
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] || fail 1 "the tree has local changes. Commit them first."
"${COMMAND[@]}"
grep -qF -- "$SHA" "$OUT_DIR/crucible.tmp" || fail 1 "the server does not hold the commit $SHA"
mv -f -- "$OUT_DIR/crucible.tmp" "$OUT"
bash "$ROOT/tools/m3c_link_gate.sh" "$OUT"
echo "Built $OUT from $SHA"
