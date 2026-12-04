#!/usr/bin/env bash
# Run a shard of compiled C++ CPU test binaries in parallel without silent retries.
set -euo pipefail
jobs="$1"
shift
if [ "$#" -eq 0 ]; then
  echo "error: empty C++ test shard" >&2
  exit 1
fi

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

run_one() {
  local bin="$1" idx="$2"
  local log="$tmpdir/$idx.log"
  if "$bin" >"$log" 2>&1; then
    printf 'PASS %s\n' "$bin"
    return 0
  else
    local rc=$?
    printf 'FAIL %s (exit %d)\n' "$bin" "$rc" >&2
    cat "$log" >&2
    return "$rc"
  fi
}

active=0
idx=0
status=0
for bin in "$@"; do
  idx=$((idx + 1))
  run_one "$bin" "$idx" &
  active=$((active + 1))
  if [ "$active" -ge "$jobs" ]; then
    if ! wait -n; then
      status=1
    fi
    active=$((active - 1))
  fi
done

while [ "$active" -gt 0 ]; do
  if ! wait -n; then
    status=1
  fi
  active=$((active - 1))
done

exit "$status"
