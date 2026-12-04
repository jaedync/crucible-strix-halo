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

pids=()
names=()
idx=0
status=0
for bin in "$@"; do
  idx=$((idx + 1))
  run_one "$bin" "$idx" &
  pids+=("$!")
  names+=("$bin")
  if [ "${#pids[@]}" -ge "$jobs" ]; then
    if ! wait "${pids[0]}"; then
      status=1
    fi
    pids=("${pids[@]:1}")
    names=("${names[@]:1}")
  fi
done

for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

exit "$status"
