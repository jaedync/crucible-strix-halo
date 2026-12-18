#!/usr/bin/env bash
# Fast opt-in pre-push check (~6 s locally): catches hygiene leaks, catalog drift,
# switch/layering ratchets, and README budget regressions before pushing to CI.
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

run_check() {
  local label="$1"
  shift
  local log="$tmpdir/${label}.log"
  if "$@" >"$log" 2>&1; then
    printf 'PASS %s\n' "$label"
    return 0
  else
    local rc=$?
    printf 'FAIL %s (exit %d)\n' "$label" "$rc" >&2
    cat "$log" >&2
    return "$rc"
  fi
}

pids=()
run_check "hygiene_scan" "$PYTHON" -I tools/ci/hygiene_scan.py --check-ancestry &
pids+=($!)
run_check "readme_budget" "$PYTHON" -I tools/readme/readme_budget.py &
pids+=($!)
run_check "onboarding_catalog" "$PYTHON" -m unittest -q tests/test_onboarding_catalog.py &
pids+=($!)
run_check "switch_ratchet" "$PYTHON" -m unittest -q tests/test_switch_ratchet.py &
pids+=($!)
run_check "layering" "$PYTHON" -m unittest -q tests/test_layering.py &
pids+=($!)

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

exit "$status"
