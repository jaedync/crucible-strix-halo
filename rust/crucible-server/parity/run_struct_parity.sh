#!/usr/bin/env bash
# The parity gate of the structured-output port (Pillar 2 M2): record the Python server's structured-output and schema
# code while server/tests runs (record_struct.py), add seeded random and mutated cases (extra_struct.py), then replay
# everything against rust/crucible-server (tests/structured_parity.rs). Exit 0 only when every case gives the same
# value or the same ApiError, and at least STRUCT_PARITY_MIN_CASES unique cases ran.
#
# Needs: STRUCT_PARITY_OUT (a folder that this script empties). STRUCT_PARITY_PYTHON: a Python with the server test
# dependencies and pytest-xdist. Cargo runs with the caller's CARGO_TARGET_DIR.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${STRUCT_PARITY_OUT:?set STRUCT_PARITY_OUT to a folder for the corpus}"
python="${STRUCT_PARITY_PYTHON:-python3}"
min_cases="${STRUCT_PARITY_MIN_CASES:-100000}"
rm -rf "$out"
mkdir -p "$out"
cd "$repo"
# The server tests are the case source here, not the gate: a test that fails for another reason still records.
set +e
STRUCT_PARITY_OUT="$out" PYTHONPATH="$repo/rust/crucible-server" "$python" -m pytest -q -p no:cacheprovider \
  -p parity.record_struct -n "${STRUCT_PARITY_JOBS:-6}" server/tests > "$out/pytest.log" 2>&1
echo "server tests: exit $? ($(tail -1 "$out/pytest.log"))"
set -e
STRUCT_PARITY_OUT="$out" PYTHONPATH="$repo:$repo/rust/crucible-server" "$python" -m parity.extra_struct
cd "$repo/rust"
STRUCT_PARITY_CORPUS="$out" STRUCT_PARITY_MIN_CASES="$min_cases" cargo test --release -p crucible-server \
  --test structured_parity -- --include-ignored --nocapture
