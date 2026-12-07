#!/usr/bin/env bash
# The parity gate of Pillar 2 M1: record the Python server's chat code while server/tests runs, add the
# real-tokenizer and eval-set cases, then replay everything against rust/crucible-chat (tests/parity.rs).
# Exit 0 only when every case gives the same bytes, IDs and error class, and at least PARITY_MIN_CASES ran.
#
# Needs: PARITY_OUT (a folder that this script empties), PARITY_QWEN4 (a Qwen4 checkpoint folder with
# tokenizer-compat/tokenizer.json and tiktoken.model), PARITY_FLASHNEXT (a Flash-Next checkpoint folder with
# tokenizer.json), PARITY_EVALSET (the Qwen4 BF16-gold eval set folder). PARITY_PYTHON: a Python with tokenizers,
# tiktoken, jinja2 and pytest-xdist. Cargo runs with the caller's CARGO_TARGET_DIR.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out="${PARITY_OUT:?set PARITY_OUT to a folder for the corpus}"
python="${PARITY_PYTHON:-python3}"
: "${PARITY_QWEN4:?}" "${PARITY_FLASHNEXT:?}" "${PARITY_EVALSET:?}"
min_cases="${PARITY_MIN_CASES:-20000}"
rm -rf "$out"
mkdir -p "$out"
cd "$repo"
# The server tests are the case source here, not the gate: a test that fails for another reason still records.
set +e
PARITY_OUT="$out" PYTHONPATH="$repo/rust/crucible-chat" "$python" -m pytest -q -p no:cacheprovider \
  -p parity.record_plugin -n "${PARITY_JOBS:-6}" server/tests > "$out/pytest.log" 2>&1
echo "server tests: exit $? ($(tail -1 "$out/pytest.log"))"
set -e
PARITY_OUT="$out" PYTHONPATH="$repo/rust/crucible-chat:$repo" "$python" -m parity.build_corpus --repo "$repo" \
  --qwen4 "$PARITY_QWEN4" --flashnext "$PARITY_FLASHNEXT" --evalset "$PARITY_EVALSET"
# The corpus must be the expected one (parity/digest.py: call IDs and the worker grouping taken out): a smaller or
# changed corpus fails here, before the replay. PARITY_EXPECT=0 skips it (only to measure a new corpus).
EXPECT_UNITS=58354
EXPECT_SHA256=8787a2663d2a74ca95ce5b77fab39567389bd22be76ea32b29acc2ae18ddbef5
if [ "${PARITY_EXPECT:-1}" != 0 ]; then
  "$python" -I "$here/digest.py" "$out" --units "$EXPECT_UNITS" --sha256 "$EXPECT_SHA256" > "$out/digest.json"
fi
cd "$repo/rust"
PARITY_CORPUS="$out" PARITY_MIN_CASES="$min_cases" cargo test --offline --release -p crucible-chat --test parity \
  -- --include-ignored --nocapture
