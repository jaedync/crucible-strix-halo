#!/usr/bin/env bash
# Run a shard of compiled C++ CPU test binaries in parallel without silent retries.
set -euo pipefail
export LC_NUMERIC=C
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
  local start="${EPOCHREALTIME}"
  local rc=0
  if "$bin" >"$log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  local end="${EPOCHREALTIME}"
  printf '%s\t%s\t%s\n' "$bin" "$start" "$end" >"$tmpdir/$idx.time"
  if [ "$rc" -eq 0 ]; then
    printf 'PASS %s\n' "$bin"
    return 0
  else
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

if [ -n "${CPP_JUNIT_XML:-}" ]; then
  python3 -I - "$tmpdir" "$CPP_JUNIT_XML" <<'PY'
import glob
import os
import sys
from xml.sax.saxutils import quoteattr

tmpdir, out_path = sys.argv[1], sys.argv[2]
rows = []
for path in sorted(glob.glob(os.path.join(tmpdir, "*.time"))):
    with open(path, encoding="utf-8") as fh:
        parts = fh.read().strip().split("\t")
    if len(parts) != 3:
        continue
    name, start, end = parts
    elapsed = max(0.0, float(end) - float(start))
    rows.append((name, elapsed))

os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
with open(out_path, "w", encoding="utf-8") as out:
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write('<testsuite name="cpp-shard">\n')
    for name, elapsed in sorted(rows):
        q = quoteattr(name)
        out.write(f'  <testcase name={q} file={q} time="{elapsed:.3f}"/>\n')
    out.write('</testsuite>\n')
PY
fi

exit "$status"
