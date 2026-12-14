#!/usr/bin/env bash
# Runs the crucible-ffi tests with the C++ side (engine/ffi) built under ASan and UBSan. LeakSanitizer is on.
# The test programs run outside cargo: LD_PRELOAD puts libasan first, and cargo and rustc must not run under it.
# Exit 0 only when every test program passes with no sanitizer report.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export CRUCIBLE_FFI_SANITIZE=1
asan="$("${CXX:-gcc}" -print-file-name=libasan.so)"
[ -f "$asan" ] || { echo "no libasan.so from ${CXX:-gcc}" >&2; exit 2; }
# A failed build must fail the run: a crate that does not build has no test program, and the others would still pass.
build_log="$(mktemp)"
artifacts="$(mktemp)"
if ! (cd "$here" && cargo test --offline --no-run --message-format=json >"$artifacts" 2>"$build_log"); then
  tail -40 "$build_log" >&2
  rm -f "$build_log" "$artifacts"
  echo "the sanitized build failed" >&2
  echo "SANITIZED TESTS FAIL"
  exit 1
fi
mapfile -t programs < <(python3 -I -c 'import json,sys
for line in sys.stdin:
    m = json.loads(line)
    # Test harnesses only: a plain bin (for example crucible-server, built for its integration tests) is no test.
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["profile"]["test"]:
        print(m["executable"])' <"$artifacts")
rm -f "$build_log" "$artifacts"
[ "${#programs[@]}" -gt 0 ] || { echo "no test programs were built" >&2; exit 2; }
status=0
for program in "${programs[@]}"; do
  echo "== $(basename "$program")"
  log="$(mktemp)"
  prog_fail=0
  if ! LD_PRELOAD="$asan" ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
      timeout -k 10 600 "$program" >"$log" 2>&1; then
    prog_fail=1
  fi
  if grep -qE "ERROR: (Address|Leak)Sanitizer|runtime error:" "$log"; then prog_fail=1; fi
  if [ "$prog_fail" -ne 0 ]; then
    status=1
    cat "$log"
  else
    tail -3 "$log"
  fi
  rm -f "$log"
done
[ "$status" -eq 0 ] && echo "SANITIZED TESTS PASS" || echo "SANITIZED TESTS FAIL"
exit "$status"
