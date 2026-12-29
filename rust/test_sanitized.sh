#!/usr/bin/env bash
# Runs the crucible-ffi tests with the C++ side (engine/ffi) built under ASan and UBSan. LeakSanitizer is on.
# The test programs run outside cargo: LD_PRELOAD puts libasan first, and cargo and rustc must not run under it.
# Exit 0 only when every test program passes with no sanitizer report.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export CRUCIBLE_FFI_SANITIZE=1
asan="$("${CXX:-gcc}" -print-file-name=libasan.so)"
[ -f "$asan" ] || { echo "no libasan.so from ${CXX:-gcc}" >&2; exit 2; }
dlopen_jobs="${CRUCIBLE_SANITIZED_JOBS:-4}"
if [[ ! "$dlopen_jobs" =~ ^[0-9]+$ ]] || ! [ "$dlopen_jobs" -ge 1 ]; then
  echo "CRUCIBLE_SANITIZED_JOBS must be a positive integer" >&2
  exit 2
fi
run_dir="$(mktemp -d)"
trap 'rm -rf "$run_dir"' EXIT
build_log="$run_dir/build.log"
artifacts="$run_dir/artifacts.json"
# A failed build must fail the run: a crate that does not build has no test program, and the others would still pass.
if ! (cd "$here" && cargo test --offline --no-run --message-format=json >"$artifacts" 2>"$build_log"); then
  tail -40 "$build_log" >&2
  echo "the sanitized build failed" >&2
  echo "SANITIZED TESTS FAIL"
  exit 1
fi
python3 -I -c 'import json, os, sys
# Start the longest single-thread tests first to keep all workers busy.
order = ["deepseekv41_plugin", "nemochonk_plugin", "glm5next_plugin", "inkling2_plugin",
         "e3_faults", "m3_plugin_serve", "plugin_v1", "muse_glimmer_warm"]
priority = {name: i for i, name in enumerate(order)}
programs = []
for line in sys.stdin:
    m = json.loads(line)
    # Test harnesses only: a plain bin (for example crucible-server, built for its integration tests) is no test.
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["profile"]["test"]:
        programs.append(m["executable"])
for program in sorted(programs, key=lambda p: priority.get(os.path.basename(p).split("-")[0], len(order))):
    print(program)' <"$artifacts" >"$run_dir/programs"
mapfile -t programs <"$run_dir/programs"
[ "${#programs[@]}" -gt 0 ] || { echo "no test programs were built" >&2; exit 2; }
dlopen_programs=()
regular_programs=()
for program in "${programs[@]}"; do
  base="${program##*/}"
  # GCC 14 can corrupt the ASan allocator if pthread_create and dlopen run concurrently
  # in one process. Separate processes can safely run one test thread each.
  extra=()
  case "$base" in
    deepseekv41_plugin-*|e3_faults-*|glm5next_plugin-*|inkling2_plugin-*|m3_plugin_serve-*|muse_glimmer_warm-*|nemochonk_plugin-*|plugin_v1-*) extra=(--test-threads=1) ;;
  esac
  if [ "${#extra[@]}" -gt 0 ]; then
    dlopen_programs+=("$program")
  else
    regular_programs+=("$program")
  fi
done

run_one_program() {
  local program="$1" log="$2" rc_file="$3" tmp_dir="$4" prog_fail=0
  shift 4
  mkdir -p "$tmp_dir" || return 1
  if ! TMPDIR="$tmp_dir" LD_PRELOAD="$asan" ASAN_OPTIONS=detect_leaks=1:abort_on_error=0 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 timeout -k 10 600 "$program" "$@" >"$log" 2>&1; then
    prog_fail=1
  fi
  if grep -qE "ERROR: (Address|Leak)Sanitizer|runtime error:" "$log"; then prog_fail=1; fi
  printf '%s\n' "$prog_fail" >"$rc_file"
  return "$prog_fail"
}

print_result() {
  local program="$1" log="$2" rc_file="$3"
  echo "== ${program##*/}"
  if [[ -f "$rc_file" && $(<"$rc_file") == 0 ]]; then
    tail -3 "$log"
  else
    status=1
    cat "$log"
  fi
}

status=0
active=0
for idx in "${!dlopen_programs[@]}"; do
  # Keep TMPDIR short for the e3_faults Unix socket path.
  run_one_program "${dlopen_programs[idx]}" "$run_dir/dl-$idx.log" "$run_dir/dl-$idx.rc" "$run_dir/t$idx" --test-threads=1 &
  active=$((active + 1))
  if [ "$active" -ge "$dlopen_jobs" ]; then
    if ! wait -n; then status=1; fi
    active=$((active - 1))
  fi
done
while [ "$active" -gt 0 ]; do
  if ! wait -n; then status=1; fi
  active=$((active - 1))
done
# Print whole logs in launch order, independent of the order of completion.
for idx in "${!dlopen_programs[@]}"; do
  print_result "${dlopen_programs[idx]}" "$run_dir/dl-$idx.log" "$run_dir/dl-$idx.rc"
done

# The other binaries already use the full Rust test thread pool.
for idx in "${!regular_programs[@]}"; do
  program="${regular_programs[idx]}"
  run_one_program "$program" "$run_dir/reg-$idx.log" "$run_dir/reg-$idx.rc" "$run_dir/r$idx" || status=1
  print_result "$program" "$run_dir/reg-$idx.log" "$run_dir/reg-$idx.rc"
done
[ "$status" -eq 0 ] && echo "SANITIZED TESTS PASS" || echo "SANITIZED TESTS FAIL"
exit "$status"
