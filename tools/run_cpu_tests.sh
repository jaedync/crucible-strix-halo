#!/usr/bin/env bash
# run_cpu_tests.sh JOBS TEST...: run the built C++ unit tests JOBS at a time.
# Why the serial rerun: a few tests assert on wall time (state_disk_test: lock wait under 15 ms). They fail on a busy
# host, when the other tests or other workers use the cores. A test that fails in the parallel pass runs again alone;
# only a failure in that run counts.
set -euo pipefail
jobs=$1; shift
failed=$(mktemp); trap 'rm -f "$failed"' EXIT
# A child that cannot record its failure makes xargs fail. Propagate that status before the rerun.
printf '%s\0' "$@" | xargs -0 -P "$jobs" -n1 sh -c '"$1" >/dev/null 2>&1 || printf "%s\n" "$1" >> "$0"' "$failed"
status=0
while IFS= read -r test; do
  echo "RERUN (failed in the parallel pass): $test"
  "$test" >/dev/null || { echo "FAILED $test" >&2; status=1; }
done < "$failed"
echo "C++ tests: $# run, $(wc -l < "$failed") needed a serial rerun, status $status"
exit $status
