#!/usr/bin/env bash
# Pillar 2 M3c ELF dynamic dependency and glibc/libstdc++ baseline gate (fail closed).
# Usage: tools/m3c_link_gate.sh <crucible-bin> [plugin1.so ...]
set -euo pipefail
[ "$#" -ge 1 ] || { echo "usage: $0 <crucible-bin> [plugin.so ...]" >&2; exit 2; }
BIN="$1"
shift
[ -f "$BIN" ] || { echo "LINK GATE FAIL: missing binary $BIN" >&2; exit 1; }

# Debian 12 (bookworm) baseline ceilings: glibc 2.36, GCC 12 libstdc++ GLIBCXX_3.4.30 / CXXABI_1.3.13.
MAX_GLIBC_MINOR="${MAX_GLIBC_MINOR:-36}"
MAX_GLIBCXX_PATCH="${MAX_GLIBCXX_PATCH:-30}"
MAX_CXXABI_PATCH="${MAX_CXXABI_PATCH:-13}"

check_no_rpath() {
  local f="$1"
  if readelf -d "$f" | grep -qE '\((RPATH|RUNPATH)\)'; then
    echo "LINK GATE FAIL: $f embeds RPATH/RUNPATH:" >&2
    readelf -d "$f" | grep -E '\((RPATH|RUNPATH)\)' >&2
    exit 1
  fi
}

check_glibc_ceiling() {
  local f="$1"
  local max_minor="$2"
  local vout
  vout="$(readelf -V "$f" 2>/dev/null || true)"
  local bad_priv
  bad_priv="$(grep -oE 'GLIBC_(PRIVATE|[3-9]\.[0-9]+)' <<< "$vout" | sort -u || true)"
  if [ -n "$bad_priv" ]; then
    echo "LINK GATE FAIL: $f references forbidden GLIBC version(s): $bad_priv" >&2
    exit 1
  fi
  local bad
  bad="$(grep -oE 'GLIBC_2\.[0-9]+' <<< "$vout" | sort -u | awk -v lim="$max_minor" -F. '$2 > lim { print }' || true)"
  if [ -n "$bad" ]; then
    echo "LINK GATE FAIL: $f requires GLIBC newer than 2.${max_minor}: $bad" >&2
    exit 1
  fi
}

check_libstdcxx_ceiling() {
  local f="$1"
  local vout
  vout="$(readelf -V "$f" 2>/dev/null || true)"
  local bad_cxx
  bad_cxx="$(grep -oE 'GLIBCXX_3\.4\.[0-9]+' <<< "$vout" | sort -u | awk -v lim="$MAX_GLIBCXX_PATCH" -F. '$3 > lim { print }' || true)"
  if [ -n "$bad_cxx" ]; then
    echo "LINK GATE FAIL: $f requires GLIBCXX newer than 3.4.${MAX_GLIBCXX_PATCH}: $bad_cxx" >&2
    exit 1
  fi
  local bad_abi
  bad_abi="$(grep -oE 'CXXABI_1\.3\.[0-9]+' <<< "$vout" | sort -u | awk -v lim="$MAX_CXXABI_PATCH" -F. '$3 > lim { print }' || true)"
  if [ -n "$bad_abi" ]; then
    echo "LINK GATE FAIL: $f requires CXXABI newer than 1.3.${MAX_CXXABI_PATCH}: $bad_abi" >&2
    exit 1
  fi
}

# 1. Unified crucible binary: ONLY core glibc/gcc_s (ZERO libpython/libssl/libstdc++/libjpeg/libwebp/libz/libamdhip64).
check_no_rpath "$BIN"
check_glibc_ceiling "$BIN" "$MAX_GLIBC_MINOR"
NEEDED="$(readelf -d "$BIN" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p')"
echo "crucible NEEDED:"
echo "$NEEDED" | sed 's/^/  /'
for lib in $NEEDED; do
  case "$lib" in
    libc.so.6|libm.so.6|libpthread.so.0|libdl.so.2|librt.so.1|libgcc_s.so.1|ld-linux-x86-64.so.2) ;;
    *)
      echo "LINK GATE FAIL: forbidden shared library in crucible: $lib" >&2
      exit 1
      ;;
  esac
done

# 2. Optional per-family .so plugins: ONLY crucible_plugin_v1 exported, ZERO RPATH, GLIBC/GLIBCXX/CXXABI ceilings, allow-listed NEEDED.
for so in "$@"; do
  [ -f "$so" ] || { echo "LINK GATE FAIL: missing plugin $so" >&2; exit 1; }
  check_no_rpath "$so"
  check_glibc_ceiling "$so" "$MAX_GLIBC_MINOR"
  EXPORTS="$(nm -D --defined-only "$so" | awk '{print $3}' | sort -u)"
  if [ "$EXPORTS" != "crucible_plugin_v1" ]; then
    echo "LINK GATE FAIL: $so exports unexpected symbols: $EXPORTS" >&2
    exit 1
  fi
  SO_NEEDED="$(readelf -d "$so" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p')"
  echo "$(basename "$so") NEEDED:"
  echo "$SO_NEEDED" | sed 's/^/  /'
  for lib in $SO_NEEDED; do
    case "$lib" in
      libc.so.6|libm.so.6|libpthread.so.0|libdl.so.2|librt.so.1|libgcc_s.so.1|ld-linux-x86-64.so.2|libamdhip64.so.7) ;;
      libstdc++.so.6)
        check_libstdcxx_ceiling "$so"
        ;;
      *)
        echo "LINK GATE FAIL: forbidden shared library in $so: $lib" >&2
        exit 1
        ;;
    esac
  done
done

echo "LINK GATE PASS (max GLIBC <= 2.${MAX_GLIBC_MINOR}, GLIBCXX <= 3.4.${MAX_GLIBCXX_PATCH}, CXXABI <= 1.3.${MAX_CXXABI_PATCH})"
