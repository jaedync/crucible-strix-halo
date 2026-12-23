#!/usr/bin/env bash
# Resilient, bounded apt-get package installer for GitHub Actions ubuntu-24.04 jobs.
# Tries warm local apt lists first (skipping apt-get update), restricts updates to Ubuntu's own
# ubuntu.sources (skipping unrelated third-party PPAs), applies short HTTP timeouts + IPv4, and
# falls back to archive.ubuntu.com if the runner's Azure mirror stalls.
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "usage: $0 <package>..." >&2
  exit 2
fi

APT_OPTS=(
  -o Acquire::Retries=2
  -o Acquire::http::Timeout=20
  -o Acquire::https::Timeout=20
  -o Acquire::ForceIPv4=true
  -o DPkg::Lock::Timeout=60
)

run_apt_install() {
  sudo env DEBIAN_FRONTEND=noninteractive timeout --kill-after=10 120 \
    apt-get install -y --no-install-recommends "${APT_OPTS[@]}" "$@"
}

run_apt_update() {
  sudo env DEBIAN_FRONTEND=noninteractive timeout --kill-after=10 60 \
    apt-get update "${APT_OPTS[@]}" "$@"
}

recover_dpkg() {
  sudo env DEBIAN_FRONTEND=noninteractive timeout --kill-after=10 60 \
    dpkg --configure -a >/dev/null 2>&1 || true
}

# 1. Fast path: install directly from warm runner apt lists (no apt-get update).
rc=0
run_apt_install -- "$@" || rc=$?
if [ "$rc" -eq 0 ]; then
  exit 0
fi
recover_dpkg

tmpdir=$(mktemp -d)
chmod 0755 "$tmpdir"
trap 'rm -rf "$tmpdir"' EXIT

# 2. Refresh Ubuntu's own package lists (skipping unrelated third-party PPAs in sources.list.d).
# If Stage 1 already timed out (124/137), skip retrying the primary mirror and go straight to archive.ubuntu.com.
if [ "$rc" -ne 124 ] && [ "$rc" -ne 137 ]; then
  if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then
    cp /etc/apt/sources.list.d/ubuntu.sources "$tmpdir/ubuntu.sources"
    chmod 0644 "$tmpdir/ubuntu.sources"
    SRC_OPTS=(-o Dir::Etc::sourcelist=/dev/null -o "Dir::Etc::sourceparts=$tmpdir")
  else
    SRC_OPTS=()
  fi

  if run_apt_update "${SRC_OPTS[@]}" && run_apt_install "${SRC_OPTS[@]}" -- "$@"; then
    exit 0
  fi
  recover_dpkg
fi

# 3. Fallback: bypass a stalled Azure mirror using official archive.ubuntu.com directly.
echo "apt_install: primary mirror failed or timed out; retrying with archive.ubuntu.com" >&2
codename="noble"
if [ -r /etc/os-release ]; then
  # shellcheck disable=SC1091
  parsed=$(. /etc/os-release && printf '%s' "${VERSION_CODENAME:-}")
  [ -n "$parsed" ] && codename="$parsed"
fi
cat >"$tmpdir/ubuntu.sources" <<EOF
Types: deb
URIs: http://archive.ubuntu.com/ubuntu/
Suites: ${codename} ${codename}-updates ${codename}-security
Components: main universe
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF
chmod 0644 "$tmpdir/ubuntu.sources"
FALLBACK_OPTS=(-o Dir::Etc::sourcelist=/dev/null -o "Dir::Etc::sourceparts=$tmpdir")
run_apt_update "${FALLBACK_OPTS[@]}"
run_apt_install "${FALLBACK_OPTS[@]}" -- "$@"
