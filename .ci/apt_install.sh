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

export DEBIAN_FRONTEND=noninteractive
APT_OPTS=(
  -o Acquire::Retries=2
  -o Acquire::http::Timeout=20
  -o Acquire::https::Timeout=20
  -o Acquire::ForceIPv4=true
  -o DPkg::Lock::Timeout=60
)

# 1. Fast path: install directly from warm runner apt lists (no apt-get update).
if timeout --kill-after=10 120 sudo apt-get install -y --no-install-recommends "${APT_OPTS[@]}" "$@"; then
  exit 0
fi
sudo dpkg --configure -a >/dev/null 2>&1 || true

# 2. Refresh Ubuntu's own package lists (skipping unrelated third-party PPAs in sources.list.d).
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then
  cp /etc/apt/sources.list.d/ubuntu.sources "$tmpdir/ubuntu.sources"
  SRC_OPTS=(-o Dir::Etc::sourcelist=/dev/null -o "Dir::Etc::sourceparts=$tmpdir")
else
  SRC_OPTS=()
fi

if timeout --kill-after=10 60 sudo apt-get update "${APT_OPTS[@]}" "${SRC_OPTS[@]}" &&
   timeout --kill-after=10 120 sudo apt-get install -y --no-install-recommends "${APT_OPTS[@]}" "${SRC_OPTS[@]}" "$@"; then
  exit 0
fi
sudo dpkg --configure -a >/dev/null 2>&1 || true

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
FALLBACK_OPTS=(-o Dir::Etc::sourcelist=/dev/null -o "Dir::Etc::sourceparts=$tmpdir")
timeout --kill-after=10 60 sudo apt-get update "${APT_OPTS[@]}" "${FALLBACK_OPTS[@]}"
timeout --kill-after=10 120 sudo apt-get install -y --no-install-recommends "${APT_OPTS[@]}" "${FALLBACK_OPTS[@]}" "$@"
