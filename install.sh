#!/usr/bin/env bash
# Crucible installer.
#
#   curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash -s -- --yes --model qwen4
#
# The default run installs the program files only. It downloads model files only with --model, --pack or --setup.
#
# What it does, in order:
#   1. checks this system and the tools it needs (git, curl, python3, sha256sum)
#   2. downloads SHA256SUMS and checks its pin
#   3. downloads the release archive (gfx1151, built with ROCm 10.2; requires ROCm 10.2+) into the same folder
#   4. checks the archive and each file against manifest.json before installation
#   5. checks that the libraries of the engine exist on this machine. A missing package is shown as an exact command,
#      and the installer asks once before it runs sudo
#   6. clones the source at the pinned tag (a normal git checkout, so updates work)
#   7. puts the server in build/ and the plugins in build/lib/, runs the read-only ./crucible doctor and shows the models
#      that fit this machine. With --setup, --pack or --model it hands over to ./crucible setup instead
# It never touches the boot loader, the kernel command line or any file outside the install folder, the install log and
# the folders of a package install that you approve. The whole script is one { ... } group: bash reads it to the
# closing brace before it runs a line, so a download that stops half way runs nothing.
#
# Environment (for mirrors and tests): CRUCIBLE_TAG, CRUCIBLE_RELEASE_BASE (https:// or file://), CRUCIBLE_REPO_URL,
# CRUCIBLE_DIR, CRUCIBLE_SUMS_SHA256, CRUCIBLE_TTY, CRUCIBLE_OS_RELEASE, CRUCIBLE_PROC, CRUCIBLE_SYS, CRUCIBLE_RUN,
# ROCM_PATH.

{
# PIN_SUMS_SHA256: the sha256 of SHA256SUMS of release PIN_TAG. The release step sets it in one commit on main after the
# release (tools/release_pin.py), so a tag's own copy has it empty. Scope of the pin:
#   it makes a replaced release file visible as a commit on main (who replaces SHA256SUMS must change this line too);
#   it does not protect against a person who can push to main.
# An empty pin gives a WARN line; a pin that is present and does not match stops the install (exit 4).
PIN_TAG="v0.63.0"
PIN_SUMS_SHA256="4e348f85c65083ace831c6a40ceb1f8796e785624c69b7954aeb2bafbb2844bb"
REPO_URL_DEFAULT="https://github.com/jaedync/crucible-strix-halo.git"
RELEASE_BASE_DEFAULT="https://github.com/jaedync/crucible-strix-halo/releases/download"
GPU_ARCH_NAME="gfx1151"
ROCM_SERIES="10.2"
TOTAL_STEPS=7
RAW_URL="https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh"
PIPE_CHAR="|"

# The options of ./crucible setup of release PIN_TAG and the values that each one takes. install.sh checks the options with
# this list before any download. tests/test_install_sh.py keeps it equal to tests/data/setup_options/<PIN_TAG>.txt; the
# release step writes both with `python3 -I tools/setup_options.py record <tag>` on the release commit.
SETUP_OPTIONS="
-h flag
--help flag
--model choice:qwen4,qwen4-4.5,qwen4-5.05,flash-next,flash-next-96g,flash-next-4.18,nemochonk,inkling2,inkling2-5.10,muse-glimmer,glm5,glm5-91g,hy4flash,hy4flash-xylo,deepseek,deepseek-1017,none
--pack choice:3.05,4.05,4.18
--models-dir value
--state-dir value
--no-state-dir flag
--state-disk-gib int
--state-write-gib-day int:0-65536
--no-disk-check flag
--port int
--bind value
--api-key flag
--no-api-key flag
--allowed-host value
--streams int:1-16
--ctx int
--layout choice:default,long,two-long
--yes flag
-y flag
--dry-run flag
--smoke flag
--service choice:yes,no
--private-runtime choice:yes,no
--ngram16 choice:yes,no
--abliterated choice:yes,no
--nemo-trunk choice:stock,full-k54
--download-anyway flag
--jobs int
--start-timeout int
--allow-rocm10 flag
"
# The disk size of each pack in GB (tools/crucible_cli/packs.py) and the smallest memory in KiB (tools/crucible_cli/doctor.py).
# The models: alias, smallest machine in GB, disk space in GB, Flash-Next pack or "-". tests/test_install_sh.py keeps this
# list equal to CATALOG in tools/crucible_cli/packs.py, so a wrong name or a machine that is too small stops the run early.
MODEL_TABLE="
qwen4 64 31 -
qwen4-4.5 64 39 -
qwen4-5.05 64 46 -
flash-next 128 110 4.05
flash-next-96g 96 90 3.05
flash-next-4.18 128 125 4.18
nemochonk 96 64 -
inkling2 64 16 -
inkling2-5.10 64 20 -
muse-glimmer 64 18 -
glm5 128 109 -
glm5-91g 128 98 -
hy4flash 128 116 -
hy4flash-xylo 128 115 -
deepseek 128 328 -
deepseek-1017 128 333 -
"
# Paged-KV models have a default conversation cache state folder (synced with packs.CATALOG paged_kv in tests/test_install_sh.py).
PAGED_KV_MODELS="qwen4 qwen4-4.5 qwen4-5.05 flash-next flash-next-96g flash-next-4.18 nemochonk inkling2 inkling2-5.10 muse-glimmer glm5 glm5-91g hy4flash hy4flash-xylo deepseek deepseek-1017"
MEM_MIN_KB=125829120
GTT_MIN_BYTES=130000000000
# The 96 GB class from 88 GiB and the 64 GB class from 56 GiB (tools/crucible_cli/machine.py): the GTT limit within 3 GiB
# of MemTotal less 1 GiB.
MEM_MID_KB=92274688
MEM_LOW_KB=58720256
# Above PLAIN_CTX the engine uses YaRN and setup refuses --state-dir (tools/crucible_cli/measured.py PLAIN_CTX and LAYOUTS,
# tools/crucible_cli/settings.py STATE_DIR_YARN_REFUSAL; tests/test_install_sh.py pins them equal).
PLAIN_CTX=262144
YARN_LAYOUTS="long two-long"
STATE_DIR_YARN_REFUSAL="Crucible cannot use --state-dir with a context above 262,144 tokens a session, because the engine then uses YaRN and keeps the conversation states in memory. Remove --state-dir, or use a context of 262,144 or less (--layout default or --ctx 262144)."

usage() {
  command_text "$(usage_text)"
  printf '\n'
}

usage_text() {
  cat <<'EOF'
Crucible installer

Usage:
  install.sh [install] [options]                   install Crucible, check this machine and list the models that fit it
  install.sh [install] --model ALIAS [options]     the same, then download that model and set it up
  install.sh status                                show what is installed
  install.sh update [options]                      update to the newest release
  install.sh uninstall [--yes] [--remove-models]   remove Crucible (asks once)
  install.sh engine                                fetch the release engine of the checked out tag (used by make update)

Options:
  --dir DIR         install folder (default $HOME/crucible)
  --tag vX.Y.Z      install this release (alias: --version); overrides CRUCIBLE_TAG
  --model ALIAS     download this model and set it up (for example qwen4 or nemochonk; ./crucible models lists them)
                    none saves the settings and downloads no model
  --setup           choose a model from a list: after the install, run ./crucible setup
  --source-build    verify the archive but skip binary installation; ./crucible setup builds it from source with the ROCm 10.2+ compiler
  --dry-run         show the plan and run the read-only machine checks; change nothing (exit 6: this machine cannot run Crucible)
  --yes, -y         no questions in ./crucible setup (the sudo question is never answered for you)
  --remove-models   with uninstall: also remove the model pack and the state folder
  -h, --help        show this text
Without --model, --setup or --pack, the installer downloads no model file.
Every other option goes to ./crucible setup, so it needs --setup, --model or --pack (for example --pack 4.05 --state-dir DIR;
--pack 3.05, 4.05 and 4.18 are the Flash-Next models). The installer checks these options before any download: use the full
names (./crucible setup --help lists them).

Steps: check the system, download SHA256SUMS and the release archive, check every sha256, check the libraries,
get the source at the pinned tag, put the engine in place, and run ./crucible doctor (or setup). Nothing runs before the sha256 check passes.
The installer asks once before it runs sudo, and shows the exact command first. It never changes the boot settings.
The log is $XDG_STATE_HOME/crucible/install.log (default ~/.local/state/crucible/install.log).
Exit codes: 0 done, 2 bad use or bad folder, 3 a package is needed (run the shown command, then run this again),
4 a download or a check failed, 5 the release engine cannot run on this machine, 6 this machine cannot run Crucible
(the dry run and step 1 check the GPU, the memory, the GPU memory limit, the HIP runtime and the disk; nothing is downloaded).
EOF
}

# ---- output and logging -------------------------------------------------------------------------------------------

log_line() {
  if [ -n "${LOG:-}" ] && [ ! -L "$LOG" ] && [ -w "$(dirname "$LOG")" ]; then
    printf '%s\n' "$*" >>"$LOG"
  fi
  return 0
}

redact_url() {
  local u=$1 scheme rest auth suffix
  case "$u" in
    https://* | http://*)
      scheme="${u%%://*}://"
      rest="${u#*://}"
      auth="${rest%%[/?#]*}"
      suffix="${rest#"$auth"}"
      case "$auth" in
        *@*) auth="REDACTED@${auth##*@}" ;;
      esac
      suffix="${suffix%%[?#]*}"
      printf '%s%s%s' "$scheme" "$auth" "$suffix"
      ;;
    *)
      printf '%s' "$u"
      ;;
  esac
}

redact_secret_url() {
  local text=$1 raw=$2 safe=$3 out=""
  if [ -z "$raw" ] || [ "$raw" = "$safe" ]; then
    printf '%s' "$text"
    return 0
  fi
  while [[ $text == *"$raw"* ]]; do
    out+="${text%%"$raw"*}$safe"
    text=${text#*"$raw"}
  done
  printf '%s' "$out$text"
}

command_text() {
  # No ${text//pat/rep}: with bash 5.2 patsub_replacement, an & in the replacement is the matched text, and that drops the
  # backslash that %q puts before &. Cut and join the text instead.
  local launcher rest="$*" out=""
  printf -v launcher '%q' "${DIR:-${CRUCIBLE_DIR:-$HOME/crucible}}/crucible"
  while [[ $rest == *./crucible* ]]; do
    out+="${rest%%./crucible*}$launcher"
    rest=${rest#*./crucible}
  done
  printf '%s' "$out$rest"
}

say() {
  local text
  text=$(command_text "$*")
  printf '%s\n' "$text"
  log_line "$text"
}

warn() {
  local text
  text=$(command_text "$*")
  printf '%s\n' "$text" >&2
  log_line "$text"
}

die() {
  local code=$1
  shift
  local text
  text=$(command_text "$*")
  printf 'install: %s\n' "$text" >&2
  log_line "install: $text"
  [ -n "${LOG:-}" ] && printf 'Log: %s\n' "$LOG" >&2
  exit "$code"
}

step() {
  say "[$1/$TOTAL_STEPS] $2"
}

cleanup() {
  [ -n "${WORK:-}" ] && [ -d "$WORK" ] && rm -rf -- "$WORK"
  [ -n "${CLONE_TMP:-}" ] && [ -d "$CLONE_TMP" ] && rm -rf -- "$CLONE_TMP"
  return 0
}

# ---- the terminal -------------------------------------------------------------------------------------------------

tty_file() {
  printf '%s' "${CRUCIBLE_TTY:-/dev/tty}"
}

have_tty() {
  local t
  t=$(tty_file)
  { : <"$t"; } 2>/dev/null
}

# ask_yn TEXT: one question, read from the terminal (stdin is the script when you pipe it). Anything but y or yes is no.
ask_yn() {
  local answer=""
  have_tty || return 1
  printf '%s (y/N) ' "$1"
  IFS= read -r answer <"$(tty_file)" || answer=""
  case "$answer" in
    y | Y | yes | YES | Yes) return 0 ;;
  esac
  return 1
}

# ---- arguments ----------------------------------------------------------------------------------------------------

parse_args() {
  CMD=install
  IN_CLONE=0
  DIR_ARG=""
  TAG_ARG=""
  DRY_RUN=0
  SOURCE_BUILD=0
  YES=0
  REMOVE_MODELS=0
  RUN_SETUP=0
  MODEL_ARG=""
  PASS=()
  local seen_cmd=0
  while [ $# -gt 0 ]; do
    case "$1" in
      install | status | update | uninstall | engine)
        if [ "$seen_cmd" = 0 ]; then
          CMD=$1
          seen_cmd=1
        else
          PASS+=("$1")
        fi
        ;;
      --dir)
        [ $# -ge 2 ] || die 2 "--dir needs a folder."
        DIR_ARG=$2
        shift
        ;;
      --dir=*) DIR_ARG=${1#--dir=} ;;
      --tag | --version)
        if [ $# -lt 2 ] || [ -z "$2" ]; then die 2 "$1 needs a release name, such as v0.37.2."; fi
        TAG_ARG=$2
        shift
        ;;
      --tag=* | --version=*)
        TAG_ARG=${1#*=}
        [ -n "$TAG_ARG" ] || die 2 "The release name must not be empty."
        ;;
      --model)
        case "${2:-}" in "" | -*) die 2 "--model needs a model name, such as qwen4. Nothing was downloaded." ;; esac
        MODEL_ARG=$2
        shift
        ;;
      --model=*)
        MODEL_ARG=${1#*=}
        [ -n "$MODEL_ARG" ] || die 2 "--model needs a model name, such as qwen4. Nothing was downloaded."
        ;;
      --setup) RUN_SETUP=1 ;;
      --dry-run) DRY_RUN=1 ;;
      --source-build) SOURCE_BUILD=1 ;;
      --remove-models) REMOVE_MODELS=1 ;;
      --yes | -y)
        YES=1
        PASS+=("--yes")
        ;;
      -h | --help) CMD=help ;;
      --)
        shift
        PASS+=("$@")
        break
        ;;
      *) PASS+=("$1") ;;
    esac
    shift
  done
  if [ "$CMD" = update ] && [ -n "$TAG_ARG" ]; then
    PASS+=("--tag" "$TAG_ARG")
  fi
}

# ---- the system ---------------------------------------------------------------------------------------------------

check_platform() {
  [ "$(uname -s)" = "Linux" ] || die 2 "Crucible runs on Linux only. This system is $(uname -s)."
  [ "$(uname -m)" = "x86_64" ] || die 2 "Crucible runs on x86-64 only. This machine is $(uname -m)."
}

# os_family: arch, debian, fedora, ostree or unknown. An ostree system (Bazzite, Silverblue and the other Fedora Atomic
# variants) has a read-only /usr, so dnf install fails on it. The rule is that of tools/crucible_cli/hostcheck.py.
os_family() {
  local file id like variant text
  file=${CRUCIBLE_OS_RELEASE:-/etc/os-release}
  id=$(sed -n 's/^ID=//p' "$file" 2>/dev/null | head -n 1 | tr -d '"')
  like=$(sed -n 's/^ID_LIKE=//p' "$file" 2>/dev/null | head -n 1 | tr -d '"')
  variant=$(sed -n 's/^VARIANT_ID=//p' "$file" 2>/dev/null | head -n 1 | tr -d '"')
  if [ -e "${CRUCIBLE_RUN:-/run}/ostree-booted" ]; then
    echo ostree
    return
  fi
  case "$id:$variant" in
    bazzite:* | *:*bazzite* | *:silverblue | *:kinoite | *:sericea | *:onyx | *:sway-atomic | *:budgie-atomic | *:iot)
      echo ostree
      return
      ;;
  esac
  text=" $id $like "
  case "$text" in
    *" arch "* | *" manjaro "*) echo arch ;;
    *" debian "* | *" ubuntu "*) echo debian ;;
    *" fedora "* | *" rhel "* | *" centos "*) echo fedora ;;
    *) echo unknown ;;
  esac
}

# pkg_for FAMILY NAME: the package that holds a library (by soname) or a tool. Empty when not known.
pkg_for() {
  local family=$1 name=$2
  [ "$family" != ostree ] || family=fedora
  case "$family:$name" in
    arch:libelf.so.1) echo libelf ;;
    debian:libelf.so.1) echo libelf1t64 ;;
    fedora:libelf.so.1) echo elfutils-libelf ;;
    arch:libdrm.so.2 | arch:libdrm_amdgpu.so.1) echo libdrm ;;
    debian:libdrm.so.2) echo libdrm2 ;;
    debian:libdrm_amdgpu.so.1) echo libdrm-amdgpu1 ;;
    fedora:libdrm.so.2 | fedora:libdrm_amdgpu.so.1) echo libdrm ;;
    arch:libnuma.so.1) echo numactl ;;
    debian:libnuma.so.1) echo libnuma1 ;;
    fedora:libnuma.so.1) echo numactl-libs ;;
    arch:libz.so.1) echo zlib ;;
    debian:libz.so.1) echo zlib1g ;;
    fedora:libz.so.1) echo zlib-ng-compat ;;
    arch:libzstd.so.1) echo zstd ;;
    debian:libzstd.so.1) echo libzstd1 ;;
    fedora:libzstd.so.1) echo libzstd ;;
    arch:libfmt.so.12) echo fmt ;;
    fedora:libfmt.so.12) echo fmt ;;
    arch:libglog.so.2) echo google-glog ;;
    debian:libglog.so.1) echo libgoogle-glog0v6t64 ;;
    fedora:libglog.so.2) echo glog ;;
    arch:libstdc++.so.6) echo gcc-libs ;;
    debian:libstdc++.so.6) echo libstdc++6 ;;
    fedora:libstdc++.so.6) echo libstdc++ ;;
    arch:tool-git | debian:tool-git | fedora:tool-git) echo git ;;
    debian:tool-python3-venv) echo python3-venv ;;
    arch:tool-python3) echo python ;;
    debian:tool-python3) echo "python3 python3-venv" ;;
    fedora:tool-python3) echo python3 ;;
    arch:tool-curl | debian:tool-curl | fedora:tool-curl) echo curl ;;
    arch:tool-sha256sum | debian:tool-sha256sum | fedora:tool-sha256sum) echo coreutils ;;
    arch:tool-make) echo "make gcc" ;;
    debian:tool-make) echo build-essential ;;
    fedora:tool-make) echo "make gcc-c++" ;;
  esac
}

# ostree_steps PACKAGES: a package on an OSTree system needs a new system image and a restart, so the user does it. Exits 3.
ostree_steps() {
  say ""
  say "These packages are missing: $1"
  say "This is an OSTree system with a read-only /usr, so the installer does not install packages. Use one of these ways:"
  say "  Fedora Atomic or Bazzite: add the packages to the system image, restart, then run the installer again:"
  say "    sudo rpm-ostree install --idempotent $1"
  say "    systemctl reboot"
  say "  distrobox or toolbox: make a Fedora container, then run the installer in it."
  say "  Podman: use the container image. docs/DOCKER.md has the commands."
  die 3 "Nothing was installed."
}

# ensure_packages FAMILY GROUP...: each GROUP is a string of package names. Show the exact commands, ask once, run them.
# The installer asks once per run: a second call (a package that only a later check finds) shows its command and stops.
# Exits 3 when the user does not run the commands.
SUDO_ASKED=0

ensure_packages() {
  local family=$1
  shift
  local groups=() g all="" update=() verb=() sudo_cmd=()
  for g in "$@"; do
    [ -n "$g" ] || continue
    groups+=("$g")
    all="$all $g"
  done
  [ ${#groups[@]} -gt 0 ] || return 0
  all=${all# }
  case "$family" in
    arch) verb=(pacman -S --needed --noconfirm) ;;
    debian)
      update=(apt-get update)
      verb=(apt-get install -y)
      ;;
    fedora) verb=(dnf install -y) ;;
    ostree) ostree_steps "$all" ;;
    *) die 3 "This system is not known. Install these packages with its package manager, then run this again: $all" ;;
  esac
  if command -v sudo >/dev/null 2>&1; then
    sudo_cmd=(sudo)
  else
    local plain=""
    [ ${#update[@]} -gt 0 ] && plain="${update[*]} && "
    for g in "${groups[@]}"; do plain="$plain${verb[*]} $g && "; done
    die 3 "sudo is not installed. As root, run: ${plain% && }"
  fi
  say ""
  say "These packages are missing: $all"
  say "The command to install them:"
  [ ${#update[@]} -gt 0 ] && say "  $(printf '%q ' "${sudo_cmd[@]}" "${update[@]}")"
  for g in "${groups[@]}"; do
    # shellcheck disable=SC2086
    say "  $(printf '%q ' "${sudo_cmd[@]}" "${verb[@]}" $g)"
  done
  if ! have_tty; then
    die 3 "No terminal is attached, so the installer does not run sudo. Run the command above yourself, then run the installer again."
  fi
  if [ "$SUDO_ASKED" = 1 ]; then
    die 3 "The installer asks for sudo once per run, and it asked already. Run the command above yourself, then run the installer again."
  fi
  SUDO_ASKED=1
  if ! ask_yn "Run it now? sudo may ask for your password."; then
    die 3 "Nothing was installed. Run the command above yourself, then run the installer again."
  fi
  if [ ${#update[@]} -gt 0 ]; then
    "${sudo_cmd[@]}" "${update[@]}" </dev/null || die 3 "The command failed: ${update[*]}"
  fi
  for g in "${groups[@]}"; do
    # shellcheck disable=SC2086
    "${sudo_cmd[@]}" "${verb[@]}" $g </dev/null || die 3 "The command failed: ${verb[*]} $g"
  done
}

# PENDING_PKGS: packages of missing tools. They are installed with the next package question (before the unpack, when the
# download can go on without them), so that a missing tool and a missing library give one question.
PENDING_PKGS=()

# venv_works: the python that setup will use can make a venv. A stock Ubuntu has python3 but not python3-venv.
venv_works() {
  local py tmp rc
  py=$(pick_python)
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/crucible-venv.XXXXXX") || return 0
  "${py:-python3}" -I -m venv "$tmp/venv" >/dev/null 2>&1
  rc=$?
  rm -rf -- "$tmp"
  return $rc
}

# check_tools [venv]: with "venv", a python3 that cannot make a venv counts as a missing tool (python3-venv).
# Only Debian and Ubuntu have a package for it; elsewhere venv comes with python, so setup reports the problem.
check_tools() {
  local family missing=() pkgs=() tool p now=0
  family=$(os_family)
  for tool in git curl python3 sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
  done
  if [ "${1:-}" = venv ] && command -v python3 >/dev/null 2>&1 && [ -n "$(pkg_for "$family" tool-python3-venv)" ] && ! venv_works; then
    missing+=(python3-venv)
  fi
  [ ${#missing[@]} -eq 0 ] && return 0
  for tool in "${missing[@]}"; do
    p=$(pkg_for "$family" "tool-$tool")
    [ -n "$p" ] || die 3 "The tool $tool is missing, and its package is not known for this system. Install it, then run this again."
    pkgs+=("$p")
    # The download and verification tools must be available before the library check.
    case "$tool" in curl | sha256sum | python3) now=1 ;; esac
  done
  if [ "$now" = 1 ]; then
    ensure_packages "$family" "${pkgs[*]}"
  else
    PENDING_PKGS=("${pkgs[@]}")
  fi
}

# settle_packages: install the packages of missing tools that are still pending (one question).
settle_packages() {
  [ ${#PENDING_PKGS[@]} -gt 0 ] || return 0
  ensure_packages "$(os_family)" "${PENDING_PKGS[*]}"
  PENDING_PKGS=()
}

python_note() {
  local v
  v=$(python3 -I -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null) || return 0
  if ! ver_ge "$v" "3.12"; then
    warn "Note: python3 is $v. ./crucible needs Python 3.12 or newer. If python3.12 is installed, the installer uses it."
  fi
}

ver_ge() {
  [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" = "$2" ]
}

pick_python() {
  local c
  if python3 -I -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
    return 0
  fi
  for c in python3.14 python3.13 python3.12; do
    if command -v "$c" >/dev/null 2>&1; then
      printf '%s' "$c"
      return 0
    fi
  done
}

# ---- the options of ./crucible setup ------------------------------------------------------------------------------

setup_opt_kind() {
  awk -v o="$1" '$1 == o { print $2; exit }' <<<"$SETUP_OPTIONS"
}

# num_gt A B: 0 when the digits A give a larger number than the digits B. The shell compare stops above 2^63-1 with an
# error, and setup takes any number, so compare the count of digits (without leading zeros) and then the digits.
num_gt() {
  local a=${1#"${1%%[!0]*}"} b=${2#"${2%%[!0]*}"}
  [ "${#a}" = "${#b}" ] || {
    [ "${#a}" -gt "${#b}" ]
    return
  }
  [[ $a > $b ]]
}

# check_value NAME KIND VALUE: stops (exit 2) when VALUE is not a value of option NAME.
check_value() {
  local name=$1 kind=$2 val=$3 list lo hi
  case "$kind" in
    choice:*)
      list=${kind#choice:}
      case ",$list," in
        *",$val,"*) return 0 ;;
      esac
      die 2 "$name must be one of ${list//,/, }, not '$val'. Nothing was downloaded."
      ;;
    int | int:*)
      [[ $val =~ ^[0-9]+$ ]] || die 2 "$name needs a number, not '$val'. Nothing was downloaded."
      if [ "$kind" != int ]; then
        lo=${kind#int:}
        hi=${lo#*-}
        lo=${lo%-*}
        { ! num_gt "$lo" "$val" && ! num_gt "$val" "$hi"; } || die 2 "$name must be from $lo to $hi, not $val. Nothing was downloaded."
      fi
      ;;
    value) [ -n "$val" ] || die 2 "$name needs a value. Nothing was downloaded." ;;
  esac
  return 0
}

# check_setup_args: every option that goes to ./crucible setup is one of its options with a good value. It runs before any
# download, so that a bad option does not stop the install after the downloads. Use the full option names.
check_setup_args() {
  local i=0 n=${#PASS[@]} a name val kind has
  while [ "$i" -lt "$n" ]; do
    a=${PASS[$i]}
    has=0
    case "$a" in
      --*=*)
        name=${a%%=*}
        val=${a#*=}
        has=1
        ;;
      -*) name=$a ;;
      *) die 2 "'$a' is not an option of ./crucible setup. Nothing was downloaded. See: install.sh --help" ;;
    esac
    kind=$(setup_opt_kind "$name")
    [ -n "$kind" ] || die 2 "$name is not an option of ./crucible setup (use the full option name). Nothing was downloaded. See: install.sh --help"
    if [ "$kind" = flag ]; then
      [ "$has" = 0 ] || die 2 "$name takes no value. Nothing was downloaded."
    else
      if [ "$has" = 0 ]; then
        i=$((i + 1))
        [ "$i" -lt "$n" ] || die 2 "$name needs a value. Nothing was downloaded."
        val=${PASS[$i]}
        case "$val" in -*) die 2 "$name needs a value, not '$val'. Nothing was downloaded." ;; esac
      fi
      check_value "$name" "$kind" "$val"
    fi
    i=$((i + 1))
  done
}

# check_state_dir_yarn: setup refuses --state-dir with a context above PLAIN_CTX (YaRN keeps the states in memory), so
# stop here with the same text, before the disk check and any download. Only the Flash-Next models use YaRN. With no
# model name, a setup without --model runs Flash-Next, and a setup with --model asks for the model and checks the context.
check_state_dir_yarn() {
  local ctx yarn=0 flash
  [ -n "$(setup_arg --state-dir)" ] || return 0
  setup_flag --no-state-dir && return 0
  case " $YARN_LAYOUTS " in *" $(setup_arg --layout) "*) yarn=1 ;; esac
  ctx=$(setup_arg --ctx)
  if [ -n "$MODEL" ]; then
    [ "$(model_field "$MODEL" 4)" != - ] && flash=1 || flash=0
  else
    setup_has_model && flash=0 || flash=1
  fi
  if [ "$flash" = 1 ] && [ -n "$ctx" ] && num_gt "$ctx" "$PLAIN_CTX"; then
    yarn=1
  fi
  [ "$yarn" = 0 ] || die 2 "$STATE_DIR_YARN_REFUSAL Nothing was downloaded."
  return 0
}

# setup_arg NAME: the last value of a setup option in PASS (empty when it is not given). setup_flag NAME: 0 when it is given.
setup_arg() {
  local i=0 n=${#PASS[@]} a out=""
  while [ "$i" -lt "$n" ]; do
    a=${PASS[$i]}
    case "$a" in
      "$1="*) out=${a#*=} ;;
      "$1") [ $((i + 1)) -lt "$n" ] && out=${PASS[$((i + 1))]} ;;
    esac
    i=$((i + 1))
  done
  printf '%s' "$out"
}

setup_flag() {
  local a
  for a in "${PASS[@]}"; do [ "$a" = "$1" ] && return 0; done
  return 1
}

# ---- the model of this run ----------------------------------------------------------------------------------------

# model_field ALIAS N: field N of the line of ALIAS in MODEL_TABLE (empty when it is not there).
model_field() {
  awk -v a="$1" -v n="$2" '$1 == a { print $n; exit }' <<<"$MODEL_TABLE"
}

model_has_paged_kv() {
  case " $PAGED_KV_MODELS " in
    *" $1 "*) return 0 ;;
    *) return 1 ;;
  esac
}

# setup_has_model: 0 when the setup that this run installs has --model. A clone at another commit has its own setup.
setup_has_model() {
  if [ "$own_source" = 1 ]; then
    grep -q '"--model"' "$DIR/tools/crucible_cli/cli.py" 2>/dev/null
  else
    [ -n "$(setup_opt_kind --model)" ]
  fi
}

# setup_has_sidecars: 0 when the setup of this run has the sidecars of nemochonk and qwen4. They came with --nemo-trunk.
setup_has_sidecars() {
  if [ "$own_source" = 1 ]; then
    grep -q '"--nemo-trunk"' "$DIR/tools/crucible_cli/cli.py" 2>/dev/null
  else
    [ -n "$(setup_opt_kind --nemo-trunk)" ]
  fi
}

# The models that setup --abliterated yes takes, when setup_has_sidecars.
ABLITERATED_MODELS="nemochonk qwen4 qwen4-5.05 flash-next flash-next-96g"

# check_sidecar_options NAME: stop before any download when the model NAME has no such sidecar.
check_sidecar_options() {
  setup_has_sidecars || return 0
  if [ "$(setup_arg --abliterated)" = yes ]; then
    case " $ABLITERATED_MODELS " in
      *" $1 "*) ;;
      *) die 2 "--abliterated yes is for ${ABLITERATED_MODELS// /, }, not for $1. Nothing was downloaded." ;;
    esac
  fi
  [ "$(setup_arg --nemo-trunk)" != full-k54 ] || [ "$1" = nemochonk ] ||
    die 2 "--nemo-trunk full-k54 is for nemochonk only, not for $1. Nothing was downloaded."
}

# check_flash_options NAME: setup refuses the Flash-Next options for the model NAME, so stop here before any download.
check_flash_options() {
  local flag=""
  [ -z "$(setup_arg --layout)" ] || flag=--layout
  [ "$(setup_arg --ngram16)" != yes ] || flag="--ngram16 yes"
  [ "$(setup_arg --abliterated)" != yes ] || setup_has_sidecars || flag="--abliterated yes"
  [ -z "$flag" ] || die 2 "$flag is for the Flash-Next models only ($(awk '$4 != "-" && NF { printf "%s%s", s, $1; s = ", " }' <<<"$MODEL_TABLE")), not for $1. Nothing was downloaded."
}

# plan_model: sets NEXT (ready: no model file; setup: run ./crucible setup; pull: ./crucible pull, for a release whose setup
# has no --model) and MODEL (the alias, or empty), and puts the model words in PASS. Stops (exit 2) on a wrong combination.
plan_model() {
  local pack a other="" none=0
  NEXT=ready
  MODEL=""
  pack=$(setup_arg --pack)
  [ -n "$pack" ] && MODEL=$(awk -v p="$pack" '$4 == p { print $1; exit }' <<<"$MODEL_TABLE")
  if [ -n "$MODEL_ARG" ]; then
    a=$(printf '%s' "$MODEL_ARG" | tr '[:upper:]' '[:lower:]')
    [ "$a" = none ] || [ -n "$(model_field "$a" 1)" ] || die 2 "'$MODEL_ARG' is not a model name. Use one of: $(awk 'NF { printf "%s, ", $1 }' <<<"$MODEL_TABLE")none. Nothing was downloaded."
    # The source catalog can add --model choices before the pinned setup supports them.
    if [ "$own_source" = 0 ] && [ "$TAG" = "$PIN_TAG" ]; then
      check_value --model "$(setup_opt_kind --model)" "$a"
    fi
    if [ -n "$pack" ] && [ "$MODEL" != "$a" ]; then
      die 2 "--pack $pack is the model $MODEL, not $a. Use --model only. Nothing was downloaded."
    fi
    if [ "$a" = none ]; then
      none=1
    else
      MODEL=$a
    fi
    if [ "$none" = 1 ] || [ "$(model_field "$a" 4)" = - ]; then
      check_flash_options "$a"
    fi
  fi
  [ "$none" = 0 ] || check_sidecar_options none
  [ -z "$MODEL" ] || check_sidecar_options "$MODEL"
  check_state_dir_yarn
  for a in "${PASS[@]}"; do
    case "$a" in
      --yes) ;;
      *)
        other=${a%%=*}
        break
        ;;
    esac
  done
  if [ -n "$pack" ] || [ "$RUN_SETUP" = 1 ]; then
    NEXT=setup
  fi
  if [ "$none" = 1 ]; then
    if setup_has_model; then
      NEXT=setup
      PASS+=("--model" none)
    elif [ "$NEXT" = setup ] || [ -n "$other" ]; then
      die 2 "The setup of release $TAG has no --model none. Use --model none without ${other:---setup}. Nothing was downloaded."
    fi
  elif [ -n "$MODEL_ARG" ]; then
    NEXT=setup
    pack=${pack:-$(model_field "$MODEL" 4)}
    if setup_has_model; then
      [ -n "$(setup_arg --pack)" ] || PASS+=("--model" "$MODEL")
    elif [ "$pack" != - ]; then
      [ -n "$(setup_arg --pack)" ] || PASS+=("--pack" "$pack")
    else
      NEXT=pull
      [ "$RUN_SETUP" = 0 ] || die 2 "The setup of release $TAG has no --model. Use --model $MODEL without --setup. Nothing was downloaded."
      [ -z "$other" ] || die 2 "$other is an option of ./crucible setup, and the setup of release $TAG does not run $MODEL. Use --model $MODEL without it. Nothing was downloaded."
    fi
  elif [ "$NEXT" = ready ] && [ -n "$other" ]; then
    die 2 "$other is an option of ./crucible setup. Add --setup, or name a model with --model. Nothing was downloaded."
  fi
}

# hub_dir: the Hugging Face cache, where ./crucible pull and ./crucible serve put model files.
hub_dir() {
  if [ -n "${HF_HUB_CACHE:-}" ]; then
    printf '%s' "$HF_HUB_CACHE"
  elif [ -n "${HF_HOME:-}" ]; then
    printf '%s' "$HF_HOME/hub"
  else
    printf '%s' "$HOME/.cache/huggingface/hub"
  fi
}

# ---- the read-only machine checks ---------------------------------------------------------------------------------

# free_kib PATH: free KiB on the file system of PATH (the nearest folder that exists).
free_kib() {
  local p=$1
  while [ ! -e "$p" ] && [ "$p" != / ]; do p=$(dirname "$p"); done
  df -Pk "$p" 2>/dev/null | awk 'NR == 2 { print $4 }'
}

# gpu_names: the gfx names of the GPUs that the kernel reports (kfd topology), else of rocminfo.
gpu_names() {
  local f v names=""
  for f in "$SYS_DIR"/class/kfd/kfd/topology/nodes/*/properties; do
    [ -r "$f" ] || continue
    v=$(awk '$1 == "gfx_target_version" { print $2; exit }' "$f")
    case "$v" in '' | 0) continue ;; esac
    [[ $v =~ ^[0-9]+$ ]] || continue
    names="$names gfx$((v / 10000))$(printf '%x' $(((v / 100) % 100)))$(printf '%x' $((v % 100)))"
  done
  if [ -z "$names" ] && [ -x "$ROCM_DIR/bin/rocminfo" ]; then
    names=$("$ROCM_DIR/bin/rocminfo" 2>/dev/null | grep -oE '\bgfx[0-9a-f]+\b' | sort -u | tr '\n' ' ')
  fi
  printf '%s' "$names" | tr ' ' '\n' | sed '/^$/d' | sort -u | tr '\n' ' ' | sed 's/ $//'
}

check_line() {
  say "  $(printf '%-4s' "$1")  $2"
}

# model_hint: what to use when the model needs a larger machine.
model_hint() {
  if [ "$MEM_CLASS" = 96 ] && [ -n "$(setup_arg --pack)" ]; then
    printf ' Use --pack 3.05.'
  else
    printf ' Use another model, for example --model qwen4.'
  fi
}

# machine_check: the read-only checks (no download, no root, no change). Sets CANNOT (the reasons that this machine cannot
# run Crucible) and FIXES (the problems that have a fix). The kernel line, the runtime and a full disk have a fix.
# The UMA frame buffer advice of the 96 GB memory line (machine.uma_advice in tools/crucible_cli/machine.py): only when
# the GPU has more than 1 GiB of VRAM. A 128 GB machine with a large frame buffer has a MemTotal of the 96 GB class.
uma_advice() {
  local f v best=0
  for f in "$SYS_DIR"/class/drm/card*/device/mem_info_vram_total; do
    [ -r "$f" ] || continue
    v=$(tr -dc '0-9' <"$f")
    if [ -n "$v" ] && [ "$v" -gt "$best" ]; then best=$v; fi
  done
  [ "$best" -gt 1073741824 ] || return 0
  printf ' The BIOS gives the GPU %s GiB of dedicated memory (UMA frame buffer). Set it to the smallest value (512 MB): the GPU uses the system memory through the GTT. On a 128 GB machine, that gives the 128 GB defaults.' "$(( (best + 536870912) / 1073741824 ))"
}

machine_check() {
  CANNOT=()
  FIXES=()
  local names mem gtt f best=0 need models free state gib
  say "Machine checks (read only):"
  names=$(gpu_names)
  case " $names " in
    *" $GPU_ARCH_NAME "*) check_line PASS "GPU: $GPU_ARCH_NAME (Radeon 8060S)" ;;
    "  ")
      check_line FAIL "GPU: no AMD GPU found. Crucible runs on $GPU_ARCH_NAME only (Ryzen AI Max+ 395, Radeon 8060S). On such a machine, check that the amdgpu driver is loaded: lsmod | grep amdgpu"
      CANNOT+=("no $GPU_ARCH_NAME GPU")
      ;;
    *)
      check_line FAIL "GPU: found $names; Crucible runs on $GPU_ARCH_NAME only (Ryzen AI Max+ 395, Radeon 8060S)"
      CANNOT+=("the GPU is $names, not $GPU_ARCH_NAME")
      ;;
  esac
  mem=$(awk '$1 == "MemTotal:" { print $2; exit }' "$PROC_DIR/meminfo" 2>/dev/null)
  local gtt_min=$GTT_MIN_BYTES need_gb line
  MEM_CLASS=0
  if [ -n "$mem" ] && [ "$mem" -ge "$MEM_LOW_KB" ]; then
    MEM_CLASS=64
    [ "$mem" -ge "$MEM_MID_KB" ] && MEM_CLASS=96
    [ "$mem" -ge "$MEM_MIN_KB" ] && MEM_CLASS=128
    [ "$MEM_CLASS" = 128 ] || gtt_min=$(((mem / 1048576 - 4) * 1073741824))
    need_gb=$(model_field "$MODEL" 2)
    line="memory: $((mem / 1048576)) GiB (a $MEM_CLASS GB machine)"
    if [ "${need_gb:-0}" -gt "$MEM_CLASS" ]; then
      check_line FAIL "$line; $MODEL needs a $need_gb GB machine.$(model_hint)$(uma_advice)"
      CANNOT+=("$MODEL does not fit $((mem / 1048576)) GiB")
    elif [ "$MEM_CLASS" = 128 ]; then
      check_line PASS "$line"
    else
      check_line PASS "$line.$(uma_advice)"
    fi
  else
    local memtext=unknown
    [ -n "$mem" ] && memtext="$((mem / 1048576)) GiB"
    check_line FAIL "memory: $memtext; Crucible needs a 64 GB, 96 GB or 128 GB machine (56 GiB or more)"
    CANNOT+=("the memory is $memtext, not 56 GiB or more")
  fi
  for f in "$SYS_DIR"/class/drm/card*/device/mem_info_gtt_total; do
    [ -r "$f" ] || continue
    gtt=$(tr -dc '0-9' <"$f")
    [ -n "$gtt" ] && [ "$gtt" -gt "$best" ] && best=$gtt
  done
  if [ "$best" -ge "$gtt_min" ]; then
    check_line PASS "GPU memory limit: $((best / 1000000000)) GB"
  elif [ "$best" -gt 0 ]; then
    local gtt_need="about 133 GB"
    [ "$MEM_CLASS" = 128 ] || [ "$MEM_CLASS" = 0 ] || gtt_need="$(((mem / 1048576 - 1) * 1024)) MiB on this $MEM_CLASS GB machine"
    check_line FAIL "GPU memory limit: $((best / 1000000000)) GB; it needs $gtt_need. Fix: two kernel parameters (./crucible setup shows the exact change, and applies it only after you type yes)"
    FIXES+=("the kernel parameters")
  else
    check_line WARN "GPU memory limit: not found in $SYS_DIR/class/drm (the amdgpu driver is not loaded?)"
  fi
  if ls "$ROCM_DIR"/lib/libamdhip64.so* >/dev/null 2>&1; then
    check_line PASS "HIP runtime: found under $ROCM_DIR"
  else
    check_line FAIL "HIP runtime: none under $ROCM_DIR. Fix: install the current ROCm (10.2 tested), or let ./crucible setup download a private runtime (--private-runtime yes)"
    FIXES+=("the HIP runtime")
  fi
  if [ -n "$MODEL" ]; then
    need=$(model_field "$MODEL" 3)
    models=$(setup_arg --models-dir)
    if [ -z "$models" ]; then
      models=$(hub_dir)
      # The setup of a release without --model puts a Flash-Next pack in the install folder.
      if [ "$NEXT" = setup ] && ! setup_has_model; then models=$DIR/models; fi
    fi
    case "$models" in \~/*) models=$HOME/${models#\~/} ;; esac
    free=$(free_kib "$models")
    if [ -z "$free" ]; then
      check_line WARN "disk for the model: the free space of $models is not known"
    elif [ "$((free * 1024 / 1000000000))" -ge "$need" ]; then
      check_line PASS "disk for the model: $((free * 1024 / 1000000000)) GB free for $MODEL (about $need GB)"
    else
      check_line FAIL "disk for the model: $((free * 1024 / 1000000000)) GB free in $models; $MODEL needs about $need GB. Fix: free the space, or choose another folder (--pack with --models-dir DIR, or HF_HUB_CACHE=DIR)"
      FIXES+=("the disk space for the model")
    fi
  fi
  # Paged-KV models have a state folder by default.
  if [ "$NEXT" != setup ] || { [ -z "$(setup_arg --state-dir)" ] && ! model_has_paged_kv "${MODEL:-none}"; }; then
    :
  elif setup_flag --no-state-dir; then
    check_line SKIP "disk for the conversation cache: in memory only (--no-state-dir)"
  else
    state=$(setup_arg --state-dir)
    [ -n "$state" ] || state=$HOME/.cache/crucible/states
    case "$state" in \~/*) state=$HOME/${state#\~/} ;; esac
    gib=$(setup_arg --state-disk-gib)
    [ -n "$gib" ] || gib=200
    free=$(free_kib "$state")
    # Compare whole GiB with num_gt: the shell reads 08 as octal, and a large limit wraps in $((gib * 1048576)).
    if [ -n "$free" ] && ! num_gt "$gib" "$((free / 1048576))"; then
      check_line PASS "disk for the conversation cache: $((free / 1048576)) GiB free, limit $gib GiB"
    elif [ -n "$free" ]; then
      check_line WARN "disk for the conversation cache: $((free / 1048576)) GiB free, limit $gib GiB. Lower the limit (--state-disk-gib N) or use --no-state-dir"
    fi
  fi
  if [ ${#CANNOT[@]} -gt 0 ]; then
    say "This machine cannot run Crucible: $(IFS=';'; printf '%s' "${CANNOT[*]}" | sed 's/;/; /g')."
  elif [ ${#FIXES[@]} -gt 0 ]; then
    say "This machine can run Crucible after the fixes above ($(IFS=';'; printf '%s' "${FIXES[*]}" | sed 's/;/; /g'))."
  else
    say "This machine can run Crucible."
  fi
}

# ---- settings -----------------------------------------------------------------------------------------------------

init_settings() {
  TAG=${TAG_ARG:-${CRUCIBLE_TAG:-$PIN_TAG}}
  [[ $TAG =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die 2 "The release tag must look like v0.34.0, not '$TAG'."
  REPO_URL=${CRUCIBLE_REPO_URL:-$REPO_URL_DEFAULT}
  case "$REPO_URL" in
    https://* | file://*) ;;
    *) die 2 "CRUCIBLE_REPO_URL must start with https:// or file://." ;;
  esac
  case "$REPO_URL" in
    *$'\n'* | *$'\r'*) die 2 "CRUCIBLE_REPO_URL must not contain control characters." ;;
  esac
  RELEASE_BASE=${CRUCIBLE_RELEASE_BASE:-$RELEASE_BASE_DEFAULT/$TAG}
  case "$RELEASE_BASE" in
    https://* | file://*) ;;
    *) die 2 "CRUCIBLE_RELEASE_BASE must start with https:// or file://." ;;
  esac
  case "$RELEASE_BASE" in
    *$'\n'* | *$'\r'*) die 2 "CRUCIBLE_RELEASE_BASE must not contain control characters." ;;
  esac
  # The built-in pin is for PIN_TAG only; CRUCIBLE_SUMS_SHA256 (a mirror, a test) pins any tag.
  SUMS_PIN=${CRUCIBLE_SUMS_SHA256:-}
  if [ -z "$SUMS_PIN" ] && [ "$TAG" = "$PIN_TAG" ]; then
    SUMS_PIN=$PIN_SUMS_SHA256
  fi
  ASSET="crucible-${TAG}-linux-x86_64-${GPU_ARCH_NAME}.tar.gz"
  ROCM_DIR=${ROCM_PATH:-/opt/rocm}
  while [[ $ROCM_DIR == */ ]]; do
    ROCM_DIR=${ROCM_DIR%/}
  done
  [ -n "$ROCM_DIR" ] || ROCM_DIR=/
  PROC_DIR=${CRUCIBLE_PROC:-/proc}
  SYS_DIR=${CRUCIBLE_SYS:-/sys}
  STATE_BASE=${XDG_STATE_HOME:-$HOME/.local/state}
  while [[ $STATE_BASE == */ ]]; do
    STATE_BASE=${STATE_BASE%/}
  done
  LOG_DIR="$STATE_BASE/crucible"
  LOG_PATH="$LOG_DIR/install.log"
  if [ -n "$DIR_ARG" ]; then
    DIR=$DIR_ARG
  elif [ -n "${CRUCIBLE_DIR:-}" ]; then
    DIR=$CRUCIBLE_DIR
  else
    DIR=$HOME/crucible
    # status, update and uninstall from the copy of this script inside an install
    local here="" self=${BASH_SOURCE[0]:-}
    here=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd -P) || here=""
    if [ -n "$here" ] && [ -f "$here/.git/crucible-install" ] && [ "$CMD" != install ]; then
      DIR=$here
    fi
    # install from the install.sh of a clone (the no-pipe way): use that clone, never clone again. A pipe has no script file.
    if [ "$CMD" = install ] && [ -n "$self" ] && [ -f "$self" ] && [ -n "$here" ] && is_clone "$here"; then
      DIR=$here
      IN_CLONE=1
    fi
  fi
  case "$DIR" in
    /*) ;;
    *) DIR="$PWD/$DIR" ;;
  esac
  while [[ $DIR == */ ]]; do
    DIR=${DIR%/}
  done
  case "$DIR" in
    "" | "$HOME" | /usr | /etc | /var | /opt | /bin | /lib | /boot | /root | /home | /tmp | /srv | /sys | /proc | /dev)
      die 2 "The install folder '$DIR' is a system or home folder. Use a new folder, for example --dir \$HOME/crucible."
      ;;
  esac
}

# is_clone DIR: 0 when DIR is a git checkout of Crucible that holds this script (a clone, or a worktree of one).
is_clone() {
  [ -e "$1/.git" ] && [ -f "$1/crucible" ] && [ -f "$1/VERSION" ] && [ -f "$1/install.sh" ]
}

start_log() {
  local old_umask
  if [ -L "$LOG_DIR" ]; then
    return 0
  fi
  old_umask=$(umask)
  umask 077
  if mkdir -p "$LOG_DIR" 2>/dev/null; then
    chmod 0700 "$LOG_DIR" 2>/dev/null || true
    if [ ! -L "$LOG_PATH" ] && { [ ! -e "$LOG_PATH" ] || [ -f "$LOG_PATH" ]; }; then
      if : >>"$LOG_PATH" 2>/dev/null && chmod 0600 "$LOG_PATH" 2>/dev/null; then
        LOG=$LOG_PATH
      fi
    fi
  fi
  umask "$old_umask"
  [ -n "${LOG:-}" ] && log_line "---- $(date -u +%Y-%m-%dT%H:%M:%SZ) install.sh $CMD tag=$TAG dir=$DIR"
  return 0
}

# ---- the install folder -------------------------------------------------------------------------------------------

# dir_state: fresh | same | other | foreign | symlink | unowned
dir_state() {
  if [ -L "$DIR" ]; then
    echo symlink
    return
  fi
  if [ ! -e "$DIR" ]; then
    echo fresh
    return
  fi
  local owner me
  owner=$(stat -c %u -- "$DIR" 2>/dev/null) || owner=""
  me=$(id -u 2>/dev/null) || me=""
  if [ ! -O "$DIR" ] || [ -z "$owner" ] || [ "$owner" != "$me" ]; then
    echo unowned
    return
  fi
  if [ -d "$DIR" ] && [ -r "$DIR" ] && [ -x "$DIR" ] && [ -z "$(ls -A "$DIR" 2>/dev/null)" ]; then
    echo fresh
    return
  fi
  if [ -e "$DIR/.git" ] && [ -f "$DIR/crucible" ] && [ -f "$DIR/VERSION" ]; then
    local head tagc
    head=$(git -C "$DIR" rev-parse HEAD 2>/dev/null) || head=""
    tagc=$(git -C "$DIR" rev-parse "refs/tags/$TAG^{commit}" 2>/dev/null) || tagc=""
    if [ -n "$head" ] && [ "$head" = "$tagc" ]; then
      echo same
    else
      echo other
    fi
    return
  fi
  echo foreign
}

json_get() {
  sed -n "s/.*\"$2\": *\"\\([^\"]*\\)\".*/\\1/p" "$1" 2>/dev/null | head -n 1
}

file_sha256() {
  sha256sum "$1" | cut -d ' ' -f 1
}

# A piped install must check the download before it can use any code from the checkout.
bundle_tool() {
  python3 -I - "$@" <<'PYTHON'
"""The release format. Keep the standalone copy in install.sh identical (see test_unified_release_assets)."""
import contextlib
import gzip
import hashlib
import json
import re
import tarfile
import zlib

ARCH = "gfx1151"
ROCM_SERIES = "10.2"
FAMILIES = ("deepseekv41", "flashnext", "glm5next", "hy4flash", "inkling2", "muse_glimmer", "nemochonk", "qwen4")
FILES = ("crucible", *(f"libcrucible_{family}.so" for family in FAMILIES))
MAX_UNPACKED = 4 << 30
MAX_MANIFEST = 1 << 20
FIVE_PLUGIN_TAGS = (
    "v0.44.27", "v0.44.28", "v0.44.29", "v0.44.30", "v0.44.31", "v0.44.32", "v0.44.33", "v0.45.0", "v0.45.1",
)
SIX_PLUGIN_TAGS = (
    "v0.46.0", "v0.46.1", "v0.46.2", "v0.46.3", "v0.46.4", "v0.46.5", "v0.46.6", "v0.46.7", "v0.46.8",
    "v0.47.0", "v0.48.0", "v0.48.1", "v0.49.0", "v0.50.0", "v0.51.0", "v0.51.1", "v0.51.2", "v0.51.3",
    "v0.51.4", "v0.51.5", "v0.51.6", "v0.52.0", "v0.53.0", "v0.54.0", "v0.55.0",
)
SEVEN_PLUGIN_TAGS = ("v0.56.0", "v0.57.0", "v0.58.0", "v0.58.1", "v0.58.2")


def published_families(tag):
    # Only these published tags shipped fewer plugins. Never infer the list from the download.
    if tag in FIVE_PLUGIN_TAGS:
        return ("deepseekv41", "flashnext", "glm5next", "inkling2", "qwen4")
    if tag in SIX_PLUGIN_TAGS:
        return ("deepseekv41", "flashnext", "glm5next", "inkling2", "nemochonk", "qwen4")
    if tag in SEVEN_PLUGIN_TAGS:
        return ("deepseekv41", "flashnext", "glm5next", "inkling2", "muse_glimmer", "nemochonk", "qwen4")
    return FAMILIES


def published_files(tag):
    return ("crucible", *(f"libcrucible_{family}.so" for family in published_families(tag)))


def asset_name(tag):
    return f"crucible-{tag}-linux-x86_64-{ARCH}.tar.gz"


def sums_hash(data, name):
    match = re.fullmatch(rb"([0-9a-f]{64}) [ *]" + re.escape(name.encode()) + rb"\n?", data)
    if not match:
        raise ValueError(f"SHA256SUMS must list only {name} with one SHA-256 hash.")
    return match[1].decode()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in the release manifest.")
    return result


def check_manifest(m, tag, commit=None, files=None):
    expected_files = FILES if files is None else tuple(files)
    if not isinstance(m, dict) or type(m.get("schema_version")) is not int or m["schema_version"] != 2:
        raise ValueError("Unknown release manifest format.")
    for key, expected in (("tag", tag), ("arch", ARCH), ("rocm_series", ROCM_SERIES)):
        if m.get(key) != expected:
            raise ValueError(f"Release manifest {key} is {m.get(key)!r}, expected {expected!r}.")
    if not isinstance(m.get("commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", m["commit"]):
        raise ValueError("Invalid release manifest commit.")
    if commit is not None and m["commit"] != commit:
        raise ValueError(f"Release manifest commit {m['commit']} differs from the commit of tag {tag} ({commit}).")
    for key in ("glibc_floor", "glibcxx_floor"):
        if not isinstance(m.get(key), str) or not re.fullmatch(r"(?:[0-9]{1,6}(?:\.[0-9]{1,6}){0,3})?", m[key]):
            raise ValueError(f"Invalid {key} in the release manifest.")
    for key in ("needs_extra", "rocm_needs"):
        if not isinstance(m.get(key), list) or not all(
            isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", n) for n in m[key]
        ):
            raise ValueError(f"Invalid library list: {key}.")
    build_info = m.get("build_info")
    members = m.get("members")
    if not isinstance(build_info, dict) or not isinstance(members, dict) or set(members) != set(expected_files):
        plugin_count = sum(1 for n in expected_files if n != "crucible")
        raise ValueError(f"The release manifest must include build_info, the server and all {plugin_count} plugins.")
    for name, entry in members.items():
        if (not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] <= 0
                or not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
            raise ValueError(f"Invalid size or SHA-256 for {name}.")
    if build_info.get("dirty") != "0":
        raise ValueError("Release manifest build_info.dirty must be '0'.")
    if build_info.get("commit") != m["commit"]:
        raise ValueError("Release manifest build_info.commit differs from the release manifest commit.")
    flashnext = members.get("libcrucible_flashnext.so")
    if flashnext is not None and build_info.get("binary_sha256") != flashnext["sha256"]:
        raise ValueError("Release manifest build_info.binary_sha256 differs from libcrucible_flashnext.so.")


def _copy(src, size, dst):
    digest = hashlib.sha256()
    while size:
        chunk = src.read(min(size, 1 << 20))
        if not chunk:
            raise ValueError("Truncated release archive.")
        digest.update(chunk)
        if dst is not None:
            dst.write(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def verify(path, tag, commit=None, output=None, *, published=False):
    """Check the current build by default. Standalone consumers can request a published tag's file list."""
    files = published_files(tag) if published else FILES
    remaining = {*files, "manifest.json"}
    actual = {}
    total = 0
    try:
        with gzip.open(path, "rb") as src:
            while remaining:
                # Read fixed headers, so extended names and sparse maps cannot allocate unbounded memory.
                item = tarfile.TarInfo.frombuf(src.read(512), "utf-8", "strict")
                name = item.name
                if name not in remaining or item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or item.linkname:
                    raise ValueError(f"Unexpected, duplicate or non-regular archive member: {name!r}.")
                remaining.remove(name)
                total += item.size
                if item.size <= 0 or total > MAX_UNPACKED or (name == "manifest.json" and item.size > MAX_MANIFEST):
                    raise ValueError(f"Archive member {name} is empty or too large.")
                if name == "manifest.json":
                    manifest = json.loads(src.read(item.size).decode(), object_pairs_hook=_unique)
                    check_manifest(manifest, tag, commit, files=files)
                else:
                    with output(name) if output else contextlib.nullcontext() as dst:
                        actual[name] = {"size": item.size, "sha256": _copy(src, item.size, dst)}
                if any(src.read(-item.size % 512)):
                    raise ValueError(f"Invalid archive padding after {name}.")
            # Consume the end markers and gzip trailer. Do not ignore a second archive or a bad CRC.
            tail = src.read(tarfile.RECORDSIZE + 1025)
            if len(tail) < 1024 or len(tail) % 512 or len(tail) > tarfile.RECORDSIZE + 512 or any(tail):
                raise ValueError("Unexpected member or invalid end of release archive.")
    except (tarfile.TarError, OSError, EOFError, zlib.error, RecursionError) as exc:
        raise ValueError(f"Cannot unpack the release archive: {exc}") from exc
    for name in files:
        if actual[name] != manifest["members"][name]:
            raise ValueError(f"The size or SHA-256 of {name} does not match the release manifest.")
    return manifest


def installed_path(build, name):
    return build / name if name == "crucible" else build / "lib" / name


def check_install(build, record, tag, files=None):
    expected_files = FILES if files is None else tuple(files)
    check_manifest(record, tag, files=expected_files)
    if record.get("asset") != asset_name(tag) or record.get("format") != 2:
        raise ValueError("Invalid release record.")
    if any(d.is_symlink() for d in (build, build / "lib", build / "engine")):
        raise ValueError("Linked build folder.")
    for name in expected_files:
        path = installed_path(build, name)
        entry = record["members"][name]
        if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or changed file: {path}")
        with path.open("rb") as src:
            if _copy(src, entry["size"], None) != entry["sha256"]:
                raise ValueError(f"Invalid SHA-256: {path}")

import ast
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path


def _read_regular_bounded(path, max_bytes):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"{Path(path).name} is too large.")
        with os.fdopen(fd, "rb", closefd=False) as src:
            data = src.read(max_bytes + 1)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"{Path(path).name} is too large.")
    return data


def _read_bundle_meta(path):
    # Parse statically with AST; never import or execute code from an existing checkout.
    if path.stat().st_size > MAX_MANIFEST:
        raise ValueError("Bundle verifier is too large.")
    tree = ast.parse(Path(path).read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("ARCH", "ROCM_SERIES", "FAMILIES"):
                values[name] = ast.literal_eval(node.value)
    return values


def bundle_compat(path, tag):
    values = _read_bundle_meta(Path(path))
    return (
        values.get("ARCH") == ARCH
        and values.get("ROCM_SERIES") == ROCM_SERIES
        and isinstance(values.get("FAMILIES"), (tuple, list))
        and tuple(values["FAMILIES"]) == published_families(tag)
    )


def prior_bundle_files(repo):
    cur = Path(repo)
    for part in ("tools", "crucible_cli", "bundle.py"):
        cur = cur / part
        if cur.is_symlink():
            return None
    if not cur.is_file():
        return None
    try:
        values = _read_bundle_meta(cur)
    except (OSError, UnicodeDecodeError, ValueError, SyntaxError, RecursionError):
        return None
    families = values.get("FAMILIES")
    if (
        values.get("ARCH") != ARCH
        or values.get("ROCM_SERIES") != ROCM_SERIES
        or not isinstance(families, (tuple, list))
        or not families
        or not all(isinstance(f, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", f) for f in families)
        or len(set(families)) != len(families)
    ):
        return None
    return ("crucible", *(f"libcrucible_{family}.so" for family in families))


def retired_engines(engines):
    # Keep developer builds. Only retire files whose hashes still match the old installer record.
    record = engines / "release.json"
    if not record.is_file() or record.is_symlink():
        return
    try:
        old = json.loads(record.read_text(), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return  # A damaged record proves no ownership.
    if isinstance(old, dict) and old.get("format") == 1:
        for name, key in (("crucible", "engine_sha256"), ("crucible-qwen4", "qwen4_sha256")):
            path = engines / name
            if not path.is_symlink() and path.is_file() and old.get(key):
                with path.open("rb") as src:
                    if _copy(src, path.stat().st_size, None) == old[key]:
                        yield path


def place(work, build, tag):
    for folder in (build, build / "lib", build / "engine"):
        if folder.is_symlink():
            raise ValueError(f"Refusing a linked folder: {folder}")
        folder.mkdir(exist_ok=True)
    # Copy across file systems before the first rename. Keep the old files until the record is in place.
    targets = {name: installed_path(build, name) for name in published_files(tag)}
    targets["release.json"] = build / "engine/release.json"
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        stage = Path(tmp)
        for name, dst in targets.items():
            if dst.is_symlink() or (dst.exists() and not dst.is_file()):
                raise ValueError(f"Invalid install target: {dst}")
            shutil.copyfile(work / name, stage / name)
            (stage / name).chmod(0o644 if name == "release.json" else 0o755)
            if dst.exists():
                os.link(dst, stage / (name + ".old"))
        changed = []
        retired = []
        try:
            for path in retired_engines(build / "engine"):
                path.replace(stage / (path.name + ".legacy"))
                retired.append(path)
            for name, dst in targets.items():
                (stage / name).replace(dst)
                changed.append(name)
        except (OSError, ValueError):
            for path in retired:
                (stage / (path.name + ".legacy")).replace(path)
            for name in reversed(changed):
                old = stage / (name + ".old")
                if old.exists():
                    old.replace(targets[name])
                else:
                    targets[name].unlink()
            raise


try:
    action, root, tag, *args = sys.argv[1:]
    root = Path(root)
    if action == "status":
        record = root / "engine/release.json"
        if record.is_symlink() or not record.is_file():
            sys.exit(1)
        data = json.loads(record.read_text(), object_pairs_hook=_unique)
        try:
            check_install(root, data, tag, files=published_files(tag))
        except ValueError:
            if not args:
                raise
            prior = prior_bundle_files(Path(args[0]))
            if not prior or prior == published_files(tag):
                raise
            check_install(root, data, tag, files=prior)
    elif action == "place":
        place(root, Path(args[0]), tag)
    elif action == "hash":
        print(sums_hash(_read_regular_bounded(root / "SHA256SUMS", 1024), asset_name(tag)))
    elif action == "compat":
        cur = Path(args[0]) if args else Path.cwd()
        for part in ("tools", "crucible_cli", "bundle.py"):
            cur = cur / part
            if cur.is_symlink():
                sys.exit(1)
        if not cur.is_file() or not bundle_compat(cur, tag):
            sys.exit(1)
    elif action == "verify":
        name = asset_name(tag)
        expected_commit = args[1] if len(args) > 1 and args[1] else None
        if args[0] == "1":
            m = verify(root / name, tag, commit=expected_commit, output=None, published=True)
        else:
            with tempfile.TemporaryDirectory(dir=root) as unpack_dir:
                unpack = Path(unpack_dir)
                m = verify(root / name, tag, commit=expected_commit, output=lambda n: (unpack / n).open("xb"), published=True)
                for member in published_files(tag):
                    (unpack / member).replace(root / member)
        (root / "release.json").write_text(json.dumps({**m, "format": 2, "asset": name}) + "\n")
        print(m["commit"], m["glibc_floor"], m["glibcxx_floor"], *m["needs_extra"], sep="\n")
except (OSError, ValueError, RecursionError, SyntaxError) as exc:
    sys.exit(str(exc))
PYTHON
}

engine_record_ok() {
  bundle_tool status "$DIR/build" "$TAG" 2>/dev/null
}

# ---- download and checks ------------------------------------------------------------------------------------------

fetch() {
  local name=$1 url="$RELEASE_BASE/$1" safe_url safe_base opts=(-fsSL) limit=3221225472 err=""
  safe_url=$(redact_url "$url")
  safe_base=$(redact_url "$RELEASE_BASE")
  [ "$name" = SHA256SUMS ] && limit=1024
  [ -t 2 ] && opts=(-fL --progress-bar)
  # https or a local file at the start; a redirect may go to https only (never to http, never to a file).
  opts+=(--max-filesize "$limit" --tlsv1.2 --proto '=https,file' --proto-redir '=https')
  log_line "download $safe_url"
  if [ -t 2 ] && [ "$url" = "$safe_url" ]; then
    if ! curl "${opts[@]}" --retry 3 --connect-timeout 20 -o "$WORK/$name.part" -- "$url" </dev/null 2>>"${LOG:-/dev/null}"; then
      rm -f -- "$WORK/$name.part"
      die 4 "The download of $safe_url failed. Nothing was installed. Check the network and run this again. To build the engine from source instead, run again with --source-build."
    fi
  else
    if ! err=$(curl "${opts[@]}" --retry 3 --connect-timeout 20 -o "$WORK/$name.part" -- "$url" </dev/null 2>&1); then
      if [ -n "$err" ]; then
        err=$(redact_secret_url "$err" "$url" "$safe_url")
        err=$(redact_secret_url "$err" "$RELEASE_BASE" "$safe_base")
        log_line "$err"
      fi
      rm -f -- "$WORK/$name.part"
      die 4 "The download of $safe_url failed. Nothing was installed. Check the network and run this again. To build the engine from source instead, run again with --source-build."
    fi
  fi
  mv -f -- "$WORK/$name.part" "$WORK/$name"
}

# ---- the libraries of the target ------------------------------------------------------------------------------------

ldconfig_list() {
  local exe
  exe=$(command -v ldconfig 2>/dev/null || true)
  [ -n "$exe" ] || for exe in /sbin/ldconfig /usr/sbin/ldconfig; do [ -x "$exe" ] && break; done
  [ -x "$exe" ] && "$exe" -p 2>/dev/null
  return 0
}

# lib_present NAME: the ldconfig list is the truth for the system folders. Folders are scanned only when ldconfig gives no list.
lib_present() {
  local name=$1 d dirs
  printf '%s\n' "$LDLIST" | grep -q "[[:space:]]$(printf '%s' "$name" | sed 's/[.+]/\\&/g') " && return 0
  dirs=("$ROCM_DIR/lib" "$ROCM_DIR/lib64" "$ROCM_DIR/lib/llvm/lib" "$ROCM_DIR/lib/rocm_sysdeps/lib" "$ROCM_DIR/llvm/lib")
  for d in "$ROCM_DIR"/core-*/lib "$ROCM_DIR"/core-*/lib/llvm/lib "$ROCM_DIR"/core-*/lib/rocm_sysdeps/lib; do
    [ -d "$d" ] && dirs+=("$d")
  done
  [ -z "$LDLIST" ] && dirs+=(/usr/lib /usr/lib64 /lib64 /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu)
  for d in "${dirs[@]}"; do
    [ -e "$d/$name" ] && return 0
  done
  return 1
}

elf_deps_tool() {
  python3 -I - "$@" <<'PYTHON'
import os
import re
import subprocess
import sys
from pathlib import Path

ROCM_PREFIXES = ("libamdhip", "libhsa", "libamd_comgr", "libhiprtc", "libroc")


def is_within(path, root):
    try:
        path.resolve().relative_to(root)
        return True
    except ValueError:
        return False


def rocm_lib_dirs(rocm_root):
    candidates = [
        rocm_root / "lib",
        rocm_root / "lib64",
        rocm_root / "lib/llvm/lib",
        rocm_root / "lib/rocm_sysdeps/lib",
        rocm_root / "llvm/lib",
    ]
    for pattern in ("core-*/lib", "core-*/lib/llvm/lib", "core-*/lib/rocm_sysdeps/lib"):
        candidates.extend(sorted(rocm_root.glob(pattern)))
    dirs = []
    seen = set()
    for cand in candidates:
        if cand.is_dir():
            real = cand.resolve()
            if real not in seen and is_within(real, rocm_root):
                seen.add(real)
                dirs.append(real)
    return dirs


def read_elf_dyn(path, rocm_root):
    env = {**os.environ, "LC_ALL": "C"}
    proc = subprocess.run(["readelf", "-d", "-W", "--", str(path)], capture_output=True, text=True, env=env, check=False)
    out = proc.stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)
    for dep in needed:
        if not dep or "/" in dep or "\x00" in dep or dep in (".", ".."):
            sys.exit(f"Invalid ELF DT_NEEDED entry: {dep!r}")
    origin = str(path.resolve().parent)
    rpaths = []
    for match in re.finditer(r"\((?:RPATH|RUNPATH)\)\s+Library r(?:un)?path: \[([^\]]*)\]", out):
        for raw_dir in match.group(1).split(":"):
            if not raw_dir or "\x00" in raw_dir:
                continue
            expanded = raw_dir.replace("${ORIGIN}", origin).replace("$ORIGIN", origin)
            if not expanded.startswith("/"):
                continue
            cand = Path(expanded)
            if cand.is_dir():
                real = cand.resolve()
                if is_within(real, rocm_root) and real not in rpaths:
                    rpaths.append(real)
    return needed, rpaths


def main():
    rocm_root = Path(sys.argv[1]).resolve()
    binaries = [Path(arg) for arg in sys.argv[2:] if Path(arg).is_file()]
    rocm_dirs = rocm_lib_dirs(rocm_root)
    queue = []
    found_any_elf = False
    for binary in binaries:
        needed, rpaths = read_elf_dyn(binary, rocm_root)
        if needed:
            found_any_elf = True
            for dep in needed:
                queue.append((dep, rpaths))
    if not found_any_elf:
        sys.exit(10)
    seen = set()
    external = []
    while queue:
        dep, parent_rpaths = queue.pop(0)
        if dep in seen:
            continue
        seen.add(dep)
        if dep.startswith(("linux-vdso", "ld-linux")):
            continue
        resolved = None
        for folder in (*parent_rpaths, *rocm_dirs):
            cand = folder / dep
            if cand.is_file() and is_within(cand, rocm_root):
                resolved = cand.resolve()
                break
        if resolved is not None:
            sub_needed, sub_rpaths = read_elf_dyn(resolved, rocm_root)
            merged = list(dict.fromkeys([*sub_rpaths, *parent_rpaths]))
            for sub_dep in sub_needed:
                queue.append((sub_dep, merged))
        elif dep.startswith(ROCM_PREFIXES):
            continue
        else:
            external.append(dep)
    for dep in external:
        print(dep)


if __name__ == "__main__":
    main()
PYTHON
}

# Fills ENGINE_USABLE (1 or 0), ENGINE_WHY and MISSING (library names). A missing library is not a reason for the source
# build: ROCm needs it too. It is a package to install.
check_target() {
  ELF_CHECKED=0
  ENGINE_USABLE=1
  ENGINE_WHY=""
  MISSING=()
  LDLIST=$(ldconfig_list)
  local have lib libcxx
  have=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{ print $2 }')
  if [ -n "$GLIBC_MIN" ] && ! [[ $have =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
    ENGINE_USABLE=0
    ENGINE_WHY="Cannot verify glibc on this system. The release needs glibc $GLIBC_MIN or newer."
    return 0
  fi
  if [ -n "$GLIBC_MIN" ] && ! ver_ge "$have" "$GLIBC_MIN"; then
    ENGINE_USABLE=0
    ENGINE_WHY="This system has glibc $have. The release engine needs glibc $GLIBC_MIN or newer."
    return 0
  fi
  libcxx=$(printf '%s\n' "$LDLIST" | awk '$1 == "libstdc++.so.6" { print $NF; exit }')
  if [ -z "$LDLIST" ]; then
    local d
    for d in /usr/lib /usr/lib64 /lib64 /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu; do
      if [ -f "$d/libstdc++.so.6" ]; then libcxx="$d/libstdc++.so.6"; break; fi
    done
  fi
  if [ -n "$GLIBCXX_MIN" ] && [ ! -r "$libcxx" ]; then
    MISSING+=("libstdc++.so.6")
  elif [ -n "$GLIBCXX_MIN" ]; then
    local pat
    pat="GLIBCXX_$(printf '%s' "$GLIBCXX_MIN" | sed 's/\./\\./g')"
    if ! LC_ALL=C grep -aqE "${pat}([^0-9]|\$)" "$libcxx"; then
      ENGINE_USABLE=0
      ENGINE_WHY="The libstdc++ of this system is older than GLIBCXX_$GLIBCXX_MIN, which the release engine needs."
      return 0
    fi
  fi
  # Only the local ROCm installation determines which indirect libraries are necessary.
  # Read ELF DT_NEEDED and RPATH/RUNPATH statically with readelf -d -W; never execute ldd or an untrusted dynamic loader.
  local has_rocm=0 deps_out="" deps_rc=0
  if [ -d "$ROCM_DIR/lib" ] || compgen -G "$ROCM_DIR/core-*/lib" >/dev/null; then
    has_rocm=1
  fi
  if [ "$has_rocm" = 1 ] && [ -f "$WORK/crucible" ] && command -v readelf >/dev/null 2>&1; then
    deps_rc=0
    deps_out=$(elf_deps_tool "$ROCM_DIR" "$WORK/crucible" "$WORK"/libcrucible_*.so) || deps_rc=$?
    if [ "$deps_rc" = 0 ]; then
      ELF_CHECKED=1
      while IFS= read -r lib; do
        [ -n "$lib" ] || continue
        if ! lib_present "$lib"; then
          printf '%s\n' "${MISSING[@]:-}" | grep -qxF "$lib" || MISSING+=("$lib")
        fi
      done <<<"$deps_out"
    elif [ "$deps_rc" != 10 ]; then
      die 4 "Invalid library dependency in the release binary. Nothing was installed."
    fi
  fi
  if [ "$ELF_CHECKED" = 0 ]; then
    for lib in "${NEEDS[@]}"; do
      lib_present "$lib" || MISSING+=("$lib")
    done
  fi
  return 0
}

# hip_runtime_note: one line about the HIP runtime of this machine. It never stops the install and never asks for an older
# version. ROCm 10.2 or later is current; any older or unknown version is named with the ROCm 10.2+ requirement and private-runtime hint.
# The version comes from $ROCM_DIR/.info/version, else from the file name of libamdhip64 (7.17.26434 is 10.2, 7.16.26385 is 10.1, 7.2.53211 is 7.2.4).
hip_runtime_note() {
  HIP_CURRENT=0
  local ver="" f name major minor rest
  if [ -r "$ROCM_DIR/.info/version" ]; then
    ver=$(head -n 1 "$ROCM_DIR/.info/version" 2>/dev/null | tr -d '[:space:]')
  fi
  if [ -z "$ver" ]; then
    for f in "$ROCM_DIR"/lib/libamdhip64.so.*; do
      [ -e "$f" ] || continue
      name=${f##*/}
      case "${name#libamdhip64.so.}" in
        7.17.26434) ver=10.2 ;;
        7.16.26385) ver=10.1 ;;
        7.2.53211) ver=7.2.4 ;;
      esac
      [ -n "$ver" ] && break
    done
  fi
  if [ -z "$ver" ]; then
    if ls "$ROCM_DIR"/lib/libamdhip64.so.* >/dev/null 2>&1; then
      say "  HIP runtime: found under $ROCM_DIR, version not known. Requires ROCm 10.2+ (run ./crucible setup --private-runtime yes or install ROCm 10.2+)."
    else
      say "  HIP runtime: none found under $ROCM_DIR. Install the current ROCm (10.2+ tested), or let ./crucible setup offer a private runtime."
    fi
    return 0
  fi
  major=${ver%%.*}
  rest=${ver#*.}
  if [ "$rest" = "$ver" ]; then minor=0; else minor=${rest%%[.-]*}; fi
  case "$major" in
    '' | *[!0-9]*) say "  HIP runtime: ROCm $ver. Requires ROCm 10.2+ (run ./crucible setup --private-runtime yes or install ROCm 10.2+)."; return 0 ;;
  esac
  case "$minor" in
    '' | *[!0-9]*) minor=0 ;;
  esac
  if [ "$major" -gt 10 ] || { [ "$major" -eq 10 ] && [ "$minor" -ge 2 ]; }; then
    HIP_CURRENT=1
    say "  HIP runtime: ROCm $ver (current)."
  else
    say "  HIP runtime: ROCm $ver. Requires ROCm 10.2+ (run ./crucible setup --private-runtime yes or upgrade to ROCm 10.2+)."
  fi
}

# lib_packages: LIB_PKGS = the packages for MISSING. Stops (exit 3) when a library has no known package.
lib_packages() {
  local family lib p unknown=()
  family=$(os_family)
  LIB_PKGS=()
  for lib in "${MISSING[@]}"; do
    p=$(pkg_for "$family" "$lib")
    if [ -n "$p" ]; then LIB_PKGS+=("$p"); else unknown+=("$lib"); fi
  done
  if [ ${#unknown[@]} -gt 0 ]; then
    if [ ${#LIB_PKGS[@]} -gt 0 ]; then
      say "These libraries have a known package: ${MISSING[*]}"
    fi
    die 3 "No package is known on this system for: ${unknown[*]}. These libraries come with ROCm or your system. Install them (the ROCm install page for your release lists them), then run this again."
  fi
}

install_missing_libraries() {
  lib_packages
  ensure_packages "$(os_family)" "${LIB_PKGS[*]}"
}

# ---- steps 2 to 5: the engine --------------------------------------------------------------------------------------

remote_tag_commit() {
  local out peeled="" direct="" sha ref safe_url
  safe_url=$(redact_url "$REPO_URL")
  out=$(git -c protocol.ext.allow=never ls-remote --tags -- "$REPO_URL" "refs/tags/$TAG" "refs/tags/$TAG^{}" </dev/null 2>/dev/null) ||
    die 4 "Could not verify tag $TAG in $safe_url. Nothing was installed."
  while IFS=$'\t' read -r sha ref; do
    case "$ref" in
      "refs/tags/$TAG^{}") peeled=$sha ;;
      "refs/tags/$TAG") direct=$sha ;;
    esac
  done <<<"$out"
  sha=${peeled:-$direct}
  [[ $sha =~ ^[0-9a-f]{40}$ ]] || die 4 "The repository $safe_url has no tag $TAG. Nothing was installed."
  printf '%s' "$sha"
}

get_pin() {
  local skip_unpack=${1:-$SOURCE_BUILD} want meta
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/crucible-install.XXXXXX") || die 4 "Could not make a temp folder."
  step 2 "Download and check SHA256SUMS for $TAG"
  fetch SHA256SUMS
  if [ -z "$SUMS_PIN" ]; then
    warn "WARN no pin for SHA256SUMS of $TAG: the check finds a damaged download, not a replaced release file."
  elif [ "$(file_sha256 "$WORK/SHA256SUMS")" != "$SUMS_PIN" ]; then
    die 4 "SHA256SUMS does not match the hash that is pinned in this installer. Nothing was installed."
  fi
  want=$(bundle_tool hash "$WORK" "$TAG") || die 4 "Invalid SHA256SUMS. Nothing was installed."
  step 3 "Download $ASSET"
  fetch "$ASSET"
  step 4 "Check the archive and its manifest (ROCm $ROCM_SERIES)"
  [ "$(file_sha256 "$WORK/$ASSET")" = "$want" ] || die 4 "The sha256 of $ASSET does not match SHA256SUMS. Nothing was installed."
  if [ -z "${EXPECTED_COMMIT:-}" ] && [ -z "$SUMS_PIN" ]; then
    if command -v git >/dev/null 2>&1; then
      EXPECTED_COMMIT=$(remote_tag_commit) || exit $?
    else
      # Without git installed yet, verify archive metadata only and defer unpack until git checks the tag commit.
      skip_unpack=1
    fi
  fi
  if [ "$skip_unpack" = 0 ] && [ -z "$SUMS_PIN" ]; then
    [ -n "${EXPECTED_COMMIT:-}" ] || die 4 "Could not resolve expected commit for tag $TAG. Nothing was installed."
  fi
  UNPACKED=0
  bundle_tool verify "$WORK" "$TAG" "$skip_unpack" "${EXPECTED_COMMIT:-}" >"$WORK/meta" || die 4 "Invalid release archive. Nothing was installed."
  [ "$skip_unpack" = 0 ] && UNPACKED=1
  mapfile -t meta <"$WORK/meta"
  MAN_COMMIT=${meta[0]}
  GLIBC_MIN=${meta[1]}
  GLIBCXX_MIN=${meta[2]}
  NEEDS=("${meta[@]:3}")
  say "  Archive and member sha256 checks passed."
}

get_engine() {
  get_pin
  step 5 "Check the libraries of the server and plugins on this machine"
  check_target
  if [ ${#PENDING_PKGS[@]} -gt 0 ]; then
    local groups=("${PENDING_PKGS[*]}")
    if [ "$ENGINE_USABLE" = 1 ] && [ ${#MISSING[@]} -gt 0 ]; then
      say "  Missing: ${MISSING[*]}"
      lib_packages
      groups+=("${LIB_PKGS[*]}")
    fi
    ensure_packages "$(os_family)" "${groups[@]}"
    PENDING_PKGS=()
    if [ "${UNPACKED:-0}" = 0 ] && [ "$SOURCE_BUILD" = 0 ]; then
      if [ -z "${EXPECTED_COMMIT:-}" ] && [ -z "$SUMS_PIN" ]; then
        EXPECTED_COMMIT=$(remote_tag_commit) || exit $?
      fi
      if [ -z "$SUMS_PIN" ]; then
        [ -n "${EXPECTED_COMMIT:-}" ] || die 4 "Could not resolve expected commit for tag $TAG. Nothing was installed."
      fi
      bundle_tool verify "$WORK" "$TAG" 0 "${EXPECTED_COMMIT:-}" >"$WORK/meta" || die 4 "Invalid release archive. Nothing was installed."
      UNPACKED=1
    fi
    check_target
  fi
  if [ "$ENGINE_USABLE" = 1 ] && [ ${#MISSING[@]} -gt 0 ]; then
    say "  Missing: ${MISSING[*]}"
    install_missing_libraries
    check_target
    [ ${#MISSING[@]} -eq 0 ] || die 3 "These libraries are still missing: ${MISSING[*]}. Install them, then run this again."
  fi
  if [ "$ENGINE_USABLE" = 1 ]; then
    if [ "${ELF_CHECKED:-0}" = 1 ]; then
      say "  Libraries: readelf finds every library of the engine."
    else
      say "  Libraries: all ${#NEEDS[@]} needed libraries are present (besides ROCm and the base system)."
    fi
  else
    say "  $ENGINE_WHY"
  fi
  hip_runtime_note
}

place_engine() {
  local head
  head=$(git -C "$DIR" rev-parse HEAD) || die 4 "Cannot check the installed commit."
  [ "$head" = "$MAN_COMMIT" ] || die 4 "The checkout does not match the commit in the release manifest."
  bundle_tool place "$WORK" "$TAG" "$DIR/build" || die 4 "Could not install the release in $DIR/build."
}

# ---- step 6: the source --------------------------------------------------------------------------------------------

clone_checked() {
  local dest=$1 commit head safe_url err=""
  safe_url=$(redact_url "$REPO_URL")
  log_line "git clone $safe_url $TAG"
  if ! err=$(git -c protocol.ext.allow=never -c advice.detachedHead=false clone --quiet --branch "$TAG" -- "$REPO_URL" "$dest" </dev/null 2>&1); then
    if [ -n "$err" ]; then
      err=$(redact_secret_url "$err" "$REPO_URL" "$safe_url")
      log_line "$err"
    fi
    die 4 "git clone of $TAG failed. Nothing was installed. Check the network and the log."
  fi
  commit=$(git -C "$dest" rev-parse "refs/tags/$TAG^{commit}" 2>/dev/null) || die 4 "The clone has no tag $TAG."
  # git clone --branch takes a branch before a tag of the same name. What is checked out must be the tag commit.
  head=$(git -C "$dest" rev-parse HEAD 2>/dev/null) || head=""
  [ "$head" = "$commit" ] || die 4 "The files that were cloned are not the commit of tag $TAG ($commit). The repository has a branch with the name of the tag. Nothing was installed."
  if [ -n "${MAN_COMMIT:-}" ] && [ "$commit" != "$MAN_COMMIT" ]; then
    die 4 "The commit of tag $TAG ($commit) is not the commit in the release manifest ($MAN_COMMIT). Nothing was installed."
  fi
  [ -f "$dest/crucible" ] || die 4 "The clone has no ./crucible command. Nothing was installed."
}

get_source() {
  local state=$1 parent
  if [ "$state" = same ]; then
    if [ -L "$DIR" ] || [ ! -d "$DIR" ] || [ ! -O "$DIR" ]; then
      die 4 "$DIR changed during install. Nothing was installed."
    fi
    [ "$(git -C "$DIR" rev-parse HEAD)" = "$MAN_COMMIT" ] || die 4 "The checkout does not match the commit in the release manifest."
    say "  The source is at $TAG already."
    return 0
  fi
  parent=$(dirname "$DIR")
  mkdir -p "$parent" || die 4 "Could not make $parent."
  CLONE_TMP=$(mktemp -d "$parent/.crucible-install.XXXXXX") || die 4 "Could not make a folder in $parent."
  clone_checked "$CLONE_TMP/src"
  if [ -L "$DIR" ]; then
    die 4 "$DIR is a symbolic link. Nothing was installed."
  fi
  if [ -e "$DIR" ]; then
    if [ ! -d "$DIR" ] || [ ! -O "$DIR" ]; then
      die 4 "$DIR changed during install. Nothing was installed."
    fi
    rmdir -- "$DIR" 2>/dev/null || die 4 "$DIR is no longer empty or cannot be replaced. Nothing was installed."
  fi
  mv -T -- "$CLONE_TMP/src" "$DIR" || die 4 "Could not move the source to $DIR."
  rmdir -- "$CLONE_TMP" 2>/dev/null || true
  CLONE_TMP=""
  if [ -L "$DIR" ] || [ ! -d "$DIR" ] || [ ! -O "$DIR" ]; then
    die 4 "$DIR changed during install. Nothing was installed."
  fi
  printf 'installed by install.sh, tag %s\n' "$TAG" >"$DIR/.git/crucible-install"
  say "  Source at $TAG ($MAN_COMMIT) in $DIR"
}

# ---- hand over -------------------------------------------------------------------------------------------------------

hand_over() {
  local py=""
  cd "$DIR" || die 4 "Cannot enter $DIR."
  py=$(pick_python)
  say ""
  say "[7/$TOTAL_STEPS] Run ./crucible setup in $DIR"
  say "Install log: ${LOG:-none}"
  cleanup
  local cmd=(./crucible)
  [ -n "$py" ] && cmd=("$py" ./crucible)
  if [ ! -t 0 ] && have_tty; then
    exec "${cmd[@]}" setup "${PASS[@]}" <"$(tty_file)"
  fi
  exec "${cmd[@]}" setup "${PASS[@]}"
}

# pull_model: the download of a model that the setup of this release does not know. ./crucible pull needs no setup.
pull_model() {
  step 7 "Download $MODEL with ./crucible pull"
  "${CRU[@]}" pull "$MODEL" </dev/null || die 4 "The download of $MODEL stopped. To continue it, run: ./crucible pull $MODEL"
  say ""
  say "Crucible $TAG is installed in $DIR. Start the server with:"
  say "  ./crucible serve $MODEL"
}

# next_commands: the end of an install without a model.
next_commands() {
  say ""
  say "Crucible is installed in $DIR. No model was downloaded. Next, run one of these commands:"
  if [ -f build/crucible ]; then
    [ -n "${HIP_CURRENT:-}" ] || hip_runtime_note >/dev/null
    if [ "$HIP_CURRENT" = 0 ]; then
      say "  ./crucible setup --private-runtime yes   run this first: it downloads a private ROCm 10.2 runtime, then lets you choose a model"
    fi
    [ "$MEM_CLASS" -ge 96 ] && say "  ./crucible serve nemochonk   download NemoChonk Nano ($(model_field nemochonk 3) GB) one time, then serve it"
    say "  ./crucible serve qwen4       download Qwen4-35B ($(model_field qwen4 3) GB) one time, then serve it"
  else
    say "  make crucible build/lib/libcrucible_qwen4.so   build the server and the Qwen4 plugin from this source"
    say "    (./crucible setup builds the plugin of the model that you choose)"
  fi
  say "  ./crucible setup             choose a model from a list, save the settings, and install the service if you want it"
  [ -f tools/crucible_cli/api_key_cmd.py ] && say "  ./crucible api-key           make the API key file for a server that other machines use"
  say "  ./crucible models            show this list of models again"
  say "Install log: ${LOG:-none}"
}

# finish: the last step. The install stays good when the doctor finds a problem: it prints the fix, and nothing started yet.
finish() {
  [ "$NEXT" != setup ] || hand_over
  local py
  cd "$DIR" || die 4 "Cannot enter $DIR."
  py=$(pick_python)
  CRU=(./crucible)
  [ -n "$py" ] && CRU=("$py" ./crucible)
  if [ "$NEXT" = pull ]; then
    pull_model
    exit 0
  fi
  step 7 "Check this machine with ./crucible doctor (read only)"
  "${CRU[@]}" doctor --no-disk-check --no-state-dir </dev/null ||
    say "The doctor found a problem. Apply the fix of each FAIL line before you start a model."
  say ""
  say "Models and their fit on this machine:"
  "${CRU[@]}" models </dev/null || warn "./crucible models failed. Run it again to see the list."
  next_commands
  exit 0
}

# needs_venv: 0 when the setup of this run makes a Python environment. A setup with --model makes one only for --ngram16
# and for the --abliterated sidecars that need a conversion or the hf command (nemochonk needs neither).
needs_venv() {
  [ "$NEXT" = setup ] || return 1
  setup_has_model || return 0
  [ "$(setup_arg --ngram16)" = yes ] || { [ "$(setup_arg --abliterated)" = yes ] && [ "$MODEL" != nemochonk ]; }
}

cmd_install() {
  check_platform
  local state
  state=$(dir_state)
  # A clone that is not at the release tag: setup builds the engine from this source, and nothing is downloaded.
  local own_source=0 ref=""
  if [ "$IN_CLONE" = 1 ] && [ "$state" = other ]; then
    own_source=1
    ref=$(git -C "$DIR" describe --tags --always --dirty 2>/dev/null || echo unknown)
  fi
  case "$state" in
    symlink) die 2 "$DIR is a symbolic link. Choose a real folder with --dir. Nothing was changed." ;;
    unowned) die 2 "$DIR is owned by another user. Choose a folder you own with --dir. Nothing was changed." ;;
    foreign) die 2 "$DIR exists and is not empty, and it is not a Crucible install. Choose another folder with --dir, or move it away. Nothing was changed." ;;
    other) [ "$own_source" = 1 ] || die 2 "$DIR is a Crucible checkout at another release than $TAG. To move it to the newest release, run: $DIR/install.sh update" ;;
  esac
  check_setup_args
  plan_model
  if [ "$NEXT" = pull ] && { [ "$own_source" = 1 ] || [ "$SOURCE_BUILD" = 1 ]; }; then
    die 2 "--model $MODEL needs the release files. Run this again without --source-build. Nothing was downloaded."
  fi
  if [ "$DRY_RUN" = 1 ]; then
    say "Plan (nothing is changed):"
    say "  release:        $TAG"
    say "  install folder: $DIR ($state)"
    say "  files:          $(redact_url "$RELEASE_BASE")/{SHA256SUMS,$ASSET}"
    say "  SHA256SUMS pin: $([ -n "$SUMS_PIN" ] && echo "${SUMS_PIN:0:16}..." || echo "none (a WARN line; the check finds a damaged download only)")"
    if [ "$IN_CLONE" = 1 ]; then
      say "  source:         this clone ($DIR)$([ "$own_source" = 1 ] && echo " at $ref, not at $TAG")"
    else
      say "  source:         $(redact_url "$REPO_URL") at tag $TAG"
    fi
    say "  engine:         $([ "$SOURCE_BUILD" = 1 ] || [ "$own_source" = 1 ] && echo 'built from source by ./crucible setup' || echo 'release engine, checked by sha256')"
    case "$NEXT" in
      setup) say "  then:           ./crucible setup ${PASS[*]:-}" ;;
      pull) say "  then:           ./crucible pull $MODEL ($(model_field "$MODEL" 3) GB)" ;;
      *) say "  then:           ./crucible doctor and ./crucible models; no model is downloaded" ;;
    esac
    say ""
    machine_check
    [ ${#CANNOT[@]} -eq 0 ] || return 6
    if [ "$NEXT" = ready ]; then
      say "After the install, start a model with: $([ "$MEM_CLASS" -ge 96 ] && printf '%s' './crucible serve nemochonk or ')./crucible serve qwen4"
    fi
    return 0
  fi
  start_log
  trap cleanup EXIT
  step 1 "Check this system"
  machine_check
  [ ${#CANNOT[@]} -eq 0 ] || die 6 "Nothing was downloaded or changed."
  check_tools "$(needs_venv && echo venv)"
  python_note
  say "  Linux x86-64, install folder $DIR"
  if [ "$own_source" = 1 ]; then
    for n in 2 3 4 5 6; do step "$n" "Skipped: this clone is at $ref, not at release $TAG"; done
    say "  The engine comes from a build of this source (no download of an engine). Nothing is cloned."
    settle_packages
    finish
  fi
  if [ "$state" = same ] && [ "$SOURCE_BUILD" = 0 ] && engine_record_ok; then
    say "Crucible $TAG is already installed in $DIR (engine checked)."
    settle_packages
    finish
  fi
  EXPECTED_COMMIT=""
  if [ "$state" = same ]; then
    EXPECTED_COMMIT=$(git -C "$DIR" rev-parse HEAD) || die 4 "Cannot check the installed commit."
  fi
  if [ "$SOURCE_BUILD" = 1 ]; then
    get_pin
    step 5 "Skipped (--source-build): ./crucible setup builds the engine from source"
    USE_ENGINE=0
  else
    get_engine
    USE_ENGINE=$ENGINE_USABLE
  fi
  settle_packages
  step 6 "Get the source at $TAG"
  get_source "$state"
  if [ "$USE_ENGINE" = 1 ]; then
    if [ "$state" = same ] && [ -f "$DIR/build/crucible" ] && [ ! -f "$DIR/build/engine/release.json" ]; then
      say "  A local build is in $DIR/build already. It is kept; setup uses it."
    else
      place_engine
      say "  Release engine placed in $DIR/build/crucible and $DIR/build/lib"
    fi
  elif [ "$SOURCE_BUILD" = 0 ]; then
    say "  Setup will build the engine from source with the ROCm 10.2+ compiler, because the release engine cannot run here."
  fi
  finish
}

# engine: the release engine for the tag that is checked out in DIR (used by tools/release_make.sh)
cmd_engine() {
  check_platform
  if [ ! -f "$DIR/crucible" ] || [ ! -d "$DIR/.git" ]; then die 2 "$DIR is not a Crucible checkout."; fi
  [ "$(dir_state)" = same ] || die 5 "$DIR is not at the release $TAG, so there is no release engine for it."
  EXPECTED_COMMIT=$(git -C "$DIR" rev-parse HEAD) || die 4 "Cannot check the installed commit."
  start_log
  trap cleanup EXIT
  check_tools
  get_engine
  settle_packages
  [ "$ENGINE_USABLE" = 1 ] || die 5 "$ENGINE_WHY"
  place_engine
  say "Release engine $TAG placed in $DIR/build/crucible and $DIR/build/lib"
}

is_install() {
  [ -f "$DIR/crucible" ] && [ -d "$DIR/.git" ]
}

cmd_status() {
  if ! is_install; then
    say "Crucible is not installed in $DIR. To install it, run: curl -fsSL $RAW_URL $PIPE_CHAR bash"
    return 1
  fi
  local ref port unit setup
  ref=$(git -C "$DIR" describe --tags --exact-match HEAD 2>/dev/null || git -C "$DIR" rev-parse --short HEAD 2>/dev/null)
  say "Crucible in $DIR"
  say "  Version:  $ref"
  if engine_record_ok_any; then
    say "  Engine:   release engine $(json_get "$DIR/build/engine/release.json" tag) (sha256 checked)"
  elif [ -f "$DIR/build/crucible" ] || [ -f "$DIR/build/engine/crucible" ]; then
    say "  Engine:   source build (or an engine that changed after the install)"
  else
    say "  Engine:   none yet (setup builds it or installs it)"
  fi
  if [ -f "$DIR/.crucible/setup-state.json" ] && command -v python3 >/dev/null 2>&1; then
    setup=$(python3 -I -c 'import json,sys
d = json.load(open(sys.argv[1])).get("steps", {})
n = sum(1 for v in d.values() if v.get("status") == "done")
print("%d of %d steps done" % (n, len(d)) + "".join("; %s: %s" % (k, v.get("status")) for k, v in d.items() if v.get("status") != "done"))' "$DIR/.crucible/setup-state.json" 2>/dev/null) || setup=""
    [ -n "$setup" ] && say "  Setup:    $setup"
  else
    say "  Setup:    not run yet (run: $DIR/crucible setup)"
  fi
  unit="crucible-server.service"
  if command -v systemctl >/dev/null 2>&1 && [ -f "$HOME/.config/systemd/user/$unit" ]; then
    say "  Service:  $(systemctl --user is-active "$unit" 2>/dev/null || true) (unit $unit, $(systemctl --user is-enabled "$unit" 2>/dev/null || echo 'not enabled'))"
  else
    say "  Service:  none"
  fi
  port=8790
  if [ -f "$DIR/.crucible/config.json" ] && command -v python3 >/dev/null 2>&1; then
    port=$(python3 -I -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("port", 8790)))' "$DIR/.crucible/config.json" 2>/dev/null || echo 8790)
  fi
  if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    say "  Server:   answers on port $port"
  else
    say "  Server:   not running on port $port"
  fi
  say "  Logs:     install: $LOG_PATH; setup: $DIR/.crucible/ (server.log, build.log)"
  return 0
}

engine_record_ok_any() {
  local tag
  tag=$(json_get "$DIR/build/engine/release.json" tag)
  [ -n "$tag" ] && bundle_tool status "$DIR/build" "$tag" "$DIR" 2>/dev/null
}

# An old launcher cannot read a newer bundle format. Import the new updater only after checking the tag and its commit.
upgrade_legacy() {
  local py
  check_platform
  start_log
  trap cleanup EXIT
  check_tools
  settle_packages
  get_pin 1
  clone_checked "$WORK/src"
  [ -f "$WORK/src/tools/crucible_cli/bundle.py" ] || die 4 "This tag has no bundle updater."
  py=$(pick_python)
  [ -n "$TAG_ARG" ] || PASS+=(--tag "$TAG")
  if [ ! -t 0 ] && have_tty; then
    CRUCIBLE_RELEASE_BASE="file://$WORK" CRUCIBLE_SUMS_SHA256="$SUMS_PIN" \
      "${py:-python3}" -I -c 'import sys
sys.path.insert(0, sys.argv[1])
from crucible_cli.cli import main
sys.exit(main(["update", *sys.argv[3:]], repo=sys.argv[2]))' "$WORK/src/tools" "$DIR" "${PASS[@]}" <"$(tty_file)"
  else
    CRUCIBLE_RELEASE_BASE="file://$WORK" CRUCIBLE_SUMS_SHA256="$SUMS_PIN" \
      "${py:-python3}" -I -c 'import sys
sys.path.insert(0, sys.argv[1])
from crucible_cli.cli import main
sys.exit(main(["update", *sys.argv[3:]], repo=sys.argv[2]))' "$WORK/src/tools" "$DIR" "${PASS[@]}"
  fi
}

# 0 when the installed updater must be bridged through the verified target tag's updater instead of running locally.
needs_legacy_upgrade() {
  local a
  for a in "${PASS[@]}"; do
    case "$a" in
      --check | --rollback | --source-build) return 1 ;;
    esac
  done
  # Pre-bundle installs (through v0.44.20) have no tools/crucible_cli/bundle.py.
  if [ ! -f tools/crucible_cli/bundle.py ]; then
    return 0
  fi
  # Format-1 release records (compact or pretty-printed JSON) always bridge through the verified target tag.
  local py
  py=$(pick_python)
  if [ -f build/engine/release.json ] &&
     "${py:-python3}" -I -c 'import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if isinstance(d, dict) and d.get("format") == 1 else 1)' build/engine/release.json 2>/dev/null; then
    return 0
  fi
  # Bundle installs without stage-bundle delegation bridge when the target bundle schema differs.
  if ! grep -q '_load_stage_bundle' tools/crucible_cli/update.py 2>/dev/null; then
    if ! bundle_tool compat tools/crucible_cli/bundle.py "$TAG" "$PWD" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

cmd_update() {
  is_install || { say "Crucible is not installed in $DIR."; return 1; }
  cd "$DIR" || return 1
  if [ -f tools/crucible_cli/update.py ]; then
    [ "$SOURCE_BUILD" = 0 ] || PASS+=(--source-build)
    if needs_legacy_upgrade; then
      upgrade_legacy
      return $?
    fi
    if [ ! -t 0 ] && have_tty; then
      exec ./crucible update "${PASS[@]}" <"$(tty_file)"
    fi
    exec ./crucible update "${PASS[@]}"
  fi
  if [ -n "$TAG_ARG" ]; then
    die 2 "This install is too old to choose a release: it has no tools/crucible_cli/update.py, so --tag $TAG_ARG cannot be used. Nothing was changed. Run the update without --tag first (it installs the newest release). Then run it again with --tag $TAG_ARG."
  fi
  local args=() a
  for a in "${PASS[@]}"; do [ "$a" = "--rollback" ] && args+=("$a"); done
  if [ -f "$HOME/.config/systemd/user/crucible-server.service" ]; then
    export CRUCIBLE_RESTART_UNIT=${CRUCIBLE_RESTART_UNIT:-crucible-server.service}
  fi
  export CRUCIBLE_MAKE=${CRUCIBLE_MAKE:-tools/release_make.sh}
  exec bash tools/update.sh "${args[@]}"
}

# size_of PATH: a short size text
size_of() {
  du -sh -- "$1" 2>/dev/null | cut -f 1
}

# safe_remove_target PATH: 0 when PATH is a folder below HOME that is safe to remove
safe_remove_target() {
  local p home
  p=$(realpath -m -- "$1" 2>/dev/null) || return 1
  home=$(realpath -m -- "$HOME")
  case "$p" in
    "$home"/*/* | "$home"/.[!.]*) ;;
    "$home"/*) ;;
    *) return 1 ;;
  esac
  [ "$p" != "$home" ] && [ "$p" != "/" ]
}

# The pack folders that ./crucible setup makes in the models folder (a test keeps this list equal to packs.PACKS).
PACK_FOLDERS=(Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6 Qwen3.8-Flash-Next-exl3-3.05bpw_h5_ng5 Qwen3.8-Flash-Next-exl3-4.18bpw_h6_ng8)

# top_name PATH REAL: the top-level name below REAL that holds PATH (both are resolved). Empty when PATH is not inside REAL.
top_name() {
  local rp rel
  rp=$(realpath -m -- "$1")
  case "$rp" in
    "$2"/*)
      rel=${rp#"$2"/}
      printf '%s' "${rel%%/*}"
      ;;
  esac
}

# holds_install PATH REAL: 0 when PATH is REAL or holds REAL (it could not stay when the install goes)
holds_install() {
  local rp
  rp=$(realpath -m -- "$1")
  [ "$rp" = "$2" ] && return 0
  case "$2" in "$rp"/*) return 0 ;; esac
  return 1
}

cmd_uninstall() {
  if ! is_install || [ ! -f "$DIR/.git/crucible-install" ]; then
    die 2 "$DIR is not an install made by install.sh, so uninstall leaves it alone."
  fi
  # The install has the uninstall command (the same code as ./crucible uninstall). Use it.
  if [ -f "$DIR/tools/crucible_cli/update.py" ]; then
    local py="" cmd=(./crucible) args=("${PASS[@]}")
    cd "$DIR" || die 4 "Cannot enter $DIR."
    py=$(pick_python)
    [ -n "$py" ] && cmd=("$py" ./crucible)
    [ "$REMOVE_MODELS" = 1 ] && args+=(--remove-models)
    if [ ! -t 0 ] && have_tty; then
      exec "${cmd[@]}" uninstall "${args[@]}" <"$(tty_file)"
    fi
    exec "${cmd[@]}" uninstall "${args[@]}"
  fi
  uninstall_old_install
}

# An install from before ./crucible uninstall existed. It removes the install folder, and with --remove-models only the
# pack folders that setup makes (never the whole models folder, never the state folder).
uninstall_old_install() {
  local models="" state="" cfg="$DIR/.crucible/config.json" real parent name pack p
  real=$(realpath -m -- "$DIR")
  parent=$(dirname "$real")
  name=$(basename "$real")
  safe_remove_target "$real" || die 2 "Refusing to remove $real."
  if [ -e "$parent/.$name.update.json" ]; then
    die 1 "An update was cut off in $real. Nothing was removed. Run $real/install.sh update to finish or undo it, then run this again."
  fi
  if command -v flock >/dev/null 2>&1; then
    exec 9<"$parent" || die 1 "Cannot open $parent. Nothing was removed."
    flock -n 9 || die 1 "An update is running. Nothing was removed."
  fi
  if [ -f "$cfg" ] && command -v python3 >/dev/null 2>&1; then
    models=$(python3 -I -c 'import json,sys; v = json.load(open(sys.argv[1])).get("models_dir"); print(v or "")' "$cfg" 2>/dev/null || true)
    state=$(python3 -I -c 'import json,sys; v = json.load(open(sys.argv[1])).get("state_dir"); print(v or "")' "$cfg" 2>/dev/null || true)
  fi
  [ -z "$models" ] && [ -d "$DIR/models" ] && models="$DIR/models"
  local packs=()
  if [ -n "$models" ]; then
    for name in "${PACK_FOLDERS[@]}"; do
      pack="$models/$name"
      if [ -e "$pack" ] || [ -L "$pack" ]; then packs+=("$pack"); fi
    done
  fi
  local state_there=0
  if [ -n "$state" ] && { [ -e "$state" ] || [ -L "$state" ]; }; then state_there=1; fi
  # What must stay inside the install folder: the packs (unless --remove-models), the models folder (when it is inside),
  # and the state folder. Found by resolved path, so a link or a models folder that is the install folder hides nothing.
  local keep_items=() keep_names=() item n
  if [ "$REMOVE_MODELS" = 0 ]; then
    keep_items+=("${packs[@]}")
    if [ -n "$models" ] && [ -n "$(top_name "$models" "$real")" ]; then keep_items+=("$models"); fi
  fi
  [ "$state_there" = 1 ] && keep_items+=("$state")
  for item in "${keep_items[@]}"; do
    if holds_install "$item" "$real"; then
      die 2 "$item is the install folder or holds it, so it cannot be kept. Nothing was removed. Move it out of the install folder, then run this again."
    fi
    n=$(top_name "$item" "$real")
    [ -n "$n" ] && keep_names+=("$n")
  done
  if [ "$REMOVE_MODELS" = 1 ]; then
    for pack in "${packs[@]}"; do
      if holds_install "$pack" "$real"; then
        die 2 "$pack holds the install folder, so it cannot be removed. Nothing was removed."
      fi
    done
  fi
  say "Uninstall plan:"
  say "  Remove:  $DIR ($(size_of "$DIR"))"
  [ -f "$HOME/.config/systemd/user/crucible-server.service" ] && say "  Remove:  the service crucible-server.service"
  if [ -n "$models" ]; then
    if [ "$REMOVE_MODELS" = 1 ]; then
      for pack in "${packs[@]}"; do say "  Remove:  $pack ($(size_of "$pack"))"; done
      say "  Keep:    every other file in $models"
    else
      for pack in "${packs[@]}"; do say "  Keep:    $pack ($(size_of "$pack")); add --remove-models to remove it"; done
      say "  Keep:    every other file in $models"
    fi
  fi
  [ "$state_there" = 1 ] && say "  Keep:    $state (the state folder is never removed by this command)"
  [ -e "$HOME/.config/crucible" ] && say "  Keep:    $HOME/.config/crucible (the API key)"
  say "  Keep:    the install log $LOG_PATH"
  if [ "$YES" = 0 ]; then
    have_tty || die 2 "Uninstall asks one question, and no terminal is attached. Add --yes."
    ask_yn "Remove these now?" || { say "Nothing was removed."; return 0; }
  fi
  if [ -x "$DIR/crucible" ]; then
    (cd "$DIR" && ./crucible service uninstall </dev/null) >>"${LOG:-/dev/null}" 2>&1 || warn "The service could not be removed. Look at: ./crucible service status"
    (cd "$DIR" && ./crucible stop </dev/null) >>"${LOG:-/dev/null}" 2>&1 ||
      die 1 "The server did not stop. Nothing was removed. Wait a minute, then run this again."
  fi
  if [ "$REMOVE_MODELS" = 1 ]; then
    for pack in "${packs[@]}"; do
      if safe_remove_target "$pack"; then
        rm -rf -- "$pack"
        say "Removed $pack."
      else
        warn "Not removed: $pack is outside your home folder or is too broad. Remove it yourself if you want."
      fi
    done
    # The models folder stays when other files are in it and it is inside the install folder.
    if [ -n "$models" ] && [ -n "$(top_name "$models" "$real")" ] && [ -d "$models" ] && [ -n "$(ls -A "$models" 2>/dev/null)" ]; then
      keep_names+=("$(top_name "$models" "$real")")
    fi
  fi
  local entry base skip k last=()
  for entry in "$real"/* "$real"/.[!.]* "$real"/..?*; do
    [ -e "$entry" ] || [ -L "$entry" ] || continue
    base=$(basename "$entry")
    skip=0
    for k in "${keep_names[@]}"; do [ "$k" = "$base" ] && skip=1; done
    [ "$skip" = 1 ] && continue
    case "$base" in crucible | .git) last+=("$entry") ;; *) rm -rf -- "$entry" ;; esac
  done
  for entry in "${last[@]}"; do rm -rf -- "$entry"; done
  if [ ${#keep_names[@]} -gt 0 ]; then
    say "Removed the install; kept ${keep_names[*]} inside $real."
  else
    rmdir "$real" 2>/dev/null || true
    say "Removed $real."
  fi
  return 0
}

main() {
  set -u
  LOG=""
  parse_args "$@"
  case "$CMD" in
    help)
      usage
      return 0
      ;;
  esac
  case "$CMD" in
    status) ;;
    *)
      [ "$(id -u 2>/dev/null)" != 0 ] ||
        die 2 "Do not run the installer as root (or with sudo). Run it as your own user. It asks for sudo itself only for system packages."
      ;;
  esac
  init_settings
  case "$CMD" in
    install) cmd_install ;;
    engine) cmd_engine ;;
    status)
      LOG=""
      cmd_status
      ;;
    update) cmd_update ;;
    uninstall) cmd_uninstall ;;
  esac
}

if true; then main "$@"; fi
}
