#!/usr/bin/env bash
# Pillar 2 M3c 5-distro no-Python container smoke matrix (fail closed).
# Verifies ONE Debian-12 glibc-2.36 `crucible` binary + in-process `crucible_plugin_v1` smoke plugin across:
#   1. Arch Linux (docker.io/library/archlinux:latest)
#   2. Ubuntu 24.04 LTS (docker.io/library/ubuntu:24.04)
#   3. Debian 12 (docker.io/library/debian:bookworm-slim)
#   4. Fedora 43 (registry.fedoraproject.org/fedora:43)
#   5. Bazzite immutable /usr simulation (fedora:43 with --read-only rootfs, user install under ~/.local)
#
# Inside every container: ZERO Python (`! command -v python3`), `crucible --version`, `crucible setup --check`,
# `crucible serve` auto-loading libcrucible_qwen4.so (zero --engine flag) + automatic CRUCIBLE_PLE_HOST=1,
# GET /health, GET /v1/models, POST /v1/chat/completions (non-stream + SSE), and clean SIGTERM (rc=0).
set -euo pipefail

DIST_DIR="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/pillar2/dist-m3c}"
[ -x "$DIST_DIR/bin/crucible" ] || { echo "missing $DIST_DIR/bin/crucible" >&2; exit 2; }
[ -f "$DIST_DIR/lib/crucible/libcrucible_qwen4.so" ] || { echo "missing $DIST_DIR/lib/crucible/libcrucible_qwen4.so" >&2; exit 2; }

# Generate the tiny valid Qwen4 ByteLevel synthetic checkpoint on the host (read-only mount into each container).
CKPT_DIR="$(mktemp -d /tmp/crucible-m3c-ckpt.XXXXXX)"
trap 'rm -rf "$CKPT_DIR"' EXIT INT TERM
python3 - "$CKPT_DIR" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
(d / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "hidden_size": 2048}))
(d / "ngram_embedding.safetensors").write_bytes(b"\x00" * 16)
(d / "tokenizer_config.json").write_text(json.dumps({
    "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
}))
vocab = {"\u010a": 0, "\u0120": 1}
nid = 2
for b in range(0x21, 0x7F):
    vocab[chr(b)] = nid
    nid += 1
added = [
    ("<|endoftext|>", 248044),
    ("<|im_start|>", 248045),
    ("<|im_end|>", 248046),
    ("<tool_call>", 248058),
    ("</tool_call>", 248059),
    ("<think>", 248068),
    ("</think>", 248069),
]
for tok, tid in added:
    vocab[tok] = tid
bl = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
tok_doc = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {"id": tid, "content": tok, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        for tok, tid in added
    ],
    "normalizer": None,
    "pre_tokenizer": bl,
    "post_processor": None,
    "decoder": bl,
    "model": {
        "type": "BPE", "dropout": None, "unk_token": None,
        "continuing_subword_prefix": None, "end_of_word_suffix": None,
        "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": [],
    },
}
(d / "tokenizer.json").write_text(json.dumps(tok_doc))
PY
chmod -R a+rX "$CKPT_DIR"

INNER_SCRIPT='
set -euo pipefail
LABEL="$1"
PORT=18799

# 1. Verify ZERO Python in container
if command -v python3 >/dev/null 2>&1 || command -v python >/dev/null 2>&1; then
  echo "FAIL [$LABEL]: python is installed in container!" >&2
  exit 1
fi

# 2. Prepare install root (immutable /usr Bazzite mode installs into $HOME/.local)
if [ "$LABEL" = "bazzite-immutable" ]; then
  if touch /usr/.crucible_ro_probe 2>/dev/null; then
    echo "FAIL [$LABEL]: /usr is unexpectedly writable!" >&2
    exit 1
  fi
  mkdir -p "$HOME/.local/bin" "$HOME/.local/lib/crucible"
  cp /dist/bin/crucible "$HOME/.local/bin/crucible"
  cp /dist/lib/crucible/libcrucible_qwen4.so "$HOME/.local/lib/crucible/libcrucible_qwen4.so"
  chmod +x "$HOME/.local/bin/crucible"
  CRUCIBLE="$HOME/.local/bin/crucible"
else
  CRUCIBLE="/dist/bin/crucible"
fi

# 3. Verify --version and setup --check
VER="$("$CRUCIBLE" --version)"
case "$VER" in
  "crucible "*) ;;
  *) echo "FAIL [$LABEL]: bad --version: $VER" >&2; exit 1 ;;
esac
case "$VER" in
  *unknown*) echo "FAIL [$LABEL]: --version printed unknown: $VER" >&2; exit 1 ;;
esac

CHK="$("$CRUCIBLE" setup --check)"
grep -q "Host memory:" <<< "$CHK" || { echo "FAIL [$LABEL]: setup --check missing Host memory" >&2; exit 1; }
grep -q "Pinned fallback runtime: ROCm 10.1" <<< "$CHK" || { echo "FAIL [$LABEL]: setup --check missing ROCm pin" >&2; exit 1; }
grep -q "Plugin qwen4:" <<< "$CHK" || { echo "FAIL [$LABEL]: setup --check did not find qwen4 plugin" >&2; exit 1; }

# 4. Pure-Bash HTTP helper over /dev/tcp (zero python, zero curl required!)
http_call() {
  local method="$1" path="$2" body="${3:-}"
  exec 3<>"/dev/tcp/127.0.0.1/$PORT"
  if [ -n "$body" ]; then
    printf "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" \
      "$method" "$path" "$PORT" "${#body}" "$body" >&3
  else
    printf "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n" "$method" "$path" "$PORT" >&3
  fi
  cat <&3
  exec 3<&- 3>&-
}

# 5. Start crucible serve (ZERO --engine flag! Auto-discovers libcrucible_qwen4.so and sets CRUCIBLE_PLE_HOST=1)
SRV_LOG="/tmp/crucible-${LABEL}.log"
"$CRUCIBLE" serve /ckpt --port "$PORT" --streams 1 --ctx 256 --no-auto-fit --no-auto-mtp --no-update-check >"$SRV_LOG" 2>&1 &
PID=$!
trap "kill -TERM $PID 2>/dev/null || true" EXIT

READY=0
for _ in $(seq 1 100); do
  if ! kill -0 "$PID" 2>/dev/null; then
    break
  fi
  if HEALTH="$(http_call GET /health 2>/dev/null)" && grep -q "200 OK" <<< "$HEALTH"; then
    READY=1
    break
  fi
  sleep 0.1
done
if [ "$READY" -ne 1 ]; then
  echo "FAIL [$LABEL]: server did not become healthy:" >&2
  cat "$SRV_LOG" >&2
  exit 1
fi

# Verify automatic CRUCIBLE_PLE_HOST=1 activation line
grep -q "CRUCIBLE_PLE_HOST=1" "$SRV_LOG" || { echo "FAIL [$LABEL]: missing auto CRUCIBLE_PLE_HOST=1 log" >&2; cat "$SRV_LOG" >&2; exit 1; }

# 6. GET /v1/models
MODELS="$(http_call GET /v1/models)"
grep -q "200 OK" <<< "$MODELS" || { echo "FAIL [$LABEL]: /v1/models not 200: $MODELS" >&2; exit 1; }
grep -q "\"qwen4-35b-a3b\"" <<< "$MODELS" || { echo "FAIL [$LABEL]: /v1/models missing qwen4-35b-a3b: $MODELS" >&2; exit 1; }

# 7. POST /v1/chat/completions (non-stream)
NS_BODY='\''{"model":"crucible","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0,"spec":0,"reasoning_effort":"none","stream":false}'\''
NS_RESP="$(http_call POST /v1/chat/completions "$NS_BODY")"
grep -q "200 OK" <<< "$NS_RESP" || { echo "FAIL [$LABEL]: non-stream chat not 200: $NS_RESP" >&2; exit 1; }
grep -qE "\"content\": ?\"ok\"" <<< "$NS_RESP" || { echo "FAIL [$LABEL]: non-stream chat unexpected body: $NS_RESP" >&2; exit 1; }

# 8. POST /v1/chat/completions (SSE stream)
SSE_BODY='\''{"model":"crucible","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0,"spec":0,"reasoning_effort":"none","stream":true}'\''
SSE_RESP="$(http_call POST /v1/chat/completions "$SSE_BODY")"
grep -q "200 OK" <<< "$SSE_RESP" || { echo "FAIL [$LABEL]: SSE chat not 200: $SSE_RESP" >&2; exit 1; }
grep -qE "\"content\": ?\"o\"" <<< "$SSE_RESP" || { echo "FAIL [$LABEL]: SSE missing first delta \"o\": $SSE_RESP" >&2; exit 1; }
grep -qE "\"content\": ?\"k\"" <<< "$SSE_RESP" || { echo "FAIL [$LABEL]: SSE missing second delta \"k\": $SSE_RESP" >&2; exit 1; }
grep -q "data: \[DONE\]" <<< "$SSE_RESP" || { echo "FAIL [$LABEL]: SSE missing [DONE]: $SSE_RESP" >&2; exit 1; }

# 9. Clean SIGTERM shutdown
trap - EXIT
kill -TERM "$PID"
RC=0
wait "$PID" || RC=$?
if [ "$RC" -ne 0 ]; then
  echo "FAIL [$LABEL]: SIGTERM exit code $RC (expected 0)" >&2
  cat "$SRV_LOG" >&2
  exit 1
fi

GLIBC="$(ldd --version 2>&1 | sed -n 1p)"
echo "PASS [$LABEL]: $VER | $GLIBC | no-python | /health + /v1/models + chat(ns+sse=\"ok\") + SIGTERM=0"
'

run_distro() {
  local label="$1" image="$2"
  shift 2
  podman run --rm \
    -v "$DIST_DIR:/dist:ro" \
    -v "$CKPT_DIR:/ckpt:ro" \
    "$@" \
    "$image" \
    bash -c "$INNER_SCRIPT" _ "$label"
}

run_distro "arch" "docker.io/library/archlinux:latest"
run_distro "ubuntu-24.04" "docker.io/library/ubuntu:24.04"
run_distro "debian-12" "docker.io/library/debian:bookworm-slim"
run_distro "fedora-43" "registry.fedoraproject.org/fedora:43"
run_distro "bazzite-immutable" "registry.fedoraproject.org/fedora:43" \
  --read-only --tmpfs /tmp:rw,exec --tmpfs /home/bazzite:rw,exec -e HOME=/home/bazzite

echo "5-DISTRO NO-PYTHON MATRIX PASS"
