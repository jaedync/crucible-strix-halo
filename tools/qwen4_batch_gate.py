#!/usr/bin/env python3
"""Qwen4 batch exactness release gate (M3).

Checks three fail-closed requirements for a Qwen4 release binary:
  1. GPU row-invariance unit binary (`tests/qwen4_batch_rows_test.hip`): exit 0,
     at least `--expect-checks` (default 16) `ok ` lines, zero `FAIL` lines, and
     final line `qwen4_batch_rows_test: PASS (0 failed)`.
  2. Batch CLI dump and token-ID exactness (`gen --batch-list` B=1..8 against
     single-stream `gen --chunk 8 --prefill 0 --dump`) across all 41 Qwen4 layer
     dumps (`h_00.f32`..`h_40.f32`, width 8192) on each configured pack (FP8 and
     at least one EXL3 pack).
  3. Batched HTTP server token-ID exactness (`c1, c4, c8` at `spec 0` and default
     spec, plus `default spec c1` vs `spec 0 c1`) across all prompts.

Prints `Q4BATCH PASS` ONLY when every requested step succeeds and passes
post-run verification; otherwise prints `Q4BATCH FAIL` with reasons and exits 1.
Writes `report.json` in the new output directory (stays `FAIL` until the final
check succeeds).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QWEN4_WIDTH = 8192
QWEN4_LAYERS = 41  # h_00 (embedding) .. h_40 (after layer 39)
ROWS_PASS_LINE = "qwen4_batch_rows_test: PASS (0 failed)"
DEFAULT_ROWS_EXPECT_CHECKS = 16
DEFAULT_PROMPT_NAMES = (
    "prose_science",
    "chat_dinner",
    "code_json",
    "prose_story",
    "chat_advice",
    "code_fibonacci",
    "code_copy",
)
SERVER_TOPICS = (
    "the water cycle", "how a bicycle gear works", "the history of the printing press",
    "why the sky is blue", "a recipe for lentil soup", "how to sort a list in Python",
    "the rules of chess castling", "photosynthesis", "how vaccines train the immune system",
    "a short poem about autumn", "the difference between TCP and UDP",
    "how a refrigerator moves heat", "the causes of the French Revolution",
    "binary search with an example", "how to plan a vegetable garden", "what a hash table is",
    "the life cycle of a star", "how tides work", "a bedtime story about a lost kite",
    "how compound interest grows", "the plot of a mystery novel you invent",
    "how to write a polite complaint letter", "what entropy means in physics",
    "how a CPU cache works", "tips for learning a new language", "how rainbows form",
    "a JSON example of a book record", "the main ideas of supply and demand",
    "how to change a flat tire", "what a prime number is", "how bees make honey",
    "a SQL query that counts orders per customer",
)
SERVER_PROMPTS = tuple(
    f"Explain {topic} in a few paragraphs." if i % 3 else f"Write about {topic}."
    for i, topic in enumerate(SERVER_TOPICS)
)
DEFAULT_SERVE_PLAN = ("0:1", "0:4", "0:8", "d:1", "d:4", "d:8")
MEM_STOP_RE = re.compile(r"\b(MEMLOW|MEMSTOP)\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ids_file(path: Path) -> list[int]:
    raw = path.read_text(encoding="utf-8").replace("\n", ",")
    ids = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not ids:
        raise ValueError(f"empty prompt ids file: {path}")
    return ids


def parse_ids_line(text: str, prefix: str) -> list[str] | None:
    for line in text.splitlines():
        if line.startswith(prefix):
            return line.split("ids:", 1)[1].split()
    return None


def chunk8_schedule(prompt_len: int) -> str:
    if prompt_len <= 0:
        raise ValueError(f"prompt_len must be positive, got {prompt_len}")
    parts: list[str] = []
    rem = prompt_len
    while rem > 8:
        parts.append("f8")
        rem -= 8
    parts.append(f"f{rem}")
    return ",".join(parts)


def compare_layer_dumps(
    batch_dir: Path,
    single_dir: Path,
    *,
    num_layers: int = QWEN4_LAYERS,
    width: int = QWEN4_WIDTH,
) -> tuple[bool, str]:
    """Compare all 41 Qwen4 layer dumps bit-for-bit as uint32."""
    first: dict[int, tuple[int, float, int, int]] = {}
    row_pair: tuple[int, int] | None = None
    for layer in range(num_layers):
        name = f"h_{layer:02d}.f32"
        fa, fb = batch_dir / name, single_dir / name
        if not (fa.is_file() and fb.is_file()):
            return False, f"missing {name}"
        raw_a = np.fromfile(fa, dtype=np.uint32)
        raw_b = np.fromfile(fb, dtype=np.uint32)
        if raw_a.size == 0 or raw_b.size == 0 or raw_a.size % width != 0 or raw_b.size % width != 0:
            return False, f"malformed {name} sizes ({raw_a.size}, {raw_b.size})"
        a = raw_a.reshape(-1, width)
        b = raw_b.reshape(-1, width)
        if len(a) != len(b):
            return False, f"row count mismatch in {name}: batch={len(a)} single={len(b)}"
        row_pair = (len(a), len(b))
        diff_rows = np.nonzero(np.any(a != b, axis=1))[0]
        if len(diff_rows):
            r = int(diff_rows[0])
            fa32 = a[r].view(np.float32)
            fb32 = b[r].view(np.float32)
            first[layer] = (r, float(np.max(np.abs(fa32 - fb32))), int(np.sum(a[r] != b[r])), len(diff_rows))
    if not first:
        return True, f"dumps EXACT ({num_layers} layers, rows {row_pair})"
    r0 = min(v[0] for v in first.values())
    l0 = min(layer for layer, v in first.items() if v[0] == r0)
    val = first[l0]
    return (
        False,
        f"dumps DIFF first at row {r0} layer h_{l0:02d} (max|d|={val[1]:.3g}, {val[2]}/{width} values differ)",
    )


def verify_rows_output(
    returncode: int,
    stdout: str,
    stderr: str,
    *,
    expect_checks: int = DEFAULT_ROWS_EXPECT_CHECKS,
) -> tuple[bool, dict]:
    lines = stdout.splitlines()
    non_empty = [line.strip() for line in lines if line.strip()]
    ok_count = sum(1 for line in lines if line.startswith("ok "))
    fail_lines = [line for line in lines if line.startswith("FAIL")]
    last_line = non_empty[-1] if non_empty else ""
    reasons: list[str] = []
    if expect_checks <= 0:
        reasons.append(f"expect_checks must be positive, got {expect_checks}")
    if returncode != 0:
        reasons.append(f"exit code {returncode}")
    if MEM_STOP_RE.search(stdout) or MEM_STOP_RE.search(stderr):
        reasons.append("memory stop marker seen")
    if ok_count <= 0:
        reasons.append("no 'ok ' check lines reported")
    elif expect_checks > 0 and ok_count < expect_checks:
        reasons.append(f"expected at least {expect_checks} 'ok ' check lines, got {ok_count}")
    if fail_lines:
        reasons.append(f"{len(fail_lines)} FAIL check lines")
    if last_line != ROWS_PASS_LINE:
        reasons.append(f"last line is {last_line!r}, expected {ROWS_PASS_LINE!r}")
    return (not reasons), {
        "ok": not reasons,
        "returncode": returncode,
        "ok_count": ok_count,
        "expect_checks": expect_checks,
        "fail_count": len(fail_lines),
        "last_line": last_line,
        "reasons": reasons,
    }


def run_rows_gate(
    rows_binary: Path,
    out_dir: Path,
    timeout_s: int = 300,
    *,
    expect_checks: int = DEFAULT_ROWS_EXPECT_CHECKS,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows_binary.is_file():
        return {"ok": False, "reasons": [f"rows binary not found: {rows_binary}"]}
    proc = subprocess.run([str(rows_binary)], capture_output=True, text=True, timeout=timeout_s)
    (out_dir / "rows.stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (out_dir / "rows.stderr.txt").write_text(proc.stderr, encoding="utf-8")
    ok, info = verify_rows_output(proc.returncode, proc.stdout, proc.stderr, expect_checks=expect_checks)
    info["binary_sha256"] = sha256_file(rows_binary)
    return info


def resolve_prompt_files(ids_dir: Path, prompt_files: list[Path] | None = None) -> list[tuple[str, Path]]:
    if prompt_files:
        resolved = [(p.stem, p) for p in prompt_files]
    else:
        resolved = []
        for name in DEFAULT_PROMPT_NAMES:
            cand = ids_dir / f"{name}.ids"
            if cand.is_file():
                resolved.append((name, cand))
        # Optional 8th prompt if present in ids_dir (e.g. mixed.ids).
        mixed = ids_dir / "mixed.ids"
        if mixed.is_file():
            resolved.append(("mixed", mixed))
        elif resolved:
            # Deterministic 8th stream when using the 7 tracked draft prompts.
            resolved.append((f"{resolved[0][0]}_dup", resolved[0][1]))
    if len(resolved) < 8:
        raise ValueError(f"need 8 prompt files for B=1..8, found {len(resolved)} in {ids_dir}")
    return resolved[:8]


def batch_schedule_runs(full: bool = True) -> list[tuple[str, list[int]]]:
    runs: list[tuple[str, list[int]]] = [
        ("b1_0", [0]), ("b1_1", [1]), ("b1_2", [2]), ("b1_3", [3]),
        ("b2", [0, 1]), ("b4", [0, 1, 2, 3]), ("b8", list(range(8))),
    ]
    if full:
        runs += [("b3", [0, 1, 2]), ("b5", list(range(5))), ("b6", list(range(6))), ("b7", list(range(7)))]
    return runs


def run_cli_probe(
    engine: Path,
    checkpoint: Path,
    out_dir: Path,
    *,
    ids_dir: Path,
    prompt_files: list[Path] | None = None,
    tokens: int = 32,
    ctx: int = 4096,
    full: bool = True,
    keep_dumps: bool = False,
    timeout_s: int = 900,
    num_layers: int = QWEN4_LAYERS,
    width: int = QWEN4_WIDTH,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = resolve_prompt_files(ids_dir, prompt_files)
    single_dir = out_dir / "single"
    batch_dir = out_dir / "batch"
    single_dir.mkdir(exist_ok=True)
    batch_dir.mkdir(exist_ok=True)

    # 1. Single-stream chunk-8 references in one engine load via --jobs.
    jobs_file = out_dir / "single.jobs"
    job_lines: list[str] = []
    for s, (_, path) in enumerate(prompts):
        dump_s = single_dir / f"dump_{s}"
        dump_s.mkdir(exist_ok=True)
        entry = {
            "args": [
                "--ids-file", str(path),
                "--n", str(tokens),
                "--spec", "0",
                "--ctx", str(ctx),
                "--prefill", "0",
                "--chunk", "8",
                "--dump", str(dump_s),
            ],
            "stdout": str(single_dir / f"gen_{s}.out"),
            "stderr": str(single_dir / f"gen_{s}.err"),
        }
        job_lines.append(json.dumps(entry))
    jobs_file.write_text("\n".join(job_lines) + "\n", encoding="utf-8")

    single_run = subprocess.run(
        [str(engine), "gen", str(checkpoint), "--jobs", str(jobs_file)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    (out_dir / "single.out").write_text(single_run.stdout, encoding="utf-8")
    (out_dir / "single.err").write_text(single_run.stderr, encoding="utf-8")
    reasons: list[str] = []
    if single_run.returncode != 0:
        reasons.append(f"single --jobs exited {single_run.returncode}")
    if MEM_STOP_RE.search(single_run.stdout + single_run.stderr):
        reasons.append("memory stop marker in single run")

    # 2. Batch CLI runs B=1..8.
    runs = batch_schedule_runs(full=full)
    for name, idxs in runs:
        lst = batch_dir / f"{name}.list"
        lines = [",".join(str(x) for x in parse_ids_file(prompts[s][1])) for s in idxs]
        lst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        run_dump = batch_dir / name
        run_dump.mkdir(exist_ok=True)
        proc = subprocess.run(
            [
                str(engine), "gen", str(checkpoint),
                "--batch-list", str(lst),
                "--n", str(tokens),
                "--ctx", str(ctx),
                "--spec", "0",
                "--dump", str(run_dump),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        (batch_dir / f"{name}.out").write_text(proc.stdout, encoding="utf-8")
        (batch_dir / f"{name}.err").write_text(proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            reasons.append(f"batch {name} exited {proc.returncode}")
        if MEM_STOP_RE.search(proc.stdout + proc.stderr):
            reasons.append(f"memory stop marker in batch {name}")

    # 3. Compare every batch stream against its single-stream reference.
    streams_checked = 0
    streams_exact = 0
    mismatches: list[str] = []
    for name, idxs in runs:
        batch_out = (batch_dir / f"{name}.out").read_text(encoding="utf-8") if (batch_dir / f"{name}.out").is_file() else ""
        for k, s in enumerate(idxs):
            streams_checked += 1
            single_out = (single_dir / f"gen_{s}.out").read_text(encoding="utf-8") if (single_dir / f"gen_{s}.out").is_file() else ""
            b_ids = parse_ids_line(batch_out, f"stream {k} ids:")
            g_ids = parse_ids_line(single_out, "ids:")
            ids_ok = b_ids is not None and g_ids is not None and len(b_ids) == tokens and b_ids == g_ids
            dump_ok, dump_msg = compare_layer_dumps(
                batch_dir / name / f"stream_{k}",
                single_dir / f"dump_{s}",
                num_layers=num_layers,
                width=width,
            )
            if ids_ok and dump_ok:
                streams_exact += 1
            else:
                id_note = f"ids ok ({len(b_ids)}/{tokens})" if ids_ok else f"ids mismatch (batch={b_ids and len(b_ids)} single={g_ids and len(g_ids)})"
                mismatches.append(f"{name} stream {k} ({prompts[s][0]}): {id_note}; {dump_msg}")

    if not keep_dumps:
        for path in list(single_dir.glob("dump_*")) + list(batch_dir.glob("b*/stream_*")):
            shutil.rmtree(path, ignore_errors=True)

    if mismatches:
        reasons.extend(mismatches)
    if streams_exact != streams_checked or streams_checked == 0:
        reasons.append(f"exact streams {streams_exact}/{streams_checked}")

    return {
        "ok": not reasons,
        "engine_sha256": sha256_file(engine),
        "streams_checked": streams_checked,
        "streams_exact": streams_exact,
        "mismatches": mismatches,
        "reasons": reasons,
    }


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(url: str, body: dict | None = None, timeout: float = 900.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def evaluate_serve_results(results: dict, order: list[str], prompt_count: int) -> tuple[bool, list[str], list[str]]:
    """Verify every c4/c8 run matches its spec's c1 baseline and d_c1_r0 matches 0_c1_r0."""
    lines: list[str] = []
    reasons: list[str] = []
    if prompt_count <= 0:
        return False, lines, ["prompt_count must be positive"]
    for key in order:
        out = results[key]["out"]
        if len(out) != prompt_count or any(not item.get("ids") for item in out):
            reasons.append(f"{key}: empty or missing token_ids")
    for key in order:
        spec_key = key.split("_", 1)[0]
        ref = f"{spec_key}_c1_r0"
        if key == ref:
            continue
        if ref not in results:
            reasons.append(f"{key}: missing baseline {ref}")
            continue
        a = results[ref]["out"]
        b = results[key]["out"]
        same = sum(1 for x, y in zip(a, b) if x.get("ids") == y.get("ids") and x.get("ids"))
        line = f"SERVE {key} vs {ref}: ids equal {same}/{prompt_count}"
        lines.append(line)
        if same != prompt_count:
            reasons.append(line)
    if "0_c1_r0" in results and "d_c1_r0" in results:
        a = results["0_c1_r0"]["out"]
        b = results["d_c1_r0"]["out"]
        same = sum(1 for x, y in zip(a, b) if x.get("ids") == y.get("ids") and x.get("ids"))
        line = f"SERVE d_c1_r0 vs 0_c1_r0: ids equal {same}/{prompt_count}"
        lines.append(line)
        if same != prompt_count:
            reasons.append(line)
    else:
        reasons.append("missing 0_c1_r0 or d_c1_r0 cross-spec comparison")
    return (not reasons), lines, reasons


def run_serve_probe(
    engine: Path,
    checkpoint: Path,
    out_dir: Path,
    *,
    repo: Path = ROOT,
    python_exe: str = sys.executable,
    plan: tuple[str, ...] = DEFAULT_SERVE_PLAN,
    prompt_count: int = 32,
    max_tokens: int = 256,
    ctx: int = 8192,
    streams: int = 8,
    port: int = 0,
    ready_timeout_s: int = 900,
    request_timeout_s: int = 900,
    server_cmd: list[str] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    port = port or _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    prompts = SERVER_PROMPTS[:prompt_count]
    crucible_bin = Path(repo) / "build" / "crucible"
    cmd = server_cmd or [
        str(crucible_bin if crucible_bin.is_file() else "crucible"), "serve", str(checkpoint),
        "--engine", str(engine),
        "--ctx", str(ctx),
        "--streams", str(streams),
        "--port", str(port),
        "--no-update-check",
    ]
    log_path = out_dir / "server.log"
    results: dict = {}
    order: list[str] = []
    reasons: list[str] = []

    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + ready_timeout_s
            model_id = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early with code {proc.returncode}")
                try:
                    models = _http_json(f"{base_url}/v1/models", timeout=5.0)
                    model_id = models["data"][0]["id"]
                    break
                except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, KeyError, IndexError):
                    time.sleep(0.5)
            if not model_id:
                raise RuntimeError("server did not become ready before timeout")

            def ask(idx: int, spec_val: int | None) -> dict:
                body: dict = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompts[idx]}],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "stream": False,
                    "enable_thinking": False,
                    "return_token_ids": True,
                }
                if spec_val is not None:
                    body["spec"] = spec_val
                choice = _http_json(f"{base_url}/v1/chat/completions", body, timeout=float(request_timeout_s))["choices"][0]
                return {"ids": choice.get("token_ids"), "finish": choice.get("finish_reason")}

            for item in plan:
                s_key, conc_str = item.split(":", 1)
                if s_key not in ("0", "d"):
                    raise ValueError(f"unsupported serve plan spec prefix {s_key!r} in {item!r} (expected '0' or 'd')")
                spec_val = 0 if s_key == "0" else None
                conc = int(conc_str)
                rep = sum(1 for k in order if k.startswith(f"{s_key}_c{conc}_"))
                key = f"{s_key}_c{conc}_r{rep}"
                t0 = time.monotonic()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    out = list(pool.map(lambda i: ask(i, spec_val), range(len(prompts))))
                elapsed = time.monotonic() - t0
                toks = sum(len(o.get("ids") or []) for o in out)
                results[key] = {"seconds": round(elapsed, 3), "tokens": toks, "out": out}
                order.append(key)
        except Exception as exc:  # noqa: BLE001 (fail closed on any server/network error)
            reasons.append(f"serve error: {exc}")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)

    (out_dir / "serve.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if MEM_STOP_RE.search(log_text):
        reasons.append("memory stop marker in server.log")

    eval_ok, summary_lines, eval_reasons = evaluate_serve_results(results, order, len(prompts))
    reasons.extend(eval_reasons)
    return {
        "ok": (not reasons) and eval_ok,
        "engine_sha256": sha256_file(engine),
        "plan": list(plan),
        "prompts": len(prompts),
        "summary": summary_lines,
        "reasons": reasons,
    }


def _parse_pack_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--pack must be NAME=PATH, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError(f"--pack must be NAME=PATH, got {spec!r}")
    return name, Path(raw_path)


def write_report(out_dir: Path, report: dict) -> None:
    tmp = out_dir / "report.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out_dir / "report.json")


def _classify_pack_kind(name: str, ckpt: Path) -> str | None:
    """Identify whether a checkpoint pack is FP8 or EXL3 from metadata or its name."""
    # EXL3 checkpoints often keep an upstream config.json alongside quantization_config.json.
    qjson = ckpt / "quantization_config.json"
    if qjson.is_file():
        try:
            qdata = json.loads(qjson.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            qdata = {}
        method = str(qdata.get("quant_method", "")).lower() if isinstance(qdata, dict) else ""
        if "exl3" in method:
            return "exl3"
        if "fp8" in method:
            return "fp8"
    cfg_path = ckpt / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cfg = {}
        qcfg = cfg.get("quantization_config") if isinstance(cfg, dict) else None
        if isinstance(qcfg, dict):
            method = str(qcfg.get("quant_method", "")).lower()
            if "exl3" in method:
                return "exl3"
            if "fp8" in method:
                return "fp8"
    for label in (name.lower(), ckpt.name.lower()):
        has_fp8 = "fp8" in label
        has_exl3 = "exl3" in label
        if has_fp8 and not has_exl3:
            return "fp8"
        if has_exl3 and not has_fp8:
            return "exl3"
    return None


def validate_required_packs(packs: list[tuple[str, Path]]) -> tuple[dict[str, str], list[str]]:
    """Enforce the gate contract: distinct pack names covering FP8 and at least one EXL3 pack."""
    reasons: list[str] = []
    kinds: dict[str, str] = {}
    seen: set[str] = set()
    for name, ckpt in packs:
        if name in seen:
            reasons.append(f"cli_probe: duplicate --pack name {name!r}")
            continue
        seen.add(name)
        kind = _classify_pack_kind(name, ckpt)
        if kind is None:
            reasons.append(
                f"cli_probe: pack {name!r} ({ckpt}) could not be classified as FP8 or EXL3 "
                "(name it with 'fp8'/'exl3' or provide checkpoint config.json)"
            )
        else:
            kinds[name] = kind
    if not packs:
        reasons.append("cli_probe: at least two --pack NAME=PATH entries (FP8 and EXL3) are required")
        return kinds, reasons
    if "fp8" not in kinds.values():
        reasons.append("cli_probe: missing required FP8 pack (need FP8 and at least one EXL3 pack)")
    if "exl3" not in kinds.values():
        reasons.append("cli_probe: missing required EXL3 pack (need FP8 and at least one EXL3 pack)")
    return kinds, reasons


def run_full_gate(args) -> int:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=False)
    report: dict = {
        "verdict": "FAIL",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "engine_sha256": sha256_file(args.engine) if args.engine.is_file() else None,
        "steps": {},
        "reasons": [],
    }
    write_report(out_dir, report)

    reasons: list[str] = []
    if not args.engine.is_file():
        reasons.append(f"engine binary not found: {args.engine}")

    pack_kinds, pack_reasons = validate_required_packs(args.pack)
    report["pack_kinds"] = pack_kinds
    reasons.extend(pack_reasons)
    if pack_reasons:
        report["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        report["reasons"] = reasons
        report["verdict"] = "Q4BATCH FAIL"
        write_report(out_dir, report)
        print("Q4BATCH FAIL")
        for reason in reasons:
            print(f"  - {reason}", file=sys.stderr)
        return 1
    write_report(out_dir, report)

    # 1. GPU row-invariance unit binary.
    rows_res = run_rows_gate(
        args.rows_binary,
        out_dir / "rows",
        timeout_s=args.timeout,
        expect_checks=args.expect_checks,
    )
    report["steps"]["rows"] = rows_res
    if not rows_res.get("ok"):
        reasons.extend(f"rows: {r}" for r in rows_res.get("reasons", ["failed"]))
    write_report(out_dir, report)

    # 2. Batch CLI dump probe on each configured pack (FP8 + at least one EXL3 pack).
    report["steps"]["cli_probe"] = {}
    for pack_name, ckpt in args.pack:
        res = run_cli_probe(
            args.engine,
            ckpt,
            out_dir / "cli" / pack_name,
            ids_dir=args.ids_dir,
            tokens=args.cli_tokens,
            ctx=args.cli_ctx,
            full=not args.quick_cli,
            keep_dumps=args.keep_dumps,
            timeout_s=args.timeout,
        )
        report["steps"]["cli_probe"][pack_name] = res
        if not res.get("ok"):
            reasons.extend(f"cli_probe[{pack_name}]: {r}" for r in res.get("reasons", ["failed"]))
        write_report(out_dir, report)

    # 3. Server ID compare (default: FP8 or --serve-pack).
    report["steps"]["serve_probe"] = {}
    default_serve = [p for p in args.pack if pack_kinds.get(p[0]) == "fp8"][:1] or args.pack[:1]
    serve_packs = args.serve_pack or default_serve
    if not serve_packs:
        reasons.append("serve_probe: at least one pack is required")
    plan = tuple(args.serve_plan.split())
    for pack_name, ckpt in serve_packs:
        res = run_serve_probe(
            args.engine,
            ckpt,
            out_dir / "serve" / pack_name,
            repo=args.repo,
            python_exe=args.python,
            plan=plan,
            prompt_count=args.serve_prompts,
            max_tokens=args.serve_max_tokens,
            ctx=args.serve_ctx,
            streams=args.serve_streams,
            ready_timeout_s=args.timeout,
            request_timeout_s=args.timeout,
        )
        report["steps"]["serve_probe"][pack_name] = res
        if not res.get("ok"):
            reasons.extend(f"serve_probe[{pack_name}]: {r}" for r in res.get("reasons", ["failed"]))
        write_report(out_dir, report)

    report["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    report["reasons"] = reasons
    if not reasons:
        report["verdict"] = "Q4BATCH PASS"
        write_report(out_dir, report)
        print("Q4BATCH PASS")
        return 0
    report["verdict"] = "Q4BATCH FAIL"
    write_report(out_dir, report)
    print("Q4BATCH FAIL")
    for reason in reasons:
        print(f"  - {reason}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rows = sub.add_parser("rows", help="run and verify build/tests/qwen4_batch_rows_test")
    p_rows.add_argument("--binary", required=True, type=Path)
    p_rows.add_argument("--output", required=True, type=Path)
    p_rows.add_argument("--expect-checks", type=int, default=DEFAULT_ROWS_EXPECT_CHECKS,
                        help=f"minimum 'ok ' check lines required (default: {DEFAULT_ROWS_EXPECT_CHECKS})")
    p_rows.add_argument("--timeout", type=int, default=300)

    p_cli = sub.add_parser("cli-probe", help="run B=1..8 batch CLI 41-layer dump comparison")
    p_cli.add_argument("--engine", required=True, type=Path)
    p_cli.add_argument("--checkpoint", required=True, type=Path)
    p_cli.add_argument("--output", required=True, type=Path)
    p_cli.add_argument("--ids-dir", type=Path, default=ROOT / "tests/data/draft")
    p_cli.add_argument("--tokens", type=int, default=32)
    p_cli.add_argument("--ctx", type=int, default=4096)
    p_cli.add_argument("--quick", action="store_true", help="run B=1,2,4,8 only (default: B=1..8)")
    p_cli.add_argument("--keep-dumps", action="store_true")
    p_cli.add_argument("--timeout", type=int, default=900)

    p_srv = sub.add_parser("serve-probe", help="run server c1/c4/c8 spec-0 and default-spec ID comparison")
    p_srv.add_argument("--engine", required=True, type=Path)
    p_srv.add_argument("--checkpoint", required=True, type=Path)
    p_srv.add_argument("--output", required=True, type=Path)
    p_srv.add_argument("--repo", type=Path, default=ROOT)
    p_srv.add_argument("--python", default=sys.executable)
    p_srv.add_argument("--plan", default=" ".join(DEFAULT_SERVE_PLAN))
    p_srv.add_argument("--prompts", type=int, default=32)
    p_srv.add_argument("--max-tokens", type=int, default=256)
    p_srv.add_argument("--ctx", type=int, default=8192)
    p_srv.add_argument("--streams", type=int, default=8)
    p_srv.add_argument("--port", type=int, default=0)
    p_srv.add_argument("--timeout", type=int, default=900)

    p_run = sub.add_parser("run", help="run all three Qwen4 batch gate steps and emit Q4BATCH PASS on full success")
    p_run.add_argument("--engine", required=True, type=Path)
    p_run.add_argument("--rows-binary", required=True, type=Path)
    p_run.add_argument("--pack", action="append", default=[], type=_parse_pack_arg,
                       help="checkpoint pack as NAME=PATH (repeat for FP8 and one EXL3 pack)")
    p_run.add_argument("--serve-pack", action="append", default=[], type=_parse_pack_arg,
                       help="optional subset of packs as NAME=PATH for serve-probe (default: first --pack)")
    p_run.add_argument("--output", required=True, type=Path)
    p_run.add_argument("--ids-dir", type=Path, default=ROOT / "tests/data/draft")
    p_run.add_argument("--repo", type=Path, default=ROOT)
    p_run.add_argument("--python", default=sys.executable)
    p_run.add_argument("--cli-tokens", type=int, default=32)
    p_run.add_argument("--cli-ctx", type=int, default=4096)
    p_run.add_argument("--quick-cli", action="store_true")
    p_run.add_argument("--keep-dumps", action="store_true")
    p_run.add_argument("--serve-plan", default=" ".join(DEFAULT_SERVE_PLAN))
    p_run.add_argument("--serve-prompts", type=int, default=32)
    p_run.add_argument("--serve-max-tokens", type=int, default=256)
    p_run.add_argument("--serve-ctx", type=int, default=8192)
    p_run.add_argument("--serve-streams", type=int, default=8)
    p_run.add_argument("--expect-checks", type=int, default=DEFAULT_ROWS_EXPECT_CHECKS,
                       help=f"minimum 'ok ' check lines required from rows binary (default: {DEFAULT_ROWS_EXPECT_CHECKS})")
    p_run.add_argument("--timeout", type=int, default=900)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "rows":
        res = run_rows_gate(args.binary, args.output, timeout_s=args.timeout, expect_checks=args.expect_checks)
        print("Q4BATCH ROWS PASS" if res["ok"] else "Q4BATCH ROWS FAIL")
        return 0 if res["ok"] else 1
    if args.cmd == "cli-probe":
        res = run_cli_probe(
            args.engine, args.checkpoint, args.output,
            ids_dir=args.ids_dir, tokens=args.tokens, ctx=args.ctx,
            full=not args.quick, keep_dumps=args.keep_dumps, timeout_s=args.timeout,
        )
        print("Q4BATCH CLI PASS" if res["ok"] else "Q4BATCH CLI FAIL")
        return 0 if res["ok"] else 1
    if args.cmd == "serve-probe":
        res = run_serve_probe(
            args.engine, args.checkpoint, args.output,
            repo=args.repo, python_exe=args.python, plan=tuple(args.plan.split()),
            prompt_count=args.prompts, max_tokens=args.max_tokens,
            ctx=args.ctx, streams=args.streams, port=args.port,
            ready_timeout_s=args.timeout, request_timeout_s=args.timeout,
        )
        print("Q4BATCH SERVE PASS" if res["ok"] else "Q4BATCH SERVE FAIL")
        return 0 if res["ok"] else 1
    return run_full_gate(args)


if __name__ == "__main__":
    sys.exit(main())
