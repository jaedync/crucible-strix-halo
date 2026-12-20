# SPDX-License-Identifier: Apache-2.0
"""Colab runtime setup and checked stages shared by the notebook and catcher."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from nemochonk_mtp_distill import backend

HERE = Path(__file__).resolve().parent
ROOT = Path("/content")
BASE = ROOT / "nano-preview"
PYTHON = ROOT / "nano-venv/bin/python"
SCRIPT = HERE / "nemochonk_mtp_distill.py"
OVERLAY = "draft_overlay.safetensors"
CHUNK = 8 * 2**20
REVISION = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
WHEEL = "5443de9e975463966b139b7d0432f074b3f0cfc2"
SNAPSHOT = "9cd610c3f4de49ebdaed5ca745acee74757713d6"


def gpu(capture):
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    name, sm, free = (v.strip() for v in info.splitlines()[0].split(","))
    method = backend(tuple(map(int, sm.split("."))), int(free), capture)
    print(name, sm, free, "MiB free:", method, flush=True)
    return method


def setup(method, root=ROOT):
    venv = root / "nano-venv"
    py = venv / "bin/python"
    if not py.exists():
        subprocess.run([sys.executable, "-m", "venv", venv], check=True)

    def install(*packages, **kwargs):
        subprocess.run(
            [py, "-m", "pip", "install", "--no-cache-dir", "--quiet", *packages], check=True, **kwargs
        )

    install(
        "torch==2.14.0",
        "safetensors==0.8.0",
        "huggingface_hub==2.6.0",
        "numpy==2.5.4",
        "mistral-common==2.0.0rc1",
    )
    if method == "vllm":
        fork = root / "nano-vllm"
        if not (fork / ".git").exists():
            subprocess.run(["git", "init", fork], check=True)
        git = ["git", "-C", fork]
        subprocess.run(
            [
                *git,
                "fetch",
                "--depth=1",
                "https://github.com/mistral/Mistral5-NemoChonk-Preview.git",
                REVISION,
            ],
            check=True,
        )
        subprocess.run([*git, "checkout", "--detach", REVISION], check=True)
        install("-r", fork / "requirements/build/cuda.txt", "setuptools-rust<1.14")
        install(
            "-e",
            ".",
            "--no-build-isolation",
            cwd=fork,
            env=dict(os.environ, VLLM_USE_PRECOMPILED="1", VLLM_PRECOMPILED_WHEEL_COMMIT=WHEEL),
        )
    subprocess.run(
        [
            py,
            "-c",
            (
                "from huggingface_hub import snapshot_download; import sys; "
                "snapshot_download('mistralai/NemoChonk-Nano-95B-A7B-Preview', revision=sys.argv[1], local_dir=sys.argv[2])"
            ),
            SNAPSHOT,
            root / "nano-preview",
        ],
        check=True,
    )


def stage(run, command, *options):
    result = ROOT / "nano-result.json"
    marker = HERE / "nano.stop"
    if marker.exists():
        raise InterruptedError("Stopped before the next stage.")
    print(command, flush=True)
    start = time.monotonic()
    subprocess.run(
        [PYTHON, SCRIPT, command, "--base", BASE, "--run", run, "--result", result, *map(str, options)],
        check=True,
        env=dict(os.environ, NANO_STOP_FILE=str(marker)),
    )
    return dict(json.loads(result.read_text()), seconds=time.monotonic() - start)


def pipeline(call, tokens, pilot):
    traces = call("generate-traces", "--tokens", tokens, "--batch", 16, "--mix", "--top-k", 16)
    train = call("train-overlay", "--depth", 3, "--save-every", 500, *(["--pilot-check"] if pilot else []))
    if pilot and not 0 <= train["loss_after"] < train["loss_before"]:
        raise RuntimeError("Pilot loss did not decrease on the same trace.")
    call("export-overlay")
    verified = call("verify-overlay")
    return {
        **train,
        **verified,
        "tokens": traces["tokens"],
        "capture": traces,
        "training_seconds": train.get("seconds"),
    }


def package(run, dest, metrics):
    # The CLI contents API encodes the entire file as base64 in one JSON response.
    chunks = 0
    with (run / OVERLAY).open("rb") as f:
        while data := f.read(CHUNK):
            (dest / f"overlay-{chunks}.bin").write_bytes(data)
            chunks += 1
    shutil.copyfile(run / (OVERLAY + ".sha256"), dest / (OVERLAY + ".sha256"))
    (dest / "metrics.json").write_text(json.dumps(dict(metrics, chunks=chunks), allow_nan=False))


def main(phase, tokens):
    pilot = phase == "pilot"
    if pilot:
        method = gpu(True)
        if shutil.disk_usage(ROOT).free < 80 * 2**30:
            raise RuntimeError("Use a fresh Colab VM with 80 GiB of local storage free.")
        setup(method)
        run = ROOT / "nano-pilot"
    else:
        drive = ROOT / "drive/MyDrive"
        if phase != "full" or not drive.is_dir():
            raise RuntimeError("Mount Drive before the full run.")
        run = drive / "nano-mtp-full"
    metrics = pipeline(lambda *args: stage(run, *args), tokens, pilot)
    package(run, HERE, metrics)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
