"""Exact FP32 NumPy reference oracle for Looped Qwen3.8-Flash-Next (qwen4_exp).

Matches alesha-pro/Strata (feat/looped-qwen4exp) and sliderforthewin/Looped-Qwen3.8-Flash-Next
(format: alesha-v3). Used to verify both the C++ CPU loader/folding logic and GPU kernel parity.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

RMS_EPS = 1e-6
HIDDEN_SIZE = 2560
HC_COUNT = 4
HC_DIM = HIDDEN_SIZE * HC_COUNT  # 10240
HADAMARD_BLOCK = 128

LOOP_TARGETS: tuple[str, ...] = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)


@dataclass(frozen=True)
class LoopConfig:
    core_start: int = 16
    core_end: int = 32
    coda_lora_layers: int = 8
    t_max: int = 9
    lora_alpha: float = 32.0
    per_pass_conditioning: bool = True
    mode: str = "gated_workspace"
    num_passes: int = 2
    cd_omega: float = 0.0
    n_layers: int = 48
    n_embd: int = HIDDEN_SIZE
    hc: int = HC_COUNT

    @property
    def hc_dim(self) -> int:
        return self.n_embd * self.hc

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start


@dataclass(frozen=True)
class FoldedLora:
    a: np.ndarray      # [rank, in_dim] float32
    b_eff: np.ndarray  # [out_dim, rank] float32


@dataclass(frozen=True)
class FoldedWorkspaceEntry:
    norm_s_w: np.ndarray  # [hc_dim]
    norm_a_w: np.ndarray  # [hc_dim]
    entry_a: np.ndarray   # [rank, 2 * hc_dim]
    entry_b: np.ndarray   # [hc_dim, rank]
    gs_eff: tuple[np.ndarray, ...]  # [extra_passes][hc_dim] (tanh applied)
    gm_eff: tuple[np.ndarray, ...]  # [extra_passes][hc_dim]


@dataclass(frozen=True)
class FoldedMixer:
    norm_w: np.ndarray  # [hc_dim]
    mix_a: np.ndarray   # [rank, hc_dim]
    mix_b: np.ndarray   # [hc_dim, rank]
    g_eff: tuple[np.ndarray, ...]   # [extra_passes][hc_dim]
    dk_eff: tuple[np.ndarray, ...]  # [extra_passes][hc_dim]


@dataclass(frozen=True)
class FoldedAdapter:
    config: LoopConfig
    workspace_entry: FoldedWorkspaceEntry
    mixers: tuple[FoldedMixer, ...]  # [core_len]
    core_loras: dict[tuple[int, int, str], FoldedLora]  # (pass>=1, physical_layer, target)
    coda_loras: dict[tuple[int, str], FoldedLora]       # (physical_layer, target)


def clamp_slot(idx: int, n_slots: int, max_slot: int) -> int:
    cap = n_slots - 1
    if max_slot >= 0:
        cap = min(cap, max_slot)
    return max(0, min(idx, cap))


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).copy()


def load_safetensors(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read F32, BF16, or F16 tensors from a safetensors file into float32 arrays."""
    p = Path(path)
    with p.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors length in {p}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        header = json.loads(handle.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        metadata = header.get("__metadata__", {})
        tensors: dict[str, np.ndarray] = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            handle.seek(data_base + off0)
            buf = handle.read(off1 - off0)
            if dtype == "F32":
                arr = np.frombuffer(buf, dtype="<f4").copy()
            elif dtype == "BF16":
                arr = _bf16_to_f32(buf)
            elif dtype == "F16":
                arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
            else:
                raise ValueError(f"unsupported dtype {dtype!r} for {name}")
            tensors[name] = arr.reshape(shape)
    return tensors, metadata


def parse_sidecar_config(
    safetensors_path: str | Path,
    *,
    num_passes: int = 2,
    cd_omega: float = 0.0,
) -> LoopConfig:
    """Parse optional sibling <stem>.json (supports nested loop_config and top-level keys)."""
    p = Path(safetensors_path)
    json_path = p.with_suffix(".json")
    cfg = LoopConfig(num_passes=num_passes, cd_omega=cd_omega)
    if not json_path.is_file():
        return cfg

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return cfg
    nested = raw.get("loop_config") if isinstance(raw.get("loop_config"), dict) else {}

    def pick(keys: tuple[str, ...], default: Any) -> Any:
        for src in (nested, raw):
            for k in keys:
                if k in src and src[k] is not None:
                    return src[k]
        return default

    return LoopConfig(
        core_start=int(pick(("core_start",), cfg.core_start)),
        core_end=int(pick(("core_end",), cfg.core_end)),
        coda_lora_layers=int(pick(("coda_lora_layers",), cfg.coda_lora_layers)),
        t_max=int(pick(("max_trained_passes", "T_max", "t_max"), cfg.t_max)),
        lora_alpha=float(pick(("lora_alpha",), cfg.lora_alpha)),
        per_pass_conditioning=bool(pick(("per_pass_conditioning",), cfg.per_pass_conditioning)),
        mode=str(pick(("mode",), cfg.mode)),
        num_passes=num_passes,
        cd_omega=cd_omega,
        n_layers=cfg.n_layers,
        n_embd=int(pick(("hidden_size",), cfg.n_embd)),
        hc=int(pick(("hc_count",), cfg.hc)),
    )


def _fold_lora(
    tensors: dict[str, np.ndarray],
    prefix: str,
    lora_alpha: float,
    p_idx: int,
    rem_idx: int,
    per_pass: bool,
    max_slot: int,
) -> FoldedLora | None:
    ka = f"{prefix}.lora_a"
    kb = f"{prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].astype(np.float32, copy=True)
    b = tensors[kb].astype(np.float32, copy=True)
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if lora_alpha > 0.0 else 1.0
    gate = np.ones((rank,), dtype=np.float32)
    if per_pass and p_idx >= 0 and rem_idx >= 0:
        kp = f"{prefix}.pass_delta"
        kr = f"{prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            tp = tensors[kp]
            tr = tensors[kr]
            pi = clamp_slot(p_idx, tp.shape[0], max_slot)
            ri = clamp_slot(rem_idx, tr.shape[0], max_slot)
            gate = gate + tp[pi] + tr[ri]
    b_eff = b * (gate * scale)[None, :]
    return FoldedLora(a=a, b_eff=b_eff.astype(np.float32))


def fold_adapter(tensors: dict[str, np.ndarray], cfg: LoopConfig) -> FoldedAdapter:
    """Pre-fold all pass gates, workspace gates, and cross-pass mixer vectors for cfg.num_passes."""
    if cfg.mode != "gated_workspace":
        raise ValueError(f"unsupported loop mode: {cfg.mode!r}")
    max_slot = max(0, cfg.t_max - 2) if cfg.t_max >= 2 else -1

    # 1. WorkspaceEntry
    gs_base = tensors["workspace_entry.g_state_base"]
    gm_base = tensors["workspace_entry.g_mix_base"]
    gsp = tensors.get("workspace_entry.g_state_pass")
    gsr = tensors.get("workspace_entry.g_state_rem")
    gmp = tensors.get("workspace_entry.g_mix_pass")
    gmr = tensors.get("workspace_entry.g_mix_rem")
    gs_eff_list: list[np.ndarray] = []
    gm_eff_list: list[np.ndarray] = []
    for p in range(1, cfg.num_passes):
        p_idx = p - 1
        rem_idx = cfg.num_passes - 1 - p
        gs = gs_base.astype(np.float32, copy=True)
        gm = gm_base.astype(np.float32, copy=True)
        if cfg.per_pass_conditioning and gsp is not None and gsr is not None and gmp is not None and gmr is not None:
            pi = clamp_slot(p_idx, gsp.shape[0], max_slot)
            ri = clamp_slot(rem_idx, gsr.shape[0], max_slot)
            gs = gs + gsp[pi] + gsr[ri]
            gm = gm + gmp[pi] + gmr[ri]
        gs_eff_list.append(np.tanh(gs).astype(np.float32))
        gm_eff_list.append(gm.astype(np.float32))

    we = FoldedWorkspaceEntry(
        norm_s_w=tensors["workspace_entry.norm_s.weight"].astype(np.float32, copy=True),
        norm_a_w=tensors["workspace_entry.norm_a.weight"].astype(np.float32, copy=True),
        entry_a=tensors["workspace_entry.entry_a"].astype(np.float32, copy=True),
        entry_b=tensors["workspace_entry.entry_b"].astype(np.float32, copy=True),
        gs_eff=tuple(gs_eff_list),
        gm_eff=tuple(gm_eff_list),
    )

    # 2. CrossPassMixers
    mixers: list[FoldedMixer] = []
    for i in range(cfg.core_len):
        pfx = f"core_steps.{i}.mixer."
        gm = tensors[pfx + "gamma"]
        dk = tensors[pfx + "delta_kappa"]
        gp = tensors.get(pfx + "gamma_pass")
        gr = tensors.get(pfx + "gamma_rem")
        dp = tensors.get(pfx + "dkappa_pass")
        dr = tensors.get(pfx + "dkappa_rem")
        g_list: list[np.ndarray] = []
        dk_list: list[np.ndarray] = []
        for p in range(1, cfg.num_passes):
            p_idx = p - 1
            rem_idx = cfg.num_passes - 1 - p
            gv = gm.astype(np.float32, copy=True)
            dv = dk.astype(np.float32, copy=True)
            if cfg.per_pass_conditioning and gp is not None and gr is not None and dp is not None and dr is not None:
                pi = clamp_slot(p_idx, gp.shape[0], max_slot)
                ri = clamp_slot(rem_idx, gr.shape[0], max_slot)
                gv = gv + gp[pi] + gr[ri]
                dv = dv + dp[pi] + dr[ri]
            g_list.append(gv.astype(np.float32))
            dk_list.append(dv.astype(np.float32))
        mixers.append(
            FoldedMixer(
                norm_w=tensors[pfx + "norm.weight"].astype(np.float32, copy=True),
                mix_a=tensors[pfx + "mix_a"].astype(np.float32, copy=True),
                mix_b=tensors[pfx + "mix_b"].astype(np.float32, copy=True),
                g_eff=tuple(g_list),
                dk_eff=tuple(dk_list),
            )
        )

    # 3. Core LoRAs (pass >= 1)
    core_loras: dict[tuple[int, int, str], FoldedLora] = {}
    for p in range(1, cfg.num_passes):
        p_idx = p - 1
        rem_idx = cfg.num_passes - 1 - p
        for i in range(cfg.core_len):
            layer = cfg.core_start + i
            lpfx = f"core_steps.{i}.layer."
            for target in LOOP_TARGETS:
                folded = _fold_lora(
                    tensors, lpfx + target, cfg.lora_alpha, p_idx, rem_idx, cfg.per_pass_conditioning, max_slot
                )
                if folded is not None:
                    core_loras[(p, layer, target)] = folded

    # 4. Coda LoRAs (layers [core_end, core_end + coda_lora_layers))
    coda_loras: dict[tuple[int, str], FoldedLora] = {}
    n_coda = min(cfg.coda_lora_layers, cfg.n_layers - cfg.core_end)
    for j in range(max(0, n_coda)):
        layer = cfg.core_end + j
        cpfx = f"coda.{j}."
        for target in LOOP_TARGETS:
            folded = _fold_lora(tensors, cpfx + target, cfg.lora_alpha, -1, -1, False, max_slot)
            if folded is not None:
                coda_loras[(layer, target)] = folded

    return FoldedAdapter(
        config=cfg,
        workspace_entry=we,
        mixers=tuple(mixers),
        core_loras=core_loras,
        coda_loras=coda_loras,
    )


def load_folded_adapter(
    safetensors_path: str | Path,
    *,
    num_passes: int = 2,
    cd_omega: float = 0.0,
) -> FoldedAdapter:
    cfg = parse_sidecar_config(safetensors_path, num_passes=num_passes, cd_omega=cd_omega)
    tensors, _ = load_safetensors(safetensors_path)
    return fold_adapter(tensors, cfg)


def grouped_rmsnorm(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    hc: int = HC_COUNT,
    n_embd: int = HIDDEN_SIZE,
    eps: float = RMS_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """4-stream grouped RMSNorm returning (normed [n_tok, hc*n_embd], rms [n_tok, hc])."""
    n_tok = x.shape[0]
    x3 = x.astype(np.float32).reshape(n_tok, hc, n_embd)
    w2 = weight.astype(np.float32).reshape(hc, n_embd)
    ms = np.mean(x3 * x3, axis=-1, keepdims=True) + np.float32(eps)
    rms = np.sqrt(ms)
    out = (x3 / rms) * w2[None, :, :]
    return out.reshape(n_tok, hc * n_embd).astype(np.float32), rms.reshape(n_tok, hc).astype(np.float32)


def workspace_entry_forward(
    anchor: np.ndarray,
    m_prev: np.ndarray,
    we: FoldedWorkspaceEntry,
    pass_idx: int,
    *,
    hc: int = HC_COUNT,
    n_embd: int = HIDDEN_SIZE,
) -> np.ndarray:
    """Anchor-grounded 4-stream HCWorkspaceEntry."""
    n_tok = anchor.shape[0]
    ns, _ = grouped_rmsnorm(m_prev, we.norm_s_w, hc=hc, n_embd=n_embd)
    na, rms_a = grouped_rmsnorm(anchor, we.norm_a_w, hc=hc, n_embd=n_embd)
    hc_dim = hc * n_embd
    s_hat = (ns.reshape(n_tok, hc, n_embd) * rms_a[:, :, None]).reshape(n_tok, hc_dim)
    tmp = ns @ we.entry_a[:, :hc_dim].T + na @ we.entry_a[:, hc_dim:].T
    delta = tmp @ we.entry_b.T
    a32 = anchor.astype(np.float32)
    return (a32 + we.gs_eff[pass_idx][None, :] * (s_hat - a32) + we.gm_eff[pass_idx][None, :] * delta).astype(
        np.float32
    )


def cross_pass_mixer_forward(
    x: np.ndarray,
    m_prev: np.ndarray,
    mx: FoldedMixer,
    pass_idx: int,
    *,
    hc: int = HC_COUNT,
    n_embd: int = HIDDEN_SIZE,
) -> np.ndarray:
    """4-stream HCCrossPassMixer."""
    ns, _ = grouped_rmsnorm(m_prev, mx.norm_w, hc=hc, n_embd=n_embd)
    tmp = ns @ mx.mix_a.T
    delta = tmp @ mx.mix_b.T
    x32 = x.astype(np.float32)
    return (x32 + mx.dk_eff[pass_idx][None, :] * x32 + mx.g_eff[pass_idx][None, :] * delta).astype(np.float32)


def lora_delta(x: np.ndarray, lora: FoldedLora) -> np.ndarray:
    """Compute (x @ A^T) @ B_eff^T in FP32."""
    tmp = x.astype(np.float32) @ lora.a.T
    return (tmp @ lora.b_eff.T).astype(np.float32)


def loop_cd_hidden(
    m_cur: np.ndarray,
    m_ref: np.ndarray,
    omega: float,
    *,
    hc: int = HC_COUNT,
    n_embd: int = HIDDEN_SIZE,
    eps: float = RMS_EPS,
) -> np.ndarray:
    """Ratio-preserving LoopCD-Hidden with per-stream RMS matching."""
    if omega == 0.0:
        return m_cur.astype(np.float32, copy=True)
    n_tok = m_cur.shape[0]
    c3 = m_cur.astype(np.float32).reshape(n_tok, hc, n_embd)
    r3 = m_ref.astype(np.float32).reshape(n_tok, hc, n_embd)
    b3 = c3 + np.float32(omega) * (c3 - r3)
    rms_c = np.sqrt(np.mean(c3 * c3, axis=-1, keepdims=True) + np.float32(eps))
    rms_b = np.sqrt(np.mean(b3 * b3, axis=-1, keepdims=True) + np.float32(eps))
    return (b3 * (rms_c / rms_b)).reshape(n_tok, hc * n_embd).astype(np.float32)


def wht128_rows(arr: np.ndarray) -> np.ndarray:
    """Normalized 128-point Walsh-Hadamard transform along the last axis (in blocks of 128)."""
    orig_shape = arr.shape
    dim = orig_shape[-1]
    if dim % HADAMARD_BLOCK != 0:
        raise ValueError(f"dimension {dim} is not a multiple of {HADAMARD_BLOCK}")
    x = arr.astype(np.float32, copy=True).reshape(-1, HADAMARD_BLOCK)
    stride = 1
    while stride < HADAMARD_BLOCK:
        x = x.reshape(-1, HADAMARD_BLOCK // (2 * stride), 2, stride)
        a = x[:, :, 0, :].copy()
        b = x[:, :, 1, :].copy()
        x[:, :, 0, :] = a + b
        x[:, :, 1, :] = a - b
        x = x.reshape(-1, HADAMARD_BLOCK)
        stride *= 2
    x *= np.float32(1.0 / np.sqrt(float(HADAMARD_BLOCK)))
    return x.reshape(orig_shape)


def exl3_input_transform(x: np.ndarray, suh: np.ndarray, *, fp16_round: bool = True) -> np.ndarray:
    """Match Crucible's EXL3 input transform: RoundH(Wht128(RoundH(RoundH(x) * suh)) * kHadNorm)."""
    suh32 = suh.astype(np.float16).astype(np.float32) if fp16_round else suh.astype(np.float32)
    if fp16_round:
        x16 = x.astype(np.float16).astype(np.float32)
        scaled = (x16 * suh32).astype(np.float16).astype(np.float32)
        rot = wht128_rows(scaled)
        return rot.astype(np.float16).astype(np.float32)
    return wht128_rows(x.astype(np.float32) * suh32)


def rotate_lora_a_for_exl3_xh(lora_a: np.ndarray, suh: np.ndarray) -> np.ndarray:
    """Pre-rotate lora_a [rank, in_dim] so (a_rot @ xh.T) == (lora_a @ x.T) for xh = H128(suh * x)."""
    suh32 = suh.astype(np.float32)
    if np.any(suh32 == 0.0):
        raise ValueError("suh contains zero entry; cannot invert input scale")
    inv_scaled = lora_a.astype(np.float32) / suh32[None, :]
    return wht128_rows(inv_scaled).astype(np.float32)
