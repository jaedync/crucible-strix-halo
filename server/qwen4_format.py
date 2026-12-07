"""Qwen4-35B-A3B (model_type qwen4_moe / qwen4_moe_text) chat protocol, tokenizer, and XML tool-call parser.

Sources:
- Qwen4 reference chat encoder (encoding_qwen4.py): control-token-aware segment encoding,
  reasoning_effort (xhigh, high, low, off), preserve_thinking, compact <think>...</think>,
  <|im_start|>tool\n turns, tool-result reordering, and parse_assistant_response_ids.
- Qwen4 other engines detector (qwen4_detector.py): XML <tool_call>/<function=...>/<parameter=...>
  batch and streaming parsing with schema-aware parameter typing.
- Qwen4-35B-A3B config.json: model_type qwen4_moe / qwen4_moe_text, hidden_size 2048,
  vocab_size 248320, max_position_embeddings 1048576 (1M native context).
"""

from __future__ import annotations

import base64
import codecs
import copy
from collections.abc import Iterable
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, ClassVar, Literal, Protocol, TypeAlias, runtime_checkable
import uuid

from .api import ApiError
from .json_values import json_object, json_value
from .tool_frame import END as CALL_END, FUNCTION, OPEN, PARAMETER, START as CALL_START, call_end, raw_string, value_close
from .tool_output import PASS_NAME, ToolOutput, malformed, unchecked as unchecked_code, whole_numbers
from .tool_schema import WorkBudget, matches, resolve, types
from .tool_stream import Stopped, ToolCallStream, dumps as json_dumps, held as stream_held

ENGINE_NAME = "crucible-qwen4"
MODEL_NAME = "qwen4-35b-a3b"
DENSE_MODEL_NAME = "qwen4-27b"
MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
DENSE_MODEL_TYPES = ("qwen4", "qwen4_text")
MODEL_TYPES = MOE_MODEL_TYPES + DENSE_MODEL_TYPES
HIDDEN_SIZE = 2048
DENSE_INTERMEDIATE_SIZE = 12288
VOCAB_SIZE = 248320
MAX_POSITION_EMBEDDINGS = 1048576
# Qwen/Qwen4-35B-A3B README "Best Practices" (generation_config.json: do_sample true, T 1.0, top_k 20, top_p 0.95): the
# server defaults of a request that leaves the field out, by its effective thinking mode. A serve flag and
# a request field win. repetition_penalty 1.0 is the server's neutral value already.
VENDOR_THINKING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)
VENDOR_NON_THINKING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)

# Canonical control-token strings (encoding_qwen4.py) and exact Qwen3.5/Qwen4 vocabulary IDs.
ENDOFTEXT = "<|endoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESP_OPEN = "<tool_response>"
TOOL_RESP_CLOSE = "</tool_response>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD = "<|audio_pad|>"

SPECIAL_IDS: dict[str, int] = {
    ENDOFTEXT: 248044,
    IM_START: 248045,
    IM_END: 248046,
    "<|object_ref_start|>": 248047,
    "<|object_ref_end|>": 248048,
    "<|box_start|>": 248049,
    "<|box_end|>": 248050,
    "<|quad_start|>": 248051,
    "<|quad_end|>": 248052,
    VISION_START: 248053,
    VISION_END: 248054,
    "<|vision_pad|>": 248055,
    IMAGE_PAD: 248056,
    VIDEO_PAD: 248057,
    TOOL_CALL_OPEN: 248058,
    TOOL_CALL_CLOSE: 248059,
    "<|fim_prefix|>": 248060,
    "<|fim_middle|>": 248061,
    "<|fim_suffix|>": 248062,
    "<|fim_pad|>": 248063,
    "<|repo_name|>": 248064,
    "<|file_sep|>": 248065,
    TOOL_RESP_OPEN: 248066,
    TOOL_RESP_CLOSE: 248067,
    THINK_OPEN: 248068,
    THINK_CLOSE: 248069,
    AUDIO_START: 248070,
    AUDIO_END: 248071,
    "<tts_pad>": 248072,
    "<tts_text_bos>": 248073,
    "<tts_text_eod>": 248074,
    "<tts_text_bos_single>": 248075,
    AUDIO_PAD: 248076,
}
REQUIRED_SPECIAL_IDS: dict[str, int] = {
    ENDOFTEXT: 248044,
    IM_START: 248045,
    IM_END: 248046,
    TOOL_CALL_OPEN: 248058,
    TOOL_CALL_CLOSE: 248059,
    THINK_OPEN: 248068,
    THINK_CLOSE: 248069,
}
STOP_IDS = (SPECIAL_IDS[IM_END], SPECIAL_IDS[ENDOFTEXT])
MARKER_IDS = (SPECIAL_IDS[THINK_CLOSE], SPECIAL_IDS[TOOL_CALL_OPEN], SPECIAL_IDS[TOOL_CALL_CLOSE])
IGNORE_INDEX = -100

QWEN4_PAT_STR = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|"""
    r"""\s*[\r\n]+|\s+(?!\S)|\s+"""
)
TIKTOKEN_FILENAMES = ("vocab.tiktoken", "qwen.tiktoken", "qwen4.tiktoken")

ReasoningEffortType: TypeAlias = Literal["xhigh", "high", "low", "off", "none"] | None


def _read_config_json(checkpoint) -> dict[str, Any] | None:
    try:
        config = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return config if isinstance(config, dict) else None


def is_qwen4_moe(checkpoint) -> bool:
    """True when checkpoint/config.json identifies Qwen4-35B-A3B (qwen4_moe / qwen4_moe_text, hidden_size 2048)."""
    config = _read_config_json(checkpoint)
    if config is None or config.get("model_type") not in MOE_MODEL_TYPES:
        return False
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict) and "hidden_size" in text_cfg:
        hidden = text_cfg.get("hidden_size")
    else:
        hidden = config.get("hidden_size")
    return hidden == HIDDEN_SIZE


# Match C++ kMaxDenseDim (INT32_MAX - 128 + 1) and IEEE-754 float32 max so Python never passes
# values that overflow C++ int32/float32 parsing or Python int-to-float conversion.
MAX_DENSE_INT = 2147483520
MIN_INT32 = -2147483648
MAX_FLOAT32 = 3.4028234663852886e38


def _require_int(cfg: dict[str, Any], key: str, default: int) -> int:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"qwen4 dense field {key} must be an integer, got {type(val).__name__}")
    if val < MIN_INT32 or val > MAX_DENSE_INT:
        raise ValueError(f"qwen4 dense field {key} out of int32 range: {val}")
    return val


def is_qwen4_dense(checkpoint) -> bool:
    """True when checkpoint/config.json identifies Qwen4 dense (model_type qwen4 / qwen4_text)."""
    config = _read_config_json(checkpoint)
    return config is not None and config.get("model_type") in DENSE_MODEL_TYPES


def qwen4_dense_config(checkpoint) -> dict[str, Any]:
    """Parse and fail-closed validate a Qwen4 dense (qwen4 / qwen4_text) config.json."""
    import math

    config = _read_config_json(checkpoint)
    if config is None or config.get("model_type") not in DENSE_MODEL_TYPES:
        raise ValueError(f"checkpoint {checkpoint} is not a qwen4 dense model")
    raw_text_cfg = config.get("text_config")
    if "text_config" in config and raw_text_cfg is not None and not isinstance(raw_text_cfg, dict):
        raise ValueError("qwen4 dense text_config must be an object or null")
    text_cfg = raw_text_cfg if isinstance(raw_text_cfg, dict) else config
    if text_cfg.get("model_type") not in (None, *DENSE_MODEL_TYPES):
        raise ValueError(f"unsupported qwen4 text model_type: {text_cfg.get('model_type')}")

    for scope in (config, text_cfg):
        raw_experts = scope.get("num_experts")
        if raw_experts is not None:
            if isinstance(raw_experts, bool) or not isinstance(raw_experts, int) or raw_experts != 0:
                raise ValueError(f"qwen4 dense forbids num_experts={raw_experts!r}")
        raw_ple = scope.get("ple_layer_ids")
        if raw_ple is not None:
            if not isinstance(raw_ple, list) or len(raw_ple) > 0:
                raise ValueError(f"qwen4 dense forbids ple_layer_ids={raw_ple!r}")

    hidden_size = _require_int(text_cfg, "hidden_size", HIDDEN_SIZE)
    num_layers = _require_int(text_cfg, "num_hidden_layers", 40)
    intermediate_size = _require_int(text_cfg, "intermediate_size", DENSE_INTERMEDIATE_SIZE)
    hc_count = _require_int(text_cfg, "hc_count", 4)
    head_dim = _require_int(text_cfg, "head_dim", 256)
    max_pos = _require_int(text_cfg, "max_position_embeddings", MAX_POSITION_EMBEDDINGS)
    if hidden_size <= 0:
        raise ValueError(f"qwen4 dense requires hidden_size > 0, got {hidden_size}")
    if num_layers <= 0 or num_layers > 1024:
        raise ValueError(f"qwen4 dense requires num_hidden_layers in [1, 1024], got {num_layers}")
    if intermediate_size <= 0:
        raise ValueError(f"qwen4 dense requires intermediate_size > 0, got {intermediate_size}")
    if hc_count <= 1:
        raise ValueError(f"qwen4 dense requires hc_count > 1, got {hc_count}")
    if head_dim <= 0:
        raise ValueError(f"qwen4 dense requires head_dim > 0, got {head_dim}")
    if max_pos <= 0:
        raise ValueError(f"qwen4 dense requires max_position_embeddings > 0, got {max_pos}")

    indexer_n_heads = _require_int(text_cfg, "indexer_n_heads", 16)
    indexer_kv_heads = _require_int(text_cfg, "indexer_kv_heads", 1)
    indexer_head_dim = _require_int(text_cfg, "indexer_head_dim", 256)
    indexer_budget = _require_int(text_cfg, "indexer_budget", 2048)
    indexer_compress_ratio = _require_int(text_cfg, "indexer_compress_ratio", 4)
    if indexer_kv_heads != 1:
        raise ValueError(f"qwen4 dense requires indexer_kv_heads=1, got {indexer_kv_heads}")
    if min(indexer_n_heads, indexer_head_dim, indexer_budget, indexer_compress_ratio) <= 0:
        raise ValueError("qwen4 dense QSA indexer fields must be positive")
    if indexer_budget % indexer_compress_ratio != 0:
        raise ValueError("qwen4 dense requires indexer_budget divisible by indexer_compress_ratio")

    rope_params = text_cfg.get("rope_parameters")
    if rope_params is not None and not isinstance(rope_params, dict):
        raise ValueError("qwen4 dense rope_parameters must be an object or null")
    rope_theta = (rope_params or {}).get("rope_theta", text_cfg.get("rope_theta", 10000000.0))
    if (
        isinstance(rope_theta, bool)
        or not isinstance(rope_theta, (int, float))
        or (isinstance(rope_theta, float) and not math.isfinite(rope_theta))
        or rope_theta <= 0
        or rope_theta > MAX_FLOAT32
    ):
        raise ValueError(f"qwen4 dense requires finite rope_theta in (0, float32_max], got {rope_theta!r}")
    prf = (rope_params or {}).get("partial_rotary_factor", text_cfg.get("partial_rotary_factor", 0.25))
    if (
        isinstance(prf, bool)
        or not isinstance(prf, (int, float))
        or (isinstance(prf, float) and not math.isfinite(prf))
        or prf <= 0
        or prf > 1.0
    ):
        raise ValueError(f"qwen4 dense requires partial_rotary_factor in (0, 1], got {prf!r}")
    rotary_dim = math.floor(head_dim * prf)
    if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > head_dim or rotary_dim > indexer_head_dim:
        raise ValueError(f"qwen4 dense requires positive even rotary_dim <= head_dim and indexer_head_dim, got {rotary_dim}")

    hidden_act = text_cfg.get("hidden_act", "silu")
    if not isinstance(hidden_act, str):
        raise ValueError(f"qwen4 dense hidden_act must be a string, got {type(hidden_act).__name__}")
    raw_gate = text_cfg.get("output_gate_type")
    gate = hidden_act if raw_gate is None else raw_gate
    if not isinstance(gate, str) or gate not in ("sigmoid", "silu"):
        raise ValueError(f"unsupported qwen4 dense output_gate_type: {gate!r}")

    raw_layers = text_cfg.get("layer_types")
    if raw_layers is None:
        interval = _require_int(text_cfg, "full_attention_interval", 4)
        if interval <= 0:
            raise ValueError("qwen4 dense full_attention_interval must be positive")
        layer_types = [
            "indexed_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_layers)
        ]
    else:
        if not isinstance(raw_layers, list) or len(raw_layers) != num_layers:
            raise ValueError("qwen4 dense layer_types must be a list of length num_hidden_layers")
        layer_types = []
        for entry in raw_layers:
            if entry == "linear_attention":
                layer_types.append("linear_attention")
            elif entry in ("indexed_attention", "full_attention"):
                layer_types.append("indexed_attention")
            else:
                raise ValueError(f"unsupported qwen4 dense layer_types entry: {entry!r}")

    return {
        "model_type": text_cfg.get("model_type") or config.get("model_type"),
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "intermediate_size": intermediate_size,
        "hc_count": hc_count,
        "indexer_n_heads": indexer_n_heads,
        "indexer_kv_heads": indexer_kv_heads,
        "indexer_head_dim": indexer_head_dim,
        "indexer_budget": indexer_budget,
        "indexer_compress_ratio": indexer_compress_ratio,
        "output_gate_type": gate,
        "layer_types": layer_types,
        "max_position_embeddings": max_pos,
        "has_ple": False,
    }


def is_qwen4(checkpoint) -> bool:
    """True when checkpoint/config.json identifies a Qwen4 MoE (35B-A3B) or Qwen4 dense (27B) model."""
    return is_qwen4_moe(checkpoint) or is_qwen4_dense(checkpoint)


def template_effort(thinking: bool, word: str | None = None, level: str | None = None) -> str:
    """Map Crucible's thinking switch and client effort word to Qwen4's effort word (xhigh, high, low, off).

    Qwen4 defaults to "high" when thinking is enabled without an explicit xhigh/max/low/minimal request.
    """
    if not thinking:
        return "off"
    if word in ("xhigh", "max"):
        return "xhigh"
    if word in ("low", "minimal"):
        return "low"
    if word is None and level == "low":
        return "low"
    return "high"


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Tokenizer contract required by Qwen4ChatEncoder and parse_assistant_response_ids."""

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]: ...

    def decode(self, token_ids: int | list[int], **kwargs) -> str: ...


@dataclass
class EncodeSegment:
    """One contiguous chunk of a rendered Qwen4 conversation."""

    text: str
    allow_special: bool
    trainable: bool = False
    tag: str = ""

    def __repr__(self) -> str:
        flag = "S" if self.allow_special else "."
        tr = "T" if self.trainable else "."
        return f"Seg[{flag}{tr} {self.tag}]{self.text!r}"


class Qwen4ChatEncoder:
    """Control-token-aware Qwen4 chat encoder (matches encoding_qwen4.py)."""

    DEFAULT_TOOL_SYSTEM = ""
    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
    SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
    REASONING_INSTRUCTIONS: ClassVar[dict[str, str]] = {
        level: f"Reasoning effort is set to {level}." for level in SUPPORTED_REASONING_EFFORTS
    }
    THINKING_MAPPING: ClassVar[dict[tuple[bool | None, str | None], str | None]] = {
        (None, None): "high",
        (None, "off"): "off",
        (None, "low"): "low",
        (None, "high"): "high",
        (None, "xhigh"): "xhigh",
        (False, None): "off",
        (False, "off"): "off",
        (False, "low"): None,
        (False, "high"): None,
        (False, "xhigh"): None,
        (True, None): "high",
        (True, "off"): None,
        (True, "low"): "low",
        (True, "high"): "high",
        (True, "xhigh"): "xhigh",
    }

    def __init__(self, tokenizer: TokenizerProtocol):
        self.tok = tokenizer
        self.strict_arguments = True
        self.reorder_tool_results = True

    @classmethod
    def normalize_thinking_controls(
        cls,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = "high",
    ) -> str:
        """Validate and normalize (enable_thinking, reasoning_effort), mapping 'none' to 'off'."""
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(
                f"unsupported enable_thinking value: {enable_thinking!r}, expected True, False, or None"
            )
        if reasoning_effort == "none":
            reasoning_effort = "off"
        if reasoning_effort is not None and reasoning_effort not in cls.SUPPORTED_REASONING_EFFORTS:
            raise ValueError(
                f"unsupported reasoning_effort value: {reasoning_effort!r}, "
                f"expected one of {cls.SUPPORTED_REASONING_EFFORTS}"
            )
        effective = cls.THINKING_MAPPING.get((enable_thinking, reasoning_effort), None)
        if effective is None:
            raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}")
        return effective

    def normalize_messages(
        self,
        messages: list[dict] | tuple[dict, ...],
        *,
        preserve_thinking: bool | None = True,
    ) -> list[dict]:
        """Normalize roles, reasoning aliases, preserve_thinking history trimming, and tool result ordering."""
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None"
            )
        if preserve_thinking is None:
            preserve_thinking = True

        msgs = copy.deepcopy(list(messages))
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m.get("role") not in self.SUPPORTED_ROLES:
                raise ValueError(
                    f"unsupported message role: {m.get('role')!r}, expected {self.SUPPORTED_ROLES}"
                )
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]

        if not preserve_thinking:
            last_user = next(
                (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"),
                -1,
            )
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []

        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def encode(
        self,
        messages: list[dict] | tuple[dict, ...],
        tools: list[dict] | tuple[dict, ...] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = None,
        preserve_thinking: bool | None = True,
    ) -> list[EncodeSegment]:
        """Build the ordered EncodeSegment list for a conversation."""
        effort = self.normalize_thinking_controls(enable_thinking, reasoning_effort)
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)
        segs: list[EncodeSegment] = []
        tools_norm = self._normalize_tools(tools)

        effort_instructions = self.REASONING_INSTRUCTIONS.get(effort)
        if effort_instructions is not None:
            msgs.insert(0, {"role": "system", "content": effort_instructions})

        tools_target = None
        if tools_norm:
            if msgs and msgs[0].get("role") == "system":
                tools_target = 0
            else:
                msgs.insert(0, {"role": "system", "content": self.DEFAULT_TOOL_SYSTEM})
                tools_target = 0

        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                self._render_system(segs, m, tools_norm if i == tools_target else None)
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                self._render_assistant(segs, m, thinking_off=(effort == "off"))
            elif role == "tool":
                self._render_tool(segs, m)
            else:
                raise ValueError(f"unsupported message role: {role!r}, expected {self.SUPPORTED_ROLES}")

        if add_generation_prompt:
            self._sp(segs, f"{IM_START}assistant\n", "gen", trainable=False)
            self._sp(segs, THINK_OPEN, "gen", trainable=False)
            if effort == "off":
                self._sp(segs, THINK_CLOSE, "gen", trainable=False)
        return segs

    def render_string(self, messages, tools=None, **kw) -> str:
        return "".join(s.text for s in self.encode(messages, tools, **kw))

    def to_tokens(self, segments: list[EncodeSegment]) -> list[int]:
        ids: list[int] = []
        for s in segments:
            ids.extend(self.tok.tokenize_segment(s.text, allow_special=s.allow_special))
        return ids

    def to_tokens_and_labels(self, segments: list[EncodeSegment]) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        labels: list[int] = []
        for s in segments:
            toks = self.tok.tokenize_segment(s.text, allow_special=s.allow_special)
            ids.extend(toks)
            labels.extend(toks if s.trainable else [IGNORE_INDEX] * len(toks))
        return ids, labels

    def render_tokens(self, messages, tools=None, **kw) -> list[int]:
        return self.to_tokens(self.encode(messages, tools, **kw))

    def render_tokens_and_labels(self, messages, tools=None, **kw) -> tuple[list[int], list[int]]:
        return self.to_tokens_and_labels(self.encode(messages, tools, **kw))

    def _sp(self, segs: list[EncodeSegment], text: str, tag: str, trainable: bool = False):
        if text:
            segs.append(EncodeSegment(text, allow_special=True, trainable=trainable, tag=tag))

    def _dt(self, segs: list[EncodeSegment], text: str, tag: str, trainable: bool = False):
        if text:
            segs.append(EncodeSegment(text, allow_special=False, trainable=trainable, tag=tag))

    def _render_system(self, segs: list[EncodeSegment], m: dict, tools_norm: list[dict] | None):
        self._sp(segs, f"{IM_START}system\n", "sys/role")
        content_segs: list[EncodeSegment] = []
        self._render_content(content_segs, m.get("content"), "sys/content", trainable=False)
        segs.extend(content_segs)
        if tools_norm:
            if any(s.text for s in content_segs):
                self._sp(segs, "\n\n", "sys/sep")
            self._render_tools_block(segs, tools_norm)
        self._sp(segs, f"{IM_END}\n", "sys/role")

    def _render_user(self, segs: list[EncodeSegment], m: dict):
        self._sp(segs, f"{IM_START}user\n", "user/role")
        self._render_content(segs, m.get("content"), "user/content", trainable=False)
        self._sp(segs, f"{IM_END}\n", "user/role")

    def _render_tool(self, segs: list[EncodeSegment], m: dict):
        self._sp(segs, f"{IM_START}tool\n", "tool/role")
        self._render_content(segs, m.get("content"), "tool/content", trainable=False)
        self._sp(segs, f"\n{IM_END}\n", "tool/role")

    def _render_assistant(self, segs: list[EncodeSegment], m: dict, *, thinking_off: bool = False):
        self._sp(segs, f"{IM_START}assistant\n", "asst/role", trainable=False)
        content_block: list[EncodeSegment] = []
        self._render_content(content_block, m.get("content"), "asst/content", trainable=True)

        for segment in content_block:
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.lstrip()
            if segment.text:
                break
        for segment in reversed(content_block):
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.rstrip()
            if segment.text:
                break

        reasoning_text = self._reasoning_to_text(m.get("reasoning_content")).strip()
        self._sp(segs, THINK_OPEN, "asst/think", trainable=False)
        self._dt(segs, reasoning_text, "asst/think", trainable=True)
        self._sp(segs, THINK_CLOSE, "asst/think", trainable=not (thinking_off and not reasoning_text))

        if content_block:
            segs.extend(content_block)
        for tc in m.get("tool_calls") or ():
            segs.extend(self._tool_call_segments(tc, trainable=True))

        self._sp(segs, IM_END, "asst/role", trainable=True)
        self._sp(segs, "\n", "asst/role", trainable=False)

    def _tool_call_segments(self, tc: dict, *, trainable: bool) -> list[EncodeSegment]:
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(("<parameter=", self._as_text(k), ">\n", self._as_text(v), "\n</parameter>\n"))
        body.append("</function>\n")
        return [
            EncodeSegment(f"{TOOL_CALL_OPEN}\n", True, trainable, "tc/open"),
            EncodeSegment("".join(body), False, trainable, "tc/body"),
            EncodeSegment(TOOL_CALL_CLOSE, True, trainable, "tc/close"),
        ]

    @staticmethod
    def _tool_call_id_index(tool_calls: Any) -> dict[str, tuple[int, Any]]:
        index: dict[str, tuple[int, Any]] = {}
        if not isinstance(tool_calls, (list, tuple)):
            return index
        for position, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            call_id = tool_call.get("id")
            if call_id is None:
                continue
            key = str(call_id)
            if key in index:
                continue
            fn = tool_call.get("function")
            name = fn.get("name") if isinstance(fn, dict) else tool_call.get("name")
            index[key] = (position, name)
        return index

    def _reorder_tool_results(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        id_index: dict[str, tuple[int, Any]] = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = self._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run, off, unresolved = [], 0, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    pos, name = matched
                    run.append((pos, off, tm, name))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved["tool"] = name
                        if "name" in resolved:
                            resolved["name"] = name
                    out.append(resolved)
        return out

    @staticmethod
    def _tc_fields(tc: dict) -> tuple[str, Any]:
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments: Any) -> list[tuple[str, Any]]:
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError:
                if self.strict_arguments:
                    raise ValueError(f"tool arguments not valid JSON: {arguments!r}")
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs: list[tuple[str, Any]] = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                elif self.strict_arguments:
                    raise ValueError(f"list argument element must be dict, got {item!r}")
            return pairs
        if self.strict_arguments:
            raise ValueError(f"unsupported arguments type: {type(arguments)}")
        return [("", arguments)]

    @staticmethod
    def _as_text(v: Any) -> str:
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning: Any) -> str:
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out: list[str] = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(self, segs: list[EncodeSegment], tools_norm: list[dict]):
        self._sp(
            segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",
            "tools/prose",
        )
        for t in tools_norm:
            self._dt(segs, json.dumps(t, ensure_ascii=False), "tools/schema")
            self._sp(segs, "\n", "tools/sep")
        self._sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
        )
        self._sp(segs, f"{TOOL_CALL_OPEN}\n", "tools/ex")
        self._dt(
            segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
            "tools/ex",
        )
        self._sp(segs, TOOL_CALL_CLOSE, "tools/ex")

    @staticmethod
    def _normalize_tools(tools) -> list[dict]:
        if not tools:
            return []
        out = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    def _render_content(self, segs: list[EncodeSegment], content: Any, tag: str, *, trainable: bool):
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content, tag, trainable=trainable)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segs, part, tag, trainable=trainable)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    self._dt(segs, part.get("text", ""), tag, trainable=trainable)
                elif ptype in ("image", "image_url"):
                    self._sp(segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}", f"{tag}/image")
                elif ptype in ("video", "video_url"):
                    self._sp(segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}", f"{tag}/video")
                elif ptype in ("audio", "audio_url"):
                    self._sp(segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}", f"{tag}/audio")
                else:
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._dt(segs, self._as_text(content), tag, trainable=trainable)


# ---- Segment tokenizer backends (tiktoken primary, HF tokenizer.json fallback) ----

@dataclass(frozen=True)
class _EncodedIds:
    ids: list[int]


def _load_tiktoken_bpe(path: Path) -> dict[bytes, int]:
    ranks: dict[bytes, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        token_b64, rank = line.split()
        ranks[base64.b64decode(token_b64)] = int(rank)
    return ranks


def _find_tiktoken_vocab(checkpoint: Path) -> Path | None:
    for name in TIKTOKEN_FILENAMES:
        candidate = checkpoint / name
        if candidate.is_file():
            return candidate
    cfg_path = checkpoint / "tokenizer_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        vocab_file = cfg.get("vocab_file") if isinstance(cfg, dict) else None
        if isinstance(vocab_file, str) and vocab_file.endswith(".tiktoken"):
            candidate = checkpoint / vocab_file
            if candidate.is_file():
                return candidate
    matches_list = sorted(checkpoint.glob("*.tiktoken"))
    return matches_list[0] if matches_list else None


def find_tokenizer_json(checkpoint: Path) -> Path | None:
    """Locate tokenizer.json at checkpoint root or tokenizer-compat/tokenizer.json."""
    for candidate in (checkpoint / "tokenizer.json", checkpoint / "tokenizer-compat" / "tokenizer.json"):
        if candidate.is_file():
            return candidate
    return None


def _read_config_specials(checkpoint: Path) -> dict[str, int]:
    specials = dict(SPECIAL_IDS)
    for cfg_path in (checkpoint / "tokenizer_config.json", checkpoint / "tokenizer-compat" / "tokenizer_config.json"):
        if not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        decoder = cfg.get("added_tokens_decoder") if isinstance(cfg, dict) else None
        if isinstance(decoder, dict):
            for tid_str, entry in decoder.items():
                if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                    try:
                        specials[entry["content"]] = int(tid_str)
                    except ValueError:
                        pass
        break
    return specials


class _TiktokenStream:
    """UTF-8 safe incremental byte decoder for tiktoken token IDs."""

    def __init__(self, encoding):
        self._enc = encoding
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def step(self, token_id: int) -> str:
        raw = self._enc.decode_single_token_bytes(token_id)
        return self._decoder.decode(raw, final=False)


class Qwen4SegmentTokenizer:
    """Control-token-aware tokenizer implementing TokenizerProtocol.

    Supports both tiktoken BPE vocabularies and HF tokenizer.json fallback.
    In both backends, allow_special=False encodes data purely through BPE without
    matching any control tokens, while allow_special=True emits exact control IDs.
    """

    def __init__(
        self,
        *,
        backend_name: str,
        control_ids: dict[str, int],
        tiktoken_enc=None,
        hf_full=None,
        hf_plain=None,
        tokenizer_path: Path | None = None,
    ):
        self.backend_name = backend_name
        self.control_ids = dict(control_ids)
        self.id_to_control = {tid: tok for tok, tid in self.control_ids.items()}
        self._tiktoken = tiktoken_enc
        self._hf_full = hf_full
        self._hf_plain = hf_plain
        self.tokenizer_path = tokenizer_path
        self._control_re = (
            re.compile("|".join(map(re.escape, sorted(self.control_ids, key=len, reverse=True))))
            if self.control_ids
            else None
        )
        for token, expected_id in REQUIRED_SPECIAL_IDS.items():
            if self.token_to_id(token) != expected_id:
                raise ValueError(f"The Qwen4 checkpoint has an unexpected special-token ID for {token}.")

    @classmethod
    def from_tiktoken(cls, vocab_path: Path, special_tokens: dict[str, int] | None = None) -> "Qwen4SegmentTokenizer":
        import tiktoken

        ranks = _load_tiktoken_bpe(vocab_path)
        specials = dict(SPECIAL_IDS) | (special_tokens or {})
        enc = tiktoken.Encoding(
            name=vocab_path.stem,
            pat_str=QWEN4_PAT_STR,
            mergeable_ranks=ranks,
            special_tokens=specials,
        )
        return cls(backend_name="tiktoken", control_ids=specials, tiktoken_enc=enc)

    @classmethod
    def from_hf_tokenizer(cls, path: Path) -> "Qwen4SegmentTokenizer":
        from tokenizers import Tokenizer

        full = Tokenizer.from_file(str(path))
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec["added_tokens"] = []
        plain = Tokenizer.from_str(json.dumps(spec))
        added = full.get_added_tokens_decoder()
        controls = {tok.content: tid for tid, tok in added.items()}
        return cls(
            backend_name="hf",
            control_ids=controls,
            hf_full=full,
            hf_plain=plain,
            tokenizer_path=path,
        )

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        if self._tiktoken is not None:
            if allow_special:
                return list(self._tiktoken.encode(text, allowed_special="all", disallowed_special=()))
            return list(self._tiktoken.encode(text, allowed_special=set(), disallowed_special=()))

        if not allow_special or self._control_re is None:
            return list(self._hf_plain.encode(text, add_special_tokens=False).ids)

        ids: list[int] = []
        pos = 0
        for match in self._control_re.finditer(text):
            if match.start() > pos:
                ids.extend(self._hf_plain.encode(text[pos : match.start()], add_special_tokens=False).ids)
            ids.append(self.control_ids[match.group(0)])
            pos = match.end()
        if pos < len(text):
            ids.extend(self._hf_plain.encode(text[pos:], add_special_tokens=False).ids)
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> _EncodedIds:
        """Compatibility helper for callers expecting tokenizer.encode(...).ids (e.g. think_budget.close_ids)."""
        return _EncodedIds(self.tokenize_segment(text, allow_special=add_special_tokens))

    def token_to_id(self, token: str) -> int | None:
        if token in self.control_ids:
            return self.control_ids[token]
        if self._tiktoken is not None:
            try:
                return self._tiktoken.encode_single_token(token)
            except KeyError:
                return None
        return self._hf_full.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        if token_id in self.id_to_control:
            return self.id_to_control[token_id]
        if self._tiktoken is not None:
            try:
                return self._tiktoken.decode_single_token_bytes(token_id).decode("utf-8", errors="replace")
            except KeyError:
                return None
        return self._hf_full.id_to_token(token_id)

    def decode(self, token_ids: int | Iterable[int], **kwargs) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        if not ids:
            return ""
        if self._tiktoken is not None:
            return self._tiktoken.decode(ids)
        return self._hf_full.decode(ids, skip_special_tokens=kwargs.get("skip_special_tokens", False))

    def stream(self):
        if self._tiktoken is not None:
            return _TiktokenStream(self._tiktoken)
        from tokenizers.decoders import DecodeStream

        return DecodeStream(skip_special_tokens=False)

    def step(self, stream, token_id: int) -> str:
        if self._tiktoken is not None:
            return stream.step(token_id)
        return stream.step(self._hf_full, token_id) or ""


def load_qwen4_tokenizer(checkpoint, prefer_tiktoken: bool = True) -> Qwen4SegmentTokenizer:
    """Load Qwen4SegmentTokenizer: tiktoken BPE vocab when available, else HF tokenizer.json fallback."""
    root = Path(checkpoint)
    if prefer_tiktoken:
        vocab_path = _find_tiktoken_vocab(root)
        if vocab_path is not None:
            try:
                import tiktoken  # noqa: F401
            except ImportError:
                pass
            else:
                return Qwen4SegmentTokenizer.from_tiktoken(vocab_path, _read_config_specials(root))

    tok_json = find_tokenizer_json(root)
    if tok_json is not None:
        return Qwen4SegmentTokenizer.from_hf_tokenizer(tok_json)
    raise FileNotFoundError(
        f"No Qwen4 tokenizer file found in {root} (expected vocab.tiktoken/qwen.tiktoken or "
        "tokenizer.json / tokenizer-compat/tokenizer.json)."
    )


def prepare_chat_inputs(messages, tools=(), tool_choice="auto"):
    """Apply Crucible's tool_choice prompt instructions without mutating caller objects."""
    prepared = tuple(messages)
    instruction = None
    if tool_choice == "required":
        instruction = "Call one of the available tools. Do not give a text-only answer."
    elif isinstance(tool_choice, dict):
        instruction = "Call the function " + tool_choice["function"]["name"] + ". Do not call another function."
    if instruction:
        if prepared and prepared[0]["role"] == "system":
            prepared = (prepared[0] | dict(content=prepared[0]["content"] + "\n\n" + instruction),) + prepared[1:]
        else:
            prepared = (dict(role="system", content=instruction),) + prepared
    available = () if tool_choice == "none" else tools
    return prepared, available


class Qwen4ChatTemplate:
    """Template adapter exposing ChatTemplate.render() backed by Qwen4ChatEncoder."""

    hy4 = False
    qwen4 = True

    def __init__(self, encoder: Qwen4ChatEncoder):
        self.encoder = encoder

    def render(
        self,
        messages,
        enable_thinking=False,
        reasoning_effort="xhigh",
        tools=(),
        tool_choice="auto",
        add_generation_prompt=True,
        preserve_thinking=None,
        effort_word=None,
    ) -> str:
        prepared, available = prepare_chat_inputs(messages, tools, tool_choice)
        effort = template_effort(enable_thinking, effort_word, level=reasoning_effort)
        return self.encoder.render_string(
            prepared,
            available,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=effort,
            preserve_thinking=preserve_thinking,
        )


# ---- Tool-call & response parsing (encoding_qwen4.py + qwen4_detector.py) ----

_TOOLCALL_RE = re.compile(
    rf"{re.escape(TOOL_CALL_OPEN)}\r?\n<function=(?P<name>.*?)>\r?\n"
    rf"(?P<body>.*?)</function>\r?\n{re.escape(TOOL_CALL_CLOSE)}",
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _schema_type(schema: Any, root: Any = None, budget: WorkBudget | None = None) -> str | None:
    """JSON-Schema type inference matching qwen4_detector.py (with optional $ref resolution)."""
    if not isinstance(schema, dict):
        return None
    if "$ref" in schema and isinstance(root, dict):
        resolved = resolve(schema, root, budget=budget or WorkBudget())
        if isinstance(resolved, dict) and resolved is not schema:
            schema = resolved
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            inferred = [_schema_type(choice, root, budget) for choice in choices]
            return next((item for item in inferred if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if "const" in schema:
        val = schema["const"]
        if val is None:
            return "null"
        if isinstance(val, str):
            return "string"
        if isinstance(val, bool):
            return "boolean"
        if isinstance(val, int):
            return "integer"
        if isinstance(val, float):
            return "number"
        if isinstance(val, dict):
            return "object"
        if isinstance(val, list):
            return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return "integer"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
            return "number"
    return None


def decode_parameter_value(raw: str, schema: Any = None, root: Any = None, budget: WorkBudget | None = None) -> Any:
    """Schema-aware Qwen4 parameter decoder (matches qwen4_detector.py _decode_value).

    String schema preserves raw text (e.g. '75001' stays '75001').
    Integer/number/boolean/object/array/null parse JSON and fall back to raw on mismatch.
    """
    kind = _schema_type(schema, root, budget)
    if kind == "string":
        return raw
    try:
        value = json.loads(
            raw,
            object_pairs_hook=json_object,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def _tool_properties(function_name: str, tools: Iterable[Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    for tool in tools or ():
        if _get(tool, "type") != "function":
            continue
        function = _get(tool, "function")
        if _get(function, "name") != function_name:
            continue
        parameters = _get(function, "parameters", {}) or {}
        properties = _get(parameters, "properties", {}) or {}
        return (properties if isinstance(properties, dict) else {}), (parameters if isinstance(parameters, dict) else {})
    return {}, {}


def _parse_parameters(body: str, schemas: dict[str, Any] | None = None, root: dict[str, Any] | None = None) -> dict:
    args: dict = {}
    schemas = schemas or {}
    for parameter in _PARAMETER_RE.finditer(body):
        key, value = parameter.group("key"), parameter.group("value")
        args[key] = decode_parameter_value(value, schemas.get(key), root)
    return args


def parse_assistant_response_ids(
    token_ids: Iterable[int],
    tokenizer: TokenizerProtocol,
    tools: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Parse generated assistant body token IDs using control-token boundaries (encoding_qwen4.py)."""
    controls: dict[str, int] = {}
    for tag in (THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE, IM_END):
        encoded = tokenizer.tokenize_segment(tag, allow_special=True)
        if len(encoded) != 1:
            raise ValueError(f"{tag!r} must encode to one control token ID")
        controls[tag] = encoded[0]
    if len(set(controls.values())) != len(controls):
        raise ValueError("protocol control token IDs must be distinct")

    ids = list(token_ids)
    if controls[IM_END] in ids:
        ids = ids[: ids.index(controls[IM_END])]

    def decode(start: int, end: int) -> str:
        return tokenizer.decode(ids[start:end])

    def close_after(tag: str, start: int) -> int:
        try:
            return ids.index(controls[tag], start)
        except ValueError:
            raise ValueError(f"incomplete assistant block: missing {tag} control ID") from None

    reasoning = None
    start = 0
    if ids and ids[0] == controls[THINK_OPEN]:
        close = close_after(THINK_CLOSE, 1)
        reasoning = decode(1, close)
        start = close + 1

    first = next((i for i in range(start, len(ids)) if ids[i] == controls[TOOL_CALL_OPEN]), len(ids))
    prefix = decode(start, first)
    result: dict[str, Any] = {
        "reasoning_content": reasoning,
        "content": prefix or None,
        "tool_calls": [],
    }
    if first == len(ids):
        return result

    pos = first
    while pos < len(ids):
        close = close_after(TOOL_CALL_CLOSE, pos + 1)
        match = _TOOLCALL_RE.fullmatch(TOOL_CALL_OPEN + decode(pos + 1, close) + TOOL_CALL_CLOSE)
        if match is None:
            raise ValueError("invalid tool-call function/parameter markup")
        name = match.group("name").strip()
        schemas, root = _tool_properties(name, tools)
        result["tool_calls"].append(
            {
                "name": name,
                "arguments": _parse_parameters(match.group("body"), schemas, root),
            }
        )
        pos = next((i for i in range(close + 1, len(ids)) if ids[i] == controls[TOOL_CALL_OPEN]), len(ids))
    return result


@dataclass
class ToolCallItem:
    tool_index: int
    name: str
    parameters: str


@dataclass
class StreamingParseResult:
    normal_text: str = ""
    calls: list[ToolCallItem] = field(default_factory=list)


def _partial_open_suffix(text: str) -> int:
    for size in range(min(len(text), len(TOOL_CALL_OPEN) - 1), 0, -1):
        if TOOL_CALL_OPEN.startswith(text[-size:]):
            return size
    return 0


def _decode_detector_call(name: str, body: str, tools: Iterable[Any] | None) -> dict[str, Any] | None:
    body = body.replace("\r\n", "\n")
    name = name.strip()
    if not name:
        return None
    schemas, root = _tool_properties(name, tools)
    return {"name": name, "arguments": _parse_parameters(body, schemas, root)}


def _detector_calls(text: str, tools: Iterable[Any] | None) -> list[dict[str, Any]]:
    return [
        call
        for match in _TOOLCALL_RE.finditer(text)
        if (call := _decode_detector_call(match.group("name"), match.group("body"), tools)) is not None
    ]


class Qwen4ToolParser:
    """Standalone batch and streaming Qwen4 XML tool parser (matches qwen4_detector.py without other engines)."""

    def __init__(self):
        self._buffer = ""
        self._normal_pos = 0
        self.current_tool_id = -1
        self.prev_tool_call_arr: list[dict[str, Any]] = []
        self.streamed_args_for_tool: list[str] = []

    def has_tool_call(self, text: str) -> bool:
        return TOOL_CALL_OPEN in text

    def detect_and_parse(self, text: str, tools: Iterable[Any] | None = None) -> StreamingParseResult:
        open_pos = text.find(TOOL_CALL_OPEN)
        if open_pos < 0:
            return StreamingParseResult(normal_text=text)
        normal = text[:open_pos]
        calls = [
            ToolCallItem(
                tool_index=index,
                name=call["name"],
                parameters=json.dumps(call["arguments"], ensure_ascii=False),
            )
            for index, call in enumerate(_detector_calls(text[open_pos:], tools))
        ]
        return StreamingParseResult(normal_text=normal, calls=calls)

    def _emit_normal(self, limit: int | None = None) -> str:
        if limit is None:
            limit = len(self._buffer) - _partial_open_suffix(self._buffer)
        if limit <= self._normal_pos:
            return ""
        text = self._buffer[self._normal_pos : limit]
        self._normal_pos = limit
        return text

    def parse_streaming_increment(self, new_text: str, tools: Iterable[Any] | None = None) -> StreamingParseResult:
        self._buffer += new_text
        open_pos = self._buffer.find(TOOL_CALL_OPEN)
        if open_pos < 0:
            return StreamingParseResult(normal_text=self._emit_normal())

        normal = self._emit_normal(open_pos)
        output: list[ToolCallItem] = []
        parsed = _detector_calls(self._buffer[open_pos:], tools)
        for call in parsed[self.current_tool_id + 1 :]:
            self.current_tool_id += 1
            parameters = json.dumps(call["arguments"], ensure_ascii=False)
            self.prev_tool_call_arr.append(call)
            self.streamed_args_for_tool.append(parameters)
            output.append(ToolCallItem(tool_index=self.current_tool_id, name=call["name"], parameters=parameters))
        return StreamingParseResult(normal_text=normal, calls=output)

    def finish(self, tools: Iterable[Any] | None = None) -> StreamingParseResult:
        result = self.parse_streaming_increment("", tools)
        if TOOL_CALL_OPEN not in self._buffer:
            result.normal_text += self._buffer[self._normal_pos :]
            self._normal_pos = len(self._buffer)
        return result


# ---- Crucible HTTP ToolOutput integration ----

def _strip_param_newlines(raw: str) -> str:
    value = raw.replace("\r\n", "\n")
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


def qwen4_argument_value(raw: str, schema: Any, root: Any, budget: WorkBudget, soft=None, whole: bool = False) -> Any:
    """Decode one Qwen4 parameter value with schema-aware typing and Crucible soft/strict validation."""
    value = _strip_param_newlines(raw)
    kind = _schema_type(schema, root, budget)
    parsed = decode_parameter_value(value, schema, root, budget)
    declared = types(schema, root, budget=budget)
    if kind is not None and kind != "string" and "string" not in declared and parsed is value:
        unchecked_code(soft, "parameter_json", "a parameter is not valid JSON for its declared type.")
        return json_value(value, "tool_calls", 1)
    if kind is None and "string" not in declared and declared and parsed is value:
        unchecked_code(soft, "parameter_json", "a parameter is not valid JSON for its declared type.")
        return json_value(value, "tool_calls", 1)
    try:
        parsed = json_value(parsed, "tool_calls", 1)
        parsed = whole_numbers(parsed) if whole else parsed
    except ApiError:
        if soft is None:
            raise
        soft.append("parameter_json")
        return value
    if not matches(parsed, schema, root, budget=budget):
        unchecked_code(soft, "schema_mismatch", "a parameter does not match its advertised schema.")
    return parsed


def parse_qwen4_function(block: str, definitions: dict, budget: WorkBudget, soft=None, whole: bool = False) -> dict:
    """Parse one <function=NAME>...</function> block with Qwen4 schema-aware typing and CRLF normalization."""
    normalized = block.replace("\r\n", "\n")
    body = normalized.lstrip()
    match = FUNCTION.match(body)
    if not match:
        raise malformed("expected a function tag.", "function_tag")
    name = match.group(1).strip()
    if not name:
        raise malformed("expected a function name.", "function_tag")
    strict = name in definitions and definitions[name].get("strict") is True
    if name not in definitions:
        if not PASS_NAME.match(name):
            soft = None
        unchecked_code(soft, "unknown_function", "the function is not advertised.")
    elif strict:
        soft = None
    schema = definitions.get(name, {}).get("parameters", {})
    resolved = resolve(schema, schema, budget=budget)
    properties = resolved.get("properties", {}) if isinstance(resolved, dict) else {}
    arguments, position, first = {}, match.end(), len(soft) if soft is not None else 0
    while not body[position:].lstrip().startswith("</function>"):
        position += len(body[position:]) - len(body[position:].lstrip())
        parameter = PARAMETER.match(body, position)
        if not parameter:
            raise malformed("expected a parameter tag or function end.", "parameter_tag")
        key = parameter.group(1)
        if key in arguments:
            raise malformed("parameter names must be unique.", "duplicate_parameter")
        close = None
        if strict and key in properties:
            close = value_close(body, parameter.end(), raw_string(properties[key], schema, budget))
        close = body.find("</parameter>", parameter.end()) if close is None else close
        if close == OPEN:
            raise malformed("a parameter end tag is missing.", "incomplete_call")
        arguments[key] = qwen4_argument_value(
            body[parameter.end() : close], properties.get(key, {}), schema, budget, soft, whole
        )
        position = close + len("</parameter>")
    rest = body[position:].lstrip()[len("</function>") :]
    if rest.strip():
        raise malformed("unexpected text after the function end.", "unexpected_text")
    if not matches(arguments, schema, schema, budget=budget) and (soft is None or len(soft) == first):
        unchecked_code(soft, "schema_mismatch", "arguments do not match the advertised object schema.")
    return dict(
        id="call_" + uuid.uuid4().hex,
        type="function",
        function=dict(name=name, arguments=json_dumps(arguments)),
    )


class Qwen4ToolCallStream(ToolCallStream):
    """Streaming XML tool-call delta emitter using Qwen4 parameter decoding and CRLF normalization."""

    def _string(self, text, deltas):
        raw = text[self.value_start :]
        close = self.value_end(raw)
        if close is None:
            ready = raw[: len(raw) - stream_held(raw, ("</parameter>", CALL_END))]
            if ready.endswith("\r\n"):
                ready = ready[:-2]
            elif ready.endswith(("\n", "\r")):
                ready = ready[:-1]
            if not ready:
                return False
            value = ready.replace("\r\n", "\n")
            value = value[1:] if value.startswith("\n") else value
        else:
            value = _strip_param_newlines(raw[:close])
        if len(value) > self.value_sent:
            self.send(deltas, json_dumps(value[self.value_sent :])[1:-1])
            self.value_sent = len(value)
        if close is None:
            return False
        self.send(deltas, '"')
        self.pos = self.value_start + close + len("</parameter>")
        self.state = "parameters"
        return True

    def _value(self, text, deltas):
        raw = text[self.value_start :]
        close = self.value_end(raw)
        if close is None:
            return False
        parsed = qwen4_argument_value(
            raw[:close],
            self.properties.get(self.key, {}),
            self.schema,
            self.budget,
            None if self.strict else [],
            self.whole,
        )
        self.send(deltas, ("{" if len(self.keys) == 1 else ",") + json_dumps(self.key) + ":" + json_dumps(parsed))
        self.pos = self.value_start + close + len("</parameter>")
        self.state = "parameters"
        return True

    def _call_end(self, text, deltas):
        rest = text[self.pos :]
        end = rest.find(CALL_END)
        if end < 0:
            if rest.strip() and not CALL_END.startswith(rest.strip()):
                raise Stopped
            return False
        if rest[:end].strip():
            raise Stopped
        call = parse_qwen4_function(text[self.call_start : self.pos + end], self.definitions, self.budget, [], self.whole)
        arguments = call["function"]["arguments"]
        sent = self.calls[-1]["sent"]
        if not arguments.startswith(sent):
            raise Stopped
        self.send(deltas, arguments[len(sent) :])
        self.pos += end + len(CALL_END)
        self.state = "between"
        return True


class Qwen4ToolOutput(ToolOutput):
    """ToolOutput for Qwen4's <tool_call> XML protocol (streaming + batch, malformed fallback preserved)."""

    def __init__(self, request, stream=False, whole=False):
        super().__init__(request, False, whole)
        if stream:
            self.stream = Qwen4ToolCallStream(request, self.definitions, whole)

    def open_call(self):
        text = self.calls_text
        if text is None:
            return False
        pos = 0
        while True:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos == len(text):
                return False
            if text.startswith(CALL_START, pos):
                end = call_end(text, pos, self.definitions, WorkBudget())
                if end == OPEN:
                    return True
                pos = end + len(CALL_END)
                continue
            return CALL_START.startswith(text[pos:])

    def release(self, final=False):
        released = ""
        while self.calls_text is not None:
            text = self.calls_text
            if not self.prose_start(text):
                break
            if self.stream is not None:
                self.stream = Qwen4ToolCallStream(self.request, self.definitions, self.whole)
            marker = text.find(CALL_START, 1)
            if marker < 0:
                keep = _partial_open_suffix(text)
                marker, self.calls_text, self.pending = len(text) - keep, None, text[len(text) - keep :]
            else:
                self.calls_text = text[marker:]
            released += text[:marker]
        return released

    def feed(self, text):
        if self.calls_text is not None:
            self.calls_text += text
            delta = ""
        else:
            combined = self.pending + text
            marker = combined.find(CALL_START)
            if marker < 0:
                keep = _partial_open_suffix(combined)
                delta = combined[: len(combined) - keep]
                self.content += delta
                self.pending = combined[len(combined) - keep :]
                return delta
            delta, self.calls_text, self.pending = combined[:marker], combined[marker:], ""
        delta += self.release()
        if self.calls_text is not None:
            self.advance()
        self.content += delta
        return delta

    def advance(self):
        if self.stream is not None:
            self.deltas += self.stream.advance(self.calls_text)

    def parse_calls(self):
        self.content += self.release(final=True)
        if self.calls_text is None:
            if self.pending and self.pending.startswith("<tool"):
                raise malformed("the tool-call start tag is incomplete.", "incomplete_call")
            self.content += self.pending
            self.pending = ""
            return []
        calls, remaining = [], self.calls_text
        budget = WorkBudget()
        while remaining.strip():
            remaining = remaining.lstrip()
            if not remaining.startswith(CALL_START):
                raise malformed("unexpected suffix after a tool call.", "unexpected_text")
            end = call_end(remaining, 0, self.definitions, budget)
            if end == OPEN:
                raise malformed("the tool-call end tag is missing.", "incomplete_call")
            calls.append(
                parse_qwen4_function(remaining[len(CALL_START) : end], self.definitions, budget, self.unchecked, self.whole)
            )
            remaining = remaining[end + len(CALL_END) :]
            if len(calls) > 128:
                raise malformed("at most 128 calls are supported.", "too_many_calls")
        return calls
