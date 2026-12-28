# SPDX-License-Identifier: Apache-2.0
"""Official Qwen4 corpus and behavior encoder wrapping the pinned encoding_qwen4 protocol.

Never executes unverified snapshot code: loading an external encoding_qwen4.py requires
an explicit SHA-256 pin check first. Supports both real tiktoken.model vocabularies and
any TokenizerProtocol implementation for isolated CPU tests.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys
import types
from typing import Any, Protocol, runtime_checkable

from .corpus import Encoded, LABELS
from .schema import canonical, digest, file_sha, parse, require, sha

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"

QWEN4_VOCAB_SIZE = 248320
QWEN4_BASE_RANKS = 248044
QWEN4_RESERVED_SLOTS = 276
QWEN4_EOT_ID = 248044
QWEN4_IM_END_ID = 248046
QWEN4_IMAGE_PAD_ID = 248056
QWEN4_DEFAULT_STOP_IDS = (QWEN4_IM_END_ID, QWEN4_EOT_ID)
QWEN4_VISION_UNIT = 32  # patch_size (16) * spatial_merge_size (2)
_ENCODING_LIMIT = 4 * 1024**2


@runtime_checkable
class TokenizerProtocol(Protocol):
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]: ...
    def decode(self, token_ids: int | list[int], **kwargs) -> str: ...


@dataclass
class _Segment:
    text: str
    allow_special: bool
    trainable: bool = False
    tag: str = ""


class _BuiltinQwen4ChatEncoder:
    """Offline fallback mirroring pinned encoding_qwen4.py when no external module is loaded."""

    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
    SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
    REASONING = {
        level: f"Reasoning effort is set to {level}."
        for level in SUPPORTED_REASONING_EFFORTS
    }
    THINKING_MAPPING = {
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

    @classmethod
    def _normalize_thinking(cls, enable_thinking: bool | None, reasoning_effort: str | None) -> str:
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError(f"unsupported enable_thinking value: {enable_thinking!r}")
        if reasoning_effort is not None and reasoning_effort not in cls.SUPPORTED_REASONING_EFFORTS:
            raise ValueError(f"unsupported reasoning_effort value: {reasoning_effort!r}")
        effective = cls.THINKING_MAPPING.get((enable_thinking, reasoning_effort))
        if effective is None:
            raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}")
        return effective

    @staticmethod
    def _reasoning_to_text(reasoning: Any) -> str:
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            parts: list[str] = []
            for part in reasoning:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    parts.append(str(part.get("text", "")))
                else:
                    parts.append(json.dumps(part, ensure_ascii=False))
            return "".join(parts)
        return json.dumps(reasoning, ensure_ascii=False)

    @staticmethod
    def _strip_outer_whitespace(content_block: list[_Segment]) -> None:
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

    @staticmethod
    def _reorder_tool_results(messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        id_order: dict[str, int] = {}
        i, n = 0, len(messages)
        while i < n:
            msg = messages[i]
            role = msg.get("role")
            if role == "assistant":
                id_order = {
                    str(tc["id"]): pos
                    for pos, tc in enumerate(msg.get("tool_calls") or ())
                    if isinstance(tc, dict) and tc.get("id") is not None
                }
                out.append(msg)
                i += 1
                continue
            if role != "tool":
                out.append(msg)
                i += 1
                continue
            run = []
            unresolved = False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                pos = id_order.get(str(cid)) if cid is not None else None
                if pos is None:
                    unresolved = True
                run.append((pos, len(run), tm))
                i += 1
            if unresolved:
                out.extend(item[2] for item in run)
            else:
                run.sort(key=lambda item: (item[0], item[1]))
                out.extend(item[2] for item in run)
        return out

    def _normalize_messages(self, messages: list[dict], *, preserve_thinking: bool | None) -> list[dict]:
        if preserve_thinking is not None and type(preserve_thinking) is not bool:
            raise ValueError(f"unsupported preserve_thinking value: {preserve_thinking!r}")
        keep = True if preserve_thinking is None else preserve_thinking
        msgs = copy.deepcopy(messages)
        for msg in msgs:
            if msg.get("role") == "developer":
                msg["role"] = "system"
            if msg.get("role") not in self.SUPPORTED_ROLES:
                raise ValueError(f"unsupported Qwen4 role: {msg.get('role')!r}")
            if "reasoning_content" not in msg and "reasoning" in msg:
                msg["reasoning_content"] = msg.pop("reasoning")
        if not keep:
            last_user = next(
                (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"),
                -1,
            )
            for i, msg in enumerate(msgs):
                if i < last_user and msg.get("role") == "assistant":
                    msg["reasoning_content"] = []
        return self._reorder_tool_results(msgs)

    def encode(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
    ) -> list[_Segment]:
        effort = self._normalize_thinking(enable_thinking, reasoning_effort)
        msgs = self._normalize_messages(messages, preserve_thinking=preserve_thinking)
        if effort in self.REASONING:
            msgs.insert(0, {"role": "system", "content": self.REASONING[effort]})
        tools_norm = self._normalize_tools(tools)
        tools_target = None
        if tools_norm:
            if msgs and msgs[0].get("role") == "system":
                tools_target = 0
            else:
                msgs.insert(0, {"role": "system", "content": ""})
                tools_target = 0
        segs: list[_Segment] = []
        for idx, msg in enumerate(msgs):
            role = msg["role"]
            if role == "system":
                segs.append(_Segment(f"{IM_START}system\n", True, False, "sys/role"))
                body: list[_Segment] = []
                self._render_content(body, msg.get("content"), "sys/content")
                segs.extend(body)
                if idx == tools_target:
                    if any(s.text for s in body):
                        segs.append(_Segment("\n\n", True, False, "sys/sep"))
                    self._render_tools(segs, tools_norm)
                segs.append(_Segment(f"{IM_END}\n", True, False, "sys/role"))
            elif role == "user":
                segs.append(_Segment(f"{IM_START}user\n", True, False, "user/role"))
                self._render_content(segs, msg.get("content"), "user/content")
                segs.append(_Segment(f"{IM_END}\n", True, False, "user/role"))
            elif role == "tool":
                segs.append(_Segment(f"{IM_START}tool\n", True, False, "tool/role"))
                self._render_content(segs, msg.get("content"), "tool/content")
                segs.append(_Segment(f"\n{IM_END}\n", True, False, "tool/role"))
            elif role == "assistant":
                segs.append(_Segment(f"{IM_START}assistant\n", True, False, "asst/role"))
                content_block: list[_Segment] = []
                self._render_content(content_block, msg.get("content"), "asst/content")
                self._strip_outer_whitespace(content_block)
                reasoning_text = self._reasoning_to_text(msg.get("reasoning_content")).strip()
                segs.append(_Segment(THINK_O, True, False, "asst/think"))
                if reasoning_text:
                    segs.append(_Segment(reasoning_text, False, True, "asst/think"))
                segs.append(_Segment(THINK_C, True, False, "asst/think"))
                segs.extend(content_block)
                for tc in msg.get("tool_calls") or ():
                    segs.extend(self._tool_call_segments(tc, trainable=True))
                segs.append(_Segment(IM_END, True, True, "asst/role"))
                segs.append(_Segment("\n", True, False, "asst/role"))
            else:
                raise ValueError(f"unsupported Qwen4 role: {role!r}")
        if add_generation_prompt:
            segs.append(_Segment(f"{IM_START}assistant\n", True, False, "gen"))
            segs.append(_Segment(THINK_O, True, False, "gen"))
            if effort == "off":
                segs.append(_Segment(THINK_C, True, False, "gen"))
        return segs

    def _tool_call_segments(self, tc: dict, *, trainable: bool) -> list[_Segment]:
        fn = tc["function"] if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name", "")
        raw_args = fn.get("arguments")
        args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
        pairs = list(args.items()) if isinstance(args, dict) else []
        body = ["<function=", name, ">\n"]
        for key, value in pairs:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            body.extend(("<parameter=", str(key), ">\n", text, "\n</parameter>\n"))
        body.append("</function>\n")
        return [
            _Segment(f"{TOOL_CALL_O}\n", True, trainable, "tc/open"),
            _Segment("".join(body), False, trainable, "tc/body"),
            _Segment(TOOL_CALL_C, True, trainable, "tc/close"),
        ]

    @staticmethod
    def _normalize_tools(tools) -> list[dict]:
        if not tools:
            return []
        return [
            t if isinstance(t, dict) and t.get("type") == "function" and "function" in t
            else {"type": "function", "function": t.get("function", t)}
            for t in tools
        ]

    def _render_tools(self, segs: list[_Segment], tools_norm: list[dict]) -> None:
        segs.append(_Segment(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            True, False, "tools/prose",
        ))
        for item in tools_norm:
            segs.append(_Segment(json.dumps(item, ensure_ascii=False), False, False, "tools/schema"))
            segs.append(_Segment("\n", True, False, "tools/sep"))
        segs.append(_Segment("</tools>\n\nIf you choose to call a function, use exactly this format:\n", True, False, "tools/prose2"))
        segs.append(_Segment(f"{TOOL_CALL_O}\n", True, False, "tools/ex"))
        segs.append(_Segment(
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
            False, False, "tools/ex",
        ))
        segs.append(_Segment(TOOL_CALL_C, True, False, "tools/ex"))

    def _render_content(self, segs: list[_Segment], content: Any, tag: str) -> None:
        if content is None:
            return
        if isinstance(content, str):
            if content:
                segs.append(_Segment(content, False, False, tag))
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    if part:
                        segs.append(_Segment(part, False, False, tag))
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    text = part.get("text", "")
                    if text:
                        segs.append(_Segment(text, False, False, tag))
                elif ptype in ("image", "image_url"):
                    segs.append(_Segment(f"{VISION_START}{IMAGE_PAD}{VISION_END}", True, False, f"{tag}/image"))
                else:
                    raise ValueError(f"unsupported Qwen4 content part: {ptype!r}")
            return
        segs.append(_Segment(json.dumps(content, ensure_ascii=False), False, False, tag))


def load_pinned_encoding_module(path: Path, expected_sha256: str):
    """Verify encoding_qwen4.py against an explicit SHA-256 pin and execute in memory without TOCTOU."""
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "missing encoding_qwen4.py")
    require(path.stat().st_size <= _ENCODING_LIMIT, "oversized encoding_qwen4.py")
    raw = path.read_bytes()
    require(sha(raw) == digest(expected_sha256), "encoding_qwen4.py SHA-256 differs from pinned digest")
    mod_name = f"_pinned_encoding_qwen4_{expected_sha256[:16]}"
    code = compile(raw, str(path), "exec")
    module = types.ModuleType(mod_name)
    module.__file__ = str(path)
    sys.modules[mod_name] = module
    try:
        exec(code, module.__dict__)
        require(hasattr(module, "Qwen4ChatEncoder"), "encoding_qwen4.py missing Qwen4ChatEncoder")
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise
    return module


def tiktoken_vocabulary_sha256(path: Path) -> str:
    """Hash tiktoken.model rank bytes identically to C++ kld_replay.h TiktokenBytes."""
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "missing tiktoken.model")
    digest_obj = hashlib.sha256()
    expected_rank = 0
    for line in path.read_bytes().splitlines():
        if not line:
            continue
        parts = line.split()
        require(len(parts) == 2 and int(parts[1]) == expected_rank, "non-contiguous tiktoken ranks")
        raw = base64.b64decode(parts[0])
        digest_obj.update(struct.pack("<I", len(raw)))
        digest_obj.update(raw)
        expected_rank += 1
    require(expected_rank > 0, "empty tiktoken.model")
    return digest_obj.hexdigest()


class TiktokenQwen4Tokenizer:
    """Official Qwen4 tiktoken tokenizer bound to local tiktoken.model and tokenizer_config.json."""

    def __init__(self, snapshot_root: Path):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        root = Path(snapshot_root).resolve(strict=True)
        model_path = root / "tiktoken.model"
        config_path = root / "tokenizer_config.json"
        require(not model_path.is_symlink() and model_path.is_file(), "missing tiktoken.model")
        require(not config_path.is_symlink() and config_path.is_file(), "missing tokenizer_config.json")
        tcfg = parse(config_path.read_bytes())
        ranks = load_tiktoken_bpe(str(model_path))
        require(len(ranks) == QWEN4_BASE_RANKS, "unexpected Qwen4 base rank count")
        known = {
            int(token_id): (item["content"] if isinstance(item, dict) else str(item))
            for token_id, item in (tcfg.get("added_tokens_decoder") or {}).items()
        }
        first_special = len(ranks)
        self.special_tokens = {
            known.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(first_special, first_special + QWEN4_RESERVED_SLOTS)
        }
        pat_str = tcfg.get("pretokenize_regex")
        require(isinstance(pat_str, str) and bool(pat_str), "missing pretokenize_regex in tokenizer_config.json")
        self.encoding = tiktoken.Encoding(
            name=model_path.name,
            pat_str=pat_str,
            mergeable_ranks=ranks,
            special_tokens=self.special_tokens,
        )
        require(self.encoding.n_vocab == QWEN4_VOCAB_SIZE, "unexpected Qwen4 vocabulary size")
        self.tokenizer_sha256 = file_sha(model_path)
        self.vocabulary_sha256 = tiktoken_vocabulary_sha256(model_path)
        self.vocab_size = self.encoding.n_vocab
        self.image_token_id = self.special_tokens[IMAGE_PAD]
        self.stop_ids = (self.special_tokens[IM_END], self.special_tokens["<|endoftext|>"])

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, token_ids: int | list[int], **kwargs) -> str:
        values = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self.encoding.decode(values)


def mrope_axes(
    ids: list[int] | tuple[int, ...],
    spans: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    image_grids: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    image_token_id: int = QWEN4_IMAGE_PAD_ID,
) -> tuple[tuple[int, int, int], ...]:
    """Compute 3D M-RoPE (T, H, W) triples matching Qwen4MoeModel.get_rope_index and multimodal.h."""
    require(len(spans) == len(image_grids), "mismatched image span and grid counts")
    total = len(ids)
    out: list[tuple[int, int, int]] = []
    pos = 0
    cursor = 0
    for (start, stop), (rows, cols) in zip(spans, image_grids, strict=True):
        require(cursor <= start < stop <= total, "unordered or out-of-range image span")
        require(rows > 0 and cols > 0 and rows * cols == stop - start, "image span differs from merged grid")
        while cursor < start:
            require(ids[cursor] != image_token_id, "stray image pad token outside image span")
            out.append((pos, pos, pos))
            pos += 1
            cursor += 1
        for k in range(rows * cols):
            require(ids[cursor] == image_token_id, "non-image token inside image span")
            out.append((pos, pos + k // cols, pos + k % cols))
            cursor += 1
        pos += max(rows, cols)
    while cursor < total:
        require(ids[cursor] != image_token_id, "stray image pad token outside image span")
        out.append((pos, pos, pos))
        pos += 1
        cursor += 1
    return tuple(out)


class Qwen4Encoder:
    """Family corpus encoder wrapping Qwen4ChatEncoder for tools.kld_reference.corpus.write_corpus."""

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        chat_encoder=None,
        image_token_id: int | None = None,
        vision_unit: int = QWEN4_VISION_UNIT,
    ):
        require(isinstance(tokenizer, TokenizerProtocol), "tokenizer must satisfy TokenizerProtocol")
        require(type(vision_unit) is int and vision_unit >= 1, "invalid vision merge unit")
        self.tok = tokenizer
        self.chat = chat_encoder if chat_encoder is not None else _BuiltinQwen4ChatEncoder(tokenizer)
        if image_token_id is None:
            pad_ids = tokenizer.tokenize_segment(IMAGE_PAD, allow_special=True)
            require(len(pad_ids) == 1, "expected one token ID for <|image_pad|>")
            image_token_id = pad_ids[0]
        self.image_token_id = image_token_id
        self.vision_unit = vision_unit

    @classmethod
    def from_snapshot(
        cls,
        snapshot_root: Path,
        *,
        encoding_sha256: str | None = None,
        vision_unit: int = QWEN4_VISION_UNIT,
    ) -> Qwen4Encoder:
        root = Path(snapshot_root).resolve(strict=True)
        tokenizer = TiktokenQwen4Tokenizer(root)
        chat = None
        if encoding_sha256 is not None:
            module = load_pinned_encoding_module(root / "encoding_qwen4.py", encoding_sha256)
            chat = module.Qwen4ChatEncoder(tokenizer)
        return cls(tokenizer, chat_encoder=chat, image_token_id=tokenizer.image_token_id, vision_unit=vision_unit)

    def _expand_segments(self, segments, image_specs, fact: str | None):
        prefix: list[int] = []
        spans: list[tuple[int, int]] = []
        grids: list[tuple[int, int]] = []
        image_idx = 0
        fact_start: int | None = None
        for seg in segments:
            if not seg.text:
                continue
            tokens = self.tok.tokenize_segment(seg.text, allow_special=seg.allow_special)
            if fact is not None and not seg.allow_special and fact in seg.text:
                before = seg.text.partition(fact)[0]
                before_tokens = self.tok.tokenize_segment(before, allow_special=False)
                # Find the exact token boundary where `fact` begins without retokenizing truncated prefixes.
                mismatch = next(
                    (i for i, (a, b) in enumerate(zip(before_tokens, tokens)) if a != b),
                    len(before_tokens),
                )
                fact_start = len(prefix) + mismatch
            if seg.allow_special and self.image_token_id in tokens:
                for token in tokens:
                    if token != self.image_token_id:
                        prefix.append(token)
                        continue
                    require(image_idx < len(image_specs), "more image markers than image_specs")
                    spec = image_specs[image_idx]
                    image_idx += 1
                    h, w = spec["height"], spec["width"]
                    require(h % self.vision_unit == 0 and w % self.vision_unit == 0, "image not divisible by vision unit")
                    rows, cols = h // self.vision_unit, w // self.vision_unit
                    start = len(prefix)
                    count = rows * cols
                    prefix.extend([self.image_token_id] * count)
                    spans.append((start, start + count))
                    grids.append((rows, cols))
            else:
                prefix.extend(tokens)
        require(image_idx == len(image_specs), "unused image_specs in rendered prompt")
        return prefix, spans, grids, fact_start

    def _encode_tool_case(self, case: dict, prefix: list[int]) -> tuple[list[int], list[int]]:
        fixture = case["fixture"]
        score = fixture["score"]
        if score == "post_result":
            labels = self.tok.tokenize_segment(case["continuation"], allow_special=False)
            return prefix, labels
        call = fixture["calls"][0]
        tc_segs = self.chat._tool_call_segments(call, trainable=True)
        tc_tokens = [
            tid for seg in tc_segs if seg.text
            for tid in self.tok.tokenize_segment(seg.text, allow_special=seg.allow_special)
        ]
        if score == "tool_opener":
            return prefix, tc_tokens
        if score == "argument_key":
            fn = call["function"]
            header = f"<function={fn['name']}>\n"
            open_toks = self.tok.tokenize_segment(tc_segs[0].text, allow_special=True)
            body_toks = self.tok.tokenize_segment(tc_segs[1].text, allow_special=False)
            head_toks = self.tok.tokenize_segment(header, allow_special=False)
            cut = next(
                (i for i, (a, b) in enumerate(zip(head_toks, body_toks)) if a != b),
                len(head_toks),
            )
            return prefix + open_toks + body_toks[:cut], body_toks[cut:] + self.tok.tokenize_segment(
                tc_segs[2].text, allow_special=True
            )
        raise ValueError(f"unknown tool score mode: {score!r}")

    def _encode_reasoning_case(self, case: dict, prefix: list[int]) -> tuple[list[int], list[int], int]:
        fixture = case["fixture"]
        transition = fixture["transition_label"]
        thought = f"Checking the correction gives {fixture['worked']}."
        thought_tokens = self.tok.tokenize_segment(thought, allow_special=False)
        require(len(thought_tokens) >= transition, "worked reasoning step too short for transition_label")
        new_prefix = prefix + thought_tokens[:-transition]
        shared_tail = thought_tokens[-transition:]
        branch = fixture["branch"]
        if branch == "continue":
            cont = case["continuation"]
            tail_text = cont[len(thought):] if cont.startswith(thought) else f" {cont}"
            rest = self.tok.tokenize_segment(tail_text, allow_special=False)
        elif branch == "close_answer":
            close = self.tok.tokenize_segment(THINK_C, allow_special=True)
            rest = close + self.tok.tokenize_segment(case["continuation"], allow_special=False)
        else:
            raise ValueError(f"unknown reasoning branch: {branch!r}")
        return new_prefix, shared_tail + rest, transition

    def __call__(self, case: dict) -> Encoded:
        options = case["render_options"]
        thinking = bool(options.get("thinking", False))
        preserve = bool(options.get("preserve_reasoning", True))
        segments = self.chat.encode(
            case["messages"],
            tools=case.get("tools") or None,
            add_generation_prompt=True,
            enable_thinking=thinking,
            preserve_thinking=preserve,
        )
        fact = case["fixture"].get("fact") if case.get("target_len") is not None else None
        prefix, spans, grids, fact_start = self._expand_segments(segments, case.get("image_specs", ()), fact)
        category = case["category"]
        transition_label: int | None = None
        if category == "math_and_reasoning_cot":
            prefix, raw_labels, transition_label = self._encode_reasoning_case(case, prefix)
        elif category == "tool_calling_and_json":
            prefix, raw_labels = self._encode_tool_case(case, prefix)
        else:
            raw_labels = self.tok.tokenize_segment(case["continuation"], allow_special=False)
        require(len(raw_labels) >= LABELS, f"continuation yielded fewer than {LABELS} tokens")
        labels = tuple(raw_labels[:LABELS])
        axes = None
        if spans:
            consumed = tuple(prefix) + labels[:-1]
            axes = mrope_axes(consumed, spans, grids, self.image_token_id)
        return Encoded(
            prefix=tuple(prefix),
            labels=labels,
            spans=tuple(spans),
            fact_start=fact_start,
            transition_label=transition_label,
            axes=axes,
        )


def build_behavior_prompts(
    tokenizer: TokenizerProtocol,
    *,
    chat_encoder=None,
    stop_ids: tuple[int, ...] = QWEN4_DEFAULT_STOP_IDS,
    specials: tuple[tuple[int, str], ...] = (),
    vocab_size: int = QWEN4_VOCAB_SIZE,
) -> tuple[list[dict], bytes, list[str]]:
    """Freeze all 24 behavior prompts (8 tool, 8 patch, 8 recall) with thinking off."""
    from tools.qualification import kld_behavior as behavior

    chat = chat_encoder if chat_encoder is not None else _BuiltinQwen4ChatEncoder(tokenizer)
    records: list[dict] = []
    chunks: list[bytes] = []
    pins: list[str] = []
    offset = 0

    def add_prompt(index: int, ids: list[int], cap: int) -> None:
        nonlocal offset
        require(bool(ids) and all(type(t) is int and 0 <= t < vocab_size for t in ids), "invalid behavior token ID")
        raw = struct.pack(f"<{len(ids)}I", *ids)
        pin = sha(raw)
        records.append(
            dict(
                index=index,
                ids_offset=offset,
                ids_count=len(ids),
                prompt_sha256=pin,
                cap=cap,
                stop_ids=list(stop_ids),
                specials=[[int(tid), text] for tid, text in specials],
            )
        )
        chunks.append(raw)
        pins.append(pin)
        offset += len(ids)

    def render_user(text: str) -> list[int]:
        segs = chat.encode(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return [
            tid for seg in segs if seg.text
            for tid in tokenizer.tokenize_segment(seg.text, allow_special=seg.allow_special)
        ]

    for i, schema in enumerate(behavior.TOOL_SCHEMAS):
        prompt = (
            "Return only one compact JSON object that matches this JSON Schema. "
            "Do not add markdown fences or extra text.\n"
            + canonical(schema).decode("utf-8")
        )
        add_prompt(i, render_user(prompt), behavior.TOKEN_CAPS[0])

    for i in range(len(behavior.PATCHES)):
        add_prompt(8 + i, render_user(behavior.patch_prompt(i)), behavior.TOKEN_CAPS[1])

    def raw_encode(text: str) -> list[int]:
        return tokenizer.tokenize_segment(text, allow_special=False)

    for i in range(len(behavior.NEEDLES)):
        ids = behavior.recall_ids(i, raw_encode)
        require(len(ids) == behavior.VISIBLE_IDS, "recall prompt length differs from VISIBLE_IDS")
        add_prompt(16 + i, ids, behavior.TOKEN_CAPS[2])

    return records, b"".join(chunks), pins
