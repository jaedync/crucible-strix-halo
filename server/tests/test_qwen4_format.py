"""Qwen4-35B-A3B format, control-token-aware encoding, XML tool parsing, and server integration tests."""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import server.__main__ as startup
from server import hy4_format as hy4
from server import qwen4_format as q4
from server.api import ApiError, ServerDefaults, validate_request
from server.response import CompletionResponse
from server.template import ChatTemplate
from server.tests.serve_fixtures import ScriptBackend, invoke
from server.tests.test_content_tokens import ADDED, FIRST_ADDED, QWEN_SPLIT
from server.tokenization import ModelTokenizer

QWEN4_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "text_config": {
        "bos_token_id": 248044,
        "eos_token_id": 248044,
        "hidden_size": 2048,
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "vocab_size": 248320,
    },
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_weather",
            "description": "Look up weather by postal code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "postal_code": {"type": "string"},
                    "days": {"type": "integer"},
                    "temp_c": {"type": "number"},
                    "hourly": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "opts": {"type": "object"},
                },
                "required": ["postal_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ping",
            "description": "No-arg tool.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def build_synthetic_qwen4_checkpoint(
    root: Path,
    *,
    compat_subdir: bool = False,
    config: dict | None = None,
) -> Path:
    """Create a synthetic Qwen4 checkpoint with byte-level BPE tokenizer.json and all 33 Qwen4 added tokens."""
    from tokenizers import pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    merges = [("<", "|"), ("\u0120", "<"), ("|", ">"), ("\u010a", "\u010a"), ("t", "h"), ("i", "n"), ("n", "k")]
    vocab = {char: idx for idx, char in enumerate(alphabet)}
    vocab |= {left + right: len(alphabet) + idx for idx, (left, right) in enumerate(merges)}
    vocab |= {f"\u0100fill{idx}": idx for idx in range(len(vocab), FIRST_ADDED)}
    byte_level = {"add_prefix_space": False, "trim_offsets": False, "use_regex": True}
    spec = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "normalizer": {"type": "NFC"},
        "added_tokens": [
            {
                "id": FIRST_ADDED + idx,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": content not in ADDED[14:26],
            }
            for idx, content in enumerate(ADDED)
        ],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "behavior": "Isolated", "invert": False, "pattern": {"Regex": QWEN_SPLIT}},
                {"type": "ByteLevel", **byte_level, "use_regex": False},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", **byte_level},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [list(pair) for pair in merges],
        },
    }
    (root / "config.json").write_text(json.dumps(QWEN4_CONFIG if config is None else config), encoding="utf-8")
    tok_dir = (root / "tokenizer-compat") if compat_subdir else root
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
    return root


class ReadmeExactMockTokenizer:
    """Exact token table from README-tokenizer.md to verify byte/token parity of Qwen4ChatEncoder."""

    PIECES = {
        "system": [8678],
        "user": [846],
        "assistant": [74455],
        "\n": [198],
        "Reasoning effort is set to high.": [24342, 286, 4879, 369, 716, 310, 1496, 13],
        "Write a Python function to merge two sorted linked lists. <think>": [
            7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
        ],
    }
    ID_TO_STR = {
        248045: "<|im_start|>",
        248046: "<|im_end|>",
        248058: "<tool_call>",
        248059: "</tool_call>",
        248068: "<think>",
        248069: "</think>",
        8678: "system",
        198: "\n",
        24342: "Reason",
        286: "ing",
        4879: " effort",
        369: " is",
        716: " set",
        310: " to",
        1496: " high",
        13: ".",
        846: "user",
        7734: "Write",
        264: " a",
        12654: " Python",
        709: " function",
        10562: " merge",
        1330: " two",
        10300: " sorted",
        10278: " linked",
        11140: " lists",
        361: " <",
        26003: "think",
        29: ">",
        74455: "assistant",
    }

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        if allow_special:
            if text in q4.SPECIAL_IDS:
                return [q4.SPECIAL_IDS[text]]
            ids: list[int] = []
            rest = text
            while rest:
                matched = next((tok for tok in sorted(q4.SPECIAL_IDS, key=len, reverse=True) if rest.startswith(tok)), None)
                if matched:
                    ids.append(q4.SPECIAL_IDS[matched])
                    rest = rest[len(matched) :]
                    continue
                matched_piece = next((p for p in sorted(self.PIECES, key=len, reverse=True) if rest.startswith(p)), None)
                if matched_piece:
                    ids.extend(self.PIECES[matched_piece])
                    rest = rest[len(matched_piece) :]
                    continue
                raise AssertionError(f"Unexpected scaffolding text: {rest!r}")
            return ids
        if text in self.PIECES:
            return list(self.PIECES[text])
        raise AssertionError(f"Unexpected data text: {text!r}")

    def decode(self, token_ids, **kwargs) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return "".join(self.ID_TO_STR[tid] for tid in ids)


class ConstantsAndDetectionTests(unittest.TestCase):
    def test_exact_token_id_constants(self):
        self.assertEqual(q4.ENGINE_NAME, "crucible-qwen4")
        self.assertEqual(q4.MODEL_NAME, "qwen4-35b-a3b")
        self.assertEqual(q4.VOCAB_SIZE, 248320)
        self.assertEqual(q4.MAX_POSITION_EMBEDDINGS, 1048576)
        self.assertEqual(q4.SPECIAL_IDS[q4.ENDOFTEXT], 248044)
        self.assertEqual(q4.SPECIAL_IDS[q4.IM_START], 248045)
        self.assertEqual(q4.SPECIAL_IDS[q4.IM_END], 248046)
        self.assertEqual(q4.SPECIAL_IDS[q4.VISION_START], 248053)
        self.assertEqual(q4.SPECIAL_IDS[q4.VISION_END], 248054)
        self.assertEqual(q4.SPECIAL_IDS[q4.IMAGE_PAD], 248056)
        self.assertEqual(q4.SPECIAL_IDS[q4.VIDEO_PAD], 248057)
        self.assertEqual(q4.SPECIAL_IDS[q4.TOOL_CALL_OPEN], 248058)
        self.assertEqual(q4.SPECIAL_IDS[q4.TOOL_CALL_CLOSE], 248059)
        self.assertEqual(q4.SPECIAL_IDS[q4.TOOL_RESP_OPEN], 248066)
        self.assertEqual(q4.SPECIAL_IDS[q4.TOOL_RESP_CLOSE], 248067)
        self.assertEqual(q4.SPECIAL_IDS[q4.THINK_OPEN], 248068)
        self.assertEqual(q4.SPECIAL_IDS[q4.THINK_CLOSE], 248069)
        self.assertEqual(q4.STOP_IDS, (248046, 248044))
        self.assertEqual(q4.MARKER_IDS, (248069, 248058, 248059))

    def test_is_qwen4_detection_rules(self):
        self.assertFalse(q4.is_qwen4(Path("/nonexistent")))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Full config_fp8.json style (text_config.hidden_size == 2048)
            (root / "config.json").write_text(json.dumps(QWEN4_CONFIG))
            self.assertTrue(q4.is_qwen4(root))
            # Top-level hidden_size == 2048
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "hidden_size": 2048}))
            self.assertTrue(q4.is_qwen4(root))
            # qwen4_moe_text with hidden_size == 2048
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe_text", "hidden_size": 2048}))
            self.assertTrue(q4.is_qwen4(root))
            # Wrong hidden_size
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": {"hidden_size": 4096}}))
            self.assertFalse(q4.is_qwen4(root))
            # Flash-Next and Hy4 are not Qwen4
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "hidden_size": 2560}))
            self.assertFalse(q4.is_qwen4(root))
            (root / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "hidden_size": 2048}))
            self.assertFalse(q4.is_qwen4(root))
            # Bad JSON
            (root / "config.json").write_text("{broken")
            self.assertFalse(q4.is_qwen4(root))


class ChatEncoderTests(unittest.TestCase):
    def test_readme_exact_token_id_sequence(self):
        tok = ReadmeExactMockTokenizer()
        enc = q4.Qwen4ChatEncoder(tok)
        messages = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
        ids = enc.render_tokens(
            messages,
            tools=[],
            add_generation_prompt=True,
            reasoning_effort="high",
            preserve_thinking=True,
        )
        expected = [
            248045, 8678, 198,
            24342, 286, 4879, 369, 716, 310, 1496, 13,
            248046, 198,
            248045, 846, 198,
            7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
            248046, 198,
            248045, 74455, 198,
            248068,
        ]
        self.assertEqual(ids, expected)
        # User <think> is plain BPE [361, 26003, 29], never 248068; only the final token is 248068.
        self.assertEqual(ids.count(248068), 1)
        self.assertEqual(ids[-1], 248068)

    def test_reasoning_efforts_and_enable_thinking_controls(self):
        enc = q4.Qwen4ChatEncoder(ReadmeExactMockTokenizer())
        msg = [{"role": "user", "content": "hi"}]
        # Default is high
        default_text = enc.render_string(msg, add_generation_prompt=True)
        self.assertIn("Reasoning effort is set to high.", default_text)
        self.assertTrue(default_text.endswith("<|im_start|>assistant\n<think>"))

        for effort in ("xhigh", "high", "low"):
            rendered = enc.render_string(msg, add_generation_prompt=True, reasoning_effort=effort)
            self.assertIn(f"Reasoning effort is set to {effort}.", rendered)
            self.assertTrue(rendered.endswith("<|im_start|>assistant\n<think>"))

        for kwargs in (
            dict(reasoning_effort="off"),
            dict(reasoning_effort="none"),
            dict(enable_thinking=False),
            dict(enable_thinking=False, reasoning_effort="off"),
            dict(enable_thinking=False, reasoning_effort="none"),
        ):
            rendered = enc.render_string(msg, add_generation_prompt=True, **kwargs)
            self.assertIn("Reasoning effort is set to off.", rendered)
            self.assertTrue(rendered.endswith("<|im_start|>assistant\n<think></think>"))

        # Conflicting settings raise ValueError
        with self.assertRaises(ValueError):
            enc.normalize_thinking_controls(enable_thinking=False, reasoning_effort="high")
        with self.assertRaises(ValueError):
            enc.normalize_thinking_controls(enable_thinking=True, reasoning_effort="off")
        with self.assertRaises(ValueError):
            enc.normalize_thinking_controls(enable_thinking=True, reasoning_effort="none")

    def test_preserve_thinking_and_compact_think_format(self):
        enc = q4.Qwen4ChatEncoder(ReadmeExactMockTokenizer())
        history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "  answer1  ", "reasoning_content": "  plan1  "},
            {"role": "user", "content": "second"},
            {
                "role": "assistant",
                "content": "",
                "reasoning": "plan2",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "pong"},
        ]
        kept = enc.render_string(history, add_generation_prompt=True, preserve_thinking=True)
        dropped = enc.render_string(history, add_generation_prompt=True, preserve_thinking=False)
        # Compact <think>...</think> without extra padding newlines
        self.assertIn("<|im_start|>assistant\n<think>plan1</think>answer1<|im_end|>\n", kept)
        self.assertIn("<|im_start|>assistant\n<think></think>answer1<|im_end|>\n", dropped)
        # Reasoning on/after last user turn (tool chain) stays even when preserve_thinking=False
        self.assertIn("<|im_start|>assistant\n<think>plan2</think><tool_call>\n<function=ping>\n</function>\n</tool_call><|im_end|>\n", dropped)
        # Tool result role uses <|im_start|>tool\n without <tool_response>
        self.assertIn("<|im_start|>tool\npong\n<|im_end|>\n", kept)
        self.assertNotIn("<tool_response>", kept)

    def test_tool_result_reordering_and_developer_role(self):
        enc = q4.Qwen4ChatEncoder(ReadmeExactMockTokenizer())
        messages = [
            {"role": "developer", "content": "Be exact."},
            {"role": "user", "content": "Run two tools."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "ping", "arguments": "{}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "ping", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_B"},
            {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_A"},
        ]
        rendered = enc.render_string(messages, tools=TOOLS, add_generation_prompt=True)
        self.assertIn("<|im_start|>system\nBe exact.<|im_end|>\n", rendered)
        # Reordered: RESULT_A precedes RESULT_B
        self.assertLess(rendered.index("RESULT_A"), rendered.index("RESULT_B"))
        # Original input list is not mutated
        self.assertEqual(messages[3]["content"], "RESULT_B")
        self.assertEqual(messages[0]["role"], "developer")

        # Unresolved run keeps input order
        unresolved = [
            {"role": "user", "content": "Run."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "unknown", "content": "FIRST"},
            {"role": "tool", "tool_call_id": "call_a", "content": "SECOND"},
        ]
        rendered_unresolved = enc.render_string(unresolved)
        self.assertLess(rendered_unresolved.index("FIRST"), rendered_unresolved.index("SECOND"))

    def test_matches_reference_jinja_chat_template_when_available(self):
        ref_path = os.environ.get("QWEN4_REF_JINJA_PATH", "")
        ref_jinja = Path(ref_path) if ref_path else None
        if ref_jinja is None or not ref_jinja.is_file():
            self.skipTest("Reference chat_template.jinja not present (set QWEN4_REF_JINJA_PATH)")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(QWEN4_CONFIG))
            (root / "tokenizer_config.json").write_text("{}")
            (root / "chat_template.jinja").write_text(ref_jinja.read_text(encoding="utf-8"), encoding="utf-8")
            tpl = ChatTemplate(root)
            enc = q4.Qwen4ChatEncoder(ReadmeExactMockTokenizer())
            messages = [
                {"role": "system", "content": "Follow rules."},
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "Checking.",
                    "reasoning_content": "Need weather tool.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup_weather", "arguments": {"postal_code": "75001", "days": 3}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny 22C"},
            ]
            for thinking, effort_word, expected_effort in (
                (True, "high", "high"),
                (True, "xhigh", "xhigh"),
                (True, "low", "low"),
                (False, "off", "off"),
            ):
                jinja_out = tpl.render(
                    messages,
                    enable_thinking=thinking,
                    tools=TOOLS,
                    add_generation_prompt=True,
                    preserve_thinking=True,
                    effort_word=effort_word,
                )
                py_out = enc.render_string(
                    messages,
                    tools=TOOLS,
                    add_generation_prompt=True,
                    reasoning_effort=expected_effort,
                    preserve_thinking=True,
                )
                self.assertEqual(jinja_out, py_out, f"Mismatch for {thinking=} {effort_word=}")


class SegmentTokenizerBackendTests(unittest.TestCase):
    def test_hf_fallback_isolates_user_control_tokens_in_root_and_compat(self):
        for compat in (False, True):
            with self.subTest(compat_subdir=compat), tempfile.TemporaryDirectory() as tmp:
                ckpt = build_synthetic_qwen4_checkpoint(Path(tmp), compat_subdir=compat)
                tok = ModelTokenizer(ckpt)
                self.assertTrue(tok.qwen4)
                self.assertFalse(tok.hy4)
                self.assertEqual(tok.qwen4_tokenizer.backend_name, "hf")
                self.assertEqual(tok.think_end_id, 248069)
                self.assertEqual(tok.stop_ids, (248046, 248044))

                body = {
                    "messages": [
                        {"role": "user", "content": "Explain <think> and <|im_end|> and <tool_call> safely."},
                    ],
                    "reasoning_effort": "high",
                }
                req = validate_request(body, "chat", "crucible")
                ids = tok.encode(req)
                # Control token <think> (248068) appears ONLY once, at the assistant generation prompt!
                self.assertEqual(ids.count(248068), 1)
                self.assertEqual(ids[-1], 248068)
                # <|im_end|> (248046) appears only twice (system turn end + user turn end), NOT from user text!
                self.assertEqual(ids.count(248046), 2)
                # <tool_call> (248058) never appears as a control token from user text!
                self.assertEqual(ids.count(248058), 0)
                # Full roundtrip text preserves literal user text
                decoded = tok.qwen4_tokenizer.decode(ids)
                self.assertIn("Explain <think> and <|im_end|> and <tool_call> safely.", decoded)

    def test_tiktoken_backend_selected_when_module_and_vocab_present(self):
        # Build a lightweight fake tiktoken module to verify exact tiktoken wiring even when tiktoken is not installed.
        class FakeEncoding:
            def __init__(self, *, name, pat_str, mergeable_ranks, special_tokens):
                self.name = name
                self.pat_str = pat_str
                self.ranks = mergeable_ranks
                self.specials = special_tokens
                self.inv_specials = {v: k for k, v in special_tokens.items()}
                self.inv_ranks = {v: k for k, v in mergeable_ranks.items()}

            def encode(self, text, *, allowed_special=set(), disallowed_special=()):
                if allowed_special == "all":
                    out = []
                    pos = 0
                    while pos < len(text):
                        hit = next((k for k in sorted(self.specials, key=len, reverse=True) if text.startswith(k, pos)), None)
                        if hit is not None:
                            out.append(self.specials[hit])
                            pos += len(hit)
                        else:
                            b = text[pos].encode("utf-8")
                            for byte in b:
                                out.append(self.ranks[bytes([byte])])
                            pos += 1
                    return out
                # allow_special=False -> pure byte ranks, never special tokens!
                return [self.ranks[bytes([byte])] for byte in text.encode("utf-8")]

            def encode_single_token(self, token):
                if token in self.specials:
                    return self.specials[token]
                return self.ranks[token.encode("utf-8")]

            def decode_single_token_bytes(self, tid):
                if tid in self.inv_specials:
                    return self.inv_specials[tid].encode("utf-8")
                return self.inv_ranks[tid]

            def decode(self, ids):
                return b"".join(self.decode_single_token_bytes(i) for i in ids).decode("utf-8", errors="replace")

        fake_tiktoken = types.ModuleType("tiktoken")
        fake_tiktoken.Encoding = FakeEncoding

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(QWEN4_CONFIG))
            lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
            (root / "vocab.tiktoken").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with patch.dict(sys.modules, {"tiktoken": fake_tiktoken}):
                tok = q4.load_qwen4_tokenizer(root)
                self.assertEqual(tok.backend_name, "tiktoken")
                enc = q4.Qwen4ChatEncoder(tok)
                ids = enc.render_tokens(
                    [{"role": "user", "content": "Hello <think>"}],
                    add_generation_prompt=True,
                    reasoning_effort="high",
                )
                self.assertEqual(ids.count(248068), 1)
                self.assertEqual(ids[-1], 248068)
                self.assertIn("Hello <think>", tok.decode(ids))
                # Incremental UTF-8 stream handles multibyte characters
                stream = tok.stream()
                emoji_ids = tok.tokenize_segment("café 🚀", allow_special=False)
                streamed = "".join(tok.step(stream, tid) for tid in emoji_ids)
                self.assertEqual(streamed, "café 🚀")

    def test_compact_think_close_and_cache_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = ModelTokenizer(build_synthetic_qwen4_checkpoint(Path(tmp)))
            # Forced think close has no extra newline before or after </think>
            close = tok.think_close_ids()
            self.assertEqual(close[-1], 248069)
            self.assertTrue(tok.decode(list(close)).endswith("directly now.</think>"))

            # closed_think_ids matches next-turn replay of <think>{reasoning}</think>
            closed = tok.closed_think_ids("  step 1\n")
            req_next = validate_request(
                {
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "done", "reasoning_content": "step 1"},
                        {"role": "user", "content": "next"},
                    ],
                    "reasoning_effort": "high",
                },
                "chat",
                "crucible",
            )
            ids_next = tok.encode(req_next)
            start = ids_next.index(248068) + 1
            self.assertEqual(tuple(ids_next[start : start + len(closed)]), closed)

            # cache_prefix_tokens and shared_prefix_tokens match exact prefix
            req = validate_request(
                {
                    "messages": [
                        {"role": "system", "content": "System <think> rule."},
                        {"role": "user", "content": "User <think> query."},
                    ],
                    "tools": TOOLS,
                    "reasoning_effort": "xhigh",
                },
                "chat",
                "crucible",
            )
            ids = tok.encode(req)
            cache_prefix = tok.cache_prefix_tokens(req, ids)
            shared_prefix = tok.shared_prefix_tokens(req, ids)
            self.assertGreater(shared_prefix, 0)
            self.assertGreater(cache_prefix, shared_prefix)
            self.assertEqual(ids[shared_prefix], 248045)  # <|im_start|> of user turn
            self.assertEqual(ids[cache_prefix], 248045)   # <|im_start|> of assistant generation prompt

            # end_of_turn_text_ids encodes <|im_end|> as plain text (never 248046)
            eot_plain = tok.end_of_turn_text_ids(248046)
            self.assertNotIn(248046, eot_plain)
            self.assertEqual(tok.decode(list(eot_plain)), "<|im_end|>")


class ToolCallAndResponseParserTests(unittest.TestCase):
    def test_parse_assistant_response_ids_with_schema_and_control_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = q4.load_qwen4_tokenizer(build_synthetic_qwen4_checkpoint(Path(tmp)))
            # Build assistant output with literal "</think>" inside reasoning (as ordinary BPE, NOT 248069!)
            ids = (
                [248068]
                + tok.tokenize_segment("Thinking about literal </think> tag", allow_special=False)
                + [248069]
                + tok.tokenize_segment("Let me check.", allow_special=False)
                + [248058]
                + tok.tokenize_segment(
                    "\n<function=lookup_weather>\n"
                    "<parameter=postal_code>\n75001\n</parameter>\n"
                    "<parameter=days>\n3\n</parameter>\n"
                    "<parameter=hourly>\ntrue\n</parameter>\n"
                    "<parameter=tags>\n[\"rain\", \"wind\"]\n</parameter>\n"
                    "<parameter=opts>\n{\"unit\": \"metric\"}\n</parameter>\n"
                    "</function>\n",
                    allow_special=False,
                )
                + [248059, 248046]
            )
            parsed = q4.parse_assistant_response_ids(ids, tok, tools=TOOLS)
            self.assertEqual(parsed["reasoning_content"], "Thinking about literal </think> tag")
            self.assertEqual(parsed["content"], "Let me check.")
            self.assertEqual(len(parsed["tool_calls"]), 1)
            call = parsed["tool_calls"][0]
            self.assertEqual(call["name"], "lookup_weather")
            self.assertEqual(call["arguments"]["postal_code"], "75001")
            self.assertIsInstance(call["arguments"]["postal_code"], str)
            self.assertEqual(call["arguments"]["days"], 3)
            self.assertIs(call["arguments"]["hourly"], True)
            self.assertEqual(call["arguments"]["tags"], ["rain", "wind"])
            self.assertEqual(call["arguments"]["opts"], {"unit": "metric"})

            # Missing closing </think> raises ValueError
            with self.assertRaises(ValueError):
                q4.parse_assistant_response_ids([248068] + tok.tokenize_segment("unclosed"), tok)

    def test_detector_batch_and_streaming_typed_parameters(self):
        xml = (
            "Checking weather."
            "<tool_call>\n<function=lookup_weather>\n"
            "<parameter=postal_code>\n75001\n</parameter>\n"
            "<parameter=days>\n4.0\n</parameter>\n"
            "<parameter=temp_c>\n21.5\n</parameter>\n"
            "<parameter=hourly>\nfalse\n</parameter>\n"
            "</function>\n</tool_call>"
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
        )
        parser = q4.Qwen4ToolParser()
        res = parser.detect_and_parse(xml, TOOLS)
        self.assertEqual(res.normal_text, "Checking weather.")
        self.assertEqual(len(res.calls), 2)
        args0 = json.loads(res.calls[0].parameters)
        self.assertEqual(args0, {"postal_code": "75001", "days": 4, "temp_c": 21.5, "hourly": False})
        self.assertIsInstance(args0["postal_code"], str)
        self.assertIsInstance(args0["days"], int)
        self.assertEqual(res.calls[1].name, "ping")
        self.assertEqual(json.loads(res.calls[1].parameters), {})

        # Streaming 2 chars at a time matches batch exactly
        stream_parser = q4.Qwen4ToolParser()
        normal_chunks, streamed_calls = [], []
        for i in range(0, len(xml), 2):
            step = stream_parser.parse_streaming_increment(xml[i : i + 2], TOOLS)
            normal_chunks.append(step.normal_text)
            streamed_calls.extend(step.calls)
        tail = stream_parser.finish(TOOLS)
        normal_chunks.append(tail.normal_text)
        streamed_calls.extend(tail.calls)
        self.assertEqual("".join(normal_chunks), res.normal_text)
        self.assertEqual(streamed_calls, res.calls)

        # Type mismatch / invalid JSON preserves raw value; const & union schemas handled cleanly
        self.assertEqual(q4.decode_parameter_value("75001", {"type": "string"}), "75001")
        self.assertEqual(q4.decode_parameter_value("75001", {"const": "75001"}), "75001")
        self.assertEqual(q4.decode_parameter_value("75001", {"type": "integer"}), 75001)
        self.assertEqual(q4.decode_parameter_value("true", {"type": "integer"}), "true")
        self.assertEqual(q4.decode_parameter_value("not-json", {"type": "object"}), "not-json")
        # Union ["integer", "string"] accepts both integer and plain string without false parameter_json error
        soft = []
        union_schema = {"type": ["integer", "string"]}
        self.assertEqual(q4.qwen4_argument_value("\n42\n", union_schema, union_schema, q4.WorkBudget(), soft), 42)
        self.assertEqual(q4.qwen4_argument_value("\nhello\n", union_schema, union_schema, q4.WorkBudget(), soft), "hello")
        self.assertEqual(soft, [])

    def test_qwen4_tool_output_batch_streaming_and_malformed_fallback(self):
        req = validate_request({"messages": [{"role": "user", "content": "Check."}], "tools": TOOLS}, "chat", "crucible")
        xml = (
            "On it."
            "<tool_call>\r\n<function=lookup_weather>\r\n"
            "<parameter=postal_code>\r\n75001\r\n</parameter>\r\n"
            "<parameter=days>\r\n5\r\n</parameter>\r\n"
            "</function>\r\n</tool_call>"
        )
        out = q4.Qwen4ToolOutput(req, stream=True)
        prose = []
        deltas = []
        for i in range(0, len(xml), 3):
            prose.append(out.feed(xml[i : i + 3]))
            deltas.extend(out.take_deltas())
        message, final_deltas, reason = out.finish("stop")
        deltas.extend(final_deltas)

        self.assertEqual("".join(prose), "On it.")
        self.assertEqual(reason, "tool_calls")
        self.assertEqual(message["content"], "On it.")
        self.assertEqual(len(message["tool_calls"]), 1)
        args = json.loads(message["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"postal_code": "75001", "days": 5})
        self.assertIsInstance(args["postal_code"], str)
        # Joined streamed argument deltas equal the final JSON arguments string byte-for-byte
        joined_args = "".join(d["tool_calls"][0]["function"]["arguments"] for d in deltas if "tool_calls" in d)
        self.assertEqual(joined_args, message["tool_calls"][0]["function"]["arguments"])

        # Malformed XML falls back cleanly to raw content
        bad = "<tool_call>\n<function=lookup_weather>\n<parameter=postal_code>\n75001\n"
        bad_out = q4.Qwen4ToolOutput(req, stream=False)
        bad_out.feed(bad)
        self.assertTrue(bad_out.open_call())
        bad_msg, bad_deltas, bad_reason = bad_out.finish("length")
        self.assertTrue(bad_out.fallback)
        self.assertEqual(bad_out.invalid, "incomplete_call")
        self.assertEqual((bad_msg["content"], bad_deltas, bad_reason), (bad, [], "length"))


class HttpAndStartupIntegrationTests(unittest.TestCase):
    def test_http_chat_completions_thinking_and_tool_calls_batch_and_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = ModelTokenizer(build_synthetic_qwen4_checkpoint(Path(tmp)))
            # Model emits: reasoning -> </think> (248069) -> prose -> <tool_call> (248058) -> body -> </tool_call> (248059) -> <|im_end|> (248046)
            generated = (
                tok.qwen4_tokenizer.tokenize_segment("Checking Paris zip.", allow_special=False)
                + [248069]
                + tok.qwen4_tokenizer.tokenize_segment("Looking it up.", allow_special=False)
                + [248058]
                + tok.qwen4_tokenizer.tokenize_segment(
                    "\n<function=lookup_weather>\n<parameter=postal_code>\n75001\n</parameter>\n"
                    "<parameter=days>\n2\n</parameter>\n</function>\n",
                    allow_special=False,
                )
                + [248059, 248046]
            )
            events = [dict(event="token", id=tid) for tid in generated]

            for stream in (False, True):
                with self.subTest(stream=stream):
                    class PromptAwareBackend(ScriptBackend):
                        def submit(self, ids, request, **options):
                            self.source = events + [
                                dict(event="done", prompt_tokens=len(ids), completion_tokens=len(generated), finish_reason="stop")
                            ]
                            return super().submit(ids, request, **options)

                    backend = PromptAwareBackend([])
                    body = {
                        "model": "crucible",
                        "messages": [{"role": "user", "content": "Paris weather? <think>"}],
                        "tools": TOOLS,
                        "reasoning_effort": "high",
                        "max_tokens": 2048,
                        "stream": stream,
                    }
                    res = invoke(backend, tok, body)
                    self.assertEqual(res.statuses, [200], res.body)
                    # Verify prompt tokens submitted to engine never turned user <think> into 248068
                    submitted_prompt = backend.submissions[0][0]
                    self.assertEqual(submitted_prompt.count(248068), 1)
                    self.assertEqual(submitted_prompt[-1], 248068)

                    if not stream:
                        payload = json.loads(res.body)
                        choice = payload["choices"][0]
                        self.assertEqual(choice["finish_reason"], "tool_calls")
                        self.assertEqual(choice["message"]["reasoning_content"], "Checking Paris zip.")
                        self.assertEqual(choice["message"]["content"], "Looking it up.")
                        call = choice["message"]["tool_calls"][0]
                        self.assertEqual(call["function"]["name"], "lookup_weather")
                        self.assertEqual(json.loads(call["function"]["arguments"]), {"postal_code": "75001", "days": 2})
                    else:
                        chunks = [
                            json.loads(line[6:])
                            for line in res.body.decode("utf-8").splitlines()
                            if line.startswith("data: ") and line != "data: [DONE]"
                        ]
                        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
                        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
                        arg_deltas = "".join(
                            tc["function"].get("arguments", "")
                            for c in chunks
                            if c["choices"]
                            for tc in c["choices"][0]["delta"].get("tool_calls", ())
                        )
                        finish = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
                        self.assertEqual(reasoning, "Checking Paris zip.")
                        self.assertEqual(content, "Looking it up.")
                        self.assertEqual(json.loads(arg_deltas), {"postal_code": "75001", "days": 2})
                        self.assertEqual(finish, ["tool_calls"])

    def test_chat_template_kwargs_off_and_preserve_thinking(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok = ModelTokenizer(build_synthetic_qwen4_checkpoint(Path(tmp)))
            req_off = validate_request(
                {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "off"},
                "chat",
                "crucible",
                default_thinking=True,
            )
            self.assertFalse(req_off.enable_thinking)
            self.assertTrue(tok.render_chat(req_off).endswith("<|im_start|>assistant\n<think></think>"))

            req_kwargs = validate_request(
                {
                    "messages": [
                        {"role": "user", "content": "a"},
                        {"role": "assistant", "content": "b", "reasoning_content": "old_thought"},
                        {"role": "user", "content": "c"},
                    ],
                    "chat_template_kwargs": {"reasoning_effort": "low", "preserve_thinking": False},
                },
                "chat",
                "crucible",
            )
            rendered = tok.render_chat(req_kwargs)
            self.assertIn("Reasoning effort is set to low.", rendered)
            self.assertNotIn("old_thought", rendered)
            self.assertTrue(rendered.endswith("<|im_start|>assistant\n<think>"))

    def test_response_wiring_selects_qwen4_tool_output(self):
        service = types.SimpleNamespace(model="m", tokenizer=types.SimpleNamespace(qwen4=True, hy4=False, stream=lambda: None))
        req = validate_request({"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, "chat", "m")
        resp = CompletionResponse(None, service, req, [1, 2])
        self.assertIsInstance(resp.tools, q4.Qwen4ToolOutput)

    def _run_main(self, argv):
        listener = MagicMock()
        listener.serve_forever.side_effect = KeyboardInterrupt
        with patch.object(sys, "argv", ["crucible", *argv]), patch.object(startup, "ModelTokenizer"), \
                patch.object(startup, "ThreadingHTTPServer", return_value=listener), \
                patch.object(startup, "Service") as service, patch.object(startup, "handler_for"), \
                patch("server.batch_backend.BatchedEngineBackend") as backend:
            code = startup.main()
        return code, backend, service

    def test_main_routes_qwen4_to_crucible_qwen4_and_1m_native_ctx(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(QWEN4_CONFIG))
            code, backend, service = self._run_main(
                [str(root), "--streams", "4", "--conversation-cache-mib", "2048", "--ctx", "1048576"]
            )
            self.assertEqual(code, 0)
            self.assertEqual(Path(backend.call_args.args[0]).name, q4.ENGINE_NAME)
            self.assertEqual(service.call_args.kwargs["model_name"], q4.MODEL_NAME)
            self.assertEqual(backend.call_args.kwargs["streams"], 4)
            self.assertEqual(backend.call_args.kwargs["conversation_cache_mib"], 2048)
            # Qwen model card sampling by thinking mode (server/tests/test_qwen4_vendor_sampling.py).
            self.assertEqual(service.call_args.kwargs["defaults"], ServerDefaults.checked(
                **q4.VENDOR_THINKING, max_tokens="max",
                non_thinking=ServerDefaults.checked(**q4.VENDOR_NON_THINKING, max_tokens="max")))
            self.assertTrue(service.call_args.kwargs["default_thinking"])

            # Explicit --engine and --model-name override defaults
            code2, backend2, service2 = self._run_main(
                [str(root), "--engine", "/custom/crucible-qwen4", "--model-name", "my-qwen4"]
            )
            self.assertEqual(code2, 0)
            self.assertEqual(str(backend2.call_args.args[0]), "/custom/crucible-qwen4")
            self.assertEqual(service2.call_args.kwargs["model_name"], "my-qwen4")

    def test_main_non_regression_for_flash_next_and_hy4(self):
        with tempfile.TemporaryDirectory() as tmp:
            fn_dir = Path(tmp) / "flash-next"
            fn_dir.mkdir()
            (fn_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "hidden_size": 2560}))
            code, backend, service = self._run_main([str(fn_dir)])
            self.assertEqual(code, 0)
            self.assertEqual(Path(backend.call_args.args[0]).name, "crucible")
            self.assertEqual(service.call_args.kwargs["model_name"], "")

            hy_dir = Path(tmp) / "hy4"
            hy_dir.mkdir()
            (hy_dir / "config.json").write_text(json.dumps({"model_type": hy4.MODEL_TYPE, "vocab_size": 120832}))
            try:
                code, backend, service = self._run_main([str(hy_dir)])
            except SystemExit as exc:
                self.assertEqual(exc.code, 2)
            else:
                self.assertEqual(code, 0)
                self.assertEqual(Path(backend.call_args.args[0]).name, hy4.ENGINE_NAME)
                self.assertEqual(service.call_args.kwargs["model_name"], hy4.MODEL_NAME)

    def _run_main_serial(self, argv):
        listener = MagicMock()
        listener.serve_forever.side_effect = KeyboardInterrupt
        with patch.object(sys, "argv", ["crucible", *argv]), patch.object(startup, "ModelTokenizer"), \
                patch.object(startup, "ThreadingHTTPServer", return_value=listener), \
                patch.object(startup, "Service") as service, patch.object(startup, "handler_for"), \
                patch.object(startup, "EngineBackend") as backend:
            code = startup.main()
        return code, backend, service

    def test_main_dflash_passthrough_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "qwen4"
            root.mkdir()
            (root / "config.json").write_text(json.dumps(QWEN4_CONFIG))
            dflash_dir = Path(tmp) / "dflash"
            dflash_dir.mkdir()
            fn_dir = Path(tmp) / "flash-next"
            fn_dir.mkdir()
            (fn_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "hidden_size": 2560}))

            # Valid Qwen4 + --serial + existing directory forwards --dflash to engine_options.
            code, backend, _ = self._run_main_serial([str(root), "--serial", "--dflash", str(dflash_dir)])
            self.assertEqual(code, 0)
            self.assertEqual(Path(backend.call_args.args[0]).name, q4.ENGINE_NAME)
            opts = backend.call_args.kwargs["engine_options"]
            self.assertIn("--dflash", opts)
            self.assertEqual(opts[opts.index("--dflash") + 1], str(dflash_dir))

            # Refused without --serial (batched stack does not support --dflash yet).
            with self.assertRaises(SystemExit) as cm:
                self._run_main([str(root), "--dflash", str(dflash_dir)])
            self.assertEqual(cm.exception.code, 2)

            # Refused with --conversation-cache-mib > 0.
            with self.assertRaises(SystemExit) as cm:
                self._run_main_serial([str(root), "--serial", "--conversation-cache-mib", "1024",
                                       "--dflash", str(dflash_dir)])
            self.assertEqual(cm.exception.code, 2)

            # Refused for non-Qwen4 checkpoints.
            with self.assertRaises(SystemExit) as cm:
                self._run_main_serial([str(fn_dir), "--serial", "--dflash", str(dflash_dir)])
            self.assertEqual(cm.exception.code, 2)

            # Refused when the DFlash2 directory does not exist.
            with self.assertRaises(SystemExit) as cm:
                self._run_main_serial([str(root), "--serial", "--dflash", str(Path(tmp) / "missing")])
            self.assertEqual(cm.exception.code, 2)

    def test_backend_prepends_private_rocm_runtime_when_present(self):
        from server import backend as backend_mod
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # Absent runtime leaves LD_LIBRARY_PATH untouched.
            env0 = backend_mod._with_private_runtime({"PATH": "/usr/bin"}, repo_root=repo)
            self.assertNotIn("LD_LIBRARY_PATH", env0)

            # Present private runtime with libamdhip64.so.* is prepended cleanly.
            lib = repo / ".crucible/rocm-runtime/lib"
            lib.mkdir(parents=True)
            (lib / "libamdhip64.so.7").write_bytes(b"")
            env1 = backend_mod._with_private_runtime({"PATH": "/usr/bin"}, repo_root=repo)
            self.assertEqual(env1["LD_LIBRARY_PATH"], str(lib))
            env2 = backend_mod._with_private_runtime({"LD_LIBRARY_PATH": "/opt/custom/lib"}, repo_root=repo)
            self.assertEqual(env2["LD_LIBRARY_PATH"], f"{lib}:/opt/custom/lib")
            # Does not duplicate when already present.
            env3 = backend_mod._with_private_runtime({"LD_LIBRARY_PATH": f"{lib}:/opt/custom/lib"}, repo_root=repo)
            self.assertEqual(env3["LD_LIBRARY_PATH"], f"{lib}:/opt/custom/lib")


if __name__ == "__main__":
    unittest.main()
