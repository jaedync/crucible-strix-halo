"""Checkpoint tokenization and Unicode-safe incremental decoding."""
from pathlib import Path
from . import hy4_format, qwen4_format
from .api import ApiError, STOP_IDS
from .content_tokens import ContentEncoder, MODES
from .template import ChatTemplate, effort_option
from .thinking import END as THINK_END_TAG
from .vision import HY4_VISION, QWEN_VISION, expand_pads

SHARED_SENTINEL = "\u2063crucible-shared-prefix\u2063"

class ModelTokenizer:
    def __init__(self, checkpoint, content_special_tokens="text"):
        """content_special_tokens: "text" encodes special-token strings in client content as text (RA-8);
        "parse" keeps the old rule, where they become control tokens."""
        if content_special_tokens not in MODES:
            raise ValueError("content_special_tokens must be text or parse.")
        self.qwen4 = qwen4_format.is_qwen4(checkpoint)
        if self.qwen4:
            self.hy4 = False
            self.qwen4_tokenizer = qwen4_format.load_qwen4_tokenizer(checkpoint)
            self.qwen4_encoder = qwen4_format.Qwen4ChatEncoder(self.qwen4_tokenizer)
            self.tokenizer = self.qwen4_tokenizer._hf_full or self.qwen4_tokenizer
            self.tokenizer_path = self.qwen4_tokenizer.tokenizer_path
            self.template = qwen4_format.Qwen4ChatTemplate(self.qwen4_encoder)
            self.decode_stream = None
            self.stop_ids = qwen4_format.STOP_IDS
            self.think_end_id = qwen4_format.SPECIAL_IDS[qwen4_format.THINK_CLOSE]
            self.content = None
            self.turn_start = qwen4_format.IM_START
            self.vision = QWEN_VISION
            return
        from tokenizers import Tokenizer
        from tokenizers.decoders import DecodeStream
        path = Path(checkpoint) / "tokenizer.json"
        self.tokenizer_path = path
        self.tokenizer = Tokenizer.from_file(str(path))
        self.template = ChatTemplate(checkpoint)
        self.decode_stream = DecodeStream
        self.hy4 = self.template.hy4
        self.stop_ids = hy4_format.STOP_IDS if self.hy4 else STOP_IDS
        # Only this token ends the reasoning (thinking.ThinkSplitter): a quoted end tag in plain pieces stays reasoning.
        self.think_end_id = self.tokenizer.token_to_id(hy4_format.THINK_END if self.hy4 else THINK_END_TAG)
        self.content = (ContentEncoder(self.tokenizer, path, self.stop_ids) if content_special_tokens == "text"
                        else None)
        self.turn_start = hy4_format.TURN_START if self.hy4 else "<|im_start|>"
        self.vision = HY4_VISION if self.hy4 else QWEN_VISION
        expected = hy4_format.SPECIAL_IDS if self.hy4 else {"<|im_end|>": 248046, "<|endoftext|>": 248044,
                                                            "<tool_call>": 248058, "</tool_call>": 248059}
        for token, token_id in expected.items():
            if self.tokenizer.token_to_id(token) != token_id:
                raise ValueError(f"The checkpoint has an unexpected special-token ID for {token}.")

    def _qwen4_segments(self, request, add_generation_prompt=True, messages=None):
        messages = request.messages if messages is None else messages
        rendered = getattr(request, "render_tools", None)
        tools = request.tools if rendered is None else rendered
        prepared, available = qwen4_format.prepare_chat_inputs(messages, tools, request.tool_choice)
        effort = qwen4_format.template_effort(
            request.enable_thinking,
            getattr(request, "effort_word", None),
            level=getattr(request, "reasoning_effort", None),
        )
        preserve = getattr(request, "preserve_thinking", None)
        return self.qwen4_encoder.encode(
            prepared,
            available,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=effort,
            preserve_thinking=preserve,
        )

    def encode_chat(self, request, add_generation_prompt=True, messages=None):
        """Encode a chat request directly through Qwen4ChatEncoder segments when on Qwen4."""
        if getattr(self, "qwen4", False):
            return self.qwen4_encoder.to_tokens(self._qwen4_segments(request, add_generation_prompt, messages))
        return self.encode_prompt(*self.render_prompt(request, add_generation_prompt, messages))

    def render_prompt(self, request, add_generation_prompt=True, messages=None):
        """(rendered text, {sentinel: special-token string}). The table is empty, and the text is the old render,
        unless client content holds a special-token string (RA-8)."""
        if getattr(self, "qwen4", False):
            segs = self._qwen4_segments(request, add_generation_prompt=add_generation_prompt, messages=messages)
            return "".join(s.text for s in segs), {}
        messages = request.messages if messages is None else messages
        rendered = getattr(request, "render_tools", None)
        tools, restore = (request.tools if rendered is None else rendered), {}
        if getattr(self, "content", None) is not None:
            (messages, tools), restore = self.content.escape(messages, tools)
        preserve = getattr(request, "preserve_thinking", None)
        options = {} if preserve is None else dict(preserve_thinking=preserve)
        options |= effort_option(request)
        return self.template.render(messages, request.enable_thinking, request.reasoning_effort, tools,
                                    request.tool_choice, add_generation_prompt=add_generation_prompt,
                                    **options), restore

    def render_chat(self, request, add_generation_prompt=True):
        return self.render_prompt(request, add_generation_prompt)[0]

    def encode_prompt(self, text, restore=None):
        if getattr(self, "qwen4", False):
            return self.qwen4_tokenizer.tokenize_segment(text, allow_special=True)
        # The text mode encodes the pieces between added tokens in one parallel encode_batch: the same IDs as one
        # encode, and about 17 ms instead of 160 ms for a 128K prompt on the test machine.
        if getattr(self, "content", None) is None:
            return self.tokenizer.encode(text, add_special_tokens=False).ids
        return self.content.encode(text, restore)

    def encode(self, request):
        # A completion prompt is raw model input, so its special-token strings stay control tokens.
        if getattr(self, "qwen4", False):
            try:
                if request.kind == "chat":
                    return self.encode_chat(request, add_generation_prompt=True)
                if isinstance(request.prompt, tuple):
                    return list(request.prompt)
                return self.qwen4_tokenizer.tokenize_segment(request.prompt, allow_special=True)
            except ApiError:
                raise
            except Exception as error:
                raise ApiError("The prompt could not be tokenized.", "messages" if request.kind == "chat" else "prompt") from error
        restore = None
        if request.kind == "chat":
            text, restore = self.render_prompt(request)
        elif isinstance(request.prompt, tuple):
            return list(request.prompt)
        else:
            text = request.prompt
        try:
            return self.encode_prompt(text, restore)
        except Exception as error:
            raise ApiError("The prompt could not be tokenized.", "messages" if request.kind == "chat" else "prompt") from error

    def encode_images(self, request):
        """(IDs with each image placeholder expanded, first-token offset of each image)."""
        return expand_pads(self.encode(request), request.images, getattr(self, "vision", QWEN_VISION))

    def cache_prefix_tokens(self, request, ids):
        if request.kind != "chat":
            return 0
        if getattr(self, "qwen4", False):
            prefix = self.encode_chat(request, add_generation_prompt=False)
        else:
            prefix = self.encode_prompt(*self.render_prompt(request, add_generation_prompt=False))
        images = getattr(request, "images", ())
        if images:
            prefix = expand_pads(prefix, images, getattr(self, "vision", QWEN_VISION))[0]
        # Tokenizer merges at the suffix boundary can invalidate a text prefix.
        return len(prefix) if ids[:len(prefix)] == prefix else 0

    def shared_prefix_tokens(self, request, ids):
        """Token count of the system-and-tools block that sessions with the same setup share."""
        if request.kind != "chat":
            return 0
        system = request.messages[:1] if request.messages and request.messages[0]["role"] == "system" else ()
        # The template needs a user turn. A sentinel turn marks where the shared block ends.
        sentinel = dict(role="user", content=SHARED_SENTINEL)
        if getattr(self, "qwen4", False):
            try:
                segs = self._qwen4_segments(request, add_generation_prompt=False, messages=system + (sentinel,))
            except ApiError:
                return 0
            sentinel_idx = next((i for i, s in enumerate(segs) if SHARED_SENTINEL in s.text), -1)
            if sentinel_idx <= 0:
                return 0
            # Back up to the <|im_start|>user\n segment opening the sentinel turn.
            cut = sentinel_idx - 1
            while cut > 0 and not segs[cut].text.startswith(qwen4_format.IM_START):
                cut -= 1
            if cut <= 0:
                return 0
            prefix = self.qwen4_encoder.to_tokens(segs[:cut])
            return len(prefix) if ids[:len(prefix)] == prefix else 0
        try:
            text, restore = self.render_prompt(request, add_generation_prompt=False, messages=system + (sentinel,))
        except ApiError:
            return 0  # The shared frontier is an optimization; a template that rejects the sentinel turn skips it.
        end = text.rfind(getattr(self, "turn_start", "<|im_start|>"), 0, max(text.find(SHARED_SENTINEL), 0))
        if end <= 0:
            return 0
        prefix = self.encode_prompt(text[:end], restore)
        # Only an exact token prefix of this prompt is useful; the engine also matches cached tokens.
        return len(prefix) if ids[:len(prefix)] == prefix else 0

    def prefix_marks(self, request, ids, system_end=0):
        """Privacy-safe hashes and token ends of the reasoning line and tools block (server/prefix_marks.py)."""
        from .prefix_marks import prefix_marks
        return prefix_marks(self, request, ids, system_end)

    def think_close_ids(self):
        """The forced close of a think block (see think_budget), tokenized once."""
        if not hasattr(self, "_think_close"):
            from .think_budget import close_ids
            if getattr(self, "qwen4", False):
                self._think_close = close_ids(self.qwen4_tokenizer, end_tag=qwen4_format.THINK_CLOSE, before="", after="")
            else:
                hy4 = dict(end_tag=hy4_format.THINK_END, before="", after="") if getattr(self, "hy4", False) else {}
                self._think_close = close_ids(self.tokenizer, **hy4)
        return self._think_close

    def closed_think_ids(self, reasoning, ids=()):
        """The reasoning and forced close as the next turn renders them.

        The template trims reasoning_content and writes "\\n</think>\\n\\n" after it. The tokenizer can split that
        text in another way than the model did (":" "<" against ":<", or a cut after a newline that joins the close's
        "\\n\\n"), and then the next prompt leaves the replay tail inside the reasoning. `ids` are the generated
        IDs so far: an added token that the model wrote in its reasoning keeps its ID, as on the next turn.
        """
        if getattr(self, "qwen4", False):
            # Qwen4 uses compact <think>{reasoning.strip()}</think> with allow_special=False on reasoning data.
            body = self.qwen4_tokenizer.tokenize_segment(reasoning.strip(), allow_special=False)
            return tuple(body) + (qwen4_format.SPECIAL_IDS[qwen4_format.THINK_CLOSE],)
        from .think_budget import THINK_END
        # Hy4-flash renders <think>reasoning</think>answer: no newline before or after the end tag.
        hy4 = getattr(self, "hy4", False)
        end_tag, newline, after = (hy4_format.THINK_END, "", "") if hy4 else (THINK_END, "\n", "\n\n")
        text, content = reasoning.strip(), getattr(self, "content", None)
        if content is not None and content.has_special(text):
            # RA-8: other special-token strings in the reasoning are text, as on the next turn.
            body = content.encode_text(text + newline, content.generated_strings(self.decode, ids, text) if ids else
                                       frozenset())
        else:
            body = self.tokenizer.encode(text + newline, add_special_tokens=False).ids
        close = self.tokenizer.encode(after, add_special_tokens=False).ids if after else []
        return tuple(body) + (self.tokenizer.token_to_id(end_tag),) + tuple(close)

    def end_of_turn_text_ids(self, token_id):
        """The string of an end-of-turn token ("<|im_end|>") as plain characters, for the end-of-turn guard
        (http.keep_end_of_turn). The text mode encodes that string so when a client sends it back in its history."""
        cache = self.__dict__.setdefault("_end_of_turn_text", {})
        if token_id not in cache:
            if getattr(self, "qwen4", False):
                name = self.qwen4_tokenizer.id_to_token(token_id)
                cache[token_id] = tuple(self.qwen4_tokenizer.tokenize_segment(name, allow_special=False))
            else:
                content = getattr(self, "content", None) or ContentEncoder(self.tokenizer, self.tokenizer_path)
                name = self.tokenizer.id_to_token(token_id)
                cache[token_id] = tuple(content.text_tokenizer().encode(name, add_special_tokens=False).ids)
        return cache[token_id]

    def remember_output(self, ids, message):
        """Text mode: remember which special-token strings of the returned answer and reasoning the model wrote as
        added tokens, so the next turn that sends the same text back keeps their IDs and its replay tail."""
        content = getattr(self, "content", None)
        if content is None:
            return
        from .content_tokens import REPLAY_FIELDS
        for field in REPLAY_FIELDS:
            text = message.get(field)
            if isinstance(text, str) and content.has_special(text):
                # Also with nothing kept: a later generation of the same text with added tokens is then ambiguous.
                content.remember(text, content.generated_strings(self.decode, ids, text))

    def stream(self):
        if getattr(self, "qwen4", False):
            return self.qwen4_tokenizer.stream()
        return self.decode_stream(skip_special_tokens=False)

    def step(self, stream, token_id):
        if token_id in getattr(self, "stop_ids", STOP_IDS):
            return ""
        if getattr(self, "qwen4", False):
            return self.qwen4_tokenizer.step(stream, token_id)
        return stream.step(self.tokenizer, token_id) or ""

    def decode(self, ids):
        stop = getattr(self, "stop_ids", STOP_IDS)
        filtered = [token for token in ids if token not in stop]
        if getattr(self, "qwen4", False):
            return self.qwen4_tokenizer.decode(filtered, skip_special_tokens=False)
        return self.tokenizer.decode(filtered, skip_special_tokens=False)
