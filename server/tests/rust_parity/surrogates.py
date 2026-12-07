"""Request bodies with lone UTF-16 surrogates, and one run of such a body (the Python server or, under the plugin, the
Rust binary). surrogate_diff.py compares the two runs; test_surrogate_parity.py runs a small seeded set."""
import copy
import json
import random
import re

from server.tests.serve_fixtures import PiecesTokenizer, ScriptBackend, invoke, token_events

# The lone surrogates and the sequences that json.loads keeps as lone surrogates: high, low, a reversed pair, two
# highs, a high before a letter, a high at the end of a valid pair.
KINDS = ("\ud800", "\udbff", "\udc00", "\udfff", "\udc00\ud800", "\ud800\ud800", "\ud83dx", "\ud83d\ude00\ud83d")

PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
         "/tokenize", "/apply-template")


def places(value, path=()):
    """Every place of a JSON value where text can be: ("key", path to the dict, key) and ("value", path)."""
    if isinstance(value, dict):
        yield ("add", path, None)
        for key, item in value.items():
            yield ("key", path, key)
            yield from places(item, path + (key,))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from places(item, path + (index,))
    elif isinstance(value, str):
        yield ("value", path, None)
    elif path:
        yield ("replace", path, None)


def at(value, path):
    for step in path:
        value = value[step]
    return value


def put(text, surrogate, where):
    if where == "only":
        return surrogate
    if where == "start":
        return surrogate + text
    if where == "middle":
        half = len(text) // 2
        return text[:half] + surrogate + text[half:]
    return text + surrogate


def inject(body, place, surrogate, where):
    """A copy of body with the surrogate at place (where: only, start, middle or end of the text)."""
    body = copy.deepcopy(body)  # not a JSON round trip: it would join a high and a low surrogate into one character
    kind, path, key = place
    if kind == "add":
        target = at(body, path)
        target[put("", surrogate, where) or surrogate] = "x"
        return body
    if kind == "key":
        target = at(body, path)
        items = list(target.items())
        target.clear()
        for name, item in items:
            target[put(name, surrogate, where) if name == key else name] = item
        return body
    if not path:
        return put(body, surrogate, where) if kind == "value" else surrogate
    parent, last = at(body, path[:-1]), path[-1]
    if kind == "value":
        parent[last] = put(parent[last], surrogate, where)
    else:
        parent[last] = surrogate
    return body


# The body encodings that json.loads(bytes) reads ("surrogatepass": raw surrogates too).
ENCODINGS = ("escape", "escape", "escape", "upper", "utf-8", "utf-8-bom", "utf-16-le", "utf-16-be", "utf-16-bom",
             "utf-32-le")
# Characters of the first blocks that a Rust stand-in can take (crucible_chat::surrogates::candidates): a body that
# holds one must still read as Python reads it.
BLOCK_CHARACTERS = ("\U000DF800", "\U000DFC00", "\U000DF000", "\U000DFFFF", "\U000FF800")
TOKENIZERS = ("pieces", "pieces", "echo")
# The backends: the plain one, and one whose engine has structured output (constraint_ready, http.py).
BACKENDS = ("plain", "plain", "structured")
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
# Bodies whose reply echoes request text (responses_api echo_format, echo_tools), added to the recorded corpus.
ECHO_BODIES = (
    ("/v1/responses", {"model": "crucible", "input": "Q", "max_output_tokens": 8, "metadata": {"k": "v"}, "user": "u",
                       "safety_identifier": "s", "prompt_cache_key": "p", "service_tier": "auto", "store": False,
                       "truncation": "disabled", "include": ["reasoning.encrypted_content"],
                       "text": {"format": {"type": "json_schema", "name": "n", "description": "d", "schema": SCHEMA,
                                           "strict": True}}}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Q"}], "max_tokens": 8,
                              "response_format": {"type": "json_schema", "json_schema": {
                                  "name": "n", "description": "d", "schema": SCHEMA, "strict": True}}}),
    ("/v1/messages", {"model": "crucible", "max_tokens": 8, "messages": [{"role": "user", "content": "Q"}],
                      "metadata": {"user_id": "u"}, "service_tier": "auto",
                      "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}),
)
# The Service options of a case: the default, and the lenient mode (lenient.py sorts and logs the unknown fields).
OPTIONS = ({}, {}, {}, {"lenient_fields": True})


def cases(bodies, seed, count):
    """count seeded cases (path, body, encoding, tokenizer, service options): one to three surrogates at random places of the given
    (path, body) pairs, at times with a character of a stand-in block in the same body."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        path, body = rng.choice(bodies)
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            options = list(places(body))
            # Mostly text values: a renamed key or a replaced value mostly gives the same early refusal.
            weighted = [place for place in options if place[0] == "value"] * 6 + options
            if not weighted:
                break
            body = inject(body, rng.choice(weighted), rng.choice(KINDS), rng.choice(("only", "start", "middle", "end")))
        if rng.random() < 0.15:
            texts = [place for place in places(body) if place[0] == "value"]
            if texts:
                body = inject(body, rng.choice(texts), rng.choice(BLOCK_CHARACTERS), rng.choice(("start", "end")))
        options = dict(rng.choice(OPTIONS), backend=rng.choice(BACKENDS))
        out.append((path, body, rng.choice(ENCODINGS), rng.choice(TOKENIZERS), options))
    return out


def encode(body, encoding="escape"):
    """The request bytes of body: JSON escapes (json.dumps) or the raw text in an encoding that json.loads detects."""
    if encoding in ("escape", "upper"):
        raw = json.dumps(body)
        if encoding == "upper":
            raw = re.sub(r"\\u(d[89a-f][0-9a-f]{2})", lambda m: "\\u" + m.group(1).upper(), raw)
        return raw.encode()
    text = json.dumps(body, ensure_ascii=False)
    if encoding == "utf-8-bom":
        return b"\xef\xbb\xbf" + text.encode("utf-8", "surrogatepass")
    if encoding == "utf-16-bom":
        return text.encode("utf-16", "surrogatepass")
    return text.encode(encoding, "surrogatepass")


class EchoTokenizer(PiecesTokenizer):
    """A tokenizer whose IDs come from the request text, so a surrogate must reach it as Python's str holds it."""

    def encode(self, request):
        text = request.prompt if isinstance(request.prompt, str) else json.dumps(request.messages)
        return [ord(c) % 4096 for c in text[:6]] + [10]

    def render_chat(self, request):
        """/apply-template: the text of the messages, surrogates included (they come back over the RPC)."""
        return json.dumps(list(request.messages), ensure_ascii=False)


# The fields that change per run: ids, times, and the random seed of a request without one (api.py secrets.randbits).
VOLATILE = re.compile(rb'("(?:id|item_id|created|created_at|request_id|system_fingerprint|seed)": )("[^"]*"|[0-9.]+)')


def run(path, raw, pieces=("hi",), tokenizer="pieces", options=None):
    """One request: the statuses, the headers, the reply bytes and the crucible_* log lines."""
    import server.metrics as metrics
    lines = []
    original = metrics.emit
    metrics.emit = lines.append
    kind = EchoTokenizer if tokenizer == "echo" else PiecesTokenizer
    options = dict(options or {})
    backend = ScriptBackend(token_events(list(pieces)))
    if options.pop("backend", "plain") == "structured":
        backend.constraint_ready = True
    try:
        response = invoke(backend, kind(list(pieces)), path=path, raw=raw, service_options=options)
    finally:
        metrics.emit = original
    body = VOLATILE.sub(lambda m: m.group(1) + b'"*"', response.body)
    lines = [VOLATILE.sub(lambda m: m.group(1) + b'"*"', line.encode("utf-8", "backslashreplace")).decode()
             for line in lines]
    headers = dict(response.headers)
    if headers.get("Content-Length") == str(len(response.body)):
        headers["Content-Length"] = "*"  # the length of a body with a random seed differs; the body is compared
    return {"statuses": response.statuses, "headers": headers, "body": body.decode("latin-1"),
            "lines": lines}
