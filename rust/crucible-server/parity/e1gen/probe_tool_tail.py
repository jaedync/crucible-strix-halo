"""The Python lines of tool_tail.extend with a fake tokenizer and backend (the inputs of tests/e1_tool_tail.rs)."""
import json, queue, threading, time
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 4)))
from types import SimpleNamespace
from server import tool_tail
from server.api import ApiError, validate_request

body = {"messages": [{"role": "user", "content": "Edit a.py"}], "max_tokens": 16, "seed": 42}
request = validate_request(body, "chat", "crucible")
message = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "edit", "arguments": '{"path": "a.py"}'}}]}
prompt, output = [1, 2, 3], [4, 5, 6]
seen = []
tok = SimpleNamespace(render_prompt=lambda r, add_generation_prompt: (seen.append(r) or "text", None), encode_prompt=lambda text, x: [1, 2, 3, 4, 9, 10])
print("extension:", tool_tail.extension(tok, request, prompt, output, message))
print("following messages:", json.dumps(seen[0].messages))
lines = []
tool_tail.metrics.emit = lines.append
def refuse(*a, **k):
    raise ApiError("The batch request queue is full. Try again later.", status=503)
svc = SimpleNamespace(tokenizer=tok, backend=SimpleNamespace(submit=refuse), tail_extensions=tool_tail.Pending())
print(tool_tail.extend(svc, request, prompt, output, message), lines)
def fault(*a, **k):
    raise RuntimeError("x")
lines.clear()
svc = SimpleNamespace(tokenizer=SimpleNamespace(render_prompt=fault, encode_prompt=fault), backend=SimpleNamespace(submit=fault), tail_extensions=tool_tail.Pending())
print(tool_tail.extend(svc, request, prompt, output, message), lines)
lines.clear()
svc = SimpleNamespace(tokenizer=tok, backend=SimpleNamespace(submit=fault), tail_extensions=tool_tail.Pending())
print(tool_tail.extend(svc, request, prompt, output, message), lines)
# the job request
got = []
def submit(ids, r, **o):
    got.append((ids, r, o))
    q = queue.Queue(); q.put(dict(event="done", cached_tokens=90))
    return SimpleNamespace(events=q, cancelled=threading.Event())
lines.clear()
svc = SimpleNamespace(tokenizer=tok, backend=SimpleNamespace(submit=submit), tail_extensions=tool_tail.Pending())
tool_tail.extend(svc, request.__class__(**{**request.__dict__, "temperature": 0.7, "stop": ("x",), "stream": True}), prompt, output, message)
time.sleep(0.3)
ids, r, o = got[0]
print(ids, r.max_tokens, r.temperature, r.stop, r.stream, r.top_logprobs, r.rope_clamped_from, o, lines)
