"""Probe the three public wire formats and the real thinking guard."""
import json
from statistics import median

from tools.qualification.meter import Meter
from tools.qualification.perf import record
from tools.qualification.runtime import GUARD, NO_THINKING_CLOSE_IDS
from tools.qualification.wire import CHAT, bounded, require

QUESTION = "Reply with the word OK only."
MESSAGES = "/v1/messages"
RESPONSES = "/v1/responses"


def guard(run, switch):
    # Exact mode forces the guard off. Verify the effective switch at startup.
    with run.server("guard-" + switch, exact=False, guard=switch) as c:
        messages = [dict(role="user", content="Prove that the sum of the first n odd integers is n squared. "
                         "Give five different proofs and explain every step.")]
        cap = max(96, run.args.decode_tokens)
        c.chat(messages, 8, thinking=True)
        rows, sensors = [], []
        for _ in range(run.args.runs):
            with Meter(run.pid) as meter:
                row = c.chat(messages, cap, thinking=True)
            require(len(row["ids"]) == cap, "The guard sample stopped early")
            rows.append(row)
            sensors.append(meter.summary())
        rate = median(r["decode_tok_s"] for r in rows)
        run.guard[switch] = rate
        record(run, "guard." + switch, rows, sensors, decode_tok_s=rate)


def guard_check(run):
    if run.family in NO_THINKING_CLOSE_IDS:
        run.note(GUARD, "Switch control only: the tokenizer supplies no thinking close IDs.")
    for switch in ("off", "on"):
        with run.test("thinking guard " + switch, GUARD):
            guard(run, switch)
    with run.test("guard overhead", GUARD):
        on, off = run.guard["on"], run.guard["off"]
        run.metrics["guard.overhead_pct"] = 100*(1 - on/off)
        require(on >= .97*off, f"Guard overhead exceeds 3%: {on:.2f} vs {off:.2f} tok/s")


def normal_body(model, path, stream):
    req = dict(model=model, stream=stream, temperature=0)
    if path == RESPONSES:
        return dict(req, input=QUESTION, reasoning={"effort": "none"}, max_output_tokens=48)
    req.update(messages=[dict(role="user", content=QUESTION)], max_tokens=48)
    if path == MESSAGES:
        return dict(req, thinking={"type": "disabled"})
    if stream:
        req["stream_options"] = {"include_usage": True}
    return dict(req, enable_thinking=False)


def stream_reply(reply, path):
    usage, text, done, finish = {}, [], False, None
    for line in reply:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            require(path == CHAT, "Unexpected terminator")
            require(finish in ("stop", "length"), "Missing chat finish reason")
            done = True
            break
        event = json.loads(data)
        require(not event.get("error"), "Stream error")
        kind = event.get("type")
        if path == RESPONSES and kind == "response.completed":
            return event["response"]
        if path == MESSAGES:
            usage.update(event.get("message", {}).get("usage", {}))
            text.append(event.get("delta", {}).get("text", ""))
            require(event.get("content_block", {}).get("type") != "tool_use", "Unexpected tool use")
            done = kind == "message_stop"
        for choice in event.get("choices", []):
            require(finish is None, "Extra choice after finish")
            finish = choice.get("finish_reason")
            delta = choice["delta"]
            require(not delta.get("tool_calls"), "Unexpected tool call")
            text.append(delta.get("content") or "")
        usage.update(event.get("usage") or {})
    require(done and "".join(text).strip(), "Incomplete or empty reply")
    return dict(usage=usage)


def check_message(path, result):
    if path == CHAT:
        msg = result["choices"][0]["message"]
        require(msg.get("content") and not msg.get("tool_calls"), "Expected ordinary assistant text")
    elif path == MESSAGES:
        parts = result["content"]
        require(any(p.get("text") for p in parts) and all(p["type"] != "tool_use" for p in parts), "Bad reply")
    else:
        parts = result["output"]
        require(all(p["type"] != "function_call" for p in parts) and
                any(k.get("text") for p in parts for k in p.get("content", [])), "Bad response output")


def ordinary(run, path, stream):
    rid = f"normal-{path.split('/')[-1]}-{int(stream)}"
    body = normal_body(run.model, path, stream)
    with run.client.open(path, body, rid=rid) as (resp, start):
        result = stream_reply(bounded(resp, start + run.client.timeout), path) if stream else json.load(resp)
    if not stream or path == RESPONSES:
        check_message(path, result)
    usage = result["usage"]
    inp = usage.get("input_tokens", usage.get("prompt_tokens", 0)) + usage.get("cache_read_input_tokens", 0)
    out = usage.get("output_tokens", usage.get("completion_tokens", 0))
    require(type(inp) is int and type(out) is int and inp > 0 and 0 < out <= 48, "Invalid usage counts")
    for fields in (usage, usage.get("completion_tokens_details", {}), usage.get("output_tokens_details", {})):
        require(not fields.get("tool_tokens"), "Spurious tool tokens")
    # Some protocols omit token classes. Check the server's turn log for this exact request.
    logged = []
    for line in run.log.read_text(errors="replace").splitlines():
        if line.startswith("crucible_turn ") and rid in line:
            turn = json.loads(line.split(" ", 1)[1])
            if turn.get("client_request_id") == rid and "tool_tokens" in turn:
                logged.append(turn["tool_tokens"])
    require(logged and all(type(n) is int for n in logged), "Missing tool token accounting")
    require(not any(logged), "The server counted tool tokens on an ordinary turn")
    run.row["usage"][rid] = dict(input_tokens=inp, output_tokens=out, tool_tokens=logged)


def structured(run, tool):
    c = run.client
    body = normal_body(c.model, CHAT, False)
    body["max_tokens"] = 128
    if tool:
        params = dict(type="object", properties={"value": {"type": "integer"}}, required=["value"],
                      additionalProperties=False)
        body.update(tools=[dict(type="function", function=dict(name="echo", parameters=params))],
                    tool_choice=dict(type="function", function=dict(name="echo")))
        body["messages"][0]["content"] = "Call echo with the integer value 7."
    else:
        body.update(response_format={"type": "json_object"})
        body["messages"][0]["content"] = 'Return this JSON object: {"ok":true}'
    if not tool and not run.structured:
        error = c.json(CHAT, body, expected=400)["error"]
        require(error["code"] == "constraint_unsupported", "Unexpected structured output refusal")
        run.note(GUARD, "The server returned constraint_unsupported. The plain JSON check used the prompt only.")
        body.pop("response_format")
    result = c.json(CHAT, body)
    require(not result["usage"].get("tool_call_fallback"), "Tool grammar fallback")
    msg = result["choices"][0]["message"]
    if tool:
        call, = msg["tool_calls"]
        fn = call["function"]
        require(fn["name"] == "echo" and json.loads(fn["arguments"]) == {"value": 7}, "Invalid tool call")
    else:
        require(isinstance(json.loads(msg["content"]), dict), "Expected a JSON object")


def protocols(run):
    for path in (CHAT, MESSAGES, RESPONSES):
        for stream in (False, True):
            with run.test(f"{path} stream={stream}", GUARD):
                ordinary(run, path, stream)
    with run.test("JSON object", GUARD):
        structured(run, False)
    with run.test("tool syntax", GUARD):
        structured(run, True)
