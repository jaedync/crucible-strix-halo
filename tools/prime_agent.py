"""Run and grade multi-turn BFCL episodes against the pinned simulators. See docs/PRIME_EVAL.md.

Each model step replays the whole call history inside the prime_grade sandbox. A replay has no state on the
host, so a resumed run and a later score see the same tool results. The harness never imports the simulators.
"""

import json

import prime_grade as grade

STEP_LIMIT = 20
MORE_TOOLS = "I have updated some more functions you can choose from. What about now?"
LIMITS = {"cpu": 10, "memory": 1 << 30, "output": 4 << 20}
OUTPUT_SHOWN = 32_000

# This program runs inside the sandbox. It reads one JSON job and prints one JSON result.
SIMULATOR = r"""
import copy, json, sys, types
from datetime import datetime

job = json.load(sys.stdin)

class Empty(types.ModuleType):
    # The long-context tables and mpmath are not needed: no selected episode uses them.
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return {}

class Frozen(datetime):
    @classmethod
    def today(cls):
        return cls(2026, 1, 1)

prefix = 'bfcl_eval.eval_checker.multi_turn_eval.func_source_code'
parts = prefix.split('.')
for i in range(len(parts)):
    name = '.'.join(parts[:i + 1])
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = []
sys.modules[prefix + '.long_context'] = Empty('long_context')
sys.modules['mpmath'] = Empty('mpmath')
sys.modules['subprocess'] = Empty('subprocess')  # imported by the file simulator, never used

classes = {}
for name, source in job['modules'].items():
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, name + '.py', 'exec'), module.__dict__)
    if module.__dict__.get('datetime') is datetime:
        module.datetime = Frozen
    classes[name] = module.__dict__[name]

def play(turns):
    instances = {}
    for name in classes:
        instance = instances[name] = classes[name]()
        if hasattr(instance, '_load_scenario'):
            instance._load_scenario(copy.deepcopy(job['config'].get(name, {})), long_context=False)
    for calls, offered in zip(turns, job['offered']):
        results = []
        for call in calls:
            owner = next((x for x in instances.values() if call['name'] in job['methods'].get(type(x).__name__, ())), None)
            try:
                if owner is None or call['name'] not in offered:
                    raise NameError("name '%s' is not defined" % call['name'])
                value = getattr(owner, call['name'])(*call.get('args', []), **call['kwargs'])
                if isinstance(value, dict):
                    try:
                        value = json.dumps(value)
                    except (TypeError, ValueError):
                        value = str(value)
                results.append(str(value))
            except Exception as exc:
                results.append('Error during execution: ' + str(exc))
        yield results, instances

def public(instance):
    return {k: v for k, v in vars(instance).items() if not k.startswith('_')}

def judge():
    # The state must match after each turn that has reference calls. The results of the reference calls must
    # all occur in the model results so far, in any order. One result answers one reference call, so a turn
    # that asks for the same result again needs it again.
    seen = []
    for expected, (got, mine), (want, ref) in zip(job['gold'], play(job['turns']), play(job['gold'])):
        seen += got
        if not expected:
            continue
        if not got or any(public(mine[k]) != public(ref[k]) for k in ref):
            return False
        for item in want:
            if item not in seen:
                return False
            seen.remove(item)
    return len(job['turns']) == len(job['gold'])

if job['mode'] == 'judge':
    out = judge()
else:
    out = [results for results, _ in play(job['turns'])]
print(json.dumps(out))
"""


class SimulatorStopped(RuntimeError):
    """The model calls used up the simulator limits. This is a model outcome, not a harness fault."""


def offers(task):
    """Return the names of the functions that the model can call in each turn."""
    names, result = {t["function"]["name"] for t in task["tools"]}, []
    for turn in task["turns"]:
        names = names | {t["function"]["name"] for t in turn.get("tools", [])}
        result.append(sorted(names))
    return result


def simulate(task, mode, turns):
    job = {
        "mode": mode,
        "turns": turns,
        "gold": task["gold"],
        "config": task["config"],
        "modules": task["modules"],
        "methods": task["methods"],
        "offered": offers(task),
    }
    done, output = grade.sandbox(SIMULATOR, json.dumps(job), timeout=30, limits=LIMITS)
    if not done:
        raise SimulatorStopped(f"The simulator stopped: {task['id']}")
    return json.loads(output)


def decode(call):
    """Return the call for the simulator, or None when the arguments are not one strict JSON object."""
    try:
        args = json.loads(call["function"]["arguments"], object_pairs_hook=grade.unique)
        # Python also reads NaN, 1e309 and lone surrogates. A receipt cannot store them.
        json.dumps(args, allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, RecursionError):
        return None
    if call["type"] != "function" or not isinstance(args, dict):
        return None
    return {"name": call["function"]["name"], "kwargs": args}


def thoughts(raw):
    choices = [c for event in raw for c in event.get("choices") or []]
    deltas = [c.get("delta", c.get("message", {})) for c in choices]
    return "".join(d.get("reasoning_content") or d.get("reasoning") or "" for d in deltas)


def total(steps, field):
    values = [s[field] for s in steps]
    return None if any(v is None for v in values) else sum(values)


def episode(task, send):
    """Drive one episode. send(messages, tools) returns (raw, first token time, wall time, parsed reply)."""
    messages, offered = [], list(task["tools"])
    turns, steps, raws, reply = [], [], [], {}
    ended = None
    for turn in task["turns"]:
        offered = offered + turn.get("tools", [])
        messages.append({"role": "user", "content": turn["content"]})
        turns.append([])
        for _ in range(STEP_LIMIT):
            raw, first, wall, reply = send(messages, offered)
            raws.append(raw)
            steps.append(dict(reply, ttft_s=first, wall_s=wall))
            if reply["finish_reason"] not in ("stop", "tool_calls"):
                ended = reply["finish_reason"]
                break
            calls = [decode(c) for c in reply["tool_calls"]]
            if None in calls:
                ended = "invalid_tool_call"
                break
            message = {"role": "assistant", "content": reply["content"]}
            if thought := thoughts(raw):
                message["reasoning_content"] = thought
            if not calls:
                messages.append(message)
                break
            start = len(turns[-1])
            turns[-1].extend(calls)
            try:
                results = simulate(task, "play", turns)[-1][start:]
            except SimulatorStopped:
                ended = "simulator_limit"
                break
            # Nine alphanumeric characters satisfy the strictest chat template.
            serial = sum(map(len, turns)) - len(calls)
            ids = [f"call{serial + i:05d}" for i in range(len(calls))]
            message["tool_calls"] = [dict(c, id=k) for c, k in zip(reply["tool_calls"], ids, strict=True)]
            messages.append(message)
            for key, result in zip(ids, results, strict=True):
                messages.append({"role": "tool", "tool_call_id": key, "content": result[:OUTPUT_SHOWN]})
        else:
            ended = "step_limit"
        if ended:
            break
    fields = ("prompt_tokens", "completion_tokens", "total_tokens", "thinking_tokens", "output_tokens")
    return dict(
        {k: total(steps, k) for k in fields},
        raw=raws,
        ttft_s=steps[0]["ttft_s"],
        wall_s=sum(s["wall_s"] for s in steps),
        finish_reason=ended or "stop",
        content=reply["content"],
        tool_calls=[],
        turns=turns,
        steps=len(steps),
    )


def verify(task, receipt):
    if receipt["finish_reason"] != "stop" or len(receipt["turns"]) != len(task["gold"]):
        return False
    try:
        return simulate(task, "judge", receipt["turns"])
    except SimulatorStopped:
        return False
