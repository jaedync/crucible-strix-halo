"""Offline replay of the two greedy responses per behavior task.

Task IDs are local to the scope. Full uses tools 0..7, patches 8..15 and
recall 16..23. Smoke uses the first two tools and first two patches as 0..3.
Validate capture receipts before grading their decoded strings.
"""
import json
import random
import subprocess
from typing import Callable, NamedTuple


SEED = 20261227
TOKEN_CAPS = (256, 768, 64)
# The short answer formats also admit a conservative, independent UTF-8 byte bound.
BYTE_CAPS = TOKEN_CAPS
DRAFT = "https://json-schema.org/draft/2020-12/schema"
TOOL_SCHEMAS = tuple(
    {"$schema": DRAFT, "type": "object", "const": {"name": name, "arguments": args}}
    for name, args in (
        ("read_bin", {"aisle": "C-12", "slot": 1}),
        ("reserve", {"item": "bolt", "units": 3, "expedite": False}),
        ("route", {"stops": ["Z03", "N09"], "return": True}),
        ("set_limits", {"sensor": "M4", "limits": {"min": -5, "max": 12}}),
        ("label", {"title": 'Café "Nord"', "copies": 2}),
        ("move", {"source": "B01", "dest": "B11", "lots": [7, 13]}),
        ("weigh", {"scale": 0, "tare": False}),
        ("close", {"case": "R-017", "reason": None}),
    )
)


def _fixture(cases, index):
    if type(index) is not int or not 0 <= index < len(cases):
        raise ValueError("invalid behavior fixture index")
    return cases[index]


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _reject_number(_text):
    # None of the pinned calls admit fractional or nonfinite arguments.
    raise ValueError("Expected integer")


def _exact(actual, expected):
    # Python equality alone accepts false for zero, even inside a nested object.
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_exact(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_exact(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _tool(index, text):
    try:
        call = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject_number, parse_float=_reject_number)
    except (ValueError, RecursionError):
        raise ValueError("invalid tool JSON") from None
    # Only the reviewed object/const subset of Draft 2020-12 is used here.
    if not _exact(call, _fixture(TOOL_SCHEMAS, index)["const"]):
        raise ValueError("tool name or arguments differ from schema")


class Patch(NamedTuple):
    task: str
    original: str
    oracle: Callable[[int, int], int]


PATCHES = (
    Patch("Count y-place trays for x parts. Count a partial tray.", "x // y", lambda x, y: -(-x // y)),
    Patch("Return the distance between x and y.", "x - y", lambda x, y: abs(x - y)),
    Patch("Round x down to a multiple of y.", "(x // y + 1) * y", lambda x, y: x // y * y),
    Patch("Count units to add to make x divisible by y.", "y - x % y", lambda x, y: -(-x // y) * y - x),
    Patch("Return x minus y with a floor of zero.", "x - y if x >= y else -1", lambda x, y: max(0, x - y)),
    Patch("Count odd numbers among y, 2y, ..., xy.", "x // 2 if y % 2 else 0",
          lambda x, y: sum(n % 2 for n in range(y, (x + 1) * y, y))),
    Patch("Count integers from x through y. Return zero if x > y.", "y - x if x < y else 0",
          lambda x, y: len(range(x, y + 1))),
    Patch("Round x / y to the nearest integer. Round halves up.", "(x + y // 3) // y",
          lambda x, y: x // y + (2 * (x % y) >= y)),
)
PUBLIC_INPUTS = ((0, 3), (1, 2), (3, 2), (3, 3), (6, 3), (7, 8))
HIDDEN_COUNT = 32
MAX_X, MAX_Y = 1024, 32
WALL_SECONDS = 4


def _hunk(original):
    return ["--- a/solve.py", "+++ b/solve.py", "@@ -1,2 +1,2 @@", " def solve(x, y):", "-    return " + original]


def patch_prompt(index):
    case = _fixture(PATCHES, index)
    examples = [(x, y, case.oracle(x, y)) for x, y in PUBLIC_INPUTS]
    template = "\n".join([*_hunk(case.original), "+    return EXPRESSION", ""])
    return (f"{case.task} Use integers x >= 0 and y > 0. Public (x,y,result) cases: {examples}.\n"
            "Return only this unified diff, including the final newline. Replace only EXPRESSION. "
            "Use x, y, small integers, +, -, *, //, %, comparisons and if/else.\n" + template)


# Only bubblewrap launches this fixed script. Apply the one-line replacement in
# memory. Never give a filesystem path or a command line to the submitted diff.
# Only bounded integer expressions can run. They cannot print, call or bind names.
_WORKER = r'''
import ast, json, resource, sys
for limit, value in ((resource.RLIMIT_CPU, 2), (resource.RLIMIT_AS, 64 << 20),
                     (resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0),
                     (resource.RLIMIT_NPROC, 0), (resource.RLIMIT_NOFILE, 16)):
    resource.setrlimit(limit, (value, value))
print("ready", flush=True)

def reject(reason):
    print(reason)
    sys.exit(1)

patch, header, cases = json.load(sys.stdin)
lines = patch.split("\n")
if (len(lines) != 7 or lines[:5] != header or lines[-1] or not lines[5].startswith("+    return ")
        or not lines[5].isascii() or not lines[5].isprintable()):
    reject("diff")
source = lines[3][1:] + "\n" + lines[5][1:] + "\n"
try:
    program = ast.parse(source, "solve.py")
except (SyntaxError, RecursionError):
    reject("expression")
body = program.body[0].body
if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
    reject("expression")
allowed = (ast.BinOp, ast.UnaryOp, ast.Constant, ast.Load, ast.Name, ast.Compare, ast.IfExp,
           ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd,
           ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
nodes = list(ast.walk(body[0].value))
if len(nodes) > 64:
    reject("expression")
for node in nodes:
    if not isinstance(node, allowed):
        reject("expression")
    if isinstance(node, ast.Name) and node.id not in ("x", "y"):
        reject("expression")
    if isinstance(node, ast.Constant) and (type(node.value) is not int or not 0 <= node.value <= 1024):
        reject("expression")
namespace = {"__builtins__": {}}
exec(compile(program, "solve.py", "exec"), namespace)
results = []
for x, y in cases:
    try:
        result = namespace["solve"](x, y)
    except ArithmeticError:
        reject("invariant")
    if type(result) is not int:
        reject("invariant")
    results.append(result)
print(json.dumps(results))
'''

# A disposable read-only root has the system runtime only. No home, host
# environment, procfs, devices, network access or inherited open files.
_COMMAND = (
    "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--new-session",
    "--die-with-parent", "--clearenv", "--cap-drop", "ALL",
    "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind-try", "/usr/lib64", "/usr/lib64",
    "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
    "--ro-bind", "/usr/bin/python3", "/usr/bin/python3", "--remount-ro", "/",
    "/usr/bin/python3", "-ISB", "-c", _WORKER,
)


def _patch(index, text):
    patch = _fixture(PATCHES, index)
    rng = random.Random(SEED + index)
    hidden = [(rng.randint(0, MAX_X), rng.randint(1, MAX_Y)) for _ in range(HIDDEN_COUNT)]
    cases = [*PUBLIC_INPUTS, *hidden]
    data = json.dumps([text, _hunk(patch.original), cases]).encode()
    try:
        # Only the worker can print. Its integer results are bounded by the AST limits.
        proc = subprocess.run(_COMMAND, input=data, env={}, cwd="/", timeout=WALL_SECONDS, check=False,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ValueError("patch sandbox timeout") from None
    except OSError:
        raise ValueError("patch sandbox unavailable") from None
    if type(proc.stdout) is not bytes or not proc.stdout.startswith(b"ready\n"):
        raise ValueError("patch sandbox unavailable")
    if proc.returncode != 0:
        for reason in ("diff", "expression", "invariant"):
            if proc.stdout == f"ready\n{reason}\n".encode():
                raise ValueError(f"patch {reason} failed")
        raise ValueError("patch sandbox execution failed")
    expected = [patch.oracle(x, y) for x, y in cases]
    if proc.stdout != b"ready\n" + json.dumps(expected).encode() + b"\n":
        raise ValueError("patch invariant failed")


VISIBLE_IDS = 65536
DEPTHS = (5, 5, 25, 25, 50, 50, 95, 95)


def _needles():
    # Distinct values prevent a distractor from giving away the answer at another depth.
    fields = random.Random(SEED).sample(range(100000, 1000000), 5 * len(DEPTHS))
    split = 3 * len(DEPTHS)
    main, near = iter(fields[:split]), iter(fields[split:])
    groups = zip(main, main, main, near, near, strict=True)
    return tuple((f"LOT-{k}", value, old, a, b) for k, value, old, a, b in groups)


NEEDLES = _needles()


def recall_ids(index, encode):
    """Build a raw-ID prompt. Supply an encoder without automatic special tokens."""
    def ids(text):
        block = encode(text)
        if (type(block) not in (list, tuple) or not 0 < len(block) <= VISIBLE_IDS
                or any(type(i) is not int or not 0 <= i < 2**32 for i in block)):
            raise ValueError("invalid recall token block")
        return list(block)

    key, current, old, a, b = _fixture(NEEDLES, index)
    near = key.replace("LOT-", "LOT-X")
    history = ids(f"{key}={old} (superseded)\n{near}={a} (current)\n")
    record = ids(f"{key}={current} (current)\n")
    query = ids(f"{key}X={b} (current)\nGive only the current entry for {key} as {key}=digits.")
    filler = ids("Inventory check: no change in other lots.\n")
    separator = ids("\n")

    def fill(count):
        count -= len(separator)
        if count < 0:
            raise ValueError("recall records do not fit")
        return (filler * (count // len(filler) + 1))[:count] + separator

    start = VISIBLE_IDS * DEPTHS[index] // 100
    return (history + fill(start - len(history)) + record
            + fill(VISIBLE_IDS - start - len(record) - len(query)) + query)


def _recall(index, text):
    key, current, *_ = _fixture(NEEDLES, index)
    if text != f"{key}={current}":
        raise ValueError("recall key or current value mismatch")


def _grade_record(row, task_id, grade, index, limit):
    if (type(row) is not dict or row.keys() != {"task_id", "output", "repeat"}
            or type(row["task_id"]) is not int or row["task_id"] != task_id):
        raise ValueError("invalid task fields or order")
    for text in (row["output"], row["repeat"]):
        if type(text) is not str or not 0 < len(text) <= limit:
            raise ValueError("invalid output size or type")
        try:
            if len(text.encode()) > limit:
                raise ValueError("output exceeds byte limit")
        except UnicodeEncodeError:
            raise ValueError("invalid output encoding") from None
    if row["output"] != row["repeat"]:
        raise ValueError("nonidentical repeat")
    grade(index, row["output"])
    grade(index, row["repeat"])


def validate_prompts(pins):
    from tools.kld_reference.schema import digest, require
    require(isinstance(pins, list) and len(pins) == 24 and len(set(map(digest, pins))) == 24,
            'Missing or duplicate behavior prompt')


def validate_captures(records, scope, pins):
    """Validate both runs of the same locked prompt, including their terminal events."""
    from tools.kld_reference.schema import keys, require
    validate_prompts(pins)
    require(scope in ('full', 'smoke_only'), 'Invalid behavior scope')
    indices = range(24) if scope == 'full' else (0, 1, 8, 9)
    require(isinstance(records, list) and len(records) == len(indices), 'Missing behavior capture')
    decoded = []
    for task, index in enumerate(indices):
        item = keys(records[task], ('task_id', 'output', 'repeat'))
        require(type(item['task_id']) is int and item['task_id'] == task, 'Wrong behavior order')
        cap = TOKEN_CAPS[index//8]
        for arm in ('output', 'repeat'):
            result = keys(item[arm], ('text', 'prompt_sha256', 'token_count', 'stop_reason'))
            require(result['prompt_sha256'] == pins[index] and result['stop_reason'] in ('stop', 'eos')
                    and type(result['token_count']) is int and 0 < result['token_count'] <= cap
                    and type(result['text']) is str and result['text'], f'Incomplete behavior task {task}')
        require(item['output'] == item['repeat'], f'Behavior repeat differs for task {task}')
        decoded.append(dict(task_id=task, output=item['output']['text'], repeat=item['repeat']['text']))
    return decoded


def grade_suite(records, scope):
    """Return the exact number of successes, or raise ValueError at the first failure."""
    if type(scope) is not str or scope not in ("full", "smoke_only"):
        raise ValueError("invalid behavior scope")
    counts = (8, 8, 8) if scope == "full" else (2, 2, 0)
    if type(records) is not list or len(records) != sum(counts):
        raise ValueError("invalid behavior record count")
    task_id = 0
    for grade, count, cap in zip((_tool, _patch, _recall), counts, BYTE_CAPS, strict=True):
        for index in range(count):
            try:
                _grade_record(records[task_id], task_id, grade, index, cap)
            except ValueError as exc:
                raise ValueError(f"behavior task {task_id}: {exc}") from None
            task_id += 1
    return task_id
