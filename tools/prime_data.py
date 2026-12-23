"""Frozen, non-redistributed benchmark inputs for prime_eval. See docs/PRIME_EVAL.md."""

import base64
import csv
import hashlib
import json
import os
import pickletools
import re
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path

CACHE = Path.home() / ".cache" / "crucible-prime-eval"
RATE = 60_000_000
PINS = {
    "aime25.parquet": [
        "MathArena/aime_2025",
        "c94da77eb22bbd6439e62a323bec18493a421302",
        "data/train-00000-of-00001.parquet",
        "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d",
    ],
    "aime26.parquet": [
        "MathArena/aime_2026",
        "d61f486805306e6e6b5913504c07763a99e1b112",
        "data/train-00000-of-00001.parquet",
        "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e",
    ],
    "live_parallel_multiple.gold.json": [
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "possible_answer/BFCL_v3_live_parallel_multiple.json",
        "f5b5f360556c5feb51db46fb9f56ee4b304f4b45b161599bbb14161c98a2873f",
    ],
    "live_parallel_multiple.json": [
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "BFCL_v3_live_parallel_multiple.json",
        "21d4b9319c1faac431e22757b367ea28917fe467364c3a4b17f16ec06d4f6e79",
    ],
    "parallel.gold.json": [
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "possible_answer/BFCL_v3_parallel.json",
        "3af54bf04e5b7640b03a9b6a82440f52474feb24b398f94435fd2b155c7727de",
    ],
    "parallel.json": [
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "BFCL_v3_parallel.json",
        "fad375d68295776efb63e5aa331dd884f8635e7bb50e05908113c74f14281c3c",
    ],
    "parallel_multiple.gold.json": [
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "possible_answer/BFCL_v3_parallel_multiple.json",
        "df4d2c16238c1465dc04697c273cf3ab4a450075fcd274e3dc86ad5bf0049b75",
    ],
    "parallel_multiple.json": [
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "BFCL_v3_parallel_multiple.json",
        "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
    ],
    "test6.jsonl": [
        "livecodebench/code_generation_lite",
        "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        "test6.jsonl",
        "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
    ],
    "gpqa_diamond.csv": [
        "Idavidrein/gpqa",
        "83022cefff930aea54f654c0b282e74b9eeda5c6",
        "gpqa_diamond.csv",
        "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
    ],
}
# Reviewed prompts with independent calls and exact, schema-compatible answer sets.
BFCL = {
    "parallel_multiple": [10, 16, 22, 23, 32, 35, 38, 40, 44, 47, 60, 71, 73, 79, 81, 111, 112, 114],
    "parallel": [0, 1, 4, 5, 6, 7, 11, 12, 13, 15, 16, 18, 20, 23, 24, 25, 28, 30],
    "live_parallel_multiple": [5, 7, 11, 15, 17, 18],
}
# Exact single-string outputs only. Do not infer eligibility from a few sample tests.
ATCODER = frozenset(
    [
        "abc387_f",
        "abc387_c",
        "abc388_c",
        "abc388_e",
        "abc389_d",
        "abc389_e",
        "abc390_e",
        "abc390_g",
        "abc390_d",
        "abc390_f",
        "abc391_f",
        "abc391_e",
        "abc393_d",
        "abc394_f",
        "abc395_c",
        "abc395_f",
        "abc395_e",
        "abc396_g",
        "abc396_c",
        "abc396_d",
        "abc397_f",
        "abc397_g",
        "abc397_b",
        "abc398_c",
        "abc399_e",
        "abc399_c",
        "abc399_f",
        "abc400_c",
        "abc400_d",
        "arc191_d",
        "arc191_a",
        "arc192_e",
        "arc192_d",
        "arc193_b",
        "arc194_c",
        "arc194_b",
        "arc194_a",
        "arc194_d",
        "arc196_c",
        "arc196_a",
    ]
)


def encode(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encode(value) + b"\n")
    os.replace(f.name, path)


def fetch(root, name, repo, revision, filename, expected):
    target = root / name
    if not target.exists():
        page = f"https://huggingface.co/datasets/{repo}"
        link = f"{page}/resolve/{revision}/{filename}"
        if repo.startswith("github:"):
            page = "https://github.com/" + repo.removeprefix("github:")
            link = f"https://raw.githubusercontent.com/{repo.removeprefix('github:')}/{revision}/{filename}"
        req = urllib.request.Request(link)
        if repo == "Idavidrein/gpqa":
            from huggingface_hub import get_token

            if token := get_token():
                req.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with (
                urllib.request.urlopen(req, timeout=120) as response,
                tempfile.NamedTemporaryFile(dir=root) as f,
            ):
                while True:
                    start = time.monotonic()
                    block = response.read(512 * 1024)
                    if not block:
                        break
                    f.write(block)
                    time.sleep(max(0, len(block) / RATE - (time.monotonic() - start)))
                f.flush()
                if checksum(Path(f.name)) != expected:
                    raise ValueError(f"SHA-256 mismatch: {name}")
                os.link(f.name, target)
        except urllib.error.HTTPError as exc:
            raise ValueError(f"HTTP {exc.code}: check access to {page}") from None
    if checksum(target) != expected:
        raise ValueError(f"SHA-256 mismatch: {target}. Use a clean cache.")
    return target


def math_rows(path, year):
    import pyarrow.parquet as pq

    for row in pq.read_table(path).to_pylist():
        n, answer = row["problem_idx"], row["answer"]
        if not (1 <= n <= 30 and type(answer) is int and 0 <= answer <= 999):
            raise ValueError("Invalid AIME key")
        group = f"aime{year}-{(n - 1) % 15 // 5}"
        yield {
            "kind": "math",
            "group": group,
            "id": f"aime{year}-{n}",
            "gold": f"{answer:03d}",
            "prompt": row["problem"]
            + "\n"
            + r"On the last line, give only \boxed{n}, with one integer n from 000 to 999.",
        }


def gpqa(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def choice_row(row, group, distinct=4):
    key = "gpqa-" + row["Record ID"]
    correct = row["Correct Answer"].strip()
    answers = [correct] + [row[f"Incorrect Answer {i}"].strip() for i in range(1, 4)]
    if not all(answers) or len(set(answers)) < distinct or answers.count(correct) != 1:
        raise ValueError(f"Ambiguous alternatives: {key}")
    answers.sort(key=lambda a: digest([key, a]))
    choices = "\n".join(f"{k}. {v}" for k, v in zip("ABCD", answers, strict=True))
    return {
        "kind": "mcq",
        "group": group,
        "id": key,
        "gold": "ABCD"[answers.index(correct)],
        "prompt": f"{row['Question']}\n{choices}\nOn the last line, give only 'Answer: X' where X is one letter A-D.",
    }


def physics(path):
    for row in gpqa(path):
        if (
            row["High-level domain"] == "Physics"
            and row["Expert Validator Accuracy"] == "1.0"
            and not row["Extra Revised Question"]
        ):
            yield choice_row(row, "physics")


def decode_cases(encoded):
    # The pinned container holds a single JSON string. Never unpickle third-party data.
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    ops = [(op.name, value) for op, value, _ in pickletools.genops(raw) if op.name != "FRAME"]
    if (
        len(ops) != 4
        or ops[1][0] not in ("BINUNICODE", "SHORT_BINUNICODE")
        or [ops[i][0] for i in (0, 2, 3)] != ["PROTO", "MEMOIZE", "STOP"]
    ):
        raise ValueError("Unexpected test container")
    return json.loads(ops[1][1])


def code_rows(path):
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            key = row["question_id"]
            if key not in ATCODER:
                continue
            hidden = decode_cases(row["private_test_cases"])
            cases = json.loads(row["public_test_cases"]) + hidden
            if (
                row["platform"] != "atcoder"
                or row["contest_date"] < "2025-01-01"
                or not hidden
                or any(
                    t["testtype"] != "stdin" or not re.fullmatch(r"-?[0-9]+", t["output"].strip())
                    for t in cases
                )
            ):
                raise ValueError(f"Unexpected code tests: {key}")
            yield {
                "kind": "code",
                "id": key,
                "group": "lcb-" + row["difficulty"],
                "gold": cases,
                "hidden": len(hidden),
                "date": row["contest_date"][:10],
                "prompt": row["question_content"]
                + "\nReturn one fenced Python 3 program. Use standard input and output and the standard library only.",
            }


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def tools_for(functions):
    # OpenAI function names cannot contain dots. All selected schemas are flat.
    for fn in functions:
        fn["name"] = fn["name"].replace(".", "_")
        params = fn["parameters"]
        params["type"] = "object"
        for prop in params["properties"].values():
            if prop["type"] == "float":
                prop["type"] = "number"
        yield {"type": "function", "function": fn}


def tool_rows(root, group, selection):
    keys = {x["id"]: x["ground_truth"] for x in jsonl(root / f"{group}.gold.json")}
    rows = jsonl(root / f"{group}.json")
    for index in selection:
        row = rows[index]
        [[message]] = row["question"]
        prompt = message["content"]
        for fn in row["function"]:
            if "." in fn["name"]:
                prompt = prompt.replace(fn["name"], fn["name"].replace(".", "_"))
        tools = list(tools_for(row["function"]))
        names = {t["function"]["name"] for t in tools}
        gold = [{k.replace(".", "_"): v for k, v in call.items()} for call in keys[row["id"]]]
        if len(names) != len(tools) or any(set(call) - names for call in gold):
            raise ValueError(f"Invalid function map: {row['id']}")
        yield {
            "kind": "tool",
            "group": group,
            "id": row["id"],
            "tools": tools,
            "gold": gold,
            "prompt": prompt
            + "\nCall all applicable functions in one turn. Use the wording and argument order in the request.",
        }


def split(rows, salt="prime-v1", fixed=None):
    """Alternate the tasks of each group in hash order. A task in fixed keeps its given panel."""
    fixed = fixed or {}
    groups = defaultdict(list)
    ids, prompts = set(), set()
    for row in rows:
        ids.add(row["id"])
        prompts.add(" ".join(row["prompt"].split()))
        groups[row["group"]].append(row)
    if len(rows) != len(ids) or len(rows) != len(prompts):
        raise ValueError("Duplicate ID or prompt")
    panels = {"dev": [], "heldout": []}
    for group in sorted(groups):
        counts = dict.fromkeys(panels, 0)
        items = sorted(groups[group], key=lambda r: (r["id"] not in fixed, digest([salt, r["id"]])))
        for item in items:
            # Fill the smaller side. On a tie, the first panel (dev) is next.
            name = fixed.get(item["id"]) or min(panels, key=counts.get)
            counts[name] += 1
            panels[name].append(item)
    for panel in panels.values():
        panel.sort(key=lambda r: digest(["order", r["id"]]))
    return panels


def prepare(root):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, pin in sorted(PINS.items(), key=lambda pair: pair[0].startswith("gpqa")):
        fetch(root, name, *pin)
    rows = [
        *math_rows(root / "aime25.parquet", 25),
        *math_rows(root / "aime26.parquet", 26),
        *physics(root / "gpqa_diamond.csv"),
        *code_rows(root / "test6.jsonl"),
    ]
    for name, selection in BFCL.items():
        rows.extend(tool_rows(root, name, selection))
    manifest = {"version": 1, "sources": PINS, "splits": {}}
    for name, panel in split(rows).items():
        if len(panel) != 100:
            raise ValueError(f"Unexpected {name} count: {len(panel)}")
        path = root / f"{name}.json"
        save(path, panel)
        manifest["splits"][name] = {"n": len(panel), "sha256": checksum(path)}
    save(root / "manifest.json", manifest)
    return manifest


def load(root, stage):
    manifest = json.loads((root / "manifest.json").read_bytes())
    path = root / f"{stage}.json"
    if manifest["sources"] != PINS or checksum(path) != manifest["splits"][stage]["sha256"]:
        raise ValueError("Benchmark changed. Run prepare in a clean cache.")
    return digest(manifest), json.loads(path.read_bytes())
