"""The hard v2 panel: frozen selections, pins and full validation. See docs/PRIME_EVAL.md."""

import ast
import json
import re
from pathlib import Path

import prime_agent
import prime_data as v1
import prime_grade as grade
import prime_if
import prime_math

MATHARENA = "data/train-00000-of-00001.parquet"
BFCL_REPO, BFCL_REVISION = v1.PINS["parallel.json"][:2]
GORILLA = "github:ShishirPatil/gorilla"
GORILLA_REVISION = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
SIMULATORS = {
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
}
PINS = {
    "test5.jsonl": [
        *v1.PINS["test6.jsonl"][:2],
        "test5.jsonl",
        "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214",
    ],
    "test6.jsonl": v1.PINS["test6.jsonl"],
    "gpqa_diamond.csv": v1.PINS["gpqa_diamond.csv"],
    "ifeval.jsonl": [
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "ifeval_input_data.jsonl",
        "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
    ],
    "ifbench.parquet": [
        "allenai/IFBench_test",
        "ed7c12452594b7028b15807b86d3938150b663ae",
        MATHARENA,
        "80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a",
    ],
}
MATH_PINS = {
    "apex-shortlist": [
        "f3efdf224ef665f129ddaae37699f6098c65781b",
        "12f2300323d4d0cbd51b4c7528ae45b626e1681b0103c3df94d5488324c44acc",
    ],
    "arxivmath-0626": [
        "dca0d771ab20c1b8e8c50d0921bf693f7bfe663d",
        "67e038c57192b6c2aaf5131d6877ce82684551ae44282c17c3906cef68de7446",
    ],
    "arxivmath-0926": [
        "4c38882866fb19388cbb4a229c160040b191d4fe",
        "3f9f6f1575f5da9dbe0f2a8124a033b0b6587e64d3a789a4ad30309fdd925b49",
    ],
    "brumo_2025": [
        "6de9bc0987f5710c6376ee980e1483dbeb55cfda",
        "ef510deea34c5b6d165c06d020acede1c1031eb91d90336cb4d615d9e55ba391",
    ],
    "cmimc_2025": [
        "7b3ca7c4b417d31b1f97f781f39fc4f97f1b9185",
        "36b33008bef3a52aad73a6c78bdfb7def581cd52fc55592ccbc74670970c1f06",
    ],
    "hmmt_feb_2025": [
        "6fdc4277120810ff75aa22d2d5489b91f7a262a1",
        "ccca64d248b89dc0765e40b893fe4ebeab242226a4336027d95d256886a3d5f2",
    ],
    "hmmt_feb_2026": [
        "589a53fe152febc0f4f99f3e561007bf8da8e664",
        "0b66a6f02933030bec1785e1e6284eeb633bb101267418b4bc12b5091ed829cb",
    ],
    "hmmt_nov_2025": [
        "118dbfb45c4c9467c672268ed55166642897aa46",
        "87ef3faaae0367b51bfa966d948106a507f39058a197e311f74fa5a65c8fe552",
    ],
    "smt_2025": [
        "d8e99d83f1583842f46d4953cd960eea5d887e45",
        "0818b4eeadefda3fc1f2866dc04a13840c7b359d3f40e5bbcaa4805828be87b0",
    ],
}
PINS.update({f"{k}.parquet": [f"MathArena/{k}", r, MATHARENA, sha] for k, (r, sha) in MATH_PINS.items()})


def sums(text):
    """Read a list in the sha256sum format. Return the digest of each path."""
    return {path: digest for digest, path in map(str.split, text.strip().splitlines())}


BFCL_SHA = sums(
    """
    edaea7666e0089062c30f3ac511914d5c27414dbe9b8214488191980d873b145  BFCL_v3_multi_turn_base.json
    21a850b8bb0b41aba63e0bbcd9b4af6c7997144180eadd4bcdf4bdfd98077c1a  BFCL_v3_multi_turn_miss_param.json
    e6cfbd225ac1182c82bfcd0a83410babd410a8cf2050942894017829e9a57e23  BFCL_v3_multi_turn_miss_func.json
    d03b360939e3ca7fe537016349f84868971340393c3d43c1dd9527b8e43102f2  possible_answer/BFCL_v3_multi_turn_base.json
    494068e24f5e821818040662efcbb88b15d5e34b98f5d08c62806f1463523dad  possible_answer/BFCL_v3_multi_turn_miss_param.json
    9f5a0ebb3627062be8ecfc0ffa375b4ca3cf15d9a899f3bdedea9588aa5b80eb  possible_answer/BFCL_v3_multi_turn_miss_func.json
    26c01bed25bf7affbc8d281cc8124ccdc220a64c374ac4a7a9181dea0a0468ee  multi_turn_func_doc/gorilla_file_system.json
    83fa31708c89442bdcf12ac4dfbe3be8663ec9183a1b1524a9fda98164bc7e0b  multi_turn_func_doc/math_api.json
    2855068a0e77c4f1861fb2c1aa581590af85eb4b56994c6ebf79e30afb83be24  multi_turn_func_doc/message_api.json
    87f9fc404a06e4107d7c366f1399c596440e84c16cb119faf374b2f532d86e8b  multi_turn_func_doc/posting_api.json
    1d78a0bbc15ca2dca3a2228be690b8b929783b2715175cd05b80ee2106581897  multi_turn_func_doc/ticket_api.json
    c04b85e9ea0795a0fea1e1c3608795aa720edde52539b2e71897aa207976a25f  multi_turn_func_doc/trading_bot.json
    5247c1f4db044d4c18c30cc8e3a4e2a0c818aa122f4aae62f9b95d94dec065a3  multi_turn_func_doc/travel_booking.json
    a0366b59ad6eabb10410eadf95aa5991262ad0bbc3f560ebba45d7fc3e4f2808  multi_turn_func_doc/vehicle_control.json
    """
)
SIMULATOR_SHA = sums(
    """
    84173750930b09aaa31b90547c9bd79ce75714682608b35e78a9c1ea259faf2b  gorilla_file_system
    abde32cc25e71b2ff3acf4d028a3c005b98409c174aba4abddbfe1c018afb9a8  math_api
    cf72af1635654147af17df1891a7fb354549e78a61930139f741a31f4be21121  message_api
    32b887aaa37c7167ad9c84ddfa7bbb855c75d3c1edab19ba868aba29acc4cfa1  posting_api
    6a9375aa6425410c07a151aef27f3e44e9ed1023bb5cc5c25f14f4a9b3c99116  ticket_api
    cc2e3949035b561e9d07418b081561aa07b211672200e2e511aec074bf79fcb2  trading_bot
    e698e22adccf0d6d41b297f2d5e44faebd828cef4752df6a4ffb1570c0c35296  travel_booking
    f5f7a2f28968728927a98ae12ec68a32d70781cfb74c2d7b14801772362b12d1  vehicle_control
    """
)


def local(path):
    return "v2-" + path.replace("/", "-")


PINS.update({local(p): [BFCL_REPO, BFCL_REVISION, p, sha] for p, sha in BFCL_SHA.items()})
PINS.update(
    {
        f"v2-{name}.py": [
            GORILLA,
            GORILLA_REVISION,
            "berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/func_source_code/"
            f"{name}.py",
            sha,
        ]
        for name, sha in SIMULATOR_SHA.items()
    }
)

# Problem index: mean pass rate in percent of open mid-size reasoning models in the published MathArena
# outputs. The selection keeps numeric answers in the 5 to 80 percent band and drops repeated problems.
MATH = {
    "apex-shortlist": {
        1: 48,
        2: 48,
        3: 72,
        4: 72,
        6: 22,
        7: 5,
        9: 30,
        10: 60,
        11: 35,
        13: 45,
        16: 50,
        17: 45,
        20: 8,
        21: 28,
        22: 20,
        23: 62,
        24: 60,
        25: 42,
        26: 35,
        27: 38,
        28: 48,
        29: 52,
        30: 65,
        31: 58,
        32: 42,
        34: 72,
        35: 20,
        36: 25,
        37: 28,
        38: 52,
        41: 75,
        42: 72,
        43: 18,
        44: 55,
        45: 60,
        46: 60,
        47: 70,
    },
    "arxivmath-0626": {
        4: 67,
        5: 33,
        8: 10,
        10: 23,
        21: 33,
        23: 30,
        25: 47,
        26: 40,
        30: 10,
        32: 80,
        34: 60,
        37: 70,
        41: 10,
        43: 23,
        45: 77,
        46: 13,
        48: 70,
    },
    "arxivmath-0926": {18: 12, 20: 75, 29: 62, 45: 62, 47: 62, 51: 62},
    "brumo_2025": {10: 79, 12: 65, 13: 60, 15: 69, 27: 79, 28: 44, 29: 77},
    "cmimc_2025": {
        5: 50,
        8: 64,
        9: 64,
        15: 31,
        16: 67,
        18: 50,
        20: 53,
        21: 56,
        25: 75,
        28: 22,
        30: 44,
        32: 39,
        34: 56,
        38: 67,
        39: 56,
        40: 22,
    },
    "hmmt_feb_2025": {
        7: 77,
        11: 77,
        12: 77,
        13: 33,
        14: 50,
        15: 58,
        17: 27,
        18: 52,
        24: 56,
        25: 65,
        29: 52,
        30: 21,
    },
    "hmmt_feb_2026": {7: 53, 10: 78, 13: 78, 17: 14, 18: 31, 25: 72, 29: 75, 31: 14, 33: 50},
    "hmmt_nov_2025": {7: 62, 10: 6, 16: 56, 19: 62, 26: 75, 28: 12},
    "smt_2025": {
        13: 67,
        17: 73,
        19: 62,
        22: 46,
        24: 71,
        27: 19,
        30: 52,
        34: 71,
        37: 76,
        38: 58,
        51: 79,
        52: 75,
        53: 23,
    },
}
# Hard AtCoder tasks with one accepted output, at least five cases and less than 12 MB of cases.
HARD = frozenset(
    """
    abc374_e abc374_f abc374_g abc375_e abc376_f abc377_f abc377_g abc378_d abc378_e abc378_f abc378_g
    abc379_e abc379_f abc379_g abc380_e abc380_f abc380_g abc381_d abc381_e abc382_f abc383_e abc384_f
    abc384_g abc385_d abc385_e abc386_e abc386_f arc184_c arc184_d arc184_e arc185_d arc185_e arc186_a
    arc186_b arc186_d arc186_e arc187_b arc188_a arc188_d arc189_b arc189_d
    abc387_f abc388_e abc388_f abc388_g abc389_e abc389_f abc389_g abc390_e abc390_f abc390_g abc391_e
    abc391_f abc391_g abc392_f abc392_g abc393_d abc393_e abc393_f abc394_e abc394_f abc394_g abc395_e
    abc395_f abc396_g abc397_e abc397_f abc397_g abc398_d abc398_g abc399_e abc399_f abc400_e abc400_g
    arc190_d arc191_d arc192_d arc192_e arc193_a arc193_b arc194_b arc194_c arc194_d arc194_e arc195_b
    arc195_e arc196_a arc196_c arc196_d
    """.split()
)
CODE_LIMITS = {"cpu": 10, "memory": 1 << 30, "output": 16 << 20}
# This prompt repeats the reference text of ifbench-14 almost word for word.
REPRINTS = {"ifbench-2"}
# These constraints are close to free when they stand alone.
EASY = {"count:conjunctions", "count:person_names", "format:list", "format:sub-bullets"}
CATEGORIES = ("base", "miss_param", "miss_func")
EPISODES = 40
# The simulator stub has no mpmath, so no episode offers or needs this function.
UNSUPPORTED = "logarithm"
SIZES = {"dev": 353, "heldout": 347}
PANELS = {
    "dev": "b336c493072e99854fb1628814050bc2fa7b1532826b282886df5cfeabf28f51",
    "heldout": "6e505b83800d87b4381c974bde910cdd97e1f6830778f65f870eb0912dc1320c",
}
SIMILAR = 0.6


def parquet(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def math_rows(root):
    for name, chosen in MATH.items():
        rows = {str(r["problem_idx"]): r for r in parquet(root / f"{name}.parquet")}
        for index, rate in chosen.items():
            row = rows[str(index)]
            yield {
                "kind": "closed",
                "group": "math-low" if rate < 45 else "math-mid",
                "id": f"{name}-{index}",
                "gold": str(row["answer"]).strip(),
                "prompt": row["problem"].strip()
                + "\n"
                + r"On the last line, give only \boxed{x}, where x is one exact number in closed form. Do not round.",
            }


def science_rows(root):
    for row in v1.gpqa(root / "gpqa_diamond.csv"):
        # Two of the 198 questions repeat one wrong option. The key stays unique, so they stay in.
        yield v1.choice_row(row, "gpqa-" + row["High-level domain"].lower(), distinct=3)


def code_rows(root):
    for name in ("test5.jsonl", "test6.jsonl"):
        with (root / name).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                key = row["question_id"]
                if key not in HARD:
                    continue
                hidden = v1.decode_cases(row["private_test_cases"])
                cases = json.loads(row["public_test_cases"]) + hidden
                yield {
                    "kind": "code",
                    "id": key,
                    "group": "lcb-hard-" + key[:3],
                    "gold": [{"input": c["input"], "output": c["output"]} for c in cases],
                    "limits": CODE_LIMITS,
                    "difficulty": row["difficulty"],
                    "types": sorted({c["testtype"] for c in cases}),
                    "date": row["contest_date"][:10],
                    "prompt": row["question_content"]
                    + "\nReturn one fenced Python 3 program. Use standard input and output and the standard library only.",
                }


def constraints(names, arguments):
    return [
        [name, {k: v for k, v in (args or {}).items() if v is not None}]
        for name, args in zip(names, arguments, strict=True)
    ]


def instruction_rows(root):
    sources = [
        ("ifbench", parquet(root / "ifbench.parquet"), 1),
        ("ifeval", v1.jsonl(root / "ifeval.jsonl"), 3),
    ]
    for source, rows, minimum in sources:
        for row in rows:
            names = row["instruction_id_list"]
            if f"{source}-{row['key']}" in REPRINTS or len(names) < minimum:
                continue
            if set(names) <= EASY or not set(names) <= prime_if.CHECKS.keys():
                continue
            yield {
                "kind": "instruction",
                "group": f"{source}-{len(names)}",
                "id": f"{source}-{row['key']}",
                "gold": constraints(names, row["kwargs"]),
                "prompt": row["prompt"],
            }


def schema(node):
    if isinstance(node, list):
        return [schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    node = {k: schema(v) for k, v in node.items()}
    if isinstance(node.get("type"), str):
        node["type"] = {"dict": "object", "float": "number"}.get(node["type"], node["type"])
    return node


def documents(root):
    """Map each simulated class to its functions, in the OpenAI format."""
    result = {}
    for name, module in SIMULATORS.items():
        rows = v1.jsonl(root / local(f"multi_turn_func_doc/{module}.json"))
        result[name] = [
            {"type": "function", "function": schema({k: r[k] for k in ("name", "description", "parameters")})}
            for r in rows
            if r["name"] != UNSUPPORTED
        ]
    return result


def reference(text):
    """Read one published reference call as data. Never evaluate it."""
    node = ast.parse(text, mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError(f"Unexpected reference call: {text[:80]}")
    return {
        "name": node.func.id,
        "args": [ast.literal_eval(a) for a in node.args],
        "kwargs": {k.arg: ast.literal_eval(k.value) for k in node.keywords},
    }


def agent_row(row, gold, docs):
    missed = {int(k): set(v) for k, v in row.get("missed_function", {}).items()}
    hidden = set().union(*missed.values()) if missed else set()
    offered = [t for name in row["involved_classes"] for t in docs[name]]
    turns = []
    for index, messages in enumerate(row["question"]):
        if index in missed:
            tools = [t for t in offered if t["function"]["name"] in missed[index]]
            if messages or len(tools) != len(missed[index]):
                raise ValueError(f"Unexpected late functions: {row['id']}")
            turns.append({"content": prime_agent.MORE_TOOLS, "tools": tools})
            continue
        [message] = messages
        if message["role"] != "user":
            raise ValueError(f"Unexpected role: {row['id']}")
        turns.append({"content": message["content"]})
    return {
        "kind": "agent",
        "group": "bfcl-" + row["id"].rsplit("_", 1)[0],
        "id": row["id"],
        "prompt": "\n".join(t["content"] for t in turns),
        "turns": turns,
        "tools": [t for t in offered if t["function"]["name"] not in hidden],
        "gold": [[reference(c) for c in turn] for turn in gold],
        "config": row["initial_config"],
        "classes": row["involved_classes"],
        "methods": {n: [t["function"]["name"] for t in docs[n]] for n in row["involved_classes"]},
    }


def agent_rows(root):
    docs = documents(root)
    sources = {}
    for category in CATEGORIES:
        name = f"BFCL_v3_multi_turn_{category}.json"
        rows = v1.jsonl(root / local(name))
        keys = {r["id"]: r["ground_truth"] for r in v1.jsonl(root / local("possible_answer/" + name))}
        sources[category] = {int(r["id"].rsplit("_", 1)[1]): (r, keys[r["id"]]) for r in rows}

    def order(index):
        row = sources["base"][index][0]
        return "GorillaFileSystem" not in row["involved_classes"], v1.digest(["prime-v2-agent", index])

    # The three categories rewrite the same 200 scenarios. Use each scenario once, so that no
    # scenario occurs in both panels. Prefer file-system work.
    counts = dict.fromkeys(CATEGORIES, 0)
    for index in sorted(sources["base"], key=order):
        for category in sorted(CATEGORIES, key=lambda c: (counts[c], c)):
            row, gold = sources[category][index]
            calls = [c for turn in gold for c in turn]
            if counts[category] < EPISODES and len(gold) >= 3 and not any(UNSUPPORTED in c for c in calls):
                counts[category] += 1
                yield agent_row(row, gold, docs)
                break
    if set(counts.values()) != {EPISODES}:
        raise ValueError(f"Unexpected episode counts: {counts}")


def shingles(prompt):
    words = re.findall(r"[^\W_]+", prompt.lower())
    return {tuple(words[i : i + 3]) for i in range(max(1, len(words) - 2))}


def separate(panels):
    """Reject close copies across the panels. An exact comparison misses reprints of one problem."""
    sets = {k: [(r["id"], shingles(r["prompt"])) for r in rows] for k, rows in panels.items()}
    for a, x in sets["dev"]:
        for b, y in sets["heldout"]:
            if len(x & y) >= SIMILAR * len(x | y):
                raise ValueError(f"Similar tasks in both panels: {a}, {b}")


def respond(turns):
    return {"finish_reason": "stop", "turns": turns, "content": "", "tool_calls": []}


def validate(task):
    """Check one task end to end. The reference must pass its own grader and an empty reply must fail."""
    kind, gold = task["kind"], task["gold"]
    empty = {"finish_reason": "stop", "content": "", "tool_calls": []}
    if not task["prompt"].strip():
        raise ValueError(f"Empty prompt: {task['id']}")
    if kind == "agent":
        names = [n for methods in task["methods"].values() for n in methods]
        if len(names) != len(set(names)):
            raise ValueError(f"Ambiguous function: {task['id']}")
        if len(gold) != len(task["turns"]):
            raise ValueError(f"Turns and references differ: {task['id']}")
        good, bad = respond(gold), respond([[] for _ in gold])
    elif kind == "closed":
        prime_math.evaluate(gold)
        good, bad = dict(empty, content=rf"\boxed{{{gold}}}"), empty
    elif kind == "mcq":
        good, bad = dict(empty, content=f"Answer: {gold}"), empty
    elif kind == "code":
        if len(gold) < 5 or task["difficulty"] != "hard" or task["types"] != ["stdin"]:
            raise ValueError(f"Unexpected code tests: {task['id']}")
        if any(not c["output"].strip() for c in gold):
            raise ValueError(f"Empty expected output: {task['id']}")
        good, bad = None, empty
    else:
        for name, args in gold:
            prime_if.CHECKS[name]("One 2 three.", **args)
        good, bad = None, empty
    if good and not grade.verify(task, good):
        raise ValueError(f"The reference fails its own grader: {task['id']}")
    if grade.verify(task, bad):
        raise ValueError(f"An empty reply passes: {task['id']}")


def modules(root, tasks):
    """Attach the pinned simulator sources. They stay out of the panel files and the receipts."""
    sources = {}
    for task in tasks:
        if task["kind"] == "agent":
            for name in task["classes"]:
                if name not in sources:
                    file = f"v2-{SIMULATORS[name]}.py"
                    path = root / file
                    if v1.checksum(path) != PINS[file][-1]:
                        raise ValueError(f"SHA-256 mismatch: {path}. Use a clean cache.")
                    sources[name] = path.read_text(encoding="utf-8")
            task = dict(task, modules={n: sources[n] for n in task["classes"]})
        yield task


def v1_sides(root):
    """A task that v1 used for tuning stays on the dev side, and a v1 heldout task stays held out."""
    rows = [*v1.physics(root / "gpqa_diamond.csv"), *v1.code_rows(root / "test6.jsonl")]
    return {r["id"]: name for name, panel in v1.split(rows).items() for r in panel}


def build(root):
    rows = [
        *math_rows(root),
        *science_rows(root),
        *code_rows(root),
        *instruction_rows(root),
        *agent_rows(root),
    ]
    panels = v1.split(rows, "prime-v2", v1_sides(root))
    separate(panels)
    return panels


def prepare(root):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, pin in sorted(PINS.items(), key=lambda pair: pair[0].startswith("gpqa")):
        v1.fetch(root, name, *pin)
    manifest = {"version": 2, "sources": PINS, "splits": {}}
    for name, panel in build(root).items():
        for task in modules(root, panel):
            validate(task)
        path = root / f"{name}-v2.json"
        v1.save(path, panel)
        manifest["splits"][name] = {
            "n": len(panel),
            "sha256": v1.checksum(path),
            "kinds": {k: sum(t["kind"] == k for t in panel) for k in sorted({t["kind"] for t in panel})},
        }
        if len(panel) != SIZES[name] or manifest["splits"][name]["sha256"] != PANELS[name]:
            raise ValueError(f"Unexpected {name} panel: {manifest['splits'][name]}")
    v1.save(root / "manifest-v2.json", manifest)
    return manifest


def load(root, stage):
    path = Path(root) / "manifest-v2.json"
    if not path.exists():
        raise ValueError("Run prepare --panel v2 first.")
    manifest = json.loads(path.read_bytes())
    panel = Path(root) / f"{stage}-v2.json"
    if (
        manifest["sources"] != PINS
        or manifest["splits"][stage]["sha256"] != PANELS[stage]
        or v1.checksum(panel) != PANELS[stage]
    ):
        raise ValueError("Benchmark changed. Run prepare --panel v2 in a clean cache.")
    return v1.digest(manifest), list(modules(Path(root), json.loads(panel.read_bytes())))
