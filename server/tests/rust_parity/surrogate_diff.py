"""The differential test of lone surrogates: seeded bodies with a lone surrogate, on the Python server and on the Rust
binary (the parity plugin), with every difference of status, headers, reply bytes and crucible_* lines.

  python -m server.tests.rust_parity.surrogate_diff run --engine python --seed 1 --count 500 --out py.json
  RUST_PARITY_SERVER_BIN=... python -m server.tests.rust_parity.surrogate_diff run --engine rust ... --out rs.json
  python -m server.tests.rust_parity.surrogate_diff compare py.json rs.json
  (run --every-place in place of --seed and --count: each place of each corpus body)
  python -m server.tests.rust_parity.surrogate_diff corpus recorded.jsonl   (surrogate_record.py output -> the corpus)

The corpus (surrogate_corpus.json) holds small request bodies of server/tests, one per shape."""
import argparse
import json
import os
import sys
from pathlib import Path

CORPUS = Path(__file__).with_name("surrogate_corpus.json")
MAX_BODY_BYTES = 2500
MAX_PER_PATH = 60


def shape(value):
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{shape(item)}" for key, item in sorted(value.items())) + "}"
    if isinstance(value, list):
        return "[" + ",".join(sorted({shape(item) for item in value})) + "]"
    return type(value).__name__


def make_corpus(recorded):
    from server.tests.rust_parity.surrogates import PATHS
    seen, kept, per_path = set(), [], {}
    for line in Path(recorded).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        path, body = entry["path"].partition("?")[0], entry["body"]
        if path == "/v1/tokenize":
            path = "/tokenize"
        if path not in PATHS or len(json.dumps(body)) > MAX_BODY_BYTES:
            continue
        key = (path, shape(body))
        if key in seen or per_path.get(path, 0) >= MAX_PER_PATH:
            continue
        seen.add(key)
        per_path[path] = per_path.get(path, 0) + 1
        kept.append([path, body])
    CORPUS.write_text(json.dumps(kept, ensure_ascii=True, indent=None, separators=(",", ":")) + "\n")
    print(f"{len(kept)} bodies: {per_path}")


def bodies():
    from server.tests.rust_parity.surrogates import ECHO_BODIES
    return [tuple(entry) for entry in json.loads(CORPUS.read_text(encoding="utf-8"))] + list(ECHO_BODIES) * 8


def start_rust():
    """The plugin's patches outside pytest (RUST_PARITY_SERVER_BIN must name the binary)."""
    from server.tests.rust_parity import plugin

    class Config:
        pass
    plugin.pytest_configure(Config())
    return plugin


def every_place():
    """Each place of each corpus body, with a high and a reversed pair, at the end of the text and as the whole text,
    on the structured backend and the echo tokenizer (about 40000 cases)."""
    from server.tests.rust_parity.surrogates import inject, places
    for path, body in bodies()[:len(bodies()) - 3 * 7]:  # the echo bodies once
        for place in places(body):
            for kind in ("\ud800", "\udc00\ud800"):
                for where in ("only", "end"):
                    yield path, inject(body, place, kind, where), "escape", "echo", {"backend": "structured"}


def run_all(seed, count, every=False):
    from server.tests.rust_parity.surrogates import cases, encode, run
    results = []
    for path, body, encoding, tokenizer, options in (every_place() if every else cases(bodies(), seed, count)):
        raw = encode(body, encoding)
        try:
            outcome = run(path, raw, tokenizer=tokenizer, options=options)
        except Exception as error:  # noqa: BLE001 (a raise is a result to compare, not a stop)
            outcome = {"raised": f"{type(error).__name__}: {error}"[:300]}
        results.append({"path": path, "raw": raw.decode("latin-1"), "encoding": encoding, "tokenizer": tokenizer,
                        "options": options, **outcome})
    return results


def differences(python, rust):
    out = []
    for index, (a, b) in enumerate(zip(python, rust)):
        assert a["raw"] == b["raw"], "the two runs did not use the same cases"
        fields = [name for name in ("raised", "statuses", "headers", "body", "lines") if a.get(name) != b.get(name)]
        if fields:
            out.append({"index": index, "path": a["path"], "raw": a["raw"][:400], "fields": fields,
                        **{f"python_{name}": a.get(name) for name in fields},
                        **{f"rust_{name}": b.get(name) for name in fields}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--engine", choices=("python", "rust"), required=True)
    runner.add_argument("--seed", type=int, default=1)
    runner.add_argument("--count", type=int, default=200)
    runner.add_argument("--out", required=True, help="a file, or - for stdout")
    runner.add_argument("--every-place", action="store_true", help="each place of each body, not seeded cases")
    compare = sub.add_parser("compare")
    compare.add_argument("python")
    compare.add_argument("rust")
    corpus = sub.add_parser("corpus")
    corpus.add_argument("recorded")
    args = parser.parse_args(argv)
    if args.command == "corpus":
        make_corpus(args.recorded)
        return 0
    if args.command == "compare":
        found = differences(json.loads(Path(args.python).read_text()), json.loads(Path(args.rust).read_text()))
        for item in found:
            print(json.dumps(item, ensure_ascii=True))
        print(f"{len(json.loads(Path(args.python).read_text()))} cases, {len(found)} differences")
        return 1 if found else 0
    if args.engine == "rust":
        if not os.environ.get("RUST_PARITY_SERVER_BIN"):
            sys.exit("set RUST_PARITY_SERVER_BIN")
        plugin = start_rust()
    results = run_all(args.seed, args.count, every=args.every_place)
    if args.engine == "rust":
        plugin.pytest_unconfigure(None)
    text = json.dumps(results, ensure_ascii=True)
    if args.out == "-":
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
