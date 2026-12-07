"""Select a small corpus (a few cases of each kind) from a full one, for a quick replay or to give to a reviewer.

    python rust/crucible-chat/parity/make_small_corpus.py FULL_CORPUS_DIR OUT_DIR

A corpus is data: before a commit, its files need leak-guard allow entries that a person reviews
(tools/leak_guard.py). None is committed now.

It takes up to PER_KIND cases of each kind, in file order, whose line is short and whose tokenizer and template
files are small, and copies those files. The full gate is run_parity.sh.
"""
import json
import re
import shutil
import sys
from pathlib import Path

PER_KIND = 40
MAX_LINE = 16 * 1024
MAX_FILE = 256 * 1024
REF_KEYS = {"qwen4_hf", "qwen4_tiktoken", "hf_json", "source", "tokenizer"}
SHA = re.compile(r"[0-9a-f]{64}\Z")


def refs(value, found):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in REF_KEYS and isinstance(item, str) and SHA.match(item):
                found.add(item)
            else:
                refs(item, found)
    elif isinstance(value, list):
        for item in value:
            refs(item, found)
    return found


def main():
    full, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        shutil.rmtree(out)
    (out / "files").mkdir(parents=True)
    taken, lines, files = {}, [], set()
    for path in sorted(full.glob("cases-*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if len(line) > MAX_LINE:
                    continue
                case = json.loads(line)
                if taken.get(case["kind"], 0) >= PER_KIND:
                    continue
                needed = refs(case, set())
                if any((full / "files" / sha).stat().st_size > MAX_FILE for sha in needed):
                    continue
                taken[case["kind"]] = taken.get(case["kind"], 0) + 1
                lines.append(line)
                files |= needed
    (out / "cases-small.jsonl").write_text("".join(lines), encoding="utf-8")
    for sha in files:
        shutil.copyfile(full / "files" / sha, out / "files" / sha)
    print(len(lines), "cases,", len(files), "files:", dict(sorted(taken.items())))


if __name__ == "__main__":
    main()
