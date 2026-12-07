"""The canonical size and digest of a parity corpus, so that the gate fails when the corpus shrinks or changes.

    python3 parity/digest.py CORPUS_DIR [--units N --sha256 HEX]

A corpus is not the same bytes from run to run: call IDs are random, and an object that the server keeps for the
process (a chat template) records the renders of several tests in one session, grouped by the pytest-xdist worker
that ran them. The canonical form takes that out:
- every call ID (call_ and 32 hex digits) becomes "call_#";
- a chat template session (its renders do not depend on each other) becomes one unit per operation;
- every other case is one unit; equal units count once.
The digest is the SHA-256 of the sorted units, one per line. The case files keep the recorded bytes, so the replay
(tests/parity.rs) is not changed by this.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

CALL_ID = re.compile(r"call_[0-9a-f]{32}")
# The prefix_marks sentinels end in 16 random hex digits per process. The recorder fixes them
# (record_plugin.fix_prefix_marks); this also covers a corpus that a recorder without that fix made.
MARK = re.compile(r"(crucible-[a-z]+-mark)-[0-9a-f]{16}")
# Sessions of objects that the server keeps for the process: the tests of one xdist worker share them.
SPLIT_SESSIONS = {"session:chat_template", "session:content_encoder"}


def units(corpus):
    """{unit text}: the canonical units of every cases-*.jsonl file in corpus."""
    found = set()
    for path in sorted(Path(corpus).glob("cases-*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                case = json.loads(MARK.sub(r"\1-#", CALL_ID.sub("call_#", line)))
                if case["kind"] in SPLIT_SESSIONS:
                    for op in case["ops"]:
                        found.add(json.dumps({"kind": case["kind"], "init": case["init"], "op": op}, sort_keys=True))
                else:
                    found.add(json.dumps(case, sort_keys=True))
    return found


def summary(corpus):
    found = units(corpus)
    kinds = Counter(json.loads(u)["kind"] for u in found)
    digest = hashlib.sha256("\n".join(sorted(found)).encode("utf-8")).hexdigest()
    return {"units": len(found), "sha256": digest, "kinds": dict(sorted(kinds.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus")
    parser.add_argument("--units", type=int, help="fail unless the corpus has this many units")
    parser.add_argument("--sha256", help="fail unless the corpus has this digest")
    args = parser.parse_args()
    got = summary(args.corpus)
    print(json.dumps(got, indent=1))
    bad = []
    if args.units is not None and got["units"] != args.units:
        bad.append(f"units {got['units']}, want {args.units}")
    if args.sha256 and got["sha256"] != args.sha256:
        bad.append(f"sha256 {got['sha256']}, want {args.sha256}")
    if bad:
        print("parity corpus changed: " + "; ".join(bad) + ". A smaller corpus fails the gate; after a reviewed change "
              "of server/tests or the generator, set the new values in parity/run_parity.sh.", file=sys.stderr)
        return 1
    if args.units is not None:
        print(f"parity corpus: {got['units']} units, digest as expected", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
