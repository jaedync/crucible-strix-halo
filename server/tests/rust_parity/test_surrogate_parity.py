"""Lone UTF-16 surrogates in request bodies: the Rust binary must answer as the Python server does (Pillar 2 M2).

Under the parity plugin, seeded cases (surrogates.py: one to three surrogates at random places of the recorded test
bodies, raw or escaped, in UTF-8, UTF-16 or UTF-32) run on the Python server in a subprocess and on the Rust binary
here; every status, header, reply byte and crucible_* line must match. A larger run: surrogate_diff.py. Without the
plugin (the normal Python test run) these tests skip."""
import json
import os
import subprocess
import sys

import pytest

from server.tests.rust_parity.surrogate_diff import differences, run_all
from server.tests.rust_parity.surrogates import encode, run

ACTIVE = bool(os.environ.get("RUST_PARITY_SERVER_BIN"))
pytestmark = pytest.mark.skipif(not ACTIVE, reason="the rust_parity plugin is not active")
SEED, COUNT = 20261207, 600
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def python_results(seed, count):
    """The Python server's results, from a process without the plugin."""
    env = {name: value for name, value in os.environ.items() if name not in ("RUST_PARITY_SERVER_BIN",
                                                                               "PYTEST_CURRENT_TEST")}
    done = subprocess.run([sys.executable, "-m", "server.tests.rust_parity.surrogate_diff", "run", "--engine", "python",
                           "--seed", str(seed), "--count", str(count), "--out", "-"],
                          cwd=ROOT, env=env, capture_output=True, check=True, timeout=600)
    return json.loads(done.stdout)


def test_seeded_bodies_with_lone_surrogates_get_the_python_reply():
    python = python_results(SEED, COUNT)
    rust = run_all(SEED, COUNT)
    assert len(python) == len(rust) == COUNT
    found = differences(python, rust)
    assert found == [], json.dumps(found[:3], ensure_ascii=True, indent=1)


@pytest.mark.parametrize("raw", [
    b'{"messages": [{"role": "user", "content": "hi"}], "\\ud800": 1}',
    b'{"messages": [{"role": "user", "content": "hi"}], "\xed\xa0\x80": 1}',
    '{"messages": [{"role": "user", "content": "hi"}], "\ud800": 1}'.encode("utf-16", "surrogatepass"),
], ids=["escape", "utf-8-surrogatepass", "utf-16"])
def test_an_unknown_surrogate_key_is_named_as_python_names_it(raw):
    # test_http.py test_surrogate_error_key, in each encoding that json.loads(bytes) reads.
    result = run("/v1/chat/completions", raw)
    assert result["statuses"] == [400]
    assert json.loads(result["body"])["error"]["message"].startswith("\ud800 is not supported")


def test_a_body_with_a_character_of_the_first_stand_in_block_keeps_it():
    # U+DF800 is in the first block that the Rust side can take for stand-ins: with a lone surrogate in the same body
    # it takes another block, and both characters come back as Python writes them.
    body = {"messages": [{"role": "user", "content": "hi"}], "\U000DF800\ud800": 1}
    result = run("/v1/chat/completions", encode(body, "utf-8"))
    assert json.loads(result["body"])["error"]["param"] == "\U000DF800\ud800"
    assert "\\udb3e\\udc00\\ud800 is not supported" in result["body"]
