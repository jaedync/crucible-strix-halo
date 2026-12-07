"""The live switch of the official SDK tests. CRUCIBLE_LIVE_BASE_URL points the SDK test classes at
a running server. Here the running server is the real HTTP layer on the CPU fake backend in this process, so the check needs no
GPU: the tests that need recorded token scripts skip with the fake-backend reason, and the rest pass against the given URL."""
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
try:
    import anthropic
    import openai
except ImportError:
    anthropic = openai = None
from server.http import Service, handler_for
from server.tests import sdk_fixture
from server.tests.sdk_fixture import RecordedBackend, RecordedTokenizer, Script, tool_block

ROOT = Path(__file__).resolve().parents[2]
MODULES = ["server/tests/test_openai_sdk.py", "server/tests/test_anthropic_sdk.py", "server/tests/test_responses_sdk.py",
           "server/tests/test_structured_formats_sdk.py"]
# The tests that need no recorded output: the server refuses each request before the engine sees it.
LIVE_SAFE = {"test_token_limit_error_names_supplied_field", "test_conflicting_limits_reject_before_submission",
             "test_invalid_stops_reject_before_submission", "test_models_and_unknown_model",
             "test_errors_have_the_anthropic_types", "test_state_fields_are_refused", "test_a_refused_schema_is_an_sdk_error"}


class LiveRootTests(unittest.TestCase):
    def test_root_normalizes_the_url(self):
        for value, want in (("", ""), ("  ", ""), ("http://127.0.0.1:9/", "http://127.0.0.1:9"),
                            ("http://127.0.0.1:9/v1", "http://127.0.0.1:9"), ("http://h:9/v1/", "http://h:9")):
            with self.subTest(value=value):
                self.assertEqual(sdk_fixture.live_root({sdk_fixture.LIVE_ENV: value}), want)
        self.assertEqual(sdk_fixture.live_root({}), "")

    def test_without_the_switch_the_fake_backend_runs(self):
        if os.environ.get(sdk_fixture.LIVE_ENV):
            self.skipTest("the switch is set in this process")
        self.assertEqual(sdk_fixture.LIVE, "")
        from server.tests import test_sdk_live
        cases = [value for value in vars(test_sdk_live).values() if isinstance(value, type) and issubclass(value, unittest.TestCase)]
        self.assertTrue(cases)
        self.assertTrue(all(getattr(case, "__unittest_skip__", False) for case in cases))   # the live cases need the switch


class StructuredBackend(RecordedBackend):
    constraint_ready = True


class ShapeBackend(StructuredBackend):
    """Answers by the shape of the request, as the model would: the sum after a tool result, a call when tools are on, a
    city for a JSON schema, else a few sentences. It runs the live cases on the CPU (their SDK calls and checks)."""
    CITY = ('{"name": "Paris",', ' "country": "France",', ' "population_millions": 2.1}')
    TEXT = ("The sky is pale", " at dawn.", " It is blue at noon.")

    def submit(self, ids, request):
        last = request.messages[-1]["role"] if request.messages else "user"
        kind = (request.constraint or {}).get("kind")
        if last == "tool":
            pieces = ("The sum is", " 42.")
        elif request.tools and request.tool_choice != "none":
            pieces = (tool_block(),)
        elif kind == "json_schema":
            pieces = self.CITY
        else:
            pieces = self.TEXT
        self.scripts.append(Script(pieces))
        return super().submit(ids, request)


def run_live(case, backend, modules, record=None):
    """pytest of `modules` in a child process with the live switch on `backend` (the real HTTP layer). The junit cases."""
    tokenizer = RecordedTokenizer()
    backend = backend(tokenizer)
    handler = handler_for(Service(backend, tokenizer))
    handler.log_message = lambda *args: None
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "junit.xml"
            env = dict(os.environ, **{sdk_fixture.LIVE_ENV: f"http://127.0.0.1:{server.server_address[1]}/v1"})
            env.pop("CRUCIBLE_PI_AI_DIR", None)
            env.pop("CRUCIBLE_LIVE_RECORD", None)
            if record:
                env["CRUCIBLE_LIVE_RECORD"] = str(record)
            run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist",
                                  f"--junitxml={junit}", *modules], cwd=ROOT, env=env, capture_output=True, text=True,
                                 timeout=120)
            case.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])
            return {c.get("name"): c for c in ET.parse(junit).iter("testcase")}, backend
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@unittest.skipUnless(openai and anthropic, "install server/tests/requirements-sdk.txt for SDK compatibility checks")
class LiveSwitchTests(unittest.TestCase):
    def test_live_cases_run_on_a_shape_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp) / "record.jsonl"
            cases, backend = run_live(self, ShapeBackend, ["server/tests/test_sdk_live.py"], record)
            rows = [json.loads(line) for line in record.read_text().splitlines()]
        self.assertEqual(len(cases), 11)
        self.assertTrue(all(c.find("skipped") is None for c in cases.values()), list(cases))
        self.assertTrue(all(request.max_tokens <= 256 and request.temperature == 0 for request in backend.requests))
        self.assertEqual(sum(row["case"] == "doc_example" for row in rows), 3)
        self.assertEqual(len({text for row in rows if row["case"] == "exactness" for text in row["texts"].values()}), 1)

    def test_live_mode_skips_fake_tests_and_runs_the_rest(self):
        cases, backend = run_live(self, StructuredBackend, MODULES)
        ran = {name for name, case in cases.items() if case.find("skipped") is None}
        self.assertEqual(ran, LIVE_SAFE)
        reasons = {name: case.find("skipped").get("message", "") for name, case in cases.items() if name not in ran}
        self.assertTrue(all(sdk_fixture.NEEDS_FAKE in why for why in reasons.values()), reasons)
        self.assertGreaterEqual(len(reasons), 30)
        self.assertEqual(backend.requests, [])   # no test sent a request that reached the engine


if __name__ == "__main__":
    unittest.main()
