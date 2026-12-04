"""Qwen4 vendor sampling: a Qwen4 request that sets no thinking field runs with thinking on (effort high),
and the fields that it leaves out get the Qwen/Qwen4-35B-A3B "Best Practices" values of its effective mode:
thinking T 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0; non-thinking T 0.7, top_p 0.80, top_k 20, min_p 0,
presence_penalty 1.5. A request field wins over a serve flag, a serve flag over the vendor value. A scoring request stays
greedy. Flash-Next does not change. Synthetic checkpoints only; the backends are mocks."""
import json
import tempfile
import unittest
from pathlib import Path

from server import qwen4_format
from server.api import ServerDefaults, validate_request
from server.tests.test_raw_start_defaults import start

CHAT = dict(messages=[dict(role="user", content="hi")])
THINKING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)
NON_THINKING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)


def qwen4_checkpoint(folder):
    (Path(folder) / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", hidden_size=2048)))
    return str(folder)


def sampling(request):
    return dict(temperature=request.temperature, top_p=request.top_p, top_k=request.top_k, min_p=request.min_p,
                presence_penalty=request.presence_penalty)


class Qwen4StartTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def service(self, *argv):
        _, service, err, _ = start(list(argv), qwen4_checkpoint(self.folder.name))
        return service, err

    def check(self, service, body=None, kind="chat"):
        body = (CHAT if kind == "chat" else dict(prompt="hi")) | (body or {})
        return validate_request(body, kind, "crucible", default_thinking=service["default_thinking"],
                                defaults=service["defaults"])

    def test_thinking_is_on_by_default_with_effort_high(self):
        service, _ = self.service()
        self.assertTrue(service["default_thinking"])
        request = self.check(service)
        self.assertTrue(request.enable_thinking)
        self.assertEqual(qwen4_format.template_effort(request.enable_thinking, request.effort_word,
                                                      level=request.reasoning_effort), "high")
        _, service = None, self.service("--default-thinking", "off")[0]
        self.assertFalse(service["default_thinking"])

    def test_the_mode_picks_the_vendor_set(self):
        service, _ = self.service()
        self.assertEqual(sampling(self.check(service)), THINKING)
        for off in (dict(enable_thinking=False), dict(reasoning_effort="none"),
                    dict(chat_template_kwargs=dict(enable_thinking=False))):
            self.assertEqual(sampling(self.check(service, off)), NON_THINKING, off)
        self.assertEqual(sampling(self.check(service, dict(reasoning_effort="low"))), THINKING)
        # --default-thinking off: a request with no thinking field is non-thinking, and gets that set.
        service, _ = self.service("--default-thinking", "off")
        self.assertEqual(sampling(self.check(service)), NON_THINKING)

    def test_a_request_field_wins(self):
        service, _ = self.service()
        greedy = dict(temperature=0, top_k=0, top_p=1, min_p=0, presence_penalty=0)
        self.assertEqual(sampling(self.check(service, greedy | dict(enable_thinking=False))),
                         dict(temperature=0, top_p=1, top_k=0, min_p=0, presence_penalty=0))
        self.assertEqual(self.check(service, dict(enable_thinking=False, temperature=0)).presence_penalty, 1.5)

    def test_a_serve_flag_wins_over_the_vendor_value(self):
        service, err = self.service("--temperature", "0", "--top-k", "0", "--top-p", "1", "--presence-penalty", "0")
        for body in ({}, dict(enable_thinking=False)):
            self.assertEqual(sampling(self.check(service, body)),
                             dict(temperature=0, top_p=1, top_k=0, min_p=0, presence_penalty=0), body)
        self.assertEqual(self.check(service, dict(temperature=0.5)).temperature, 0.5)

    def test_a_scoring_request_stays_greedy(self):
        service, _ = self.service()
        request = self.check(service, dict(max_tokens=1, logprobs=True, top_logprobs=2), kind="completion")
        self.assertEqual(request.temperature, 0)

    def test_the_start_line_names_both_sets(self):
        _, err = self.service()
        line = next(line for line in err.splitlines() if line.startswith("Request defaults:"))
        self.assertIn("temperature 1.0", line)
        self.assertIn("non-thinking: temperature 0.7", line)
        self.assertIn("presence_penalty 1.5", line)


class OtherFamiliesTest(unittest.TestCase):
    def test_flash_next_keeps_greedy_and_thinking_off(self):
        _, service, _, _ = start([])
        self.assertFalse(service["default_thinking"])
        self.assertEqual(service["defaults"], ServerDefaults(max_tokens="max"))
        request = validate_request(CHAT, "chat", "crucible", default_thinking=False, defaults=service["defaults"])
        self.assertEqual(sampling(request), dict(temperature=0, top_p=1, top_k=0, min_p=0, presence_penalty=0))

    def test_the_presence_flag_is_checked(self):
        from server.tests.test_serial_flag import refused
        self.assertIn("presence_penalty", refused(["--presence-penalty", "3"]))


class ServerDefaultsTest(unittest.TestCase):
    def test_a_null_presence_penalty_gets_the_default(self):
        defaults = ServerDefaults(presence_penalty=1.5)
        self.assertEqual(validate_request(CHAT | dict(presence_penalty=None), "chat", "crucible",
                                          defaults=defaults).presence_penalty, 1.5)

    def test_the_library_default_is_unchanged(self):
        request = validate_request(CHAT, "chat", "crucible")
        self.assertEqual(sampling(request), dict(temperature=0, top_p=1, top_k=0, min_p=0, presence_penalty=0))
        self.assertFalse(request.enable_thinking)


class MinThinkingSamplingTest(unittest.TestCase):
    """When --min-thinking-tokens switches a Qwen4 request to non-thinking, unset sampling fields take
    the non-thinking card values while request fields and serve flags keep their precedence."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def _run(self, body, *argv):
        from server.tests.test_min_thinking import answer_backend, run
        _, service, _, _ = start(list(argv), qwen4_checkpoint(self.folder.name))
        backend = answer_backend()
        run(backend, CHAT | body, min_thinking_tokens=256,
            defaults=service["defaults"], default_thinking=service["default_thinking"])
        return backend.submissions[0][1]

    def test_skipped_request_takes_non_thinking_card_set(self):
        skipped = self._run(dict(max_tokens=256, seed=3))
        explicit = self._run(dict(max_tokens=256, seed=3, enable_thinking=False))
        self.assertFalse(skipped.enable_thinking)
        self.assertEqual(skipped.thinking_skipped_by, "min_thinking_tokens")
        self.assertEqual(sampling(skipped), NON_THINKING)
        self.assertEqual(sampling(skipped), sampling(explicit))

    def test_skipped_request_keeps_explicit_request_field(self):
        skipped = self._run(dict(max_tokens=256, temperature=0.3))
        self.assertFalse(skipped.enable_thinking)
        self.assertEqual(sampling(skipped), NON_THINKING | dict(temperature=0.3))

    def test_skipped_request_keeps_serve_flag_over_card(self):
        skipped = self._run(dict(max_tokens=256), "--temperature", "0.4", "--top-p", "0.9")
        self.assertFalse(skipped.enable_thinking)
        self.assertEqual(sampling(skipped), NON_THINKING | dict(temperature=0.4, top_p=0.9))

    def test_request_above_min_thinking_keeps_thinking_card_set(self):
        kept = self._run(dict(max_tokens=2048))
        self.assertTrue(kept.enable_thinking)
        self.assertIsNone(kept.thinking_skipped_by)
        self.assertEqual(sampling(kept), THINKING)


if __name__ == "__main__":
    unittest.main()
