"""The defaults of a raw start (python3 -m server CKPT, no flags) are the useful ones of ./crucible start:
a 262,144-token context with no YaRN, the conversation cache of the batched server, and --clamp-max-tokens on. A raw start
with the old 32,768 context refused a client's prompt plus max_tokens with HTTP 400, and the client compacted at once.
Synthetic checkpoints only; the backends are mocks."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import server.__main__ as startup
from server import qwen4_format
from server.rope import ROPE_ENV, ROPE_NATIVE_POSITIONS


def start(argv, checkpoint="checkpoint"):
    """main() with mocked backends, tokenizer, listener and Service. Returns (backend mock, Service kwargs, stderr text,
    the CRUCIBLE_ROPE_MODE value that the engine start saw)."""
    listener = MagicMock()
    listener.serve_forever.side_effect = KeyboardInterrupt
    seen = {}

    def backend_start(*args, **kwargs):
        seen["rope"] = os.environ.get(ROPE_ENV)
        return MagicMock()
    err = io.StringIO()
    environ = {key: value for key, value in os.environ.items() if key != ROPE_ENV}
    with patch.dict(os.environ, environ, clear=True), patch.object(sys, "argv", ["crucible", checkpoint, *argv]), \
            patch.object(startup.signal, "signal"), patch.object(startup, "ModelTokenizer"), \
            patch.object(startup, "ThreadingHTTPServer", return_value=listener), \
            patch.object(startup, "Service") as service, patch.object(startup, "handler_for"), \
            patch.object(startup, "EngineBackend", side_effect=backend_start) as serial, \
            patch("server.batch_backend.BatchedEngineBackend", side_effect=backend_start) as batched, \
            patch.object(sys, "stderr", err):
        assert startup.main() == 0
    backend = serial if serial.called else batched
    return backend, service.call_args.kwargs, err.getvalue(), seen["rope"]


def qwen4_checkpoint(folder):
    (Path(folder) / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", hidden_size=2048)))
    return str(folder)


def context_of(backend):
    return backend.call_args.args[2]


class RawStartDefaultsTest(unittest.TestCase):
    def test_flash_next_starts_at_the_plain_context_with_the_cache_and_the_clamp(self):
        backend, service, err, rope = start([])
        self.assertEqual(context_of(backend), 262144)
        self.assertEqual(backend.call_args.kwargs["streams"], 1)
        self.assertEqual(backend.call_args.kwargs["conversation_cache_mib"], 9700)
        self.assertEqual(backend.call_args.kwargs["engine_options"], ("--host-reserve-mib", "11264"))
        self.assertTrue(backend.call_args.kwargs["session_replay"])
        self.assertEqual(backend.call_args.kwargs["fit"], "auto")  # a smaller machine starts through the memory fit
        self.assertTrue(service["clamp_max_tokens"])
        self.assertIsNone(rope)  # the default never turns YaRN on
        self.assertIsNone(service["rope_word"])
        self.assertNotIn("NOTICE", err)
        self.assertNotIn("rope:", err)

    def test_qwen4_starts_at_the_same_context_without_yarn(self):
        with tempfile.TemporaryDirectory() as folder:
            backend, service, err, rope = start([], qwen4_checkpoint(folder))
        self.assertEqual(Path(backend.call_args.args[0]).name, qwen4_format.ENGINE_NAME)
        self.assertEqual(context_of(backend), 262144)
        self.assertEqual(backend.call_args.kwargs["conversation_cache_mib"], 9700)
        self.assertEqual(backend.call_args.kwargs["engine_options"], ("--host-reserve-mib", "11264"))
        self.assertTrue(service["clamp_max_tokens"])
        self.assertIsNone(rope)
        self.assertIsNone(service["rope_word"])
        self.assertNotIn("NOTICE", err)

    def test_serial_gets_the_context_but_no_cache(self):
        # The serial engine has no memory fit, and --dflash (serial only) refuses a cache: the cache stays off there.
        backend, service, err, _ = start(["--serial"])
        self.assertEqual(context_of(backend), 262144)
        self.assertEqual(backend.call_args.args[3], 0)
        self.assertNotIn("--host-reserve-mib", backend.call_args.kwargs["engine_options"])
        self.assertIn("NOTICE: the conversation cache is off", err)

    def test_explicit_values_win(self):
        backend, service, err, _ = start(["--ctx", "32768", "--conversation-cache-mib", "0", "--no-clamp-max-tokens"])
        self.assertEqual(context_of(backend), 32768)
        self.assertEqual(backend.call_args.kwargs["conversation_cache_mib"], 0)
        self.assertEqual(backend.call_args.kwargs["engine_options"], ())
        self.assertFalse(backend.call_args.kwargs["session_replay"])
        self.assertFalse(service["clamp_max_tokens"])
        self.assertIn("NOTICE: the conversation cache is off", err)
        # An explicit cache keeps the engine's own host reserve unless the flag is given (the command stays as before).
        backend, _, _, _ = start(["--conversation-cache-mib", "4096"])
        self.assertEqual(backend.call_args.kwargs["engine_options"], ())

    def test_the_old_clamp_flag_is_still_accepted(self):
        _, service, _, _ = start(["--clamp-max-tokens"])
        self.assertTrue(service["clamp_max_tokens"])

    def test_the_default_flags_of_the_cache_need_no_explicit_cache(self):
        # Options that need a conversation cache work with the default one.
        backend, _, _, _ = start(["--cache-idle-minutes", "60", "--cache-probation", "1"])
        self.assertEqual(backend.call_args.kwargs["cache_idle_minutes"], 60)

    def test_the_notice_does_not_call_zero_the_default(self):
        line = startup.conversation_cache_notice(0)
        self.assertNotIn("the default)", line)
        self.assertIn("--conversation-cache-mib 9700 --host-reserve-mib 11264", line)

    def test_a_request_without_a_count_gets_all_the_room(self):
        # The serve default of max_tokens is max, for python3 -m server and ./crucible start alike.
        _, service, _, _ = start([])
        self.assertEqual(service["defaults"].max_tokens, "max")
        _, service, _, _ = start(["--default-max-tokens", "128"])
        self.assertEqual(service["defaults"].max_tokens, 128)  # an explicit value wins

    def test_the_defaults_are_named_constants(self):
        self.assertEqual(startup.CTX_DEFAULT, ROPE_NATIVE_POSITIONS)
        self.assertEqual(startup.CONVERSATION_CACHE_MIB_DEFAULT, 9700)
        self.assertEqual(startup.HOST_RESERVE_MIB_DEFAULT, 11264)


if __name__ == "__main__":
    unittest.main()
