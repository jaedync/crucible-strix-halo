"""Memory stage 2: the server takes the layout of the engine's start-time memory fit (engine/runtime/batch_admission.h
FitServeLayout), reports the real slot count, and prints one line that names the change, the cause and the holders."""
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from server import __main__ as startup
from server import memory_fit
from server.api import ApiError, validate_request
from server.backend import ProtocolError
from server.batch_backend import BatchedEngineBackend

FAKE = Path(__file__).parent / "fake_batch_engine.py"
GIB = 1 << 30


def start(env, **options):
    """A backend on the fake engine, which gets the server's engine arguments."""
    popen = subprocess.Popen

    def launch(arguments, **keywords):
        return popen([sys.executable, str(FAKE), *arguments[1:]], **keywords)

    options = dict(dict(context=128, streams=2, output_timeout=1), **options)
    with patch.dict(os.environ, env), patch("server.backend.subprocess.Popen", side_effect=launch):
        return BatchedEngineBackend("unused", "unused", **options)


def collect(job):
    ids = []
    while True:
        event = job.events.get(timeout=5)
        assert event["event"] != "error", event
        if event["event"] == "done":
            return ids
        ids.append(event["id"])


def test_a_layout_that_fits_keeps_the_ready_event_and_the_engine_arguments(tmp_path):
    log = tmp_path / "argv.json"
    backend = start({"FAKE_SLOT_CONTEXTS": "128,128", "FAKE_ARGV_LOG": str(log)})
    try:
        assert (backend.streams, backend.context, backend.memory_fit) == (2, 128, None)
        # No new engine option on the default command line.
        assert "--fit" not in json.loads(log.read_text())
    finally:
        backend.close()


def test_fit_off_reaches_the_engine(tmp_path):
    log = tmp_path / "argv.json"
    backend = start({"FAKE_SLOT_CONTEXTS": "128,128", "FAKE_ARGV_LOG": str(log)}, fit="off")
    try:
        arguments = json.loads(log.read_text())
        assert arguments[arguments.index("--fit") + 1] == "off"
    finally:
        backend.close()
    with pytest.raises(ValueError):
        BatchedEngineBackend("unused", "unused", context=128, streams=2, fit="on")


def test_fewer_slots_queue_the_second_request_and_both_finish():
    backend = start({"FAKE_SLOT_CONTEXTS": "128", "FAKE_FIT": "streams"})
    try:
        assert (backend.streams, backend.context, backend.session_counts()) == (1, 128, (0, 1))
        fit = backend.memory_fit
        assert (fit.step, fit.requested_streams, fit.streams, fit.context) == ("streams", 2, 1, 128)
        request = validate_request(dict(prompt="x", max_tokens=8, spec=0), "completion", "crucible")
        jobs = [backend.submit([token], request) for token in (1, 9)]
        assert collect(jobs[0]) == list(range(2, 10))
        assert collect(jobs[1]) == list(range(10, 18))
        assert not backend.fatal
    finally:
        backend.close()


def test_a_cache_fit_keeps_the_slots_and_records_the_budget():
    backend = start({"FAKE_SLOT_CONTEXTS": "128,128", "FAKE_FIT": "cache", "FAKE_FIT_CACHE_MIB": "2048"},
                    conversation_cache_mib=9700)
    try:
        fit = backend.memory_fit
        assert (backend.streams, fit.requested_cache_mib, fit.cache_mib) == (2, 9700, 2048)
    finally:
        backend.close()


def test_a_context_fit_refuses_a_longer_prompt_with_400_not_5xx():
    backend = start({"FAKE_SLOT_CONTEXTS": "64", "FAKE_FIT": "context"}, streams=1)
    try:
        assert (backend.streams, backend.context) == (1, 64)
        long = validate_request(dict(prompt="x", max_tokens=80, spec=0), "completion", "crucible")
        with pytest.raises(ApiError) as error:
            backend.submit([1], long)
        assert error.value.status == 400 and error.value.code == "context_length"
        short = validate_request(dict(prompt="x", max_tokens=8, spec=0), "completion", "crucible")
        assert collect(backend.submit([1], short)) == list(range(2, 10))
    finally:
        backend.close()


@pytest.mark.parametrize("env", [
    {"FAKE_SLOT_CONTEXTS": "128"},  # fewer slots without a fit object: the old protocol check
    {"FAKE_SLOT_CONTEXTS": "128", "FAKE_FIT": "streams", "FAKE_FIT_REQUESTED": '{"streams":3,"context":128,"cache_mib":0}'},
    {"FAKE_SLOT_CONTEXTS": "128,128,128", "FAKE_FIT": "streams"},  # more slots than requested
    {"FAKE_SLOT_CONTEXTS": "128", "FAKE_FIT": "shrink"},  # an unknown step
    {"FAKE_SLOT_CONTEXTS": "128", "FAKE_FIT": "cache"},  # the cache step keeps the slots
    {"FAKE_SLOT_CONTEXTS": "64,64", "FAKE_FIT": "streams"},  # the slot step keeps --ctx
    {"FAKE_SLOT_CONTEXTS": "128,128", "FAKE_FIT": "context"},  # the context step lowers --ctx
    {"FAKE_SLOT_CONTEXTS": "128,128", "FAKE_FIT": "cache", "FAKE_FIT_CACHE_MIB": "1"},  # a budget above the request
])
def test_a_fit_that_does_not_match_the_request_is_a_protocol_error(env):
    with pytest.raises(ProtocolError):
        start(env)


def holder(pid, name, rss_gb, gtt_gb):
    return memory_fit.MemoryHolder(pid, name, int(rss_gb * 1e9), int(gtt_gb * 1e9))


def test_the_fit_line_names_old_and_new_values_the_cause_and_the_holders():
    fit = memory_fit.MemoryFit("streams", 4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB)
    line = memory_fit.fit_line(fit, [holder(4120, "ollama", 0.4, 31.2), holder(2210, "firefox", 6.1, 0)])
    assert "\n" not in line
    assert line.startswith("Memory fit: ")
    assert "4 sessions of 262,144 tokens with a 9,700 MiB conversation cache need 80.0 GiB free" in line
    assert "70.0 GiB is free" in line
    assert "Crucible starts 3 sessions of 262,144 tokens with a 2,048 MiB conversation cache" in line
    assert "PID 4120 ollama: 0.4 GB host, 31.2 GB GPU; PID 2210 firefox: 6.1 GB host, 0.0 GB GPU" in line
    assert "Crucible does not stop other programs" in line
    assert "3.05 pack" in line and "--fit off" in line
    one = memory_fit.fit_line(memory_fit.MemoryFit("context", 1, 262144, 0, 1, 131072, 0, 8 * GIB, 16 * GIB), [])
    assert "1 session of 262,144 tokens needs" in one and "Crucible starts 1 session of 131,072 tokens." in one
    assert "no readable process memory values" in one


def test_the_holder_scan_leaves_out_the_server_and_its_engine(tmp_path):
    for pid, name, gtt in ((10, "crucible", 70_000_000), (11, "python", 0), (12, "ollama", 31_000_000)):
        entry = tmp_path / str(pid)
        (entry / "fdinfo").mkdir(parents=True)
        (entry / "comm").write_text(name + "\n")
        (entry / "status").write_text("VmRSS:\t1000 kB\n")
        (entry / "fdinfo" / "5").write_text(f"drm-client-id:\t{pid}\ndrm-memory-gtt:\t{gtt} KiB\n")
    found = memory_fit.memory_holders_now(exclude={10, 11}, proc=tmp_path, uid=os.getuid())
    assert [(h.pid, h.name, h.gtt) for h in found] == [(12, "ollama", 31_000_000 * 1024)]


def test_the_start_prints_the_sessions_and_the_fit_line_and_health_reports_them():
    backend = MagicMock()
    backend.session_counts.return_value = (0, 3)
    backend.context = 262144
    backend.memory_fit = memory_fit.MemoryFit("streams", 4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB)
    backend.process.pid = 99
    listener = MagicMock()
    listener.serve_forever.side_effect = KeyboardInterrupt
    with patch.object(sys, "argv", ["crucible", "checkpoint", "--streams", "4", "--ctx", "262144"]), \
            patch.object(startup.signal, "signal"), patch.object(startup, "ModelTokenizer"), \
            patch("server.batch_backend.BatchedEngineBackend", return_value=backend) as made, \
            patch.object(startup, "ThreadingHTTPServer", return_value=listener), \
            patch.object(memory_fit, "memory_holders_now", return_value=[holder(4120, "ollama", 0.4, 31.2)]), \
            patch("sys.stderr") as err:
        assert startup.main() == 0
    text = "".join(call.args[0] for call in err.write.call_args_list)
    assert made.call_args.kwargs["fit"] == "auto"
    assert "Memory fit: 4 sessions of 262,144 tokens" in text and "PID 4120 ollama" in text
    assert "Sessions: 3 of 262,144 tokens (memory fit; 4 requested)." in text
    assert text.index("Sessions: ") < text.index("Crucible is ready at")


def test_health_reports_the_real_slot_count():
    from server.tests.serve_fixtures import PiecesTokenizer, ScriptBackend, invoke, token_events
    backend = ScriptBackend(token_events(["hi"]))
    backend.session_counts = lambda: (0, 3)
    backend.context = 262144
    response = invoke(backend, PiecesTokenizer(["hi"]), path="/health", method="GET", raw=b"")
    assert response.statuses[0] == 200
    assert json.loads(response.body) == dict(status="ok", sessions=3, context=262144)
    # A backend without the counts (the test scripts) keeps the small body.
    plain = invoke(ScriptBackend(token_events(["hi"])), PiecesTokenizer(["hi"]), path="/health", method="GET", raw=b"")
    assert json.loads(plain.body) == dict(status="ok")


def test_the_fit_line_says_when_the_holder_scan_is_not_available():
    fit = memory_fit.MemoryFit("streams", 4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB)
    line = memory_fit.fit_line(fit, None)
    assert "Programs that hold the most memory: not known (the holder scan of tools/crucible_cli is not available)" in line
    with patch.object(memory_fit, "memory_holders", None):
        assert memory_fit.memory_holders_now(exclude=set()) is None


def test_fit_with_serial_is_refused():
    with patch.object(sys, "argv", ["crucible", "checkpoint", "--serial", "--fit", "off"]), \
            patch("sys.stderr"), pytest.raises(SystemExit) as stop:
        startup.main()
    assert stop.value.code == 2
