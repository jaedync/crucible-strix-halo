"""Phase-dependent thinking vs output sampling (issue #17): validation, presets, payload, and continuations."""
import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from server.api import ApiError, OutputSampling, ServerDefaults, validate_request
from server.backend import EngineBackend
from server.batch_backend import BatchedEngineBackend
from server.http import continuation_request
from server.qwen4_format import VENDOR_NON_THINKING, VENDOR_THINKING
from server.tests.serve_fixtures import PiecesTokenizer, ScriptBackend, chat, invoke, token_events

FAKE_BATCH = Path(__file__).parent / "fake_batch_engine.py"
FAKE_SERIAL = Path(__file__).parent / "fake_engine.py"


def chat_body(**extra):
    return dict(model="crucible", messages=[{"role": "user", "content": "hi"}], max_tokens=16, seed=7,
                enable_thinking=True) | extra


def test_output_sampling_inherits_base_fields_and_overrides_specified():
    req = validate_request(
        chat_body(temperature=1.0, top_k=20, top_p=0.95, min_p=0.05, presence_penalty=0.25,
                  output_sampling=dict(temperature=0.0, presence_penalty=1.5)),
        "chat", "crucible",
    )
    assert req.output_sampling == OutputSampling(
        temperature=0.0, top_k=20, top_p=0.95, min_p=0.05,
        presence_penalty=1.5, frequency_penalty=0.0, repetition_penalty=1.0,
    )
    assert req.supplied_output_sampling is True


def test_output_sampling_null_is_unset():
    plain = validate_request(chat_body(), "chat", "crucible")
    with_null = validate_request(chat_body(output_sampling=None), "chat", "crucible")
    assert plain.output_sampling is None
    assert with_null == plain


def test_output_sampling_validation_errors():
    for bad in (1, "greedy", [], True):
        with pytest.raises(ApiError) as caught:
            validate_request(chat_body(output_sampling=bad), "chat", "crucible")
        assert caught.value.status == 400 and caught.value.param == "output_sampling"

    with pytest.raises(ApiError) as caught:
        validate_request(chat_body(output_sampling=dict(seed=9)), "chat", "crucible")
    assert caught.value.status == 400 and caught.value.param == "output_sampling"

    for field, val in (("temperature", -0.1), ("temperature", 2.5), ("temperature", math.nan),
                       ("top_k", -1), ("top_k", 300000), ("top_p", 1.1), ("min_p", -0.01),
                       ("presence_penalty", 2.5), ("frequency_penalty", -3.0), ("repetition_penalty", 0.0)):
        with pytest.raises(ApiError) as caught:
            validate_request(chat_body(output_sampling={field: val}), "chat", "crucible")
        assert caught.value.status == 400
        assert caught.value.param == f"output_sampling.{field}"


def test_output_sampling_rejected_on_completions():
    body = dict(model="crucible", prompt="hello", max_tokens=8, seed=7, output_sampling=dict(temperature=0.0))
    with pytest.raises(ApiError) as caught:
        validate_request(body, "completion", "crucible")
    assert caught.value.status == 400 and caught.value.param == "output_sampling"


def test_output_sampling_preset_applies_only_to_thinking_without_explicit_override():
    defaults = ServerDefaults.checked(**VENDOR_THINKING, output_sampling_preset="vendor-non-thinking")
    thinking_req = validate_request(chat_body(enable_thinking=True), "chat", "crucible", defaults=defaults)
    assert thinking_req.output_sampling == OutputSampling(
        temperature=VENDOR_NON_THINKING["temperature"],
        top_k=VENDOR_NON_THINKING["top_k"],
        top_p=VENDOR_NON_THINKING["top_p"],
        min_p=VENDOR_NON_THINKING["min_p"],
        presence_penalty=VENDOR_NON_THINKING["presence_penalty"],
    )
    assert thinking_req.supplied_output_sampling is False

    # Non-thinking request keeps its own sampling without overriding via preset.
    non_thinking_req = validate_request(chat_body(enable_thinking=False, temperature=0.3),
                                        "chat", "crucible", defaults=defaults)
    assert non_thinking_req.output_sampling is None
    assert non_thinking_req.temperature == 0.3

    # Explicit client output_sampling wins over preset.
    explicit = validate_request(chat_body(enable_thinking=True, output_sampling=dict(temperature=0.0)),
                                "chat", "crucible", defaults=defaults)
    assert explicit.output_sampling.temperature == 0.0
    assert explicit.supplied_output_sampling is True

    # Invalid preset refused at startup.
    with pytest.raises(ApiError):
        ServerDefaults.checked(output_sampling_preset="unknown")


def test_default_preset_none_leaves_output_sampling_unset():
    defaults = ServerDefaults.checked(**VENDOR_THINKING)
    assert defaults.output_sampling_preset == "none"
    req = validate_request(chat_body(enable_thinking=True), "chat", "crucible", defaults=defaults)
    assert req.output_sampling is None


def test_continuation_request_propagates_penalty_prompt_and_phase():
    # Neutral thinking penalties + penalized output_sampling must still carry penalty_prompt on continuation.
    req = validate_request(
        chat_body(temperature=1.0, output_sampling=dict(temperature=0.7, presence_penalty=1.5)),
        "chat", "crucible",
    )
    closed = continuation_request(req, room=10, prompt_ids=[1, 2, 3], in_thinking=False)
    assert closed.penalty_prompt == 3
    assert closed.in_thinking is False

    still_thinking = continuation_request(req, room=10, prompt_ids=[1, 2, 3], in_thinking=True)
    assert still_thinking.penalty_prompt == 3
    assert still_thinking.in_thinking is True


def test_engine_payload_unchanged_when_unset_and_wired_when_set(tmp_path):
    popen = subprocess.Popen
    env_override = dict(FAKE_OUTPUT_SAMPLING="1")
    with patch("server.backend.subprocess.Popen",
               side_effect=lambda *args, **kwargs: popen(
                   [sys.executable, str(FAKE_BATCH)],
                   **(kwargs | dict(env=(kwargs.get("env") or {}) | env_override)),
               )):
        backend = BatchedEngineBackend("unused", "unused", context=128, streams=2)
    try:
        assert backend.output_sampling_ready is True
        plain_req = validate_request(chat_body(), "chat", "crucible")
        plain_job = backend.submit([1, 2], plain_req)
        while plain_job.events.get(timeout=5)["event"] != "done":
            pass
        assert "output_sampling" not in plain_job.payload
        assert "think_end_id" not in plain_job.payload
        assert "in_thinking" not in plain_job.payload

        phased_req = validate_request(
            chat_body(temperature=1.0, output_sampling=dict(temperature=0.0, presence_penalty=1.5)),
            "chat", "crucible",
        )
        phased_job = backend.submit([1, 2], phased_req, think_end_id=248069)
        while phased_job.events.get(timeout=5)["event"] != "done":
            pass
        assert phased_job.payload["output_sampling"] == dict(
            temperature=0.0, top_k=0, top_p=1.0, min_p=0.0,
            presence_penalty=1.5, frequency_penalty=0.0, repetition_penalty=1.0,
        )
        assert phased_job.payload["think_end_id"] == 248069
        assert phased_job.payload["in_thinking"] == 1
        assert "penalty_prompt" not in phased_job.payload

        # Closed continuation sends in_thinking=0 and penalty_prompt.
        cont_req = continuation_request(phased_req, room=8, prompt_ids=[1, 2], in_thinking=False)
        cont_job = backend.submit([1, 2, 3, 248069], cont_req, think_end_id=248069)
        while cont_job.events.get(timeout=5)["event"] != "done":
            pass
        assert cont_job.payload["in_thinking"] == 0
        assert cont_job.payload["penalty_prompt"] == 2
    finally:
        backend.close()


def test_engine_without_output_sampling_capability_refuses_with_400():
    popen = subprocess.Popen
    with patch("server.backend.subprocess.Popen",
               side_effect=lambda *args, **kwargs: popen([sys.executable, str(FAKE_SERIAL)], **kwargs)):
        backend = EngineBackend("unused", "unused", context=32)
    try:
        assert backend.output_sampling_ready is False
        req = validate_request(chat_body(output_sampling=dict(temperature=0.0)), "chat", "crucible")
        with pytest.raises(ApiError) as caught:
            backend.submit([1], req)
        assert caught.value.status == 400 and caught.value.code == "output_sampling_unsupported"
    finally:
        backend.close()


def test_http_end_to_end_with_output_sampling():
    backend = ScriptBackend(token_events(["hi"]))
    backend.output_sampling_ready = True
    response = invoke(backend, PiecesTokenizer(["hi"]),
                      chat(temperature=1.0, enable_thinking=True, output_sampling=dict(temperature=0.0)))
    assert response.statuses[0] == 200
    assert backend.submissions[0][1].output_sampling.temperature == 0.0


def test_lenient_refuses_repeat_last_n_when_output_sampling_penalized():
    from server.lenient import lenient_body
    with pytest.raises(ApiError) as caught:
        lenient_body(chat_body(repeat_last_n=64, output_sampling=dict(presence_penalty=1.5)))
    assert caught.value.status == 400 and caught.value.param == "repeat_last_n"


def test_engine_dict_emits_neutral_penalties_to_override_thinking_penalties():
    # P-H1: when thinking phase has non-neutral penalties and output_sampling resets them to neutral,
    # engine_dict() must still emit all three penalty keys so the engine does not inherit thinking penalties.
    req = validate_request(
        chat_body(
            temperature=1.0, presence_penalty=1.5, frequency_penalty=0.5, repetition_penalty=1.2,
            output_sampling=dict(temperature=0.7, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0),
        ),
        "chat", "crucible",
    )
    out_dict = req.output_sampling.engine_dict()
    assert out_dict["presence_penalty"] == 0.0
    assert out_dict["frequency_penalty"] == 0.0
    assert out_dict["repetition_penalty"] == 1.0


def test_preset_does_not_override_explicit_client_sampling():
    # P-M1: explicit client sampling (such as temperature=0 for a deterministic canary) must not be overridden
    # by --output-sampling-preset vendor-non-thinking unless the client also sends output_sampling.
    defaults = ServerDefaults.checked(**VENDOR_THINKING, output_sampling_preset="vendor-non-thinking")
    greedy_req = validate_request(chat_body(enable_thinking=True, temperature=0), "chat", "crucible", defaults=defaults)
    assert greedy_req.temperature == 0.0
    assert greedy_req.output_sampling is None

    custom_top_p = validate_request(chat_body(enable_thinking=True, top_p=0.5), "chat", "crucible", defaults=defaults)
    assert custom_top_p.output_sampling is None

    # Omitting all sampling fields still applies the preset.
    defaulted = validate_request(chat_body(enable_thinking=True), "chat", "crucible", defaults=defaults)
    assert defaulted.output_sampling is not None
    assert defaulted.output_sampling.temperature == VENDOR_NON_THINKING["temperature"]


def test_cli_rejects_serial_with_output_sampling_preset():
    # P-M2: --serial combined with --output-sampling-preset vendor-non-thinking must fail at startup (exit 2).
    root = Path(__file__).resolve().parents[2]
    res = subprocess.run(
        [sys.executable, "-m", "server", "/nonexistent", "--serial",
         "--output-sampling-preset", "vendor-non-thinking"],
        cwd=root, capture_output=True, text=True,
    )
    assert res.returncode == 2
    assert "--output-sampling-preset" in res.stderr


def test_missing_think_end_id_on_tokenizer_refuses_output_sampling():
    # P-L1: a tokenizer with think_end_id=None must raise ApiError instead of falling back to markers[0].
    popen = subprocess.Popen
    env_override = dict(FAKE_OUTPUT_SAMPLING="1")
    with patch("server.backend.subprocess.Popen",
               side_effect=lambda *args, **kwargs: popen(
                   [sys.executable, str(FAKE_BATCH)],
                   **(kwargs | dict(env=(kwargs.get("env") or {}) | env_override)),
               )):
        backend = BatchedEngineBackend("unused", "unused", context=128, streams=2)
    try:
        req = validate_request(chat_body(output_sampling=dict(temperature=0.0)), "chat", "crucible")
        with pytest.raises(ApiError, match="think-end"):
            backend.submit([1, 2], req, think_end_id=None)
    finally:
        backend.close()
