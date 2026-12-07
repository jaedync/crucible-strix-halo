"""The canary of the parity adapter: under the plugin, every reply comes from the Rust binary.

Without the plugin (the normal Python test run) these tests skip."""
import http.client
import json
import os
from http.server import ThreadingHTTPServer

import pytest

from server.tests.serve_fixtures import PiecesTokenizer, ScriptBackend, chat, invoke, token_events

ACTIVE = bool(os.environ.get("RUST_PARITY_SERVER_BIN"))
pytestmark = pytest.mark.skipif(not ACTIVE, reason="the rust_parity plugin is not active")


def test_python_service_is_replaced():
    import server.http as python_http
    from server.tests.rust_parity.service import RustService
    assert python_http.Service is RustService


def test_an_invoke_reply_carries_the_rust_canary_and_the_adapter_removes_it():
    from server.tests.rust_parity.binary import binary
    backend = ScriptBackend(token_events(["hi"]))
    response = invoke(backend, PiecesTokenizer(["hi"]), chat())
    assert response.statuses == [200]
    assert "X-Crucible-Rust" not in response.headers  # the adapter counted it and took it out
    assert response.handler._rust_canary == 1 and response.handler._rust_statuses == 1
    assert binary().process.poll() is None


def test_a_listener_belongs_to_the_rust_process():
    from server.http import Service, handler_for
    from server.tests.rust_parity import canary
    from server.tests.rust_parity.binary import binary
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(Service(ScriptBackend(token_events(["a"])),
                                                                         PiecesTokenizer(["a"]))))
    try:
        port = server.server_address[1]
        assert canary.owns_listener(binary().pid, port)
        assert not canary.owns_listener(os.getpid(), port)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        connection.request("POST", "/v1/chat/completions", json.dumps(chat()),
                           {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
        reply = connection.getresponse()
        assert reply.status == 200 and reply.getheader("Server") == "Crucible/0.1"
        connection.close()
    finally:
        server.server_close()


def test_an_option_set_after_the_start_reaches_rust_or_fails():
    from server.http import Service
    from server.tests.rust_parity.service import NotParity
    service = Service(ScriptBackend([]), PiecesTokenizer([]))
    service.remote()
    service.default_thinking = True  # Python reads it at each request
    with pytest.raises(NotParity, match="cannot change model"):
        service.model = "other"


def test_the_python_service_cannot_run():
    import server.http as python_http
    from server.tests.rust_parity import plugin
    assert plugin._PATCHED
    with pytest.raises(AssertionError, match="Python Service ran"):
        plugin._ORIGINAL_SERVICE(ScriptBackend([]), PiecesTokenizer([]))
