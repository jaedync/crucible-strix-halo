"""pytest plugin: -p server.tests.rust_parity.plugin with RUST_PARITY_SERVER_BIN set. See __init__.py."""
import http.server
import inspect
import os
import sys

import pytest

from server.tests.rust_parity.binary import BIN_ENV

_PATCHED = False
_ORIGINAL_SERVICE = None  # the Python Service class, kept for the canary test


def _guard(*args, **kwargs):
    raise AssertionError("rust_parity: the Python Service ran; the adapter missed a path")


def pytest_configure(config):
    global _PATCHED, _ORIGINAL_SERVICE
    path = os.environ.get(BIN_ENV)
    if not path or not os.access(path, os.X_OK):
        raise pytest.UsageError(f"rust_parity: set {BIN_ENV} to the built crucible-server binary")
    from server.tests.rust_parity import service as rust
    real_server = http.server.ThreadingHTTPServer
    http.server.ThreadingHTTPServer = rust.make_http_server(real_server)
    import server.http as python_http
    original_service, original_handler_for = python_http.Service, python_http.handler_for
    replacements = {id(original_service): rust.RustService, id(original_handler_for): rust.handler_for,
                    id(real_server): http.server.ThreadingHTTPServer}
    for name, module in list(sys.modules.items()):
        if not (name == "server" or name.startswith("server.")) or module is None:
            continue
        for attribute, value in list(vars(module).items()):
            if id(value) in replacements and value in (original_service, original_handler_for, real_server):
                setattr(module, attribute, replacements[id(value)])
    # inspect.signature(Service) gives the Python defaults (test_lenient_fields reads one).
    rust.RustService.__signature__ = inspect.signature(original_service)
    rust.RustService.python_init_signature = inspect.signature(original_service.__init__)
    original_service.__init__ = _guard
    _ORIGINAL_SERVICE = original_service
    # server/__main__.py main() runs in the Rust binary (src/cli); its collaborators stay the Python names.
    import server.__main__ as python_main
    from server.tests.rust_parity import startup
    startup.record_originals(python_main)
    python_main.main = startup.rust_main
    startup.wrap_module_entry(python_main)
    startup.rewrite_module_runs(path)
    _PATCHED = True


def pytest_unconfigure(config):
    if _PATCHED:
        from server.tests.rust_parity.binary import close
        close()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    from server.tests.rust_parity import binary
    item.rust_calls_before, item.rust_served_before = binary.CALLS, binary.served() or 0
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Each test's count of control calls to the Rust binary (setup and call), as the junit property rust_calls.
    junitxml reads the properties from the teardown report, so they go in before the teardown runs."""
    from server.tests.rust_parity import binary
    item.user_properties.append(("rust_calls", binary.CALLS - getattr(item, "rust_calls_before", binary.CALLS)))
    item.user_properties.append(("rust_requests", (binary.served() or 0) - getattr(item, "rust_served_before", 0)))
    yield


def pytest_report_header(config):
    return f"rust_parity: {os.environ.get(BIN_ENV)}"
