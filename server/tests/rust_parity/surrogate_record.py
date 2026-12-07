"""Record the parsed request bodies of the Python server while server/tests runs (the corpus of surrogate_diff.py).

Use (the Python server, not the plugin): SURROGATE_CORPUS_OUT=FILE python -m pytest -p
server.tests.rust_parity.surrogate_record server/tests. Each body that read_body parsed goes to FILE once, as one JSON
line {"path", "body"}. Run surrogate_diff.py --corpus FILE to shrink it into surrogate_corpus.json."""
import json
import os
import threading

LOCK = threading.Lock()
SEEN = set()


def pytest_configure(config):
    out = os.environ.get("SURROGATE_CORPUS_OUT")
    if not out:
        return
    import server.http as python_http
    original = python_http.handler_for

    def handler_for(service):
        handler = original(service)
        read_body = handler.read_body

        def recording(self):
            body = read_body(self)
            try:
                text = json.dumps({"path": self.path, "body": body}, allow_nan=False, sort_keys=False)
            except (TypeError, ValueError):
                return body
            with LOCK:
                if text not in SEEN:
                    SEEN.add(text)
                    with open(out, "a", encoding="utf-8") as stream:
                        stream.write(text + "\n")
            return body

        handler.read_body = recording
        return handler

    python_http.handler_for = handler_for
    import sys
    for name, module in list(sys.modules.items()):
        if name.startswith("server") and module is not None and getattr(module, "handler_for", None) is original:
            module.handler_for = handler_for
