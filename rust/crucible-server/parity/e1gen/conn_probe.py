"""The stdlib request head parse (BaseHTTPRequestHandler.handle_one_request up to the method call) on raw bytes."""
import io
from http.server import BaseHTTPRequestHandler


class Probe(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # server/http.py Handler
    def __init__(self, data):
        self.rfile, self.wfile = io.BytesIO(data), io.BytesIO()
        self.client_address = ("127.0.0.1", 0)
        self.request_version = self.default_request_version
        self.command = None
        self.close_connection = True
        self.error = None

    def send_error(self, code, message=None, explain=None):
        self.error = code


def head(data):
    """("closed",) | ("blank",) | ("error", status, request_version, command) | ("ok", command, path, version, close, items)"""
    p = Probe(data)
    p.raw_requestline = p.rfile.readline(65537)
    if len(p.raw_requestline) > 65536:
        p.requestline, p.request_version, p.command = "", "", ""
        p.send_error(414)
        return ("error", 414, p.request_version, p.command)
    if not p.raw_requestline:
        return ("closed",)
    ok = p.parse_request()
    if not ok:
        if p.error is None:
            return ("blank",)
        return ("error", p.error, p.request_version, p.command)
    items = list(p.headers.items()) if p.headers is not None else None
    return ("ok", p.command, p.path, p.request_version, p.close_connection, items)


if __name__ == "__main__":
    for data in (b"GARBAGE x\r\n\r\n", b"GET / HTTP/1.x\r\n\r\n", b"GET / HTTP/2.0\r\n\r\n", b"GET /\r\n", b"   \r\n", b""):
        print(data, head(data))
