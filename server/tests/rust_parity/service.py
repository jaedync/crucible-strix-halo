"""The stand-ins of server.http.Service, handler_for and ThreadingHTTPServer under the parity adapter."""
import builtins
import dataclasses
import http.server
import sys
import threading

from server import api
from server.tests.rust_parity import canary
from server.tests.rust_parity.binary import binary
from server.tests.rust_parity.codec import OBJECTS, REQUEST, decode, encode, image_value

SERVICE_ARGS = ("model", "clamp_max_tokens", "default_thinking", "max_body_mib", "thinking_answer_room",
                "max_thinking_tokens", "stream_tool_calls", "max_requests_per_client", "vision", "default_mtp_prefix",
                "capture", "allowed_hosts", "defaults", "min_thinking_tokens", "client_request_id_header",
                "end_of_turn_guard", "model_name", "rope_reserve", "rope_word", "api_key", "lenient_fields",
                "extend_tool_tails")
HANDLE_ARGS = ("capture", "api_key")


from server.tool_tail import Pending as ORIGINAL_PENDING  # noqa: E402 (after the stdlib imports)


class NotParity(AssertionError):
    """A path of the test that the Rust binary cannot serve. The test fails: it never runs on the Python server."""


def defaults_value(defaults):
    if defaults is None:
        return None
    values = dataclasses.asdict(defaults)
    if defaults.non_thinking is not None:
        values["non_thinking"] = defaults_value(defaults.non_thinking)
    return values


def option_value(name, value):
    if name == "defaults":
        return defaults_value(value)
    if name == "allowed_hosts":
        return None if value is None else [list(entry) for entry in value]
    if name == "vision":
        # vision.VisionSettings by value (the Rust VisionSettings::from_value reads the asdict layout).
        return None if value is None else dataclasses.asdict(value)
    return encode(value)


class RustService:
    """Service(backend, tokenizer, **options) of the Rust binary. The remote service starts at the first request, so a
    test can still set an option attribute after it builds the service, as it can on the Python one."""

    # inspect.signature of the Python Service.__init__ (the plugin sets it): the same positional and keyword rules.
    python_init_signature = None

    def __init__(self, *args, **kwargs):
        options = dict(self.python_init_signature.bind(self, *args, **kwargs).arguments)
        options.pop("self")
        backend, tokenizer = options.pop("backend"), options.pop("tokenizer")
        unknown = set(options) - set(SERVICE_ARGS)
        if unknown:
            raise NotParity(f"the Service options {sorted(unknown)} are not mapped to the Rust service")
        self.backend, self.tokenizer = backend, tokenizer
        self.options = dict(options)
        for name in SERVICE_ARGS:
            if name in options:
                setattr(self, name, options[name])
        self.sid, self.lock = None, threading.Lock()
        # Service.__init__ makes tool_tail.Pending(); a test that patched that name gives the service its own object.
        import server.tool_tail as tool_tail
        self.tail_pending = tool_tail.Pending() if tool_tail.Pending is not ORIGINAL_PENDING else None

    def remote(self):
        with self.lock:
            if self.sid is None:
                rust = binary()
                options = {name: option_value(name, value) for name, value in self.options.items()
                           if name not in HANDLE_ARGS}
                handles = {name: OBJECTS.add(self.options[name]) for name in HANDLE_ARGS
                           if self.options.get(name) is not None}
                if self.tail_pending is not None:
                    handles["tail_pending"] = OBJECTS.add(self.tail_pending)
                reply = rust.call(op="service", backend=OBJECTS.add(self.backend), tokenizer=OBJECTS.add(self.tokenizer),
                                  options=options, **handles)
                if "err" in reply:
                    raise NotParity(f"the Rust service refused the options: {reply['err']}")
                self.sid = reply["ok"]
            return self.sid

    @staticmethod
    def next_event(job, timeout=None, idle=None):
        """Service.next_event on the Rust side, with the test's job."""
        if idle is not None:
            raise NotParity("Service.next_event with a Python idle callback")
        if timeout is None:
            timeout = sys.modules["server.http"].NEXT_EVENT_SECONDS
        reply = binary().call(op="next_event", job=OBJECTS.add(job), timeout=timeout)
        if "raise" in reply:
            raise_reply(reply)
        if "err" in reply:
            raise NotParity(f"the Rust binary refused next_event: {reply['err']}")
        return decode(reply["ok"])

    def service_call(self, method, **args):
        reply = binary().call(op="service_call", sid=self.remote(), method=method, **args)
        if "raise" in reply:
            raise_reply(reply)
        if "err" in reply:
            raise NotParity(f"the Rust binary refused Service.{method}: {reply['err']}")
        return decode(reply["ok"])

    def fit(self, request, prompt_count):
        return self.service_call("fit", request=request_value(request), prompt_count=prompt_count)

    def prompt_text(self, request):
        return self.service_call("prompt_text", request=request_value(request))

    def validate_event(self, event, ids, prompt_count, request, first_id=0):
        return self.service_call("validate_event", event=encode(event), ids=list(ids), prompt_count=prompt_count,
                                 request=request_value(request), first_id=first_id)

    def capture_turn(self, request, prompt_ids, output_ids):
        self.service_call("capture_turn", tools=bool(request.tools), thinking=bool(request.enable_thinking),
                          prompt_ids=list(prompt_ids), output_ids=list(output_ids))

    @property
    def client_requests(self):
        return {address: count for address, count in self.service_call("client_requests")}

    def __setattr__(self, name, value):
        """An option set on a started service goes to the Rust service; the binary refuses the ones it cannot change."""
        object.__setattr__(self, name, value)
        if name in SERVICE_ARGS and self.__dict__.get("sid") is not None:
            reply = binary().call(op="set_option", sid=self.sid, name=name, value=encode(value))
            if "err" in reply:
                raise NotParity(f"the Rust service cannot change {name} after its start: {reply['err']}")

    def __getattr__(self, name):
        raise NotParity(f"Service.{name} is Python server internals; the Rust binary does not expose it")


def request_value(request):
    """A server.api.Request as the Rust binary reads it (rpc.rs Request::from_value)."""
    fields = {}
    for field in dataclasses.fields(request):
        value = getattr(request, field.name)
        if isinstance(value, frozenset):
            value = sorted(value)
        if field.name == "images":
            value = [image_value(image) for image in value]
        if isinstance(value, api.OutputSampling):
            value = dataclasses.asdict(value)
        fields[field.name] = value
    return {REQUEST: fields}


def raise_reply(reply):
    kind, at, handle = reply["raise"], reply.get("at", ""), reply.get("handle", 0)
    if handle:
        raise OBJECTS.get(handle)
    if kind == "ApiError":
        raise api.ApiError(at, reply.get("param"), status=reply.get("status", 400))
    error = getattr(builtins, kind, None)
    if isinstance(error, type) and issubclass(error, BaseException):
        raise error(at)
    raise NotParity(f"the Rust handler raised {kind}: {at}")


class RustHandler(http.server.BaseHTTPRequestHandler):
    """The handler class of handler_for(service). An invoke() test calls do_GET or do_POST on an instance built with
    __new__; the listener path never makes one (the Rust binary owns the socket)."""

    rust_service = None

    def do_GET(self):
        self.rust_dispatch("GET")

    def do_POST(self):
        self.rust_dispatch("POST")

    def log_request(self, code="-", size="-"):
        """Handler.log_request: the Rust access line, written as log_message writes it."""
        address = getattr(self, "client_address", None)
        reply = binary().call(op="access_line", command=getattr(self, "command", None),
                              version=getattr(self, "request_version", None), path=getattr(self, "path", None),
                              address=address[0] if isinstance(address, tuple) else "", code=code, size=size)
        sys.stderr.write(reply["ok"])

    def rust_dispatch(self, method):
        self._rust_statuses = self._rust_canary = 0
        service = type(self).rust_service
        headers = getattr(self, "headers", None)
        address = getattr(self, "client_address", None)
        reply = binary().call(
            op="request", sid=service.remote(), method=method, path=self.path,
            headers=None if headers is None else [[name, value] for name, value in headers.items()],
            conn=OBJECTS.add(self), client=address[0] if isinstance(address, tuple) else None,
            port=self.server.server_address[1],
        )
        if self._rust_statuses != self._rust_canary:
            raise NotParity("a reply status came without the Rust canary header")
        if "err" in reply:
            raise NotParity(f"the Rust binary refused the request: {reply['err']}")
        if "close" in reply:
            self.close_connection = reply["close"]
        if "raise" in reply:
            raise_reply(reply)


class NoRustService:
    """The service of a handler class that a startup test made from a mock Service. Python builds such a class and never
    uses it (the test also mocks the listener); a request on it fails the test."""

    def __init__(self, service):
        self.kind = type(service).__name__

    def remote(self):
        raise NotParity(f"a request reached a handler of a {self.kind} service, not the Rust service")


def handler_for(service):
    rust_service = service if isinstance(service, RustService) else NoRustService(service)
    return type("Handler", (RustHandler,), {"rust_service": rust_service})


def make_http_server(real):
    class RustAwareHTTPServer(real):
        """ThreadingHTTPServer: the Rust binary listens for a Rust handler; any other handler gets the real server."""

        def __init__(self, server_address, handler, bind_and_activate=True):
            self.rust = isinstance(handler, type) and issubclass(handler, RustHandler)
            if not self.rust:
                super().__init__(server_address, handler, bind_and_activate)
                return
            host, port = server_address[:2]
            rust = binary()
            reply = rust.call(op="listen", sid=handler.rust_service.remote(), host=host, port=port)
            if "err" in reply:
                raise OSError(reply["err"])
            self.server_address = (host, reply["ok"])
            # HTTPServer.server_bind sets these; the Rust binary did the bind.
            self.server_name, self.server_port = str(host), reply["ok"]
            self.RequestHandlerClass = handler
            self.stopped = threading.Event()
            self.service_actions()
            if not canary.owns_listener(rust.pid, reply["ok"]):
                raise NotParity(f"port {reply['ok']} does not belong to the Rust binary")

        def serve_forever(self, poll_interval=0.5):
            if not self.rust:
                return super().serve_forever(poll_interval)
            # socketserver.serve_forever calls service_actions after each poll (server/__main__.py feeds its
            # watchdog there).
            while not self.stopped.wait(poll_interval):
                self.service_actions()

        def shutdown(self):
            if not self.rust:
                return super().shutdown()
            self.stopped.set()

        def server_close(self):
            if not self.rust:
                return super().server_close()
            binary().call(op="unlisten", port=self.server_address[1])
            self.stopped.set()

        def fileno(self):
            if self.rust:
                raise NotParity("the Rust binary owns this listener socket")
            return super().fileno()

    return RustAwareHTTPServer
