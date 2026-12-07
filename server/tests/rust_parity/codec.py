"""Values between the test process and the Rust binary: JSON, with handles for Python objects."""
import base64
import os
import sys
import threading

from server import api

OBJ, REQUEST = "__obj__", "__request__"
# A vision.VisionImage in a Request value (rust vision_input.rs image_value): the pixels go as base64.
IMAGE = "__vision_image__"
TUPLE_FIELDS = ("messages", "tools", "stop", "images")


class Objects:
    """The Python objects that the Rust binary holds by handle (backends, tokenizers, jobs, handlers, errors)."""

    def __init__(self):
        self.lock, self.items, self.next = threading.Lock(), {}, 1

    def add(self, value):
        with self.lock:
            handle, self.next = self.next, self.next + 1
            self.items[handle] = value
            return handle

    def get(self, handle):
        with self.lock:
            return self.items[handle]


OBJECTS = Objects()


def plain(value):
    """True when JSON keeps the value (tuples come back as lists: the Rust side never compares them)."""
    if value is None or type(value) in (bool, int, float, str):
        return True
    if type(value) in (list, tuple):
        return all(plain(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and plain(item) for key, item in value.items())
    return False


def encode(value, force=False):
    if not force and plain(value):
        return value
    return {OBJ: OBJECTS.add(value)}


def image_value(image):
    """A vision.VisionImage as the Rust binary reads it (vision_input.rs image_of_value)."""
    return {IMAGE: dict(height=image.height, width=image.width, digest=image.digest, row_end=image.row_end,
                        rgb=base64.b64encode(image.rgb).decode())}


def image_of(value):
    """The vision.VisionImage of image_value."""
    from server.vision import VisionImage
    fields = value[IMAGE]
    return VisionImage(fields["height"], fields["width"], base64.b64decode(fields["rgb"]), fields["digest"],
                       fields["row_end"])


def request_of(fields):
    """The server.api.Request that the Rust binary describes, with the Python field types."""
    values = dict(fields)
    values["images"] = [image_of(image) for image in values["images"]]
    for name in TUPLE_FIELDS:
        values[name] = tuple(values[name])
    if values["render_tools"] is not None:
        values["render_tools"] = tuple(values["render_tools"])
    if isinstance(values["prompt"], list):
        values["prompt"] = tuple(values["prompt"])
    values["supplied_sampling"] = frozenset(values["supplied_sampling"])
    if isinstance(values.get("output_sampling"), dict):
        values["output_sampling"] = api.OutputSampling(**values["output_sampling"])
    return api.Request(**values)


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        if len(value) == 1 and OBJ in value:
            return OBJECTS.get(value[OBJ])
        if len(value) == 1 and REQUEST in value:
            return request_of(value[REQUEST])
        return {key: decode(item) for key, item in value.items()}
    return value


def failure(error):
    """The reply of a call that raised: an ApiError by value, any other exception by handle (it is raised again)."""
    if isinstance(error, api.ApiError):
        headers = getattr(error, "headers", None) or {}
        return {"err": {"api": {
            "message": str(error), "param": error.param, "status": error.status, "code": error.code,
            "counts": error.counts if plain(error.counts) else None, "kind": getattr(error, "kind", None),
            "headers": [[name, value] for name, value in headers.items()],
        }}}
    return {"err": {"type": type(error).__name__, "at": frames(error), "handle": OBJECTS.add(error)}}


ADAPTER_DIR = os.path.dirname(os.path.abspath(__file__))


def frames(error):
    """The last code locations of a fault in a test object, as server/http.py names them for its 500 line
    (basename:line:function, innermost last). The adapter's own frames are left out. Python uses
    server.http.extract_tb, so a test that patches it reaches this text too; a fault there gives no locations."""
    try:
        extract_tb = sys.modules["server.http"].extract_tb
        stack = [frame for frame in extract_tb(error.__traceback__)
                 if not os.path.abspath(frame.filename).startswith(ADAPTER_DIR + os.sep)]
        return " > ".join(f"{os.path.basename(frame.filename)}:{frame.lineno}:{frame.name}" for frame in stack[-3:])
    except Exception:  # noqa: BLE001 (http.py gives the line without locations then)
        return ""
