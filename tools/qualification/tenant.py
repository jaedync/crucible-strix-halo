#!/usr/bin/env python3
"""A batch-v1 test adapter for the three tenant requests. HTTP has no tenant field.

The server still builds the launch arguments and installs the tokenizer map.
Only the open commands change. Run a disposable copy beside the plugin link.
"""
import ctypes as c
import json
import os
import sys
from pathlib import Path


class Config(c.Structure):
    _fields_ = [("size", c.c_uint32), ("checkpoint", c.c_char_p),
                ("args", c.POINTER(c.c_char_p)), ("count", c.c_size_t)]


# See engine/ffi/crucible_plugin_v1.h. Keep the unused pointers for the ABI size check.
Status = c.c_int32
Handle = c.c_void_p
Sink = c.CFUNCTYPE(None, Handle, c.c_size_t, Handle)
Start = c.CFUNCTYPE(Status, c.POINTER(Config), Sink, Handle, c.POINTER(Handle), c.POINTER(Status))
Command = c.CFUNCTYPE(Status, Handle, c.c_char_p, c.c_size_t)
Stop = c.CFUNCTYPE(Status, Handle, c.POINTER(Status))


class Plugin(c.Structure):
    _fields_ = [("size", c.c_uint32), ("abi", c.c_uint32), ("family", c.c_char_p),
                ("build", c.c_char_p), ("version", c.CFUNCTYPE(c.c_uint32)), ("error", Handle),
                ("start", Start), ("command", Command), ("stop", Stop), ("unused", Handle * 6)]


def dispatch(plugin, handle, folder):
    tenants = iter("aab")
    with (folder / "tenants").open("x") as record:
        for line in sys.stdin.buffer:
            message = json.loads(line)
            raw = line.rstrip(b"\n")
            if message.get("op") == "open":
                tenant = next(tenants)
                message["request"]["tenant"] = tenant * 64
                raw = json.dumps(message, separators=(",", ":")).encode()
                print(tenant, file=record, flush=True)
            if plugin.command(handle, raw, len(raw)):
                raise RuntimeError("The plugin rejected a batch command")


def main():
    folder = Path(__file__).parent
    library, = folder.glob("libcrucible_*.so")
    module = c.CDLL(str(library))
    module.crucible_plugin_v1.argtypes = [c.POINTER(Plugin)]
    plugin = Plugin(c.sizeof(Plugin))
    if module.crucible_plugin_v1(c.byref(plugin)) or plugin.abi != 1 or plugin.version() != 1:
        raise RuntimeError("Use plugin ABI v1")
    if library.name != f"libcrucible_{plugin.family.decode()}.so":
        raise RuntimeError("Wrong plugin family")
    args = (c.c_char_p * len(sys.argv[3:]))(*map(os.fsencode, sys.argv[3:]))
    config = Config(c.sizeof(Config), os.fsencode(sys.argv[2]), args, len(args))
    handle, status = Handle(), Status()

    @Sink
    def emit(ptr, length, _):
        sys.stdout.buffer.write(c.string_at(ptr, length).rstrip(b"\n") + b"\n")
        sys.stdout.buffer.flush()

    if plugin.start(c.byref(config), emit, None, c.byref(handle), c.byref(status)) or not handle:
        raise RuntimeError(f"Cannot start the plugin: {status.value}")
    try:
        dispatch(plugin, handle, folder)
    finally:
        if plugin.stop(handle, c.byref(status)) or status.value:
            raise RuntimeError(f"Cannot stop the plugin: {status.value}")


if __name__ == "__main__":
    main()
