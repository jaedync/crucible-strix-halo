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


def nano(command):
    # NemoChonk requires an in-process plugin. Its native batch API needs no tokenizer handshake.
    replies = []
    for number, tag in enumerate("aab", start=1):
        ids = list(range(1000, 1512 if number == 1 else 1528))
        request = dict(tenant=tag*64, ids=ids, spec=0, cache_control="auto", seed=42,
                       temperature=0.0, max_tokens=1, stop_ids=[])
        command("open", number, request=request)
        for _ in range(len(ids)+1):
            events = command("prefill", number)
            if any(e["event"] == "done" for e in events):
                token, = [e["id"] for e in events if e["event"] == "token"]
                cached, = [e["cached_tokens"] for e in events if e["event"] == "done"]
                replies.append((token, cached))
                break
        else:
            raise ValueError("Incomplete tenant prefill")
    _, (a, hit), (b, miss) = replies
    if hit <= 0:
        raise ValueError("Tenant A did not hit its prefix")
    if miss != 0 or a != b:
        raise ValueError("tenant B read tenant A's prefix or returned a different token")
    return {"cache.tenant_a": hit, "cache.tenant_b": miss}


def direct(plugin, handle, lines):
    def command(op, request_id, **fields):
        lines.clear()
        raw = json.dumps(dict(op=op, request_id=request_id, **fields), separators=(",", ":")).encode()
        if plugin.command(handle, raw, len(raw)):
            raise RuntimeError(f"The plugin rejected {op}")
        events = list(map(json.loads, lines))
        if not events or events[-1]["event"] != "batch_end" or any(e["event"] == "error" for e in events):
            raise ValueError(f"Invalid {op} response: {events[-2:]}")
        return events[:-1]

    print(json.dumps(nano(command)), flush=True)


def stop(plugin, handle, status):
    primary = sys.exception()
    try:
        if plugin.stop(handle, c.byref(status)) or status.value:
            raise RuntimeError(f"Cannot stop the plugin: {status.value}")
    except (RuntimeError, OSError, c.ArgumentError) as cleanup:
        if primary is None:
            raise
        primary.add_note(str(cleanup))


def main():
    folder = Path(__file__).parent
    local = sys.argv[1] == "nano"
    if local:
        library = Path(sys.argv[3])
        flags = ["--ctx", "2048", "--streams", "1", "--conversation-cache-mib", "1024", "--session-replay", "1"]
    else:
        library, = folder.glob("libcrucible_*.so")
        flags = sys.argv[3:]
    module = c.CDLL(str(library))
    module.crucible_plugin_v1.argtypes = [c.POINTER(Plugin)]
    plugin = Plugin(c.sizeof(Plugin))
    if module.crucible_plugin_v1(c.byref(plugin)) or plugin.abi != 1 or plugin.version() != 1:
        raise RuntimeError("Use plugin ABI v1")
    if library.name != f"libcrucible_{plugin.family.decode()}.so":
        raise RuntimeError("Wrong plugin family")
    args = (c.c_char_p * len(flags))(*map(os.fsencode, flags))
    lines = []
    config = Config(c.sizeof(Config), os.fsencode(sys.argv[2]), args, len(args))
    handle, status = Handle(), Status()

    @Sink
    def emit(ptr, length, _):
        if local:
            lines.append(c.string_at(ptr, length))
            return
        sys.stdout.buffer.write(c.string_at(ptr, length).rstrip(b"\n") + b"\n")
        sys.stdout.buffer.flush()

    if plugin.start(c.byref(config), emit, None, c.byref(handle), c.byref(status)) or not handle:
        raise RuntimeError(f"Cannot start the plugin: {status.value}")
    try:
        if local:
            direct(plugin, handle, lines)
        else:
            dispatch(plugin, handle, folder)
    finally:
        stop(plugin, handle, status)


if __name__ == "__main__":
    main()
