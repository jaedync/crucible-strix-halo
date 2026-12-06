"""Bound schema work and keep caches local to one request or model output."""
import json

MAX_SCHEMA_WORK = 65536
MAX_SCHEMA_DEPTH = 64
MAX_SCHEMA_NODES = 16384
MAX_GRAMMAR_SCHEMA_WORK = 16384
MAX_GRAMMAR_SCHEMA_NODES = 4096
MAX_SCHEMA_BYTES = 128 * 1024
MAX_SCHEMA_REFERENCES = 512
MAX_REFERENCE_CHAIN = 32


class SchemaLimitError(ValueError):
    """Raised when a schema exceeds a named resource bound in this module."""


class WorkBudget:
    def __init__(
        self,
        *,
        max_nodes=MAX_SCHEMA_NODES,
        max_work=MAX_SCHEMA_WORK,
        node_limit_name="MAX_SCHEMA_NODES",
        work_limit_name="MAX_SCHEMA_WORK",
    ):
        self.max_nodes = max_nodes
        self.max_work = max_work
        self.node_limit_name = node_limit_name
        self.work_limit_name = work_limit_name
        self.remaining = max_work
        self.nodes = self.bytes = self.references = self.instance = 0
        self.caches = {"schema": {}, "types": {}, "matches": {}}
        self.active = set()
        self.frames = []

    def clone(self):
        copy = WorkBudget(
            max_nodes=self.max_nodes,
            max_work=self.max_work,
            node_limit_name=self.node_limit_name,
            work_limit_name=self.work_limit_name,
        )
        copy.remaining = self.remaining
        copy.nodes = self.nodes
        copy.bytes = self.bytes
        copy.references = self.references
        return copy

    def visit(self, depth=0):
        if depth > MAX_SCHEMA_DEPTH:
            raise SchemaLimitError(
                f"The JSON schema exceeds the schema limit MAX_SCHEMA_DEPTH = {MAX_SCHEMA_DEPTH} (nesting levels)."
            )
        self.remaining -= 1
        if self.remaining < 0:
            raise SchemaLimitError(
                f"The JSON schema exceeds the schema limit {self.work_limit_name} = {self.max_work} "
                "(validation work steps)."
            )
        for frame in self.frames:
            frame[1] = max(frame[1], depth)

    def memo(self, kind, key, depth, compute):
        self.visit(depth)
        cache = self.caches[kind]
        if key in cache:
            result, height = cache[key]
            self.visit(depth + height)
            return result
        active = (kind, key)
        if active in self.active:
            raise ValueError("cyclic schema references are not supported")
        self.active.add(active)
        frame = [depth, depth]
        self.frames.append(frame)
        try:
            result = compute()
            cache[key] = (result, frame[1] - depth)
            return result
        finally:
            self.frames.pop()
            self.active.remove(active)

    def new_instance(self):
        # Separate parser calls can reuse Python scalar identities. Use a scope and path instead.
        self.instance += 1
        return self.instance

    def inspect(self, schema):
        pending = [(schema, 0)]
        while pending:
            value, depth = pending.pop()
            self.visit(depth)
            self.nodes += 1
            if self.nodes > self.max_nodes:
                raise SchemaLimitError(
                    f"The JSON schema exceeds the schema limit {self.node_limit_name} = {self.max_nodes} "
                    "(JSON nodes across request schemas)."
                )
            children = 2 * len(value) if isinstance(value, dict) else len(value) if isinstance(value, list) else 0
            if self.nodes + len(pending) + children > self.max_nodes:
                raise SchemaLimitError(
                    f"The JSON schema exceeds the schema limit {self.node_limit_name} = {self.max_nodes} "
                    "(JSON nodes across request schemas)."
                )
            if isinstance(value, dict):
                self.references += "$ref" in value
                if self.references > MAX_SCHEMA_REFERENCES:
                    raise SchemaLimitError(
                        f"The JSON schema exceeds the schema limit MAX_SCHEMA_REFERENCES = {MAX_SCHEMA_REFERENCES} "
                        "($ref entries)."
                    )
                pending.extend((item, depth + 1) for pair in value.items() for item in pair)
            elif isinstance(value, list):
                pending.extend((item, depth + 1) for item in value)
        self.bytes += len(json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"))
        if self.bytes > MAX_SCHEMA_BYTES:
            raise SchemaLimitError(
                f"The JSON schema exceeds the schema limit MAX_SCHEMA_BYTES = {MAX_SCHEMA_BYTES} "
                "(bytes of compact UTF-8 JSON)."
            )
