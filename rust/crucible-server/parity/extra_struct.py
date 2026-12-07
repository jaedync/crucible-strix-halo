"""Extra cases for the structured-output parity corpus (Pillar 2 M2): seeded random patterns and schemas, and
mutations of the schemas that record_struct.py recorded. Each call goes through the recorder, so the cases land in
STRUCT_PARITY_OUT as the test cases do.

Use: STRUCT_PARITY_OUT=DIR PYTHONPATH=<repo>:<repo>/rust/crucible-server python -m parity.extra_struct [--schemas N]
"""
import argparse
import copy
import glob
import json
import os
import random

from parity import record_struct

PATTERN_CHARS = list("ab()[]{}|?*+^$\\.,-:=!<>P0123456789 ") + ["\u0663", "\u0662", "\u00a0", "\u3000", "x", "u", "d", "w", "i"]
VALUE_KEYWORDS = ("$ref", "const", "enum", "anyOf", "type", "minimum", "maximum", "exclusiveMinimum",
                  "exclusiveMaximum", "minLength", "maxLength", "pattern", "format", "items", "prefixItems", "minItems",
                  "maxItems", "properties", "required", "additionalProperties")
OTHER_KEYWORDS = ("$defs", "definitions", "title", "description", "default", "$id", "additionalItems", "not",
                  "oneOf", "allOf", "minProperties", "uniqueItems", "examples", "$comment")
TYPES = ("string", "integer", "number", "boolean", "object", "array", "null")
FORMATS = ("date", "time", "date-time", "email", "ipv4", "ipv6", "hostname", "uri-template", "uuid",
           "relative-json-pointer", "bogus")
NUMBERS = (0, 1, -1, 2, 5, 3.5, 0.5, 1e-7, 0.000001, 0.0000015, 1.0000005, -0.0000005, 10 ** 15, 10 ** 15 - 1,
           -(10 ** 15), 2 ** 63, 2 ** 63 - 1, -(2 ** 63) - 1, 2 ** 64, 1e300, 1e-300, 999999.9999995, 70000, 65537, 129)


def random_pattern(rng):
    if rng.random() < 0.5:
        from server.tests.test_pattern_fuzz import Generator
        return Generator(rng).pattern()[0]
    return "".join(rng.choice(PATTERN_CHARS) for _ in range(rng.randint(0, 24)))


def random_value(rng, depth=0):
    kind = rng.randrange(12 if depth < 2 else 8)
    if kind == 0:
        return rng.choice((None, True, False))
    if kind <= 2:
        return rng.choice(NUMBERS)
    if kind == 3:
        return rng.choice(TYPES)
    if kind == 4:
        return rng.choice(FORMATS)
    if kind == 5:
        return random_pattern(rng)
    if kind == 6:
        return rng.choice(("", "a", "b", "#/$defs/d", "#/properties/a", "#", "#/", "#/$defs/missing", "x.json",
                           "#/definitions/d", "#/$defs/d%20"))
    if kind == 7:
        return rng.sample(TYPES, rng.randint(0, 3))
    if kind == 8:
        return [random_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    if kind == 9:
        return {"type": rng.choice(TYPES)}
    return {rng.choice(VALUE_KEYWORDS + OTHER_KEYWORDS): random_value(rng, depth + 1) for _ in range(rng.randint(0, 3))}


def nodes(value, out):
    if isinstance(value, dict):
        out.append(value)
        for item in value.values():
            nodes(item, out)
    elif isinstance(value, list):
        out.append(value)
        for item in value:
            nodes(item, out)
    return out


def mutate(schema, rng):
    schema = copy.deepcopy(schema)
    for _ in range(rng.randint(1, 3)):
        targets = nodes(schema, [])
        if not targets:
            break
        node = rng.choice(targets)
        if isinstance(node, list):
            if node and rng.random() < 0.5:
                node[rng.randrange(len(node))] = random_value(rng)
            else:
                node.append(random_value(rng))
            continue
        action = rng.randrange(5)
        if action == 0 and node:
            del node[rng.choice(list(node))]
        elif action == 1 and node:
            node[rng.choice(list(node))] = random_value(rng)
        elif action == 2:
            node[rng.choice(VALUE_KEYWORDS)] = random_value(rng)
        elif action == 3:
            node[rng.choice(OTHER_KEYWORDS + VALUE_KEYWORDS)] = random_value(rng)
        else:
            key = rng.choice(("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength",
                              "minItems", "maxItems"))
            node[key] = rng.choice(NUMBERS)
            if rng.random() < 0.5:
                node["type"] = rng.choice(("number", "integer", ["number", "string"], "string", "array"))
    return schema


def seeds(folder):
    found = []
    for path in glob.glob(os.path.join(folder, "cases-*.jsonl")):
        with open(path, encoding="utf-8") as cases:
            for line in cases:
                case = json.loads(line)
                args = case["args"]
                if case["fn"] == "schema_exact.check_exact" and isinstance(args["schema"], dict):
                    found.append(args["schema"])
                if case["fn"] == "tool_requests.validate_tools" and isinstance(args["value"], list):
                    for tool in args["value"]:
                        parameters = tool.get("function", {}).get("parameters") if isinstance(tool, dict) else None
                        if isinstance(parameters, dict) and isinstance(tool.get("function"), dict):
                            found.append(parameters)
    unique = {}
    for schema in found:
        text = json.dumps(schema, sort_keys=True)
        if len(text) < 4000:
            unique[text] = schema
    return [unique[key] for key in sorted(unique)]


def quiet(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception:  # noqa: BLE001 (the recorder keeps the outcome; the generator only needs to go on)
        return None


def run_schema(schema, rng):
    from server import structured
    from server.tool_requests import validate_tools
    body = dict(response_format=dict(type="json_schema", json_schema=dict(name="x", schema=schema)))
    quiet(structured.constraint, body, "chat", (), "auto", True, "response_format")
    quiet(structured.constraint, body, "responses" if rng.random() < 0.05 else "chat", (), "auto", True, "text.format")
    parameters = schema if rng.random() < 0.5 else dict(type="object", properties=dict(p=schema, q=dict(type="string")),
                                                         required=["p"])
    raw = [dict(type="function", function=dict(name="f", parameters=parameters, strict=rng.random() < 0.85)),
           dict(type="function", function=dict(name="g", strict=True))]
    tools = quiet(validate_tools, raw)
    if tools is None:
        return
    choice = rng.choice(("auto", "required", "none", dict(type="function", function=dict(name="f"))))
    form = "hy4" if rng.random() < 0.3 else None
    answer = rng.choice(({}, body, dict(response_format=dict(type="json_object"))))
    quiet(structured.constraint, answer, "chat", tools, choice, rng.random() < 0.5, "response_format", form=form)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schemas", type=int, default=20000)
    parser.add_argument("--patterns", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=20261206)
    options = parser.parse_args()
    record_struct.pytest_configure(None)
    from server import grammar_limits, pattern_grammar, json_values
    from server.tests.test_structured_random import Gen
    from server.tests.test_structured_property import random_response_schema, random_tools
    rng = random.Random(options.seed)
    for _ in range(options.patterns):
        pattern = random_pattern(rng)
        quiet(pattern_grammar.refusal, pattern)
        quiet(pattern_grammar.engine_pattern, pattern)
        quiet(grammar_limits.pattern_expansion, pattern, "response_format")
    for _ in range(2000):
        text = json.dumps(random_value(rng))
        cut = text[:rng.randint(0, len(text))]
        quiet(json_values.history_arguments, cut, "messages")
        quiet(json_values.history_arguments, "{" + cut, "messages")
    for seed in range(40):
        gen = Gen(seed)
        for _ in range(50):
            run_schema(gen.schema(), rng)
    for _ in range(300):
        run_schema(random_response_schema(rng), rng)
        from server import structured
        quiet(structured.constraint, {}, "chat", tuple(random_tools(rng)), rng.choice(("auto", "required")), True,
              "response_format", form=rng.choice((None, "hy4")))
    pool = seeds(str(record_struct.OUT))
    for index in range(options.schemas):
        base = pool[index % len(pool)] if pool and rng.random() < 0.8 else random_value(rng)
        run_schema(mutate(base, rng) if rng.random() < 0.9 else base, rng)
    record_struct.report()


if __name__ == "__main__":
    main()
