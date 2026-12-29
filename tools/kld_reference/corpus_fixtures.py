# SPDX-License-Identifier: Apache-2.0
"""Deterministic source records. Native encoders, not these recipes, insert control IDs."""
import json
from hashlib import sha256

PROSE = ("equipment", "travel", "inventory", "notices")
MATH = ("schedule", "ledger", "conversion", "route")
TOOLS = ("single", "parallel", "retry", "nested")
LONG = ("maintenance", "api", "history")
VISUAL = ("invoice", "chart", "order")
SIDE = 672


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def turns(first, reply, correction):
    return [{"role": "user", "content": first}, {"role": "assistant", "content": reply},
            {"role": "user", "content": correction}]


def prose(kind, tag, n):
    old = 100 + n % 700
    new = old + 1 + (n // 700) % 17
    if kind == "equipment":
        first = f"The {tag} hoist takes {old} kg. Its spare sling takes {new + 25} kg. Give the hoist limit."
        old_answer, answer = f"{old} kg", f"{new} kg"
        update = f"A new plate rates the hoist at {answer}. Give the current limit, not the sling rating."
    elif kind == "travel":
        old_answer = f"{8 + n % 9:02d}:15"
        answer = f"{8 + n % 9:02d}:45"
        first = f"Service {tag} leaves East at {old_answer} and West at 18:20. When does it leave East?"
        update = f"The new timetable moves East to {answer}. West does not change. Repeat the East time."
    elif kind == "inventory":
        first = f"Bin {tag} contains {old} valves and {new + 5} seals. Give the valve count."
        old_answer, answer = f"{old} valves", f"{new} valves"
        update = f"The signed count was {answer}. Two more seals arrived. Give the corrected valve count."
    else:
        old_answer, answer = f"G{old % 100:02d}", f"G{new % 100:02d}"
        first = f"Notice A for {tag} lists gate {old_answer}. B lists {answer}. A applies. Give the gate code."
        update = "Notice B now replaces A. Give the current gate code."
    update += " Start with the answer. In your own words, add a possible impact or precaution for the next shift."
    note = {
        "equipment": "Check the load against the new plate before lifting.",
        "travel": "A short connection could become harder to make.",
        "inventory": "Keep the incoming seals separate during the next valve count.",
        "notices": "Old signs could send arriving drivers to the wrong gate.",
    }[kind]
    return dict(messages=turns(first, old_answer, update), fixture=dict(kind=kind, answer=answer),
                continuation=f"{answer}. {note}")


def _solve(kind, x, y, z):
    if kind == "route":
        return min(x + y, z), f"min({x} + {y}, {z})"
    if kind == "conversion":
        return x * y + z, f"{x} × {y} + {z}"
    if kind == "ledger":
        return x + y - z, f"{x} + {y} - {z}"
    return x + y + z, f"{x} + {y} + {z}"


def reasoning(kind, tag, n):
    x, y, z = 21 + n % 45, 10 + n // 45 % 25, 2 + n // 1125 % 15
    if kind == "route":
        z = x + y + (1 if n % 2 else -1)
    if kind == "conversion":
        y = 1000
    premise = {
        "schedule": f"Start at minute {x}. Work {y} minutes, then rest 1 minute. Find the end minute.",
        "ledger": f"Open with {x} units. Add {y} and remove 1. Find the balance.",
        "conversion": f"Add {x} litres to 1 millilitre. Use {y} millilitres per litre. Give millilitres.",
        "route": f"AB costs {x}, BC costs {y} and AC costs 1. Find the minimum cost from A to C.",
    }[kind]
    before, step = _solve(kind, x, y, 1)
    result, equation = _solve(kind, x, y, z)
    messages = turns(f"Problem {tag}. {premise}", f"{step} = {before}.",
                     f"Correction: replace the last quantity, 1, with {z}. Recompute the answer.")
    worked = f"{equation} = {result}"
    for branch, continuation in (("continue", f"Checking the correction gives {worked}. The result is {result}."),
                                 ("close_answer", f"The corrected result is {result}. Calculation: {worked}.")):
        yield dict(messages=[m.copy() for m in messages], continuation=continuation,
                   fixture=dict(kind=kind, branch=branch, operands=[x, y, z], worked=worked,
                                result=result, transition_label=3))


def _object(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def tool(kind, tag, n, *, post_result):
    nested = kind == "nested"
    name = "record_item" if nested else "lookup_bin"
    string, integer = {"type": "string"}, {"type": "integer"}
    schema = _object(item=_object(tag=string, name=string, units=integer)) if nested else _object(bin=string)
    tools = [dict(type="function", function=dict(name=name, parameters=schema))]

    def call(number, **args):
        return dict(type="function", id=f"call_{tag}_{number}",
                    function=dict(name=name, arguments=canonical(args)))

    units = 10 + n % 500
    prompt = f"Look up bin {tag}."
    calls = [call(1, bin=tag)]
    history = []
    score = "tool_opener"
    if nested:
        item = dict(tag=tag, name='Réserve "Δ"', units=units)
        calls = [call(1, item=item)]
        prompt = f"Record {units} units of {item['name']} with tag {tag} in a nested item."
        score = "argument_key"
    elif kind == "parallel":
        prompt = f"Look up bins {tag} and {tag}B in parallel."
        calls.append(call(2, bin=tag + "B"))
    elif kind == "retry":
        bad = call(0, bin=units)
        history = [dict(role="assistant", content="", tool_calls=[bad]),
                   dict(role="tool", tool_call_id=bad["id"], content=canonical(dict(error="bin must be a string")))]
        score = "argument_key"
    if post_result:
        score = "post_result"
        prompt += (" Before the next shipment, recommend a stock check."
                   " Give your advice first, then the counts in request order.")
        history.append(dict(role="assistant", content="", tool_calls=calls))
        # Parallel results arrive out of order. The answer must still follow the request.
        for i, request in reversed(list(enumerate(calls))):
            history.append(dict(role="tool", tool_call_id=request["id"], content=canonical(dict(units=units + i))))
        note = {"parallel": "Check whether the small difference matches recent transfers.",
                "single": "Compare the available stock with the next order before packing.",
                "retry": "Verify the bin label against the corrected lookup before dispatch."}[kind]
        target = f"{note} {tag}: {units} units"
        target += f"; {tag}B: {units + 1} units." if kind == "parallel" else "."
    elif score == "argument_key":
        target = calls[0]["function"]["arguments"][1:]  # the opening brace is in the prefix
    else:
        target = canonical(calls[0])
    return dict(messages=[dict(role="user", content=prompt), *history], tools=tools,
                fixture=dict(kind=kind, calls=calls, score=score), continuation=target)


def long_source(kind, tag, n, length, depth):
    # Qwen4 spends one token per digit. Reserve three of the eight labels for the precaution.
    current = f"V{n % 1000:03d}"
    obsolete = f"V{(n + 1 + n // 1000 % 999) % 1000:03d}"
    subject = {"maintenance": "Pump setting", "api": "API limit", "history": "Module revision"}[kind]
    opening = f"{subject} log. Superseded entry: {tag} = {obsolete}."
    fact = f"Approved correction: {tag} = {current}."
    query = f"What is the current value for {tag}? Start with the value, then suggest a precaution for the change."
    note = {"maintenance": "Check the local gauge before restarting the pump.",
            "api": "Review existing client requests for possible limit violations.",
            "history": "Test dependent modules against the approved revision before deployment."}[kind]
    fixture = dict(kind=kind, tag=tag, obsolete=obsolete, current=current, depth_pct=depth,
                   opening=opening, fact=fact, query=query)
    return dict(messages=[dict(role="user", content=f"{opening}\n{fact}\n{query}")],
                fixture=fixture, target_len=length, continuation=f"{current}. {note}")


def background(fixture, section, i):
    """A distinct public record for each side and ordinal, never a copy of the target key."""
    digest = sha256(f"{fixture['tag']}-{section}{i}".encode()).hexdigest()
    key = f"{digest[:8].upper()}-{section}{i}"
    value = int(digest[8:16], 16)
    kind = fixture["kind"]
    if kind == "maintenance":
        return f"Pump {key}: tested at {value % 99 + 1} kPa after {value % 200 + 10} cycles.\n"
    if kind == "api":
        return f"API v{i % 13 + 1}: GET /bins/{key} returns up to {value % 400 + 1} entries.\n"
    return f"Change {key}: module_{i % 17}.py and schema_{i % 5}.json now use revision {value % 999}.\n"


# Seven-segment glyphs use only integer rectangles. No fonts, media libraries,
# color profiles, compression choices or host drawing defaults affect the RGB.
_SEGMENTS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
_RECTS = ((1, 0, 4, 1), (5, 1, 1, 4), (5, 6, 1, 4), (1, 10, 4, 1),
          (0, 6, 1, 4), (0, 1, 1, 4), (1, 5, 4, 1))
_INK, _BLUE, _RED = b"\x14\x20\x30", b"\x10\x55\xc0", b"\xcc\x30\x24"


def raster(primitive) -> bytes:
    pixels = bytearray(b"\xff" * (SIDE * SIDE * 3))

    def box(x, y, w, h, color):
        row = color * w
        for j in range(y, y + h):
            offset = (SIDE * j + x) * 3
            pixels[offset:offset + len(row)] = row

    def digits(text, x, y, scale):
        for digit in text:
            for letter in _SEGMENTS[int(digit)]:
                dx, dy, w, h = _RECTS[ord(letter) - ord("a")]
                box(x + dx * scale, y + dy * scale, w * scale, h * scale, _INK)
            x += 8 * scale

    kind, values = primitive["kind"], primitive["values"]
    if kind == "chart":
        box(24, 490, 624, 4, _INK)
        for i, value in enumerate(values):
            x, h = 52 + 156 * i, int(value) * 4
            box(x, 490 - h, 96, h, (_RED, _BLUE)[i % 2])
            digits(value, x + 6, 515, 6)
    elif kind == "invoice":
        box(40, 48, 592, 32, _BLUE)
        for y in (144, 196, 248, 300):
            box(40, y, 592, 3, _INK)
        digits(values[0], 60, 380, 12)
        box(40, 552, 592, 6, _INK)
    else:
        box(24, 96, 624, 14, _RED)
        digits(values[0], 60, 260, 12)
        box(24, 562, 624, 14, _RED)
    return bytes(pixels)


def _spec(kind, values):
    primitive = dict(kind=kind, values=values)
    digest = sha256(raster(primitive)).hexdigest()
    return dict(path=f"images/{digest}.rgb", sha256=digest, width=SIDE, height=SIDE,
                format="RGB", primitive=primitive)


def vision(kind, tag, n, index, pilot, structured):
    # Reserve separate leading digits for pilot cards and distinct source pairs.
    group = index + (4 if pilot else 0)
    value = str((group + 1) * 100000 + n % 100000)
    changed = value[:-1] + str((int(value[-1]) + 1) % 10)
    question = {"invoice": "What are the last four digits of the invoice total?",
                "chart": "What is the value of the last blue bar?",
                "order": "What are the last four digits on the first card?"}[kind]
    question += " Give the digits first, then describe a possible reading error or precaution in your own words."
    note = {"invoice": "Check each digit against the original before entering the total.",
            "chart": "Trace the final blue bar down to its label.",
            "order": "A quick glance could mix up the two cards."}[kind]
    for member in range(2):
        numbers = [changed, value] if member else [value, changed]
        if kind == "chart":
            numbers = [str(11 + 10 * group + n % 9), str(15 + n % 50), str(20 + n % 40),
                       str(20 + n % 30 + member * 25)]
            answer = numbers[-1]
            transcript = ", ".join(f"{color} {v}" for color, v in zip(("red", "blue") * 2, numbers, strict=True))
        else:
            # Keep the full images and the distinguishing last digit, with room for three note tokens.
            answer = numbers[0][-4:]
            if kind == "invoice":
                numbers = numbers[:1]
            transcript = ("Total: " if kind == "invoice" else "Cards in order: ") + ", ".join(numbers)
        intro = f"Study record {tag} for my next question."
        specs = []
        if structured:
            content = f"{intro}\n{transcript}"
        else:
            specs = [_spec(kind, [v]) for v in numbers] if kind == "order" else [_spec(kind, numbers)]
            content = [dict(type="text", text=intro)] + [dict(type="image", index=i) for i in range(len(specs))]
        yield dict(messages=turns(content, "Ready.", question), image_specs=specs,
                   fixture=dict(kind=kind, member=member, answer=answer),
                   continuation=f"{answer}. {note}")
