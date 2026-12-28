"""Generate the image corpus in memory. Compare same-shape image prefixes and cold controls."""
import base64
import os.path
import struct
import zlib

from tools.qualification.checks import parity
from tools.qualification.meter import Meter
from tools.qualification.perf import record
from tools.qualification.runtime import PERF, VISION
from tools.qualification.wire import CHAT, require

RED = (255, 0, 0)
BLUE = (0, 0, 255)
QUESTION = "Name the color of this square in one word."
# Square inputs at the default pixel limits in cli/run/runtime.rs and vision/mod.rs.
MAX_SIDE = {"qwen4": 1920, "flashnext": 1920, "glm5next": 1792, "muse_glimmer": 1792,
            "nemochonk": 1540, "deepseekv41": 2048, "hy4flash": 2048}


def png(width, height, color=RED, *, alpha=False):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))

    header = struct.pack(">IIBBBBB", width, height, 8, 6 if alpha else 2, 0, 0, 0)
    if alpha:
        # Transparent black surrounds an opaque, high-contrast cross.
        black, white = bytes(4), bytes([255] * 4)
        bar = black * (width//3) + white * (width-2*(width//3)) + black * (width//3)
        rows = b"".join(b"\0" + (white*width if height//3 <= y < 2*height//3 else bar) for y in range(height))
    else:
        rows = (b"\0" + bytes(color)*width) * height
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def messages(images, text=QUESTION):
    parts = [dict(type="image_url", image_url={"url": "data:image/png;base64," + base64.b64encode(im).decode()})
             for im in images]
    return [dict(role="user", content=parts + [dict(type="text", text=text)])]


def image_stats(run, count):
    rows, sensors = [], []
    images = [png(112, 112)] * count
    for _ in range(run.args.runs):
        with Meter(run.pid) as meter:
            rows.append(run.client.chat(messages(images), 4))
        sensors.append(meter.summary())
    label = f"vision.{count}"
    record(run, label, rows, sensors)
    for key in ("ttft_p50_ms", "gtt_delta_mib"):
        now, base = label + "." + key, "vision.0." + key
        if count and now in run.metrics and base in run.metrics:
            run.metrics[now + ".over_text"] = run.metrics[now] - run.metrics[base]


def isolation(run):
    c = run.client
    red, blue = png(224, 224), png(224, 224, BLUE)

    def tokens(chat):
        return c.json("/tokenize", dict(model=c.model, messages=chat, enable_thinking=False,
                                        temperature=0, max_tokens=16))["tokens"]

    padding = " data" * 96
    for _ in range(4):
        text = padding + "\n" + QUESTION
        a, b = messages([red], text), messages([blue], text)
        ids = tokens(a)
        if not len(ids) % 64:
            break
        padding += " x" * (-len(ids) % 64)
    require(ids and ids == tokens(b), "Image prompts have different token IDs")
    head = len(os.path.commonprefix([ids, tokens(messages([], text))]))
    run.metrics["vision.identical_prompt_tokens"] = len(ids)
    first = c.chat(a, 16, cache="auto")
    changed = c.chat(b, 16, cache="auto")
    with run.test("image isolation", VISION):
        require(changed["cached_tokens"] <= head, "Image prefix collision")
        require(first["ids"] != changed["ids"], "Possible image collision: identical answers")
        parity(changed, c.chat(b, 16))
    with run.test("image follow-up", VISION):
        reply = first["content"] or first["reasoning"]
        require(reply, "Empty first image reply")
        follow = a + [dict(role="assistant", content=reply), dict(role="user", content="What color was it?")]
        hit = c.chat(follow, 16, cache="auto")
        run.metrics["vision.follow_tokens"] = hit["cached_tokens"]
        require(hit["cached_tokens"] > head, "Image follow-up missed the image prefix")
        parity(hit, c.chat(follow, 16))


def exercise(run):
    keys = run.selected(VISION, PERF)
    maximum = run.args.max_images
    for count in sorted({0, 1, 2, 4, maximum}):
        with run.test(f"images={count}", *keys):
            image_stats(run, count)
    if VISION not in keys:
        return
    cases = [(14, 14, False), (28, 28, False), (1400, 140, False), (224, 224, True)]
    for width, height, alpha in cases:
        with run.test(f"{width}x{height} alpha={alpha}", VISION):
            row = run.client.chat(messages([png(width, height, alpha=alpha)]), 4)
            run.metrics[f"image.{width}x{height}.ttft_ms"] = row["ttft_ms"]
    small = png(28, 28)
    for name, images in [("truncated", [small[:24]]), ("corrupt", [b"invalid"]), ("overflow", [small]*(maximum+1))]:
        with run.test(name, VISION):
            body = dict(model=run.model, messages=messages(images), max_tokens=1)
            error = run.client.json(CHAT, body, expected=400)
            require(error.get("error"), "Expected an HTTP error object")
    with run.test("same-token images", VISION):
        isolation(run)
    # Keep independent results if the largest image exceeds the device time limit.
    for side in (1536, MAX_SIDE[run.family]):
        for name, color in (("red", RED), ("blue", BLUE)):
            with run.test(f"{side}x{side} {name}", VISION):
                row = run.client.chat(messages([png(side, side, color)]), 4)
                # Retain the original timing key for the red square.
                suffix = "" if name == "red" else ".blue"
                run.metrics[f"image.{side}x{side}{suffix}.ttft_ms"] = row["ttft_ms"]
                answer = row["content"].strip().strip(".*!\"'").casefold()
                require(answer == name, f"Expected the single color {name}")
