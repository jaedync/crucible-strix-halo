"""Differential test of the Rust image decode against Pillow (server.vision.decode_bytes and decode_url).

The Rust side is the example rust/crucible-server/examples/vision_decode.rs. The script builds a corpus (PNG, JPEG,
WebP, GIF and BMP in many modes and encoders, corrupt and truncated files, size limits, data: URLs), runs both
decoders and compares the result of each case: the shape and the sha256 digest of the RGB bytes, or the error text.

  python -m server.tests.rust_parity.vision_diff --bin <target>/debug/examples/vision_decode --work <scratch folder>

It prints the match rate per kind and every mismatch (with the first differing pixel), and writes summary.json to the
work folder. The exit status is 1 when a case differs."""
import argparse
import base64
import dataclasses
import io
import json
import random
import shutil
import struct
import subprocess
import sys
import warnings
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

from server.api import ApiError
from server.vision import HY4_VISION, VisionSettings, decode_bytes, decode_url

SETTINGS = {
    "default": VisionSettings(),
    "hy4": VisionSettings(family=HY4_VISION, max_pixels=HY4_VISION.max_pixels),
    "small": VisionSettings(max_pixels=65536),
    "tokens": VisionSettings(max_image_tokens=50),
    "bytes": VisionSettings(max_image_bytes=64),
}
SIZES = [(64, 48), (320, 224), (900, 700), (40, 5000)]


@dataclasses.dataclass
class Case:
    kind: str
    name: str
    data: object  # bytes for a file, str for a URL
    settings: str = "default"


# ---------------------------------------------------------------------------------------------------- images


def photo(width, height, seed):
    """An RGB test picture: gradients, noise and hard-edged shapes (they exercise the DCT, the filters, the resize)."""
    rnd = random.Random(seed)
    red = Image.linear_gradient("L").resize((width, height))
    green = Image.radial_gradient("L").resize((width, height))
    blue = Image.effect_noise((width, height), 40 + seed % 50)
    image = Image.merge("RGB", (red, green, blue))
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x0, y0 = rnd.randrange(width), rnd.randrange(height)
        x1, y1 = x0 + rnd.randrange(1, max(2, width // 2)), y0 + rnd.randrange(1, max(2, height // 2))
        color = tuple(rnd.randrange(256) for _ in range(3))
        if rnd.random() < 0.5:
            draw.rectangle((x0, y0, x1, y1), fill=color)
        else:
            draw.ellipse((x0, y0, x1, y1), fill=color)
    for _ in range(4):
        draw.line((rnd.randrange(width), rnd.randrange(height), rnd.randrange(width), rnd.randrange(height)),
                  fill=tuple(rnd.randrange(256) for _ in range(3)), width=rnd.randrange(1, 4))
    return image


def alpha(width, height, seed):
    """An alpha band with fully transparent, partial and opaque areas."""
    rnd = random.Random(seed + 1)
    band = Image.linear_gradient("L").rotate(90).resize((width, height))
    draw = ImageDraw.Draw(band)
    for value in (0, 0, 255, 128, 3):
        x0, y0 = rnd.randrange(width), rnd.randrange(height)
        draw.rectangle((x0, y0, x0 + rnd.randrange(1, max(2, width // 3)), y0 + rnd.randrange(1, max(2, height // 3))),
                       fill=value)
    return band


def save(image, fmt, **params):
    buffer = io.BytesIO()
    image.save(buffer, fmt, **params)
    return buffer.getvalue()


def magick(data, *args, out="png:-"):
    """ImageMagick: convert the input bytes with args and return the output bytes."""
    result = subprocess.run(["magick", "-", *args, out], input=data, capture_output=True, check=True)
    return result.stdout


def cjpeg(image, *args):
    ppm = save(image.convert("RGB") if image.mode != "L" else image, "PPM")
    return subprocess.run(["cjpeg", *args], input=ppm, capture_output=True, check=True).stdout


# ---------------------------------------------------------------------------------------------------- PNG writer


def png_chunk(cid, data):
    return struct.pack(">I", len(data)) + cid + data + struct.pack(">I", zlib.crc32(cid + data) & 0xFFFFFFFF)


def png_filter(kind, row, previous, bpp):
    out = bytearray()
    for i, value in enumerate(row):
        a = row[i - bpp] if i >= bpp else 0
        b = previous[i]
        c = previous[i - bpp] if i >= bpp else 0
        if kind == 0:
            predictor = 0
        elif kind == 1:
            predictor = a
        elif kind == 2:
            predictor = b
        elif kind == 3:
            predictor = (a + b) // 2
        else:
            pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
            predictor = a if pa <= pb and pa <= pc else b if pb <= pc else c
        out.append((value - predictor) & 0xFF)
    return bytes(out)


def pack_row(pixels, depth, channels):
    if depth >= 8:
        size = depth // 8
        return b"".join(value.to_bytes(size, "big") for pixel in pixels for value in pixel)
    bits = "".join(format(pixel[0], f"0{depth}b") for pixel in pixels)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def write_png(pixels, width, height, depth, color, interlace=False, seed=0, before=(), after=(), split=0,
              plte=None, trns=None, trns_after=False):
    """A PNG from a list of rows of sample tuples, with random filters per row."""
    rnd = random.Random(seed)
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    bpp = max(1, depth * channels // 8)
    raw = bytearray()
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    for x0, y0, dx, dy in passes:
        rows = [[pixels[y][x] for x in range(x0, width, dx)] for y in range(y0, height, dy)]
        if not rows or not rows[0]:
            continue
        previous = bytes(len(pack_row(rows[0], depth, channels)))
        for row in rows:
            packed = pack_row(row, depth, channels)
            kind = rnd.randrange(5)
            raw.append(kind)
            raw += png_filter(kind, packed, previous, bpp)
            previous = packed
    data = zlib.compress(bytes(raw), rnd.choice([0, 1, 6, 9]))
    out = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color, 0, 0,
                                                                 int(interlace)))
    for chunk in before:
        out += chunk
    if plte is not None:
        out += png_chunk(b"PLTE", plte)
    if trns is not None and not trns_after:
        out += png_chunk(b"tRNS", trns)
    pieces = [data[i:i + split] for i in range(0, len(data), split)] if split else [data]
    for piece in pieces:
        out += png_chunk(b"IDAT", piece)
    if trns is not None and trns_after:
        out += png_chunk(b"tRNS", trns)
    for chunk in after:
        out += chunk
    return out + png_chunk(b"IEND", b"")


def raw_png_cases():
    cases = []
    rnd = random.Random(7)
    width, height = 97, 61
    for depth, color in [(1, 0), (2, 0), (4, 0), (8, 0), (16, 0), (8, 2), (16, 2), (1, 3), (2, 3), (4, 3), (8, 3),
                         (8, 4), (16, 4), (8, 6), (16, 6)]:
        channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
        top = (1 << depth) - 1
        pixels = [[tuple(min(top, (x * 7 + y * 13 + c * 50 + rnd.randrange(top // 8 + 1)) % (top + 1))
                         for c in range(channels)) for x in range(width)] for y in range(height)]
        plte = bytes(rnd.randrange(256) for _ in range(3 * min(256, 1 << depth))) if color == 3 else None
        for interlace in (False, True):
            name = f"d{depth}c{color}{'-i' if interlace else ''}"
            cases.append(Case("png-raw", name, write_png(pixels, width, height, depth, color, interlace,
                                                          seed=depth * 10 + color, plte=plte, split=200)))
        trns = None
        if color == 0:
            trns = struct.pack(">H", pixels[3][3][0])
        elif color == 2:
            trns = struct.pack(">HHH", *pixels[5][5])
        elif color == 3:
            trns = bytes(rnd.randrange(256) for _ in range(min(256, 1 << depth)))
        if trns is not None:
            cases.append(Case("png-raw", f"d{depth}c{color}-trns", write_png(
                pixels, width, height, depth, color, seed=5, plte=plte, trns=trns)))
            cases.append(Case("png-raw", f"d{depth}c{color}-trns-after", write_png(
                pixels, width, height, depth, color, seed=6, plte=plte, trns=trns, trns_after=True)))
    # Text chunks before and after the image data; a text chunk named transparency.
    pixels = [[(x % 256, y % 256, (x * y) % 256) for x in range(width)] for y in range(height)]
    text = [png_chunk(b"tEXt", b"Comment\0hello"), png_chunk(b"zTXt", b"Title\0\0" + zlib.compress(b"z" * 900)),
            png_chunk(b"iTXt", b"Author\0\0\0en\0\0\xc3\xa9t\xc3\xa9")]
    cases.append(Case("png-raw", "text-before", write_png(pixels, width, height, 8, 2, before=text)))
    cases.append(Case("png-raw", "text-after", write_png(pixels, width, height, 8, 2, after=text)))
    cases.append(Case("png-raw", "text-transparency", write_png(
        pixels, width, height, 8, 2, before=[png_chunk(b"tEXt", b"transparency\0x")])))
    cases.append(Case("png-raw", "text-interlace", write_png(
        pixels, width, height, 8, 2, before=[png_chunk(b"tEXt", b"interlace\0x")])))
    cases.append(Case("png-raw", "unknown-chunks", write_png(
        pixels, width, height, 8, 2, before=[png_chunk(b"prVt", b"123"), png_chunk(b"gAMA", struct.pack(">I", 45455)),
                                             png_chunk(b"sRGB", b"\0"), png_chunk(b"pHYs", b"\0" * 9)])))
    cases.append(Case("png-raw", "bad-gama", write_png(pixels, width, height, 8, 2, before=[png_chunk(b"gAMA", b"")])))
    cases.append(Case("png-raw", "bad-chrm", write_png(pixels, width, height, 8, 2, before=[png_chunk(b"cHRM", b"123")])))
    cases.append(Case("png-raw", "empty-idat", write_png(pixels, width, height, 8, 2, split=1)))
    # Palette image with a short PLTE and indices past it, and a palette with more than 256 entries.
    pixels = [[((x + y) % 256,) for x in range(width)] for y in range(height)]
    cases.append(Case("png-raw", "short-plte", write_png(pixels, width, height, 8, 3, plte=bytes(range(30)))))
    cases.append(Case("png-raw", "long-plte", write_png(pixels, width, height, 8, 3, plte=bytes(800))))
    cases.append(Case("png-raw", "no-plte", write_png(pixels, width, height, 8, 3)))
    cases.append(Case("png-raw", "trns-index-zero-newline", write_png(
        pixels, width, height, 8, 3, plte=bytes(range(256)) * 3, trns=b"\xff\x00\n")))
    return cases


# ---------------------------------------------------------------------------------------------------- the corpus


def png_cases():
    cases = []
    for index, (width, height) in enumerate(SIZES):
        base = photo(width, height, index)
        rgba = base.copy()
        rgba.putalpha(alpha(width, height, index))
        tag = f"{width}x{height}"
        p = base.quantize(64)
        key = base.getpixel((width // 2, height // 2))
        gray = base.convert("L")
        low16 = gray.point(lambda v: v + v // 5).convert("I").point(lambda v: v * 1).convert("I;16")
        high16 = gray.convert("I").point(lambda v: v * 257).convert("I;16")
        items = {
            "1": save(base.convert("1"), "PNG"),
            "1-trns": save(base.convert("1"), "PNG", transparency=0),
            "L": save(gray, "PNG"),
            "L-trns": save(gray, "PNG", transparency=gray.getpixel((1, 1))),
            "LA": save(rgba.convert("LA"), "PNG"),
            "P": save(p, "PNG"),
            "P-trns-index": save(p, "PNG", transparency=p.getpixel((2, 2))),
            "P-trns-bytes": save(p, "PNG", transparency=bytes(range(0, 256, 4))),
            "RGB": save(base, "PNG"),
            "RGB-trns": save(base, "PNG", transparency=key),
            "RGBA": save(rgba, "PNG"),
            "I16-low": save(low16, "PNG"),
            "I16-high": save(high16, "PNG"),
            "I16-trns": save(low16, "PNG", transparency=40),
        }
        for name, data in items.items():
            cases.append(Case("png", f"{name}-{tag}", data))
        if width < 1000:
            cases.append(Case("png", f"magick-interlaced-{tag}", magick(items["RGBA"], "-interlace", "PNG")))
            cases.append(Case("png", f"magick-png48-{tag}", magick(items["RGB"], "-depth", "16", out="png48:-")))
            cases.append(Case("png", f"magick-png8-{tag}", magick(items["RGBA"], out="png8:-")))
            frames = [base, base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
            cases.append(Case("png", f"apng-{tag}", save(frames[0], "PNG", save_all=True, append_images=frames[1:])))
            cases.append(Case("png", f"apng-default-{tag}", save(frames[0], "PNG", save_all=True,
                                                                 append_images=frames[1:], default_image=True)))
    return cases + raw_png_cases()


def jpeg_cases():
    cases = []
    sizes = SIZES[:3] + [(33, 17), (1001, 701)]
    for index, (width, height) in enumerate(sizes):
        base = photo(width, height, 10 + index)
        tag = f"{width}x{height}"
        items = {
            "q75": save(base, "JPEG"),
            "q30-420": save(base, "JPEG", quality=30, subsampling=2),
            "q95-444": save(base, "JPEG", quality=95, subsampling=0),
            "q85-422": save(base, "JPEG", quality=85, subsampling=1),
            "progressive": save(base, "JPEG", progressive=True, quality=80),
            "progressive-444": save(base, "JPEG", progressive=True, subsampling=0),
            "optimize": save(base, "JPEG", optimize=True),
            "gray": save(base.convert("L"), "JPEG"),
            "gray-progressive": save(base.convert("L"), "JPEG", progressive=True),
            "cmyk": save(base.convert("CMYK"), "JPEG"),
            "exif-icc": save(base, "JPEG", exif=b"Exif\0\0MM\0*\0\0\0\x08\0\0", icc_profile=b"\0" * 300),
            "cjpeg-arith": cjpeg(base, "-arithmetic"),
            "cjpeg-restart": cjpeg(base, "-restart", "1"),
            "cjpeg-411": cjpeg(base, "-sample", "4x1"),
            "cjpeg-440": cjpeg(base, "-sample", "1x2"),
            "cjpeg-float": cjpeg(base, "-dct", "float", "-quality", "60"),
            "cjpeg-lossless": cjpeg(base, "-lossless", "1"),
            "cjpeg-12bit": cjpeg(base, "-precision", "12"),
            "magick-cmyk": magick(save(base, "PNG"), "-colorspace", "CMYK", out="jpeg:-"),
        }
        for name, data in items.items():
            cases.append(Case("jpeg", f"{name}-{tag}", data))
    return cases


def webp_cases():
    cases = []
    for index, (width, height) in enumerate(SIZES[:3] + [(901, 703)]):
        base = photo(width, height, 20 + index)
        rgba = base.copy()
        rgba.putalpha(alpha(width, height, index))
        tag = f"{width}x{height}"
        items = {
            "lossy-q50": save(base, "WEBP", quality=50),
            "lossy-q90": save(base, "WEBP", quality=90, method=6),
            "lossless": save(base, "WEBP", lossless=True),
            "lossy-alpha": save(rgba, "WEBP", quality=70),
            "lossless-alpha": save(rgba, "WEBP", lossless=True, exact=True),
            "animated": save(base, "WEBP", save_all=True, append_images=[rgba], duration=100),
            "magick": magick(save(base, "PNG"), "-quality", "40", out="webp:-"),
        }
        for name, data in items.items():
            cases.append(Case("webp", f"{name}-{tag}", data))
    return cases


def patch_gif_offset(data):
    """Grow the logical screen by 7x5 pixels and move the first frame to (3, 2)."""
    out = bytearray(data)
    width, height = struct.unpack("<HH", out[6:10])
    out[6:10] = struct.pack("<HH", width + 7, height + 5)
    flags = out[10]
    position = 13 + (3 << ((flags & 7) + 1) if flags & 128 else 0)
    while out[position] == 0x21:
        position += 2
        while out[position]:
            position += out[position] + 1
        position += 1
    assert out[position] == 0x2C
    out[position + 1:position + 5] = struct.pack("<HH", 3, 2)
    return bytes(out)


def gif_cases():
    cases = []
    for index, (width, height) in enumerate(SIZES):
        base = photo(width, height, 30 + index)
        tag = f"{width}x{height}"
        p = base.quantize(255)
        items = {
            "p": save(p, "GIF", interlace=False),
            "p-interlace": save(p, "GIF", interlace=True),
            "p-trns": save(p, "GIF", transparency=p.getpixel((1, 1))),
            "p4": save(base.quantize(4), "GIF"),
            "gray": save(base.convert("L"), "GIF"),
            "animated": save(p, "GIF", save_all=True, append_images=[base.quantize(16)], disposal=2),
        }
        items["offset"] = patch_gif_offset(items["p"])
        items["offset-trns"] = patch_gif_offset(items["p-trns"])
        if width < 1000:
            items["magick"] = magick(save(base, "PNG"), out="gif:-")
        for name, data in items.items():
            cases.append(Case("gif", f"{name}-{tag}", data))
    return cases


def bmp_negate_height(data):
    out = bytearray(data)
    (height,) = struct.unpack("<i", out[22:26])
    out[22:26] = struct.pack("<i", -height)
    return bytes(out)


def bmp_cases():
    cases = []
    for index, (width, height) in enumerate(SIZES[:3] + [(31, 7)]):
        base = photo(width, height, 40 + index)
        rgba = base.copy()
        rgba.putalpha(alpha(width, height, index))
        tag = f"{width}x{height}"
        png = save(base, "PNG")
        items = {
            "1": save(base.convert("1"), "BMP"),
            "L": save(base.convert("L"), "BMP"),
            "P": save(base.quantize(200), "BMP"),
            "RGB": save(base, "BMP"),
            "RGBA": save(rgba, "BMP"),
            "rgb-topdown": bmp_negate_height(save(base, "BMP")),
            "magick-bmp3": magick(png, out="bmp3:-"),
            "magick-bmp2": magick(png, "-type", "Palette", out="bmp2:-"),
            "magick-rle8": magick(png, "-colors", "200", "-type", "Palette", "-compress", "RLE", out="bmp3:-"),
            "magick-rle4": magick(png, "-colors", "16", "-type", "Palette", "-compress", "RLE", out="bmp3:-"),
            "magick-565": magick(png, "-define", "bmp:subtype=RGB565", out="bmp:-"),
            "magick-555": magick(png, "-define", "bmp:subtype=RGB555", out="bmp:-"),
            "magick-argb": magick(save(rgba, "PNG"), "-define", "bmp:subtype=ARGB8888", out="bmp:-"),
            "magick-bmp4": magick(save(rgba, "PNG"), out="bmp:-"),
        }
        for name, data in items.items():
            cases.append(Case("bmp", f"{name}-{tag}", data))
    return cases


def corrupt_cases(valid):
    """Truncations, bit flips and appended bytes of some valid files of each format."""
    cases = []
    rnd = random.Random(99)
    for case in valid:
        length = len(case.data)
        for cut in sorted({8, 20, 60, length // 3, length // 2, length - 40, length - 12, length - 1}):
            if 0 < cut < length:
                cases.append(Case("corrupt", f"{case.name}-cut{cut}", case.data[:cut]))
        for flip in range(6):
            data = bytearray(case.data)
            for _ in range(1 + flip % 3):
                position = rnd.randrange(min(length, 400) if flip < 3 else length)
                data[position] ^= 1 << rnd.randrange(8)
            cases.append(Case("corrupt", f"{case.name}-flip{flip}", bytes(data)))
        cases.append(Case("corrupt", f"{case.name}-tail", case.data + b"garbage\0\xff\xd9" * 3))
    cases.append(Case("corrupt", "empty-ish", b"\x89PNG\r\n\x1a\n"))
    cases.append(Case("corrupt", "text", b"not an image"))
    return cases


def ihdr_png(width, height):
    pixels = zlib.compress(b"\0" * 16)
    return (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            png_chunk(b"IDAT", pixels) + png_chunk(b"IEND", b""))


def limit_cases():
    cases = []
    for width, height in [(6000, 6000), (5000, 4000), (4000, 10), (10, 4000), (60000, 60000), (0, 10), (3000, 2500)]:
        cases.append(Case("limits", f"png-header-{width}x{height}", ihdr_png(width, height)))
    sof = bytearray(save(photo(64, 48, 1), "JPEG"))
    position = sof.index(b"\xff\xc0")
    big = bytes(sof[:position + 5]) + struct.pack(">HH", 60000, 60000) + bytes(sof[position + 9:])
    cases.append(Case("limits", "jpeg-sof-60000", big))
    gif = bytearray(save(photo(64, 48, 1).quantize(16), "GIF"))
    gif[6:10] = struct.pack("<HH", 65535, 65535)
    cases.append(Case("limits", "gif-screen-65535", bytes(gif)))
    bmp = bytearray(save(photo(64, 48, 1), "BMP"))
    bmp[18:22] = struct.pack("<i", -64)
    cases.append(Case("limits", "bmp-negative-width", bytes(bmp)))
    for name in ("png", "jpeg"):
        data = save(photo(600, 500, 2), name.upper())
        for settings in ("small", "tokens", "hy4"):
            cases.append(Case("limits", f"{name}-600x500-{settings}", data, settings))
    data = save(photo(100, 100, 3), "PNG")
    cases.append(Case("limits", "png-100-hy4", data, "hy4"))
    return cases


def real_cases():
    cases = []
    roots = [Path("/usr/share/pixmaps"), Path("/usr/share/doc"), Path("/usr/share/systemd"), Path("/usr/share/qemu"),
             Path("/usr/share/nmap"), Path(__file__).resolve().parents[3] / "docs"]
    seen = 0
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp") and path.is_file():
                if path.stat().st_size > 4 << 20:
                    continue
                cases.append(Case("real", str(path), path.read_bytes()))
                seen += 1
                if seen >= 80:
                    return cases
    return cases


def url_cases():
    png = base64.b64encode(save(photo(40, 30, 5), "PNG")).decode()
    urls = [
        "data:image/png;base64," + png,
        png,
        "data:image/png;base64," + png[:-2],
        "data:image/png;base64," + png.rstrip("="),
        "data:image/png;base64," + " \n".join(png[i:i + 60] for i in range(0, len(png), 60)),
        "data:image/png;base64," + png + "====",
        "data:image/png;base64," + png + "@@",
        "data:image/png;base64," + png[:8] + "=" + png[8:],
        "data:image/png," + png,
        "data:image/png;base64",
        "data:image/png;base64,",
        "data:;base64,====",
        "data:;base64,a",
        "data:;base64,ab",
        "data:;base64,abc",
        "data:;base64,abc=",
        "data:;base64,ab=c",
        "data:;base64,a===",
        "data:;base64,ab==x",
        "data:;base64,é" + png,
        "http://example.com/a.png",
        "https://example.com/a.png",
        "ftp://x",
        "",
        "data:image/png;base64," + base64.b64encode(b"not an image").decode(),
    ]
    rnd = random.Random(3)
    head = "data:image/png;base64,"
    for _ in range(300):
        # Random padding and junk around a valid PNG: the result is an image, or an error when the base64 breaks.
        text = list(png)
        for _ in range(rnd.randrange(1, 4)):
            text.insert(rnd.randrange(len(text) + 1), rnd.choice(["=", "==", "\n", " ", "@", "A", "=A", "-", "_"]))
        urls.append(head + "".join(text))
    for _ in range(200):
        urls.append("data:;base64," + "".join(rnd.choice("ab=x\n@+/") for _ in range(rnd.randrange(1, 9))))
    cases = [Case("url", f"url{i}", url) for i, url in enumerate(urls)]
    cases += [Case("url", f"url{i}-bytes", url, "bytes") for i, url in enumerate(urls[:6])]
    return cases


def fuzz_cases(groups, count, seed):
    """count random mutations of small valid files: byte flips, byte runs, cuts and spliced chunks."""
    rnd = random.Random(seed)
    small = [case for group in groups for case in group if len(case.data) < 200_000]
    cases = []
    for index in range(count):
        data = bytearray(rnd.choice(small).data)
        for _ in range(rnd.randrange(1, 6)):
            action, position = rnd.randrange(4), rnd.randrange(len(data))
            if action == 0:
                data[position] ^= 1 << rnd.randrange(8)
            elif action == 1:
                data[position:position + rnd.randrange(1, 9)] = bytes([rnd.choice((0, 255, rnd.randrange(256)))]) * 4
            elif action == 2:
                del data[position:position + rnd.randrange(1, 64)]
            else:
                other = rnd.choice(small).data
                start = rnd.randrange(len(other))
                data[position:position] = other[start:start + rnd.randrange(1, 64)]
        cases.append(Case("fuzz", f"fuzz{index}", bytes(data)))
    return cases


def corpus(fuzz=0, seed=1):
    groups = [png_cases(), jpeg_cases(), webp_cases(), gif_cases(), bmp_cases()]
    valid = [group[i] for group in groups for i in (0, 3, len(group) // 2)]
    cases = [case for group in groups for case in group]
    extra = fuzz_cases(groups, fuzz, seed) if fuzz else []
    return cases + corrupt_cases(valid) + limit_cases() + real_cases() + url_cases() + extra


# ---------------------------------------------------------------------------------------------------- comparison


def python_result(case):
    settings = SETTINGS[case.settings]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if isinstance(case.data, str):
                image = decode_url(case.data, settings)
            else:
                image = decode_bytes(case.data, settings)
        except ApiError as error:
            return {"error": str(error)}, None
    return {"height": image.height, "width": image.width, "digest": image.digest}, image.rgb


def first_difference(expected, actual, width):
    for i, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            pixel = i // 3
            return dict(x=pixel % width, y=pixel // width, channel=i % 3, pillow=a, rust=b,
                        differing_bytes=sum(x != y for x, y in zip(expected, actual)))
    return None


def run(binary, work, cases):
    work.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, settings in SETTINGS.items():
        group = [(i, case) for i, case in enumerate(cases) if case.settings == name]
        if not group:
            continue
        folder = work / name
        if folder.exists():
            shutil.rmtree(folder)
        (folder / "dump").mkdir(parents=True)
        urls = [case.data for _, case in group if isinstance(case.data, str)]
        files = []
        for i, case in group:
            if not isinstance(case.data, str):
                path = folder / f"{i}.bin"
                path.write_bytes(case.data)
                files.append(str(path))
        command = [str(binary), "--settings", json.dumps(dataclasses.asdict(settings)), "--dump", str(folder / "dump")]
        if urls:
            (folder / "urls.json").write_text(json.dumps(urls))
            command += ["--urls", str(folder / "urls.json")]
        output = subprocess.run(command + files, capture_output=True, text=True, check=True).stdout.splitlines()
        ordered = [i for i, case in group if isinstance(case.data, str)] + \
                  [i for i, case in group if not isinstance(case.data, str)]
        for position, (i, line) in enumerate(zip(ordered, output, strict=True)):
            rust = json.loads(line)
            rust.pop("file")
            results[i] = (rust, folder / "dump" / f"{position}.rgb")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--keep", action="store_true", help="keep the corpus files")
    parser.add_argument("--fuzz", type=int, default=0, help="add this many random mutations of valid files")
    parser.add_argument("--seed", type=int, default=1, help="the seed of the mutations")
    args = parser.parse_args()
    work = Path(args.work)
    cases = corpus(args.fuzz, args.seed)
    rust_results = run(Path(args.bin), work, cases)
    kinds, mismatches = {}, []
    for i, case in enumerate(cases):
        expected, rgb = python_result(case)
        actual, dump = rust_results[i]
        total, same = kinds.get(case.kind, (0, 0))
        match = expected == actual
        kinds[case.kind] = (total + 1, same + int(match))
        if not match:
            detail = dict(kind=case.kind, name=case.name, settings=case.settings, pillow=expected, rust=actual)
            if rgb is not None and dump.exists() and "digest" in actual and actual["height"] == expected["height"] \
                    and actual["width"] == expected["width"]:
                detail["first_difference"] = first_difference(rgb, dump.read_bytes(), expected["width"])
            mismatches.append(detail)
    outcomes = {}
    for i, case in enumerate(cases):
        expected = python_result(case)[0]
        if expected is not None:
            key = "ok" if "digest" in expected else expected["error"][:40]
            outcomes.setdefault(case.kind, {}).setdefault(key, 0)
            outcomes[case.kind][key] += 1
    summary = dict(kinds={k: dict(total=t, match=m) for k, (t, m) in kinds.items()}, mismatches=mismatches,
                   outcomes=outcomes)
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    for kind, (total, same) in kinds.items():
        print(f"{kind:8} {same}/{total} match")
    for detail in mismatches:
        print("MISMATCH", json.dumps(detail))
    if not args.keep:
        for name in SETTINGS:
            shutil.rmtree(work / name, ignore_errors=True)
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
