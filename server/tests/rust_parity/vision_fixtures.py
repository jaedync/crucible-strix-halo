"""Print the fixtures of rust/crucible-server/src/vision/tests/fixtures.rs: small images that Pillow wrote, with the
shape and digest of server.vision.decode_bytes, and the reference values that vision/tests.rs checks.

  PYTHONPATH=. python -m server.tests.rust_parity.vision_fixtures
"""
import base64, io, json, random, sys, warnings
from PIL import Image, ImageDraw
from server.api import ApiError
from server.vision import VisionSettings, decode_bytes, decode_url, smart_resize, HY4_VISION
import base64 as b64

def photo(w, h, seed, mode="RGB"):
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h))
    im.putdata([tuple(rnd.randrange(256) for _ in range(3)) for _ in range(w * h)])
    return im

def save(im, fmt, **kw):
    b = io.BytesIO(); im.save(b, fmt, **kw); return b.getvalue()

base = photo(13, 9, 1)
rgba = base.copy(); a = Image.new("L", (13, 9)); a.putdata([(i * 37) % 256 for i in range(117)]); rgba.putalpha(a)
p = base.quantize(16)
files = {
  "png_rgb": save(base, "PNG"), "png_rgba": save(rgba, "PNG"), "png_p_trns": save(p, "PNG", transparency=3),
  "png_l": save(base.convert("L"), "PNG"), "png_1": save(base.convert("1"), "PNG"),
  "png_i16": save(base.convert("L").convert("I").point(lambda v: v * 200).convert("I;16"), "PNG"),
  "png_interlace": None,
  "jpeg": save(base, "JPEG", quality=80), "jpeg_progressive": save(base, "JPEG", progressive=True),
  "jpeg_gray": save(base.convert("L"), "JPEG"), "jpeg_cmyk": save(base.convert("CMYK"), "JPEG"),
  "webp_lossy": save(base, "WEBP", quality=60), "webp_lossless_alpha": save(rgba, "WEBP", lossless=True),
  "gif": save(p, "GIF"), "gif_trns": save(p, "GIF", transparency=2),
  "bmp_rgb": save(base, "BMP"), "bmp_p": save(p, "BMP"), "bmp_rgba": save(rgba, "BMP"),
}
files["png_interlace"] = save(base, "PNG")  # Pillow writes no interlace; the corpus covers Adam7.
del files["png_interlace"]
out = []
rows = []
s = VisionSettings()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for name, data in files.items():
        im = decode_bytes(data, s)
        b64_data = base64.b64encode(data).decode()
        out.append("    (\"%s\", \"%s\", %d, %d, \"%s\")," % (name, b64_data, im.height, im.width, im.digest))
        rows.append([name, b64_data, im.height, im.width, im.digest])
    if "--json" in sys.argv:
        hy4 = VisionSettings(family=HY4_VISION, max_pixels=HY4_VISION.max_pixels)
        hy = decode_bytes(files["png_rgb"], hy4)
        print(json.dumps({"files": rows, "hy4_digest": hy.digest}))
        raise SystemExit(0)
    errs = []
    for name, data, st in [("truncated_png", files["png_rgb"][:60], s), ("text", b"not an image", s),
                           ("truncated_jpeg", files["jpeg"][:200], s)]:
        try: decode_bytes(data, st); errs.append((name, "ok"))
        except ApiError as e: errs.append((name, str(e)))
    hy4 = VisionSettings(family=HY4_VISION, max_pixels=HY4_VISION.max_pixels)
    hy = decode_bytes(files["png_rgb"], hy4)
print("const FILES: &[(&str, &str, i64, i64, &str)] = &[")
print("\n".join(out))
print("];")
print("// errors", json.dumps(errs))
print("// hy4", hy.height, hy.width, hy.digest, hy.row_end, hy.tokens)
for hw in [(9,13),(1000,1000),(3000,4000),(10,1999),(4000,30),(256*3, 255)]:
    print("// resize", hw, smart_resize(*hw, 256*256, 2560*1440))
for t in ["YWJj", "YW Jj\n", "YWI=", "YWI", "YQ==YQ==", "ab==x", "abc=d", "@@YWJj@@", "a=bc", "ab=c"]:
    try: print("// b64", repr(t), list(b64.b64decode(t)))
    except Exception as e: print("// b64", repr(t), "ERR")
