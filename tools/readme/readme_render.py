#!/usr/bin/env python3
"""Look at the README as GitHub shows it: render it with the GitHub markdown API and take screenshots.

Use:  python3 tools/readme/readme_render.py TREE OUT_DIR   (TREE: an exported public tree)
TREE holds README.md and docs/img. OUT_DIR gets local.html, preview.html (one file, the charts inside) and 8 PNG files:
the first screen and the full page at 1280 px and 400 px, light and dark. It prints where the code blocks are, so the
first-screen rule (the second install block ends above 800 px at 1280 px) is a number, not a look.
Needs: the `gh` command (signed in), the Python package `playwright` with Chromium, and the network. It sends the
README text to api.github.com.
"""
import base64
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

CSS_URL = "https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.8.1/github-markdown.min.css"
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>Crucible README draft</title><style>%s
html{color-scheme:light dark}body{margin:0;background:#fff}@media(prefers-color-scheme:dark){body{background:#0d1117}}
.frame{box-sizing:border-box;max-width:902px;margin:0 auto;padding:32px}
@media(max-width:600px){.frame{padding:24px 33px}}
.note{font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#59636e;border:1px solid #d1d9e0;border-radius:6px;padding:8px 12px;margin-bottom:24px}
@media(prefers-color-scheme:dark){.note{color:#9198a1;border-color:#30363d}}
</style></head><body><div class="frame">%s<article class="markdown-body">%s</article></div></body></html>"""
NOTE = ('<div class="note">Draft preview of README.md, rendered with the GitHub markdown API. The column is as wide as on the GitHub '
        'repository page (838 px on a desktop, 334 px on a phone). Links to files of the repository do not work here.</div>')


def main(argv):
    tree, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    css = out / "gh.css"
    if not css.exists():
        css.write_bytes(urllib.request.urlopen(CSS_URL, timeout=30).read())
    # mode=markdown is how GitHub renders a README file (mode=gfm is for comments: it breaks each line)
    body = subprocess.run(["gh", "api", "markdown", "-f", "mode=markdown", "-F", f"text=@{tree / 'README.md'}"],
                          capture_output=True, text=True, check=True).stdout
    # The API wraps each image in a link. The repository page keeps <img> as a direct child of <picture>
    # (seen on github.com), and only then does the dark source apply.
    body = re.sub(r'<a target="_blank" rel="noopener noreferrer" href="docs/img/[^"]+">(<img [^>]+>)</a>', r"\1", body)

    def inline(m):
        data = base64.b64encode((tree / m.group(2)).read_bytes()).decode()
        return f'{m.group(1)}="data:image/svg+xml;base64,{data}"'

    body = re.sub(r'(srcset|src)="(docs/img/[^"]+\.svg)"', inline, body)
    (out / "local.html").write_text(PAGE % (css.read_text(), "", body))
    (out / "preview.html").write_text(PAGE % (css.read_text(), NOTE, body))
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for width in (1280, 400):
            for scheme in ("light", "dark"):
                page = browser.new_page(viewport={"width": width, "height": 800}, color_scheme=scheme,
                                        device_scale_factor=2 if width == 400 else 1)
                page.goto((out / "local.html").resolve().as_uri())
                page.screenshot(path=str(out / f"first-{width}-{scheme}.png"))
                page.screenshot(path=str(out / f"full-{width}-{scheme}.png"), full_page=True)
                m = page.evaluate("""() => { const box = e => { const r = e.getBoundingClientRect(); return [Math.round(r.top), Math.round(r.bottom)] };
                    const imgs = [...document.querySelectorAll('article img')];
                    return { column: Math.round(document.querySelector('article').getBoundingClientRect().width),
                             sideways_scroll: document.documentElement.scrollWidth > document.documentElement.clientWidth,
                             page_height: document.documentElement.scrollHeight,
                             code_blocks: [...document.querySelectorAll('article pre')].slice(0, 3).map(box),
                             chart_widths: imgs.map(i => Math.round(i.getBoundingClientRect().width)),
                             smallest_chart_text_px: Math.round(Math.min(...imgs.map(i => 150 * i.getBoundingClientRect().width / 480))) / 10 } }""")
                print(width, scheme, m)
                page.close()
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
