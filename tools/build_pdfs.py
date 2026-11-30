"""Build typeset PDFs of the course notes and the course README (KaTeX math) using headless Chrome.

    python tools/build_pdfs.py               # README + every module + capstone + combined course.pdf
    python tools/build_pdfs.py m02_mdp_dp    # one module

Output goes to pdf/. Needs Google Chrome and an internet connection (KaTeX is loaded from a CDN).
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
KATEX = "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9"

md = (
    MarkdownIt("commonmark", {"html": True, "typographer": False})
    .enable("table")
    .use(dollarmath_plugin, allow_space=True, double_inline=True)
)

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm; }
body { font-family: "STIX Two Text", "Palatino", Georgia, serif; font-size: 11pt; line-height: 1.5;
       color: #1a1a1a; max-width: 100%; }
h1 { font-size: 21pt; color: #1F3A68; border-bottom: 2px solid #1F3A68; padding-bottom: 4px; margin-top: 0; }
h2 { font-size: 15pt; color: #1F5FAD; margin-top: 1.4em; border-bottom: 1px solid #d0d7e2; padding-bottom: 2px; }
h3 { font-size: 12.5pt; color: #222; margin-top: 1.1em; }
h1, h2, h3 { page-break-after: avoid; break-after: avoid; }
blockquote { margin: 0.8em 0; padding: 0.4em 1em; border-left: 4px solid #1F5FAD; background: #f3f6fb;
             font-style: italic; color: #333; }
code { font-family: Menlo, monospace; font-size: 0.85em; background: #f2f2f2; padding: 1px 4px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #e1e4e8; border-radius: 4px; padding: 8px 10px;
      font-size: 0.82em; line-height: 1.35; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 1em; }
table { border-collapse: collapse; margin: 0.8em 0; font-size: 0.9em; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #c8ced8; padding: 4px 7px; vertical-align: top; text-align: left; }
th { background: #e9eef6; }
tr:nth-child(even) td { background: #fafbfd; }
a { color: #1F5FAD; text-decoration: none; }
hr { border: 0; border-top: 1px solid #ccc; margin: 1.5em 0; }
.katex { font-size: 1.05em; }
.katex-display { margin: 0.7em 0; overflow-x: auto; overflow-y: hidden; }
.pagebreak { page-break-before: always; }
li { margin: 0.15em 0; }
"""

TEMPLATE = """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<link rel="stylesheet" href="{katex}/katex.min.css">
<script src="{katex}/katex.min.js"></script>
<style>{css}</style></head><body>{body}
<script>
document.querySelectorAll('.math').forEach(function (el) {{
  var display = el.classList.contains('block') || el.tagName === 'DIV';
  try {{
    katex.render(el.textContent, el, {{displayMode: display, throwOnError: false, strict: false}});
  }} catch (e) {{ el.style.color = 'red'; }}
}});
</script></body></html>"""


def render(md_text: str, title: str) -> str:
    md_text = md_text.replace("☐", "□").replace("- [ ]", "- □")
    # links between notes -> links between the PDFs (all live side by side in pdf/)
    md_text = re.sub(r"\((?:\.\./)*modules/(m\d\d_\w+)/README\.md\)", r"(\1.pdf)", md_text)
    md_text = re.sub(r"\((?:\.\./)*capstone/README\.md\)", "(capstone.pdf)", md_text)
    body = md.render(md_text)
    return TEMPLATE.format(title=html.escape(title), katex=KATEX, css=CSS, body=body)


def to_pdf(html_text: str, out_pdf: Path, tmpdir: Path) -> None:
    src = tmpdir / (out_pdf.stem + ".html")
    src.write_text(html_text, encoding="utf-8")
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         "--run-all-compositor-stages-before-draw", "--virtual-time-budget=15000",
         f"--user-data-dir={tmpdir / ('chrome-' + out_pdf.stem)}",
         f"--print-to-pdf={out_pdf}", src.as_uri()],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
    )
    print(f"  ✓ {out_pdf.relative_to(ROOT)}")


def main(argv: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    modules = argv or sorted(p.name for p in (ROOT / "modules").iterdir() if (p / "README.md").exists())
    jobs = {m: (ROOT / "modules" / m / "README.md").read_text() for m in modules}
    if not argv:
        jobs["README"] = (ROOT / "README.md").read_text()
        jobs["capstone"] = (ROOT / "capstone" / "README.md").read_text()
        brk = '\n\n<div class="pagebreak"></div>\n\n'
        jobs["course"] = brk.join([(ROOT / "README.md").read_text()] + [jobs[m] for m in modules] + [jobs["capstone"]])
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=6) as pool:
        tmpdir = Path(tmp)
        list(pool.map(lambda kv: to_pdf(render(kv[1], kv[0]), OUT / f"{kv[0]}.pdf", tmpdir), jobs.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
