"""Render APPROACH.md to APPROACH.pdf.

Pure-Python (no system deps). Run:
    python -m scripts.build_approach_pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import markdown
from xhtml2pdf import pisa

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "APPROACH.md"
OUT = REPO_ROOT / "APPROACH.pdf"

CSS = """
@page {
  size: A4;
  margin: 1.5cm 1.6cm 1.6cm 1.6cm;
  @frame footer {
    -pdf-frame-content: footer;
    bottom: 0.6cm;
    left: 1.6cm; right: 1.6cm; height: 0.6cm;
  }
}
body {
  font-family: "Helvetica", "Arial", sans-serif;
  font-size: 9.5pt;
  line-height: 1.35;
  color: #222;
}
h1 {
  font-size: 16pt;
  color: #0a4d36;
  margin: 0 0 4pt 0;
  border-bottom: 1pt solid #0a4d36;
  padding-bottom: 3pt;
}
h2 {
  font-size: 11.5pt;
  color: #0a4d36;
  margin: 10pt 0 3pt 0;
}
h3 {
  font-size: 10pt;
  color: #444;
  margin: 8pt 0 2pt 0;
}
p { margin: 0 0 4pt 0; }
ul, ol { margin: 0 0 4pt 16pt; padding: 0; }
li { margin: 0 0 1pt 0; }
code {
  font-family: "Courier New", monospace;
  font-size: 9pt;
  background: #f4f4f4;
  padding: 0 2pt;
}
pre {
  font-family: "Courier New", monospace;
  font-size: 9pt;
  background: #f4f4f4;
  padding: 4pt 6pt;
  border-left: 2pt solid #0a4d36;
}
strong, b { color: #0a4d36; }
em, i { color: #444; }
table {
  border-collapse: collapse;
  width: 100%;
  margin: 4pt 0;
  font-size: 9pt;
}
th, td {
  border: 0.5pt solid #ccc;
  padding: 3pt 5pt;
  text-align: left;
  vertical-align: top;
}
th { background: #f0f5f1; color: #0a4d36; }
hr { border: none; border-top: 0.5pt solid #ccc; margin: 6pt 0; }
a { color: #0a4d36; text-decoration: none; }
.footer {
  font-size: 8pt;
  color: #888;
  text-align: center;
}
"""

FOOTER = """
<div id="footer" class="footer">
  SHL Conversational Assessment Recommender &mdash; Approach &mdash;
  page <pdf:pagenumber/> of <pdf:pagecount/>
</div>
"""


def main() -> int:
    if not SRC.exists():
        print(f"ERROR: {SRC} not found", file=sys.stderr)
        return 1

    md_text = SRC.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )

    html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body>
{html_body}
{FOOTER}
</body></html>"""

    with OUT.open("wb") as f:
        result = pisa.CreatePDF(src=html_doc, dest=f, encoding="utf-8")

    if result.err:
        print(f"ERROR: pisa reported {result.err} error(s)", file=sys.stderr)
        return 2

    print(f"Wrote {OUT.relative_to(REPO_ROOT)} ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
