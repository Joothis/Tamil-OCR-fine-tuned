"""Render the hard Tamil clusters in every training font, one row per font,
so a font with broken shaping (e.g. ஸ்ரீ drawn as ஸ + ் + ரீ) is caught by eye
before it pollutes the training set.

    python scripts/font_check.py --out data/synth/font_check.png
"""

from __future__ import annotations

import argparse

from PIL import Image

from tamil_ocr.synth.generate import scan_fonts
from tamil_ocr.synth.render import FontSpec, render_line

SAMPLE = "ஸ்ரீ க்ஷ க்ஷே கொ கோ கௌ ஜூ ஷு ஹி டி டீ ணா றா னை ௧௨௩௰ ₹50 Abc"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", default="data/fonts")
    ap.add_argument("--out", default="data/synth/font_check.png")
    ap.add_argument("--label-font", default="C:/Windows/Fonts/Nirmala.ttc")
    args = ap.parse_args()
    rows = []
    for f in scan_fonts(args.fonts):
        text = "".join(c for c in SAMPLE if c.isspace() or c in f.covered)
        missing = sorted({c for c in SAMPLE if not c.isspace() and c not in f.covered})
        rows.append(render_line(f"{f.family}/{f.path.split(chr(92))[-1].split('/')[-1]}  missing: {''.join(missing) or '-'}",
                                FontSpec(args.label_font), size=14, pad=2, color=(0, 90, 0)))
        rows.append(render_line(text, FontSpec(f.path), size=34, pad=4))
    w = max(r.width for r in rows)
    sheet = Image.new("RGB", (w, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(args.out)
    print(f"{len(rows) // 2} fonts -> {args.out}")


if __name__ == "__main__":
    main()
