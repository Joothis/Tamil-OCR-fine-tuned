"""Render a small synthetic line set to smoke-test the benchmark harness.

This is NOT the real test set. It only proves that every backend runs and
that scoring works end to end. All items are split=dev, capture=render.

    python scripts/make_smoke_set.py --font C:/Windows/Fonts/Nirmala.ttc --out data/smoke
"""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

from PIL import Image, ImageFilter

from tamil_ocr.data.manifest import write_manifest
from tamil_ocr.synth.render import FontSpec, font_covers, render_line

# (text, category, script). Thirukkural lines are ~2000 years old (public domain);
# the rest were written for this file.
LINES = [
    ("அகர முதல எழுத்தெல்லாம் ஆதி", "literature", "ta"),
    ("பகவன் முதற்றே உலகு", "literature", "ta"),
    ("கற்க கசடறக் கற்பவை கற்றபின்", "literature", "ta"),
    ("நிற்க அதற்குத் தக", "literature", "ta"),
    ("தமிழ்நாடு அரசு பள்ளிக் கல்வித் துறை", "govt_form", "ta"),
    ("சென்னை மாநகராட்சி அறிவிப்பு எண் ௧௨௩", "govt_form", "ta"),
    ("பொதுமக்கள் கவனத்திற்கு", "signboard", "ta"),
    ("ஜனவரி 15 அன்று பொங்கல் விடுமுறை", "newspaper", "ta"),
    ("ஸ்ரீ லட்சுமி ஹோட்டல், கும்பகோணம்", "signboard", "ta"),
    ("பேருந்து கட்டணம் ரூ. 45.00", "bill_ticket", "ta"),
    ("Aadhaar அட்டை மற்றும் PAN card நகல்", "govt_form", "ta+en"),
    ("மொத்தம் ௫௦௦ ரூபாய் மட்டும்", "bill_ticket", "ta"),
    ("க்ஷேத்திரம் ஷண்முகம் ஹரிஹரன்", "newspaper", "ta"),
    ("இன்று மாலை ஆறு மணிக்கு கூட்டம் நடைபெறும்", "newspaper", "ta"),
    ("கௌரவ விரிவுரையாளர் பணியிடம்", "newspaper", "ta"),
    ("தொலைபேசி: 044-2345 6789", "signboard", "ta"),
    ("நூலகம் காலை 9 மணி முதல் இரவு 8 மணி வரை திறந்திருக்கும்", "signboard", "ta"),
    ("மாணவர்கள் தேர்வு அறைக்குள் கைபேசி கொண்டு வரக்கூடாது", "textbook", "ta"),
    ("ஒளிச்சேர்க்கை என்பது தாவரங்கள் உணவு தயாரிக்கும் முறை", "textbook", "ta"),
    ("Invoice No. 2041 - விலை ரூ. 1,250", "bill_ticket", "ta+en"),
]


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.rotate(rng.uniform(-2.5, 2.5), resample=Image.BICUBIC, expand=True, fillcolor=(245, 242, 235))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.2)))
    w, h = img.size
    scale = rng.uniform(0.55, 0.75)
    img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(25, 45))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", default="C:/Windows/Fonts/Nirmala.ttc")
    ap.add_argument("--font-index", type=int, default=0)
    ap.add_argument("--out", default="data/smoke")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    font = FontSpec(args.font, args.font_index)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    records = []
    for i, (text, category, script) in enumerate(LINES):
        if not font_covers(font, text):
            print(f"skip (font lacks glyphs): {text}")
            continue
        clean = render_line(text, font, size=rng.choice([32, 36, 40]))
        for variant, img in (("clean", clean), ("degraded", degrade(clean, rng))):
            item_id = f"smoke-{i:03d}-{variant}"
            rel = f"images/{item_id}.png"
            img.save(out / rel)
            records.append(
                {
                    "id": item_id,
                    "image": rel,
                    "text": text,
                    "level": "line",
                    "category": category,
                    "script": script,
                    "capture": "render",
                    "split": "dev",
                    "source": "smoke-render",
                    "notes": variant,
                }
            )
    write_manifest(out / "manifest.jsonl", records)
    print(f"wrote {len(records)} items to {out / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
