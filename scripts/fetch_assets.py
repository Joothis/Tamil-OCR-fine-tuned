"""Download the fonts and text corpus used by the synthetic generator.

    python scripts/fetch_assets.py            # fonts + Tamil Wikipedia shard 0
    python scripts/fetch_assets.py --fonts-only

Fonts: Tamil families from github.com/google/fonts, all SIL OFL 1.1
(each family folder keeps its OFL.txt). Text: Tamil Wikipedia (CC BY-SA 4.0)
from huggingface.co/datasets/wikimedia/wikipedia. Both are logged in
data/LICENSES.md. Files land under data/, which git ignores.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

FONT_FAMILIES = [
    "notosanstamil",
    "notoseriftamil",
    "muktamalar",
    "catamaran",
    "hindmadurai",
    "pavanam",
    "arima",
    "meerainimai",
    "kavivanar",
    "baloothambi2",
    "tirotamil",
    "anektamil",
    "coiny",
]
WIKI_URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ta/train-00000-of-00002.parquet"
UA = {"User-Agent": "tamil-ocr-asset-fetch"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def fetch_fonts(dest: Path) -> None:
    for fam in FONT_FAMILIES:
        listing = json.loads(_get(f"https://api.github.com/repos/google/fonts/contents/ofl/{fam}"))
        files = [f for f in listing if f["name"].endswith((".ttf", ".otf")) or f["name"] == "OFL.txt"]
        out = dest / fam
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            target = out / f["name"]
            if not target.exists():
                target.write_bytes(_get(f["download_url"]))
        print(f"{fam}: {len(files) - 1} font files")


def fetch_wiki(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "tawiki-20231101-00000.parquet"
    if target.exists():
        print(f"exists: {target}")
        return
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(urllib.request.Request(WIKI_URL, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(target)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--fonts-only", action="store_true")
    args = ap.parse_args()
    data = Path(args.data)
    fetch_fonts(data / "fonts")
    if not args.fonts_only:
        fetch_wiki(data / "corpus" / "raw")


if __name__ == "__main__":
    main()
