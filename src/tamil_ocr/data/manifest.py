"""Test-set manifest: one JSON object per line, image paths relative to the file.

Example line (data/real_test/manifest.jsonl):

    {"id": "news-0007-l03", "image": "images/news-0007-l03.jpg",
     "text": "தமிழ்நாடு அரசு அறிவிப்பு", "level": "line",
     "category": "newspaper", "script": "ta", "capture": "photo",
     "split": "test", "source": "own", "notes": ""}

Fields
  id        unique, stable (never reuse an id for a different image)
  image     path relative to the manifest file
  text      ground-truth transcription; line breaks as "\\n" for blocks/pages
  level     line | block | page
  category  newspaper | textbook | govt_form | bill_ticket | signboard | old_book | ...
  script    ta | ta+en  (does the reference contain English)
  capture   scan | photo | render
  split     dev (tune prompts, thresholds, checkpoints) | test (locked, scored once)
  source    own | <dataset name>
  notes     optional free text
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

LEVELS = {"line", "block", "page"}
SPLITS = {"dev", "test"}
REQUIRED = ("id", "image", "text", "level", "category", "split")


@dataclass(frozen=True)
class Item:
    id: str
    image: Path
    text: str
    level: str
    category: str
    split: str
    script: str = "ta"
    capture: str = "scan"
    source: str = "own"
    notes: str = ""
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    def meta(self) -> dict:
        return {
            "id": self.id,
            "level": self.level,
            "category": self.category,
            "split": self.split,
            "script": self.script,
            "capture": self.capture,
            "source": self.source,
        }


def load_manifest(path: str | Path, *, split: str = "all", check_images: bool = True) -> list[Item]:
    path = Path(path)
    root = path.parent
    items: list[Item] = []
    seen: set[str] = set()
    known = {f for f in Item.__dataclass_fields__ if f != "extra"}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            rec = json.loads(line)
            missing = [k for k in REQUIRED if k not in rec]
            if missing:
                raise ValueError(f"{path}:{lineno}: missing fields {missing}")
            if rec["id"] in seen:
                raise ValueError(f"{path}:{lineno}: duplicate id {rec['id']!r}")
            if rec["level"] not in LEVELS:
                raise ValueError(f"{path}:{lineno}: level must be one of {sorted(LEVELS)}")
            if rec["split"] not in SPLITS:
                raise ValueError(f"{path}:{lineno}: split must be one of {sorted(SPLITS)}")
            seen.add(rec["id"])
            image = (root / rec["image"]).resolve()
            if check_images and not image.exists():
                raise FileNotFoundError(f"{path}:{lineno}: image not found: {image}")
            kwargs = {k: v for k, v in rec.items() if k in known and k != "image"}
            extra = {k: v for k, v in rec.items() if k not in known}
            items.append(Item(image=image, extra=extra, **kwargs))
    if split != "all":
        items = [it for it in items if it.split == split]
    return items


def write_manifest(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
