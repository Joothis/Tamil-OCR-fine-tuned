"""Generate the synthetic training set as sharded parquet files.

    # 1) text: python -m tamil_ocr.synth.corpus --wiki data/corpus/raw/*.parquet
    # 2) images:
    python -m tamil_ocr.synth.generate --n 300000 --out data/synth/v1 --workers 6
    # small eyeball set: PNGs + contact sheet + manifest.jsonl for run_bench
    python -m tamil_ocr.synth.generate --preview 60 --out data/synth/preview

Each shard (`shard-00000.parquet`) holds `--shard-size` rows: id, image
(JPEG bytes), text, level, kind, script, font, size, weight, severity, aug
(JSON of applied degradations), width, height. Shards are seeded by index
and skipped if they exist, so an interrupted run (or a Kaggle session
timeout) resumes where it stopped, and the same seed gives the same data.

Fonts: every .ttf/.otf under --fonts (OFL Google Fonts, see
scripts/fetch_assets.py), sampled per family so a family with 7 weights is
not 7x more likely. Variable fonts get a random weight. A font is only used
for a line if it has a glyph for every character. Nirmala (Windows) is NOT
used, so the smoke set stays a held-out-font check.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from tamil_ocr.synth.augment import augment, ink_mask
from tamil_ocr.synth.render import FontSpec, render_line, weight_range
from tamil_ocr.synth.templates import Templates

DEFAULT_MIX = {
    "wiki": 0.66,
    "grantha": 0.08,
    "mixed": 0.09,
    "tamil_numeral": 0.07,
    "money_date": 0.07,
    "english": 0.03,
}
CHARSET = [chr(c) for c in range(0x0B80, 0x0C00)] + [chr(c) for c in range(0x21, 0x7F)] + ["₹"]
MAX_SIDE = 1600


@dataclass
class GenConfig:
    out: str
    n: int = 1000
    corpus: str = "data/corpus"
    fonts: str = "data/fonts"
    shard_size: int = 2000
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    seed: int = 0
    mix: dict = field(default_factory=lambda: dict(DEFAULT_MIX))
    block_p: float = 0.0  # share of multi-line block samples (stage 2)
    size_range: tuple[int, int] = (22, 64)
    italic_p: float = 0.05
    neighbor_p: float = 0.12


# ---------------------------------------------------------------- fonts
@dataclass(frozen=True)
class FontEntry:
    path: str
    family: str
    italic: bool
    wrange: tuple[float, float] | None
    covered: frozenset


def scan_fonts(fonts_dir: str) -> list[FontEntry]:
    import skia

    out = []
    for p in sorted(Path(fonts_dir).rglob("*")):
        if p.suffix.lower() not in (".ttf", ".otf"):
            continue
        tf = skia.Typeface.MakeFromFile(str(p), 0)
        if tf is None:
            continue
        glyphs = tf.unicharsToGlyphs([ord(c) for c in CHARSET])
        # a glyph id alone isn't enough: Coiny maps ₹ to an empty glyph, which
        # would give an image with nothing where the label says ₹
        bounds = skia.Font(tf, 40).getBounds(glyphs)
        covered = frozenset(c for c, g, b in zip(CHARSET, glyphs, bounds) if g != 0 and not b.isEmpty())
        if "க" not in covered:
            continue
        out.append(FontEntry(str(p), p.parent.name, "italic" in p.name.lower(), weight_range(str(p)), covered))
    return out


@lru_cache(maxsize=4)
def _fonts_cached(fonts_dir: str) -> tuple[dict[str, list[FontEntry]], ...]:
    fam: dict[str, list[FontEntry]] = defaultdict(list)
    for f in scan_fonts(fonts_dir):
        fam[f.family].append(f)
    if not fam:
        raise FileNotFoundError(f"no Tamil fonts under {fonts_dir} (run scripts/fetch_assets.py)")
    return (dict(fam),)


def pick_font(families: dict[str, list[FontEntry]], text: str, rng: random.Random, italic_p: float) -> FontSpec | None:
    need = {c for c in text if not c.isspace()}
    fams = list(families)
    rng.shuffle(fams)
    want_italic = rng.random() < italic_p
    for fam in fams:
        options = [f for f in families[fam] if need <= f.covered]
        upright = [f for f in options if not f.italic]
        italic = [f for f in options if f.italic]
        pool = (italic or upright) if want_italic else (upright or italic)
        if not pool:
            continue
        f = rng.choice(pool)
        weight = None
        if f.wrange:
            lo, hi = max(f.wrange[0], 250.0), min(f.wrange[1], 800.0)
            weight = float(int(rng.uniform(lo, hi) / 50) * 50) if hi > lo else None
        return FontSpec(f.path, 0, weight)
    return None


# ---------------------------------------------------------------- text
def load_lines(corpus_dir: str) -> list[str]:
    p = Path(corpus_dir) / "lines.txt"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (run python -m tamil_ocr.synth.corpus first)")
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln]


def plan_shard(cfg: GenConfig, shard: int, n: int, lines: list[str]) -> list[dict]:
    """Decide every sample's text in the main process (cheap), so workers
    don't each hold the whole corpus in memory."""
    rng = random.Random(f"plan-{cfg.seed}-{shard}")
    kinds = rng.choices(list(cfg.mix), weights=list(cfg.mix.values()), k=n)
    plan = []
    for i, kind in enumerate(kinds):
        item = {"id": f"syn{cfg.seed}-{shard:05d}-{i:05d}", "kind": kind}
        if kind == "wiki":
            if rng.random() < cfg.block_p:
                item["lines"] = [rng.choice(lines) for _ in range(rng.randint(2, 5))]
            else:
                item["lines"] = [rng.choice(lines)]
        item["neighbor"] = rng.choice(lines) if rng.random() < cfg.neighbor_p else None
        plan.append(item)
    return plan


# ---------------------------------------------------------------- rendering
def render_mask(lines: list[str], font: FontSpec, size: float, rng: random.Random) -> np.ndarray:
    masks = [ink_mask(render_line(t, font, size=size, pad=2)) for t in lines]
    if len(masks) == 1:
        return masks[0]
    width = max(m.shape[1] for m in masks)
    align = rng.choice(["left", "left", "center"])
    gap = int(size * rng.uniform(0.05, 0.5))
    rows = []
    for m in masks:
        extra = width - m.shape[1]
        left = extra // 2 if align == "center" else 0
        rows.append(np.pad(m, ((0, gap), (left, extra - left))))
    return np.vstack(rows)[:-gap or None]


def make_sample(item: dict, cfg: GenConfig, templates: Templates, families, rng: random.Random) -> dict | None:
    kind = item["kind"]
    if kind == "wiki":
        lines, script = item["lines"], "ta"
        if any("a" <= c.lower() <= "z" for c in "".join(lines)):
            script = "ta+en"
    else:
        text, _, script = templates.generate(kind, rng)
        lines = [text]
    text = "\n".join(lines)
    font = pick_font(families, text, rng, cfg.italic_p)
    if font is None:
        return None
    size = float(rng.randint(*cfg.size_range))
    mask = render_mask(lines, font, size, rng)
    neighbor = None
    if item.get("neighbor") and len(lines) == 1:
        covered = next(f.covered for fs in families.values() for f in fs if f.path == font.path)
        if {c for c in item["neighbor"] if not c.isspace()} <= covered:
            neighbor = ink_mask(render_line(item["neighbor"], font, size=size, pad=2))
    aug = augment(mask, rng, neighbor=neighbor)
    img = aug.image
    if max(img.size) > MAX_SIDE:
        s = MAX_SIDE / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=94)
    return {
        "id": item["id"],
        "image": buf.getvalue(),
        "text": text,
        "level": "block" if len(lines) > 1 else "line",
        "kind": kind,
        "script": script,
        "font": Path(font.path).name,
        "size": size,
        "weight": font.weight or 0.0,
        "severity": aug.meta["severity"],
        "aug": json.dumps(aug.meta, ensure_ascii=False),
        "width": img.width,
        "height": img.height,
    }


# ---------------------------------------------------------------- shards
def _worker(args) -> dict:
    cfg_dict, shard, plan = args
    import pyarrow as pa
    import pyarrow.parquet as pq

    cfg = GenConfig(**cfg_dict)
    (families,) = _fonts_cached(cfg.fonts)
    templates = Templates.from_corpus(cfg.corpus)
    rng = random.Random(f"render-{cfg.seed}-{shard}")
    rows, skipped = [], 0
    for item in plan:
        s = make_sample(item, cfg, templates, families, rng)
        if s is None:
            skipped += 1
        else:
            rows.append(s)
    path = Path(cfg.out) / f"shard-{shard:05d}.parquet"
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    tmp.replace(path)
    return {
        "shard": shard,
        "rows": len(rows),
        "skipped_no_font": skipped,
        "kind": Counter(r["kind"] for r in rows),
        "severity": Counter(r["severity"] for r in rows),
        "font": Counter(r["font"] for r in rows),
    }


def generate(cfg: GenConfig) -> dict:
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    lines = load_lines(cfg.corpus)
    n_shards = -(-cfg.n // cfg.shard_size)
    todo = []
    for s in range(n_shards):
        if (out / f"shard-{s:05d}.parquet").exists():
            continue
        n = min(cfg.shard_size, cfg.n - s * cfg.shard_size)
        todo.append((asdict(cfg), s, plan_shard(cfg, s, n, lines)))
    del lines
    print(f"{n_shards} shards, {n_shards - len(todo)} already done, {len(todo)} to generate with {cfg.workers} workers")
    totals: dict = {"rows": 0, "skipped_no_font": 0, "kind": Counter(), "severity": Counter(), "font": Counter()}
    def collect(results):
        for res in results:
            for k in ("rows", "skipped_no_font"):
                totals[k] += res[k]
            for k in ("kind", "severity", "font"):
                totals[k].update(res[k])
            print(f"shard {res['shard']:05d}: {res['rows']} rows", flush=True)

    if todo and cfg.workers <= 1:
        collect(map(_worker, todo))
    elif todo:
        with Pool(cfg.workers) as pool:
            collect(pool.imap_unordered(_worker, todo))
    stats_path = out / "stats.json"
    prev = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None
    stats = {k: (dict(v.most_common()) if isinstance(v, Counter) else v) for k, v in totals.items()}
    if prev:
        stats = {"this_run": stats, "previous": prev}
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


# ---------------------------------------------------------------- preview
def preview(cfg: GenConfig, k: int, label_font: str = "C:/Windows/Fonts/Nirmala.ttc") -> Path:
    """Write k samples as PNGs + manifest.jsonl (split=dev) + contact_sheet.png."""
    from tamil_ocr.data.manifest import write_manifest

    out = Path(cfg.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    lines = load_lines(cfg.corpus)
    (families,) = _fonts_cached(cfg.fonts)
    templates = Templates.from_corpus(cfg.corpus)
    rng = random.Random(f"render-{cfg.seed}-preview")
    records, sheet_rows = [], []
    lf = FontSpec(label_font, 0) if Path(label_font).exists() else None
    for item in plan_shard(cfg, 99999, k, lines):
        s = make_sample(item, cfg, templates, families, rng)
        if s is None:
            continue
        rel = f"images/{s['id']}.png"
        img = Image.open(io.BytesIO(s["image"])).convert("RGB")
        img.save(out / rel)
        records.append({
            "id": s["id"], "image": rel, "text": s["text"], "level": s["level"], "category": s["kind"],
            "script": s["script"], "capture": f"synth-{s['severity']}", "split": "dev", "source": "synth-preview",
            "notes": f"{s['font']} size={s['size']:.0f} w={s['weight']:.0f}",
        })
        if lf is not None and len(sheet_rows) < 40:
            h = 56
            thumb = img.resize((max(1, int(img.width * h / img.height)), h))
            label = render_line(s["text"].replace("\n", " | ") + f"   [{s['font']} · {s['severity']}]", lf, size=18, pad=4, color=(0, 90, 0))
            sheet_rows += [thumb, label]
    write_manifest(out / "manifest.jsonl", records)
    if sheet_rows:
        w = min(1400, max(r.width for r in sheet_rows))
        sheet = Image.new("RGB", (w, sum(r.height + 4 for r in sheet_rows)), (200, 200, 200))
        y = 0
        for r in sheet_rows:
            sheet.paste(r.crop((0, 0, min(r.width, w), r.height)), (0, y))
            y += r.height + 4
        sheet.save(out / "contact_sheet.png")
    print(f"wrote {len(records)} preview samples to {out}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--fonts", default="data/fonts")
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=GenConfig.workers)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-p", type=float, default=0.0, help="share of multi-line samples (stage 2)")
    ap.add_argument("--preview", type=int, help="write N PNG samples + manifest + contact sheet instead of shards")
    args = ap.parse_args(argv)
    cfg = GenConfig(out=args.out, n=args.n, corpus=args.corpus, fonts=args.fonts, shard_size=args.shard_size,
                    workers=args.workers, seed=args.seed, block_p=args.block_p)
    if args.preview:
        preview(cfg, args.preview)
    else:
        print(json.dumps(generate(cfg), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
