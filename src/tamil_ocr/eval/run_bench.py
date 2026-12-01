"""Run OCR backends over a manifest, cache predictions, score, and report.

    python -m tamil_ocr.eval.run_bench \
        --manifest data/smoke/manifest.jsonl \
        --backends tesseract,surya,paddleocr-vl \
        --split dev --out results/smoke

Predictions are cached per backend in <out>/preds/<backend>.jsonl, so an
interrupted run resumes where it stopped and re-scoring never re-runs models.
Use --rescore-only to rebuild scores and the report from cached predictions.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from tamil_ocr.data.manifest import Item, load_manifest
from tamil_ocr.eval.failure_modes import class_hits, detect
from tamil_ocr.eval.metrics import score_pair


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _cuda():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return torch
    return None


def run_backend(spec: str, items: list[Item], out: Path, *, max_errors: int = 5) -> str:
    from tamil_ocr.infer.backends import make_backend

    backend = make_backend(spec)
    preds_path = out / "preds" / f"{backend.name}.jsonl"
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_jsonl(preds_path)}
    todo = [it for it in items if it.id not in done]
    print(f"[{backend.name}] {len(done)} cached, {len(todo)} to run")
    if not todo:
        return backend.name

    t0 = time.perf_counter()
    backend.load()
    load_s = time.perf_counter() - t0
    torch = _cuda()
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()

    errors = 0
    run_s = 0.0
    with preds_path.open("a", encoding="utf-8") as f:
        for i, it in enumerate(todo, 1):
            image = Image.open(it.image).convert("RGB")
            t = time.perf_counter()
            try:
                pred = backend.recognize(image, it.level)
                rec = {"id": it.id, "pred": pred.text, "seconds": None, **({"meta": pred.meta} if pred.meta else {})}
            except Exception as e:  # keep going; record the failure
                errors += 1
                rec = {"id": it.id, "pred": "", "error": f"{type(e).__name__}: {e}"}
                print(f"[{backend.name}] {it.id}: {rec['error']}")
                if errors >= max_errors and errors == i:
                    raise RuntimeError(f"{backend.name}: first {errors} items all failed, stopping") from e
            dt = time.perf_counter() - t
            run_s += dt
            rec["seconds"] = round(dt, 4)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[{backend.name}] {i}/{len(todo)}  {run_s / i:.2f}s/item")

    torch = _cuda()
    info = {
        "backend": backend.name,
        "spec": spec,
        "n": len(todo),
        "errors": errors,
        "load_seconds": round(load_s, 2),
        "run_seconds": round(run_s, 2),
        "items_per_minute": round(60 * len(todo) / run_s, 2) if run_s else None,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch is not None and backend.uses_gpu else None,
        "device": (torch.cuda.get_device_name(0) if torch is not None and backend.uses_gpu else platform.processor()),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    runinfo = out / "runinfo"
    runinfo.mkdir(exist_ok=True)
    (runinfo / f"{backend.name}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    backend.close()
    del backend
    gc.collect()
    if torch is not None:
        torch.cuda.empty_cache()
    return info["backend"]


def score_all(items: list[Item], out: Path) -> Path:
    by_id = {it.id: it for it in items}
    rows = []
    for preds_path in sorted((out / "preds").glob("*.jsonl")):
        backend = preds_path.stem
        for rec in _read_jsonl(preds_path):
            it = by_id.get(rec["id"])
            if it is None:  # prediction for an item outside this split/limit
                continue
            s = score_pair(it.text, rec["pred"])
            fm = detect(it.text, rec["pred"], counts=s.grapheme)
            row = {"backend": backend, **it.meta(), **s.to_dict(), **{f"fm_{k}": v for k, v in fm.to_dict().items()}}
            for cls, (hit, total) in class_hits(it.text, rec["pred"]).items():
                row[f"cls_{cls}_hit"] = hit
                row[f"cls_{cls}_total"] = total
            row["seconds"] = rec.get("seconds")
            row["error"] = rec.get("error")
            row["ref"] = it.text
            row["pred"] = rec["pred"]
            meta = rec.get("meta") or {}
            row["input_tokens"] = meta.get("input_tokens")
            row["output_tokens"] = meta.get("output_tokens")
            rows.append(row)
    path = out / "scores.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--backends", default="", help="comma-separated backend specs; use ';' to separate specs that contain commas")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rescore-only", action="store_true")
    args = ap.parse_args(argv)

    if args.split == "test":
        print("NOTE: scoring the locked test split. Do this once per final model, not while tuning.")

    items = load_manifest(args.manifest, split=args.split)
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.rescore_only:
        sep = ";" if ";" in args.backends else ","
        specs = [s for s in args.backends.split(sep) if s.strip()]
        if ";" not in args.backends and any("=" in s for s in specs):
            # "kind:a=1,b=2" was split on commas; glue key=value pieces back on
            merged: list[str] = []
            for s in specs:
                if "=" in s and ":" not in s and merged:
                    merged[-1] += "," + s
                else:
                    merged.append(s)
            specs = merged
        for spec in specs:
            try:
                run_backend(spec.strip(), items, out)
            except Exception as e:
                print(f"!! backend {spec} failed: {type(e).__name__}: {e}")

    score_all(items, out)
    from tamil_ocr.eval.report import build_report

    report = build_report(out)
    print(report.read_text(encoding="utf-8").split("\n## ")[0])
    print(f"full report: {report}")


if __name__ == "__main__":
    main()
