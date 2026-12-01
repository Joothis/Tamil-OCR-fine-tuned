"""Turn <out>/scores.jsonl + <out>/runinfo/*.json into <out>/report.md."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CLASSES = ["grantha", "pulli", "tamil_numeral", "ascii_digit", "ksha", "sri"]
FAILURES = ["empty", "loop", "wrong_script", "translation", "hallucination"]


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v).replace("|", "\\|").replace("\n", " ⏎ "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _micro(g: pd.DataFrame, err: str, ref: str) -> float:
    total = g[ref].sum()
    return float(g[err].sum() / total) if total else float("nan")


def summarize(df: pd.DataFrame, runinfo: dict[str, dict]) -> pd.DataFrame:
    df = df.copy()
    df["g_err"] = df["g_sub"] + df["g_dele"] + df["g_ins"]
    df["w_err"] = df["w_sub"] + df["w_dele"] + df["w_ins"]
    df["c_err"] = df["c_sub"] + df["c_dele"] + df["c_ins"]
    rows = []
    for backend, g in df.groupby("backend", sort=False):
        r = {
            "backend": backend,
            "n": len(g),
            "CER %": 100 * _micro(g, "g_err", "g_ref_len"),
            "CER code-pt %": 100 * _micro(g, "c_err", "c_ref_len"),
            "WER %": 100 * _micro(g, "w_err", "w_ref_len"),
            "exact %": 100 * g["exact"].mean(),
        }
        for fm in FAILURES:
            r[f"{fm} %"] = 100 * g[f"fm_{fm}"].mean()
        for cls in CLASSES:
            hit, tot = f"cls_{cls}_hit", f"cls_{cls}_total"
            if tot in g and g[tot].sum() > 0:
                r[f"{cls} recall %"] = 100 * g[hit].sum() / g[tot].sum()
        info = runinfo.get(backend, {})
        r["s/item"] = g["seconds"].mean()
        r["items/min"] = info.get("items_per_minute")
        r["peak VRAM MB"] = info.get("peak_vram_mb")
        r["errors"] = int(g["error"].notna().sum())
        rows.append(r)
    out = pd.DataFrame(rows)
    return out.sort_values("CER %") if len(out) else out


def build_report(out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    scores = out_dir / "scores.jsonl"
    df = pd.read_json(scores, lines=True) if scores.exists() and scores.stat().st_size else pd.DataFrame()
    runinfo = {}
    for p in (out_dir / "runinfo").glob("*.json"):
        info = json.loads(p.read_text(encoding="utf-8"))
        runinfo[info["backend"]] = info

    parts = [f"# OCR benchmark: {out_dir.name}\n"]
    if df.empty:
        parts.append("No predictions scored yet.\n")
        path = out_dir / "report.md"
        path.write_text("\n".join(parts), encoding="utf-8")
        return path

    parts.append(
        f"{df['id'].nunique()} items, splits: {', '.join(sorted(df['split'].unique()))}. "
        "CER is per grapheme cluster after NFC normalization, micro-averaged "
        "(total edits / total reference letters). Code-point CER is computed the same way over Unicode code points, shown for contrast.\n"
    )
    summary = summarize(df, runinfo)
    parts.append(_md_table(summary))

    df["g_err"] = df["g_sub"] + df["g_dele"] + df["g_ins"]
    for dim in ("category", "capture", "script", "level"):
        if df[dim].nunique() > 1:
            piv = (
                df.groupby([dim, "backend"])
                .apply(lambda g: 100 * _micro(g, "g_err", "g_ref_len"), include_groups=False)
                .unstack("backend")
                .reset_index()
            )
            parts.append(f"\n## CER % by {dim}\n")
            parts.append(_md_table(piv, "{:.1f}"))

    parts.append("\n## Primary failure mode counts\n")
    fm = df.groupby(["backend", "fm_primary"]).size().unstack(fill_value=0).reset_index()
    parts.append(_md_table(fm))

    parts.append("\n## Worst items per backend\n")
    for backend, g in df.groupby("backend", sort=False):
        worst = g.sort_values("cer", ascending=False).head(5)[["id", "cer", "fm_primary", "ref", "pred"]]
        parts.append(f"\n### {backend}\n")
        parts.append(_md_table(worst))

    path = out_dir / "report.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    summary.to_csv(out_dir / "summary.csv", index=False)
    return path


if __name__ == "__main__":
    import sys

    print(build_report(sys.argv[1]).read_text(encoding="utf-8"))
