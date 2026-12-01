"""Build the text side of the synthetic set: line-sized chunks of real Tamil.

    python -m tamil_ocr.synth.corpus --wiki data/corpus/raw/*.parquet \
        --exclude data/smoke/manifest.jsonl data/real_test/manifest.jsonl \
        --out data/corpus

Writes:
  lines.txt       unique line-sized chunks (1-14 words), one per line
  rare_words.txt  words with Grantha / க்ஷ / ஸ்ரீ / Tamil numerals, with counts
  stats.json

Real OCR lines are fragments cut by the page width, not whole sentences, so
each sentence gives random word windows of varied length. Every chunk is
NFC-normalized with the same `normalize()` used for scoring, and must only
contain characters we can label reliably (Tamil block, printable ASCII, ₹).

Test-set leakage: any chunk sharing a 4-word sequence with a test or dev
transcription (or equal to a short one) is dropped.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from tamil_ocr.eval.failure_modes import GRANTHA, SEQUENCES, TAMIL_DIGITS
from tamil_ocr.text.normalize import normalize

TAMIL_BLOCK = range(0x0B80, 0x0C00)
EXTRA_ALLOWED = frozenset("₹")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
EXCLUDE_NGRAM = 4


def allowed_char(ch: str) -> bool:
    return ord(ch) in TAMIL_BLOCK or (" " <= ch <= "~") or ch in EXTRA_ALLOWED


def tamil_share(text: str) -> float:
    letters = [c for c in text if c.isalpha() or ord(c) in TAMIL_BLOCK]
    if not letters:
        return 0.0
    return sum(ord(c) in TAMIL_BLOCK for c in letters) / len(letters)


def clean_chunk(text: str) -> str | None:
    """Normalize; None if the chunk has characters we won't train on."""
    text = normalize(text)
    if not text or not all(allowed_char(c) for c in text):
        return None
    # a dangling combining mark at the start means we cut mid-grapheme upstream
    if 0x0BBE <= ord(text[0]) <= 0x0BD7:
        return None
    return text


def is_rare(word: str) -> bool:
    return any(c in GRANTHA or c in TAMIL_DIGITS for c in word) or any(s in word for s in SEQUENCES.values())


def sample_n_words(rng: random.Random) -> int:
    r = rng.random()
    if r < 0.15:
        return rng.randint(1, 2)  # labels, signboard words
    if r < 0.60:
        return rng.randint(3, 6)  # newspaper columns, form fields
    return rng.randint(7, 14)  # book / textbook lines


def chunks_from_sentence(sentence: str, rng: random.Random, max_chars: int = 90, per_sentence: int = 2) -> list[str]:
    words = sentence.split()
    if not words:
        return []
    out = []
    for _ in range(per_sentence):
        n = min(sample_n_words(rng), len(words))
        start = rng.randint(0, len(words) - n)
        chunk = " ".join(words[start : start + n])
        while len(chunk) > max_chars and " " in chunk:
            chunk = chunk.rsplit(" ", 1)[0]
        out.append(chunk)
    return out


class Exclusion:
    """Drop corpus text that overlaps any held-out transcription."""

    def __init__(self, texts: list[str], n: int = EXCLUDE_NGRAM):
        self.n = n
        self.short: set[str] = set()
        self.grams: set[tuple[str, ...]] = set()
        for t in texts:
            for line in normalize(t, keep_newlines=True).split("\n"):
                w = line.split()
                if len(w) < n:
                    if line:
                        self.short.add(line)
                else:
                    self.grams.update(tuple(w[i : i + n]) for i in range(len(w) - n + 1))

    @classmethod
    def from_manifests(cls, paths: list[str]) -> "Exclusion":
        texts = []
        for p in paths:
            if Path(p).exists():
                for raw in Path(p).read_text(encoding="utf-8").splitlines():
                    if raw.strip():
                        texts.append(json.loads(raw)["text"])
        return cls(texts)

    def __len__(self) -> int:
        return len(self.short) + len(self.grams)

    def hits(self, text: str) -> bool:
        if text in self.short:
            return True
        w = text.split()
        return any(tuple(w[i : i + self.n]) in self.grams for i in range(len(w) - self.n + 1))


def iter_wiki_text(paths: list[str], max_articles: int | None = None):
    import pyarrow.parquet as pq

    seen = 0
    for p in paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(columns=["text"], batch_size=512):
            for text in batch.column(0).to_pylist():
                yield text
                seen += 1
                if max_articles and seen >= max_articles:
                    return


def build(
    wiki: list[str],
    texts: list[str],
    exclude: list[str],
    out: Path,
    *,
    max_lines: int = 2_000_000,
    max_articles: int | None = None,
    keep: float = 0.25,
    seed: int = 0,
) -> dict:
    """`keep` = share of sentences used, so the line cap is reached only after
    reading the whole dump rather than just its first (alphabetical) articles."""
    rng = random.Random(seed)
    excl = Exclusion.from_manifests(exclude)
    lines: dict[str, None] = {}  # ordered set
    rare: Counter = Counter()
    stats = Counter()

    def docs():
        yield from iter_wiki_text(wiki, max_articles) if wiki else ()
        for t in texts:
            yield Path(t).read_text(encoding="utf-8")

    for doc in docs():
        stats["docs"] += 1
        for para in doc.split("\n"):
            para = para.strip()
            if len(para) < 2 or tamil_share(para) < 0.5:
                continue
            for sent in _SENT_SPLIT.split(para):
                for w in sent.split():
                    w = w.strip(".,;:!?()[]\"'")
                    if is_rare(w) and clean_chunk(w):
                        rare[normalize(w)] += 1
                if rng.random() > keep:
                    continue
                for chunk in chunks_from_sentence(sent, rng):
                    c = clean_chunk(chunk)
                    if c is None:
                        stats["rejected_chars"] += 1
                    elif excl.hits(c):
                        stats["excluded_overlap"] += 1
                    elif c not in lines:
                        lines[c] = None
        if len(lines) >= max_lines:
            break

    out.mkdir(parents=True, exist_ok=True)
    (out / "lines.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rare_words = [(w, n) for w, n in rare.most_common() if n >= 2 and not excl.hits(w)]
    (out / "rare_words.txt").write_text("".join(f"{w}\t{n}\n" for w, n in rare_words), encoding="utf-8")
    result = {
        **stats,
        "lines": len(lines),
        "rare_words": len(rare_words),
        "exclusion_entries": len(excl),
        "exclude_manifests": exclude,
    }
    (out / "stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wiki", nargs="*", default=[], help="Wikipedia parquet files (column 'text')")
    ap.add_argument("--texts", nargs="*", default=[], help="extra plain-text files")
    ap.add_argument("--exclude", nargs="*", default=["data/smoke/manifest.jsonl", "data/real_test/manifest.jsonl"])
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--max-lines", type=int, default=2_000_000)
    ap.add_argument("--max-articles", type=int)
    ap.add_argument("--keep", type=float, default=0.25, help="share of sentences sampled")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = build(args.wiki, args.texts, args.exclude, Path(args.out), max_lines=args.max_lines,
                max_articles=args.max_articles, keep=args.keep, seed=args.seed)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
