"""Accuracy metrics: grapheme CER, code-point CER, WER, line exact match.

All rates are edits / reference length. Corpus-level numbers are *micro*
averages (sum of edits / sum of reference units), which is what published OCR
papers report; per-item means are also available from `aggregate`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Hashable, Iterable, Sequence

from tamil_ocr.text.normalize import codepoints, graphemes, normalize, words

try:  # fast C++ path
    from rapidfuzz.distance import Levenshtein as _RFLev
except ImportError:  # pragma: no cover - exercised only without rapidfuzz
    _RFLev = None


@dataclass(frozen=True)
class EditCounts:
    sub: int
    dele: int
    ins: int
    ref_len: int
    hyp_len: int

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def rate(self) -> float:
        if self.ref_len == 0:
            return 0.0 if self.hyp_len == 0 else 1.0
        return self.errors / self.ref_len

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(
            self.sub + other.sub,
            self.dele + other.dele,
            self.ins + other.ins,
            self.ref_len + other.ref_len,
            self.hyp_len + other.hyp_len,
        )


ZERO = EditCounts(0, 0, 0, 0, 0)


def _edit_counts_dp(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> tuple[int, int, int]:
    """Levenshtein with S/D/I breakdown, O(len(hyp)) memory."""
    # each cell: (cost, sub, del, ins)
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        cur = [(i, 0, i, 0)]
        r = ref[i - 1]
        for j in range(1, len(hyp) + 1):
            diag = prev[j - 1]
            if r == hyp[j - 1]:
                best = diag
            else:
                best = (diag[0] + 1, diag[1] + 1, diag[2], diag[3])
            up = prev[j]  # deletion of ref[i-1]
            if up[0] + 1 < best[0]:
                best = (up[0] + 1, up[1], up[2] + 1, up[3])
            left = cur[j - 1]  # insertion of hyp[j-1]
            if left[0] + 1 < best[0]:
                best = (left[0] + 1, left[1], left[2], left[3] + 1)
            cur.append(best)
        prev = cur
    _, s, d, ins = prev[-1]
    return s, d, ins


def edit_counts(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> EditCounts:
    if _RFLev is not None:
        s = d = ins = 0
        for op in _RFLev.editops(ref, hyp):
            if op.tag == "replace":
                s += 1
            elif op.tag == "delete":
                d += 1
            else:
                ins += 1
    else:
        s, d, ins = _edit_counts_dp(ref, hyp)
    return EditCounts(s, d, ins, len(ref), len(hyp))


@dataclass(frozen=True)
class PairScore:
    grapheme: EditCounts
    codepoint: EditCounts
    word: EditCounts
    exact: bool

    @property
    def cer(self) -> float:
        return self.grapheme.rate

    @property
    def cer_codepoint(self) -> float:
        return self.codepoint.rate

    @property
    def wer(self) -> float:
        return self.word.rate

    def to_dict(self) -> dict:
        return {
            "cer": self.cer,
            "cer_codepoint": self.cer_codepoint,
            "wer": self.wer,
            "exact": self.exact,
            **{f"g_{k}": v for k, v in asdict(self.grapheme).items()},
            **{f"c_{k}": v for k, v in asdict(self.codepoint).items()},
            **{f"w_{k}": v for k, v in asdict(self.word).items()},
        }


def score_pair(ref: str, hyp: str, *, do_normalize: bool = True) -> PairScore:
    """Score one reference/hypothesis pair (line, block or page)."""
    if do_normalize:
        ref, hyp = normalize(ref), normalize(hyp)
    return PairScore(
        grapheme=edit_counts(graphemes(ref), graphemes(hyp)),
        codepoint=edit_counts(codepoints(ref), codepoints(hyp)),
        word=edit_counts(words(ref), words(hyp)),
        exact=ref == hyp,
    )


def cer(ref: str, hyp: str) -> float:
    return score_pair(ref, hyp).cer


def wer(ref: str, hyp: str) -> float:
    return score_pair(ref, hyp).wer


def aggregate(scores: Iterable[PairScore]) -> dict:
    """Corpus-level micro rates plus per-item macro means."""
    scores = list(scores)
    if not scores:
        return {"n": 0}
    g = sum((s.grapheme for s in scores), ZERO)
    c = sum((s.codepoint for s in scores), ZERO)
    w = sum((s.word for s in scores), ZERO)
    n = len(scores)
    return {
        "n": n,
        "cer": g.rate,
        "cer_codepoint": c.rate,
        "wer": w.rate,
        "exact_match": sum(s.exact for s in scores) / n,
        "cer_macro": sum(s.cer for s in scores) / n,
        "wer_macro": sum(s.wer for s in scores) / n,
        "g_sub": g.sub,
        "g_del": g.dele,
        "g_ins": g.ins,
        "g_ref": g.ref_len,
    }
