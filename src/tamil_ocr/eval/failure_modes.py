"""Detectors for the typical ways VLM-based OCR fails, beyond plain CER.

Each item gets boolean flags plus one `primary` label, picked in priority
order so every failed item is counted once in the headline table:

    empty > loop > wrong_script > translation > hallucination > ok

wrong_script = output in another non-Latin script (seen in practice: the
base PaddleOCR-VL answered a blurred Tamil line entirely in Telugu).

All detectors compare against the reference, so a page that genuinely has a
dotted leader line ("........") or English text is not flagged.
Thresholds are module constants: tune them on the dev split only, then freeze.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

from tamil_ocr.eval.metrics import EditCounts, edit_counts
from tamil_ocr.text.normalize import graphemes, normalize

# --- thresholds (freeze after dev-split tuning) ---
LOOP_MAX_PERIOD = 60  # longest repeated unit, in graphemes
LOOP_MIN_REPEATS = 3  # unit must appear this many times in a row
LOOP_EXCESS = 15  # hyp's repeated span must exceed ref's by this many graphemes
TRANSLATION_LATIN_GAP = 0.5  # hyp Latin share minus ref Latin share
WRONG_SCRIPT_GAP = 0.3  # hyp non-Tamil, non-Latin letter share minus ref's
HALLUCINATION_INS_RATE = 0.3  # inserted graphemes / ref graphemes
HALLUCINATION_LEN_RATIO = 1.5
HALLUCINATION_LEN_SLACK = 5

TAMIL_BLOCK = range(0x0B80, 0x0C00)

# Character classes tracked separately (checked on code points after NFC)
GRANTHA = frozenset("ஜஷஸஹ")
PULLI = "்"
TAMIL_DIGITS = frozenset("௦௧௨௩௪௫௬௭௮௯")
TAMIL_NUMBER_SIGNS = frozenset("௰௱௲")  # 10, 100, 1000
SEQUENCES = {"ksha": "க்ஷ", "sri": "ஸ்ரீ"}


def latin_share(text: str) -> float:
    """Share of letters that are Latin, among Latin + Tamil letters/marks."""
    latin = tamil = 0
    for ch in text:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            latin += 1
        elif ord(ch) in TAMIL_BLOCK:
            tamil += 1
    total = latin + tamil
    return latin / total if total else 0.0


def foreign_script_share(text: str) -> float:
    """Share of letters/marks that are neither Tamil nor Latin (e.g. Telugu,
    Malayalam, Thai, CJK): the model switched to another writing system."""
    foreign = total = 0
    for ch in text:
        cat = unicodedata.category(ch)
        if not (cat.startswith("L") or cat.startswith("M")):
            continue
        total += 1
        if ord(ch) in TAMIL_BLOCK or ch.isascii():
            continue
        foreign += 1
    return foreign / total if total else 0.0


def longest_repeat_span(seq: list[str], max_period: int = LOOP_MAX_PERIOD, min_repeats: int = LOOP_MIN_REPEATS) -> int:
    """Length (in items) of the longest stretch made of one unit repeated
    at least `min_repeats` times back to back. 0 if none."""
    best = 0
    n = len(seq)
    for p in range(1, min(max_period, n // min_repeats) + 1):
        run = 0  # number of consecutive i with seq[i] == seq[i-p]
        for i in range(p, n):
            if seq[i] == seq[i - p]:
                run += 1
                span = run + p
                if span >= p * min_repeats and span > best:
                    best = span
            else:
                run = 0
    return best


@dataclass(frozen=True)
class FailureReport:
    empty: bool
    loop: bool
    wrong_script: bool
    translation: bool
    hallucination: bool
    primary: str
    loop_excess: int
    latin_gap: float
    insertion_rate: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def detect(ref: str, hyp: str, counts: EditCounts | None = None) -> FailureReport:
    ref, hyp = normalize(ref), normalize(hyp)
    rg, hg = graphemes(ref), graphemes(hyp)
    if counts is None:
        counts = edit_counts(rg, hg)

    empty = len(hg) == 0 and len(rg) > 0

    loop_excess = longest_repeat_span(hg) - longest_repeat_span(rg)
    loop = loop_excess >= LOOP_EXCESS

    wrong_script = foreign_script_share(hyp) - foreign_script_share(ref) >= WRONG_SCRIPT_GAP

    latin_gap = latin_share(hyp) - latin_share(ref)
    translation = latin_gap >= TRANSLATION_LATIN_GAP

    ins_rate = counts.ins / max(len(rg), 1)
    too_long = len(hg) > HALLUCINATION_LEN_RATIO * len(rg) + HALLUCINATION_LEN_SLACK
    hallucination = ins_rate >= HALLUCINATION_INS_RATE or too_long

    if empty:
        primary = "empty"
    elif loop:
        primary = "loop"
    elif wrong_script:
        primary = "wrong_script"
    elif translation:
        primary = "translation"
    elif hallucination:
        primary = "hallucination"
    else:
        primary = "ok"

    return FailureReport(
        empty=empty,
        loop=loop,
        wrong_script=wrong_script,
        translation=translation,
        hallucination=hallucination,
        primary=primary,
        loop_excess=loop_excess,
        latin_gap=latin_gap,
        insertion_rate=ins_rate,
    )


def _class_counts(text: str) -> Counter:
    c: Counter = Counter()
    for ch in text:
        if ch in GRANTHA:
            c["grantha"] += 1
        elif ch == PULLI:
            c["pulli"] += 1
        elif ch in TAMIL_DIGITS or ch in TAMIL_NUMBER_SIGNS:
            c["tamil_numeral"] += 1
        elif ch.isascii() and ch.isdigit():
            c["ascii_digit"] += 1
    for name, seq in SEQUENCES.items():
        c[name] += text.count(seq)
    return c


def class_hits(ref: str, hyp: str) -> dict[str, tuple[int, int]]:
    """Per-class (hits, ref_total) using clipped counts (bag-of-characters,
    alignment-free). Sum hits and totals over the corpus, then divide, to
    get recall for Grantha letters, pulli, Tamil numerals, etc.

    This is an approximation: a correct count in the wrong place still counts
    as a hit. It is a fair upper bound and is the same for every backend.
    """
    rc, hc = _class_counts(normalize(ref)), _class_counts(normalize(hyp))
    return {k: (min(rc[k], hc[k]), rc[k]) for k in rc if rc[k]}
