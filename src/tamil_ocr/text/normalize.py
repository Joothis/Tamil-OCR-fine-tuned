"""Text normalization and grapheme segmentation for Tamil OCR evaluation.

Every backend's output and every reference go through `normalize()` before
scoring, so differences in Unicode storage are never counted as OCR errors.

Why this matters
----------------
Tamil two-part vowel signs can be stored two ways:

    ொ  U+0BCA            == U+0BC6 (ெ) + U+0BBE (ா)
    ோ  U+0BCB            == U+0BC7 (ே) + U+0BBE (ா)
    ௌ  U+0BCC            == U+0BC6 (ெ) + U+0BD7 (ௗ)

These are canonical equivalents, so NFC folds the two-code-point form into
the single code point. Without NFC, "கொ" typed one way vs the other differs by
2 code-point edits while looking identical on the page.

Grapheme rule (documented choice)
---------------------------------
We count errors per extended grapheme cluster (`regex` `\\X`), i.e. one visible
letter: consonant + optional vowel sign or pulli. Tamil's pulli (virama) is
*not* a conjunct linker in Unicode's grapheme rules, so:

    தமிழ்   -> த | மி | ழ்        (3)
    க்ஷ     -> க் | ஷ             (2)
    ஸ்ரீ     -> ஸ் | ரீ            (2)

க்ஷ and ஸ்ரீ often render as a single ligature, but counting them as two
letters matches how Tamil readers spell them and keeps the unit stable
across fonts.

Not handled (left visible as errors on purpose): the visually similar but
wrong sequence ெ + ள (U+0BB3) used in place of ௌ, which is a real encoding
mistake rather than an equivalent form.
"""

from __future__ import annotations

import re
import unicodedata

import regex

# Invisible characters that carry no meaning in Tamil OCR output.
_INVISIBLE = dict.fromkeys(
    map(
        ord,
        "​"  # zero width space
        "‌"  # zero width non-joiner
        "‍"  # zero width joiner
        "⁠"  # word joiner
        "﻿"  # BOM / zero width no-break space
        "­",  # soft hyphen
    ),
    None,
)

# Typographic punctuation folded to ASCII so quote/dash style is not scored.
_PUNCT = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "−": "-",
        "…": "...",
        " ": " ",
    }
)

_SPACES = re.compile(r"[^\S\n]+")  # whitespace except newline
_NEWLINES = re.compile(r"\s*\n\s*")
_GRAPHEME = regex.compile(r"\X")


def normalize(text: str | None, *, keep_newlines: bool = False, unify_punct: bool = True) -> str:
    """Return the canonical form used for all scoring.

    - NFC (folds decomposed two-part vowel signs)
    - drops zero-width characters and soft hyphens
    - optionally folds curly quotes / dashes / ellipsis to ASCII
    - collapses whitespace; newlines become spaces unless keep_newlines
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_INVISIBLE)
    if unify_punct:
        text = text.translate(_PUNCT)
    if keep_newlines:
        text = _SPACES.sub(" ", text)
        text = _NEWLINES.sub("\n", text)
    else:
        text = " ".join(text.split())
    return text.strip()


def graphemes(text: str) -> list[str]:
    """Split already-normalized text into extended grapheme clusters."""
    return _GRAPHEME.findall(text)


def codepoints(text: str) -> list[str]:
    return list(text)


def words(text: str) -> list[str]:
    return text.split()
