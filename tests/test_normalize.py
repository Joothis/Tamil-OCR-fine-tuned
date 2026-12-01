import unicodedata

import pytest

from tamil_ocr.text.normalize import graphemes, normalize

KO_COMPOSED = "கொ"  # கொ as one vowel-sign code point
KO_DECOMPOSED = "கொ"  # க + ெ + ா
KOO_DECOMPOSED = "கோ"  # கோ
KAU_DECOMPOSED = "கௌ"  # கௌ


def test_two_part_vowels_fold_to_single_codepoint():
    assert normalize(KO_DECOMPOSED) == KO_COMPOSED
    assert normalize(KOO_DECOMPOSED) == "கோ"
    assert normalize(KAU_DECOMPOSED) == "கௌ"


def test_invisible_chars_removed():
    assert normalize("தமி‍ழ்‌") == "தமிழ்"
    assert normalize("﻿சென்னை") == "சென்னை"


def test_whitespace_and_punct():
    assert normalize("  ஒன்று \t இரண்டு\n மூன்று ") == "ஒன்று இரண்டு மூன்று"
    assert normalize("அ \n  ஆ", keep_newlines=True) == "அ\nஆ"
    assert normalize("“வணக்கம்” – சரி") == '"வணக்கம்" - சரி'
    assert normalize(None) == ""


def test_output_is_nfc():
    s = normalize("கொடி " + KO_DECOMPOSED)
    assert unicodedata.is_normalized("NFC", s)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("தமிழ்", ["த", "மி", "ழ்"]),
        ("க்ஷ", ["க்", "ஷ"]),
        ("ஸ்ரீ", ["ஸ்", "ரீ"]),
        (KO_COMPOSED, [KO_COMPOSED]),
        ("கௌரவம்", ["கௌ", "ர", "வ", "ம்"]),
        ("௧௨௩", ["௧", "௨", "௩"]),
        ("Tamil தமிழ்", ["T", "a", "m", "i", "l", " ", "த", "மி", "ழ்"]),
    ],
)
def test_grapheme_split(text, expected):
    assert graphemes(normalize(text)) == expected


def test_decomposed_vowel_is_one_grapheme_even_before_nfc():
    # \X already groups the marks; NFC matters for code-point counts and equality
    assert len(graphemes(KO_DECOMPOSED)) == 1
