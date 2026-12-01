import pytest

from tamil_ocr.eval import metrics
from tamil_ocr.eval.metrics import _edit_counts_dp, aggregate, edit_counts, score_pair

KO_COMPOSED = "கொ"
KO_DECOMPOSED = "கொ"


def test_composed_vs_decomposed_is_zero_error():
    s = score_pair("கொடி " + KO_COMPOSED, "கொடி " + KO_DECOMPOSED)
    assert s.cer == 0
    assert s.cer_codepoint == 0
    assert s.exact


def test_without_normalization_codepoint_cer_is_misleading():
    s = score_pair(KO_COMPOSED, KO_DECOMPOSED, do_normalize=False)
    # one visible letter, unchanged on the page...
    assert s.grapheme.ref_len == 1
    # ...but code points disagree
    assert s.cer_codepoint > 0


def test_single_vowel_sign_error_is_one_grapheme_two_codepoints():
    # கொ -> கோ : one wrong letter
    s = score_pair("கொடி", "கோடி")
    assert s.grapheme.errors == 1
    assert s.cer == pytest.approx(1 / 2)
    # missing pulli: ம் -> ம is one grapheme error
    s = score_pair("தமிழ்", "தமிழ")
    assert s.grapheme.errors == 1
    assert s.cer == pytest.approx(1 / 3)


def test_wer_and_exact():
    s = score_pair("நான் பள்ளிக்கு போனேன்", "நான் பள்ளிக்கு போனென்")
    assert s.wer == pytest.approx(1 / 3)
    assert not s.exact


def test_empty_cases():
    assert score_pair("", "").cer == 0
    assert score_pair("அ", "").cer == 1
    assert score_pair("", "அ").cer == 1


@pytest.mark.parametrize(
    "ref, hyp, expected",
    [
        ("abc", "abc", (0, 0, 0)),
        ("abc", "axc", (1, 0, 0)),
        ("abc", "ac", (0, 1, 0)),
        ("abc", "abxc", (0, 0, 1)),
        ("", "ab", (0, 0, 2)),
        ("ab", "", (0, 2, 0)),
    ],
)
def test_dp_breakdown(ref, hyp, expected):
    assert _edit_counts_dp(list(ref), list(hyp)) == expected


def test_dp_matches_backend_total():
    ref, hyp = list("kitten sitting on"), list("sitting kitten no")
    s, d, i = _edit_counts_dp(ref, hyp)
    assert s + d + i == edit_counts(ref, hyp).errors


def test_aggregate_is_micro():
    a = score_pair("அஆ", "அஆ")  # 0 / 2
    b = score_pair("இஈஉஊ", "இ")  # 3 / 4
    agg = aggregate([a, b])
    assert agg["cer"] == pytest.approx(3 / 6)
    assert agg["cer_macro"] == pytest.approx((0 + 0.75) / 2)
    assert agg["exact_match"] == 0.5


def test_rapidfuzz_and_dp_agree_if_available():
    if metrics._RFLev is None:
        pytest.skip("rapidfuzz not installed")
    ref, hyp = list("தமிழ்நாடு அரசு"), list("தமிழநாடு அரக")
    assert sum(_edit_counts_dp(ref, hyp)) == edit_counts(ref, hyp).errors
