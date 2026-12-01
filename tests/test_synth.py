import io
import json
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tamil_ocr.eval.failure_modes import GRANTHA, SEQUENCES, TAMIL_DIGITS
from tamil_ocr.synth.augment import SEVERITY_P, augment
from tamil_ocr.synth.corpus import Exclusion, build, chunks_from_sentence, clean_chunk
from tamil_ocr.synth.templates import TEMPLATE_KINDS, Templates, _indian_grouping, to_tamil_digits
from tamil_ocr.text.normalize import normalize

FONTS = Path(__file__).resolve().parents[1] / "data" / "fonts"


# ---------------------------------------------------------------- corpus
def test_clean_chunk():
    assert clean_chunk("தமிழ் Nadu ₹ 500") == "தமிழ் Nadu ₹ 500"
    assert clean_chunk("தமிழ் 東京") is None  # CJK
    assert clean_chunk("ా తెలుగు") is None  # Telugu
    assert clean_chunk("ாக்கம்") is None  # starts with a dangling vowel sign
    # decomposed ொ (ெ + ா) comes out composed, same as scoring
    assert clean_chunk("கொடி".replace("ொ", "ொ")) == "கொடி"


def test_chunks_are_word_windows():
    rng = random.Random(0)
    sent = " ".join(f"சொல்{i}" for i in range(30))
    for c in chunks_from_sentence(sent, rng, per_sentence=50):
        assert 1 <= len(c.split()) <= 14
        assert c in sent


def test_exclusion():
    ex = Exclusion(["தமிழ்நாடு அரசு பள்ளிக் கல்வித் துறை அறிவிப்பு", "நன்றி"])
    assert ex.hits("இன்று தமிழ்நாடு அரசு பள்ளிக் கல்வித் துறை")  # shares a 4-word run
    assert ex.hits("நன்றி")  # short test line, exact
    assert not ex.hits("தமிழ்நாடு அரசு செய்தி")


def test_build_corpus(tmp_path):
    src = tmp_path / "doc.txt"
    src.write_text(
        "இது ஒரு சோதனை வாக்கியம் ஆகும். ஸ்ரீ லக்ஷ்மி கோவில் ஜனவரி மாதம் திறக்கப்படும்.\n"
        "ஸ்ரீ லக்ஷ்மி கோவில் பற்றிய செய்தி.\nEnglish only line here.\n",
        encoding="utf-8",
    )
    man = tmp_path / "test.jsonl"
    man.write_text(json.dumps({"text": "இது ஒரு சோதனை வாக்கியம்"}, ensure_ascii=False) + "\n", encoding="utf-8")
    res = build([], [str(src)], [str(man)], tmp_path / "out", keep=1.0)
    lines = (tmp_path / "out" / "lines.txt").read_text(encoding="utf-8").split()
    assert res["lines"] > 0
    assert "English" not in lines  # < 50% Tamil paragraph skipped
    text = (tmp_path / "out" / "lines.txt").read_text(encoding="utf-8")
    assert "இது ஒரு சோதனை வாக்கியம்" not in text  # held-out text excluded
    rare = (tmp_path / "out" / "rare_words.txt").read_text(encoding="utf-8")
    assert "ஸ்ரீ\t2" in rare and "லக்ஷ்மி\t2" in rare


# ---------------------------------------------------------------- templates
def test_helpers():
    assert to_tamil_digits("2024") == "௨௦௨௪"
    assert _indian_grouping(1234567) == "12,34,567"
    assert _indian_grouping(999) == "999"


@pytest.mark.parametrize("kind", TEMPLATE_KINDS)
def test_templates_produce_clean_text(kind):
    t = Templates(["ஜனவரி", "விஜய்"])
    rng = random.Random(1)
    for _ in range(200):
        text, _, script = t.generate(kind, rng)
        assert clean_chunk(text) == text == normalize(text), text
        assert script in ("ta", "ta+en", "en")


def test_templates_hit_target_classes():
    t, rng = Templates(), random.Random(2)
    nums = [t.tamil_numeral(rng)[0] for _ in range(100)]
    assert all(any(c in TAMIL_DIGITS for c in s) for s in nums)
    gr = [t.grantha(rng)[0] for _ in range(300)]
    # most, not all: "name, place" lines may use plain Tamil names
    assert sum(any(c in GRANTHA for c in s) for s in gr) > 0.7 * len(gr)
    assert any(SEQUENCES["ksha"] in s for s in gr) and any(SEQUENCES["sri"] in s for s in gr)


# ---------------------------------------------------------------- augment
@pytest.mark.parametrize("sev", list(SEVERITY_P))
def test_augment_outputs_rgb(sev):
    mask = np.zeros((40, 200), dtype=np.float32)
    mask[10:30, 20:180] = 1.0
    out = augment(mask, random.Random(3), neighbor=mask.copy(), severity=sev)
    assert out.image.mode == "RGB" and out.image.width > 10 and out.image.height > 5
    assert out.meta["severity"] == sev


def test_augment_is_deterministic():
    mask = np.random.default_rng(0).random((48, 300)).astype(np.float32)
    a = augment(mask, random.Random(7)).image
    b = augment(mask, random.Random(7)).image
    assert np.array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------- generate
@pytest.mark.skipif(not FONTS.exists(), reason="fonts not downloaded (scripts/fetch_assets.py)")
def test_generate_shards_and_resume(tmp_path):
    import pyarrow.parquet as pq

    from tamil_ocr.synth.generate import GenConfig, generate

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "lines.txt").write_text("தமிழ் மொழி\nசென்னை மாநகராட்சி அறிவிப்பு\nPAN card நகல்\n", encoding="utf-8")
    cfg = GenConfig(out=str(tmp_path / "synth"), n=25, corpus=str(corpus), fonts=str(FONTS), shard_size=10, workers=1, block_p=0.3)
    stats = generate(cfg)
    assert stats["rows"] + stats["skipped_no_font"] == 25
    shards = sorted((tmp_path / "synth").glob("shard-*.parquet"))
    assert len(shards) == 3
    rows = pq.read_table(shards[0]).to_pylist()
    for r in rows:
        assert r["text"] == normalize(r["text"], keep_newlines=True)
        img = Image.open(io.BytesIO(r["image"]))
        assert img.size == (r["width"], r["height"])
        assert r["level"] == ("block" if "\n" in r["text"] else "line")
    # rerun: everything already there, nothing regenerated
    before = [s.stat().st_mtime_ns for s in shards]
    again = generate(cfg)
    assert again["this_run"]["rows"] == 0
    assert [s.stat().st_mtime_ns for s in shards] == before
