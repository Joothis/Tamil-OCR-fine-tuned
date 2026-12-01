import json

from PIL import Image

from tamil_ocr.data.manifest import load_manifest, write_manifest
from tamil_ocr.eval import run_bench
from tamil_ocr.infer import backends
from tamil_ocr.infer.backends import Backend, Prediction, parse_spec

TEXTS = ["தமிழ்நாடு அரசு", "ஜனவரி ௧௫", "கொடி"]


class FakeBackend(Backend):
    """Returns canned outputs keyed by image width (stands in for a model)."""

    def __init__(self, name="fake", mode="perfect"):
        self.name = name
        self.mode = mode
        self.calls = 0

    def recognize(self, image, level):
        self.calls += 1
        i = image.size[0] - 10
        if self.mode == "perfect":
            return Prediction(TEXTS[i])
        if self.mode == "loop":
            return Prediction(TEXTS[i] + " அரசு" * 10)
        raise RuntimeError("boom")


def _make_set(tmp_path):
    recs = []
    (tmp_path / "images").mkdir()
    for i, t in enumerate(TEXTS):
        Image.new("RGB", (10 + i, 5), "white").save(tmp_path / "images" / f"{i}.png")
        recs.append({"id": f"x{i}", "image": f"images/{i}.png", "text": t, "level": "line", "category": "c", "split": "dev"})
    write_manifest(tmp_path / "manifest.jsonl", recs)
    return tmp_path / "manifest.jsonl"


def test_end_to_end_with_fake_backends(tmp_path, monkeypatch):
    manifest = _make_set(tmp_path)
    made = {}

    def fake_make(spec):
        kind, kw = parse_spec(spec)
        made[spec] = FakeBackend(**kw)
        return made[spec]

    monkeypatch.setattr(backends, "make_backend", fake_make)
    out = tmp_path / "out"
    run_bench.main(["--manifest", str(manifest), "--backends", "fake:name=good,mode=perfect;fake:name=loopy,mode=loop", "--out", str(out)])

    rows = [json.loads(line) for line in (out / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    good = [r for r in rows if r["backend"] == "good"]
    loopy = [r for r in rows if r["backend"] == "loopy"]
    assert len(good) == len(loopy) == 3
    assert all(r["cer"] == 0 and r["fm_primary"] == "ok" for r in good)
    assert all(r["fm_primary"] == "loop" for r in loopy)
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "| good |" in report and "| loopy |" in report

    # second run resumes from cache: no new recognize() calls
    made.clear()
    run_bench.main(["--manifest", str(manifest), "--backends", "fake:name=good,mode=perfect", "--out", str(out)])
    assert made["fake:name=good,mode=perfect"].calls == 0


def test_errors_are_recorded_and_fail_fast(tmp_path, monkeypatch):
    manifest = _make_set(tmp_path)
    monkeypatch.setattr(backends, "make_backend", lambda spec: FakeBackend(name="bad", mode="error"))
    items = load_manifest(manifest)
    out = tmp_path / "out"
    run_bench.run_backend("bad", items, out, max_errors=10)
    preds = (out / "preds" / "bad.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(preds) == 3 and all("boom" in json.loads(p)["error"] for p in preds)


def test_spec_parsing():
    assert parse_spec("tesseract") == ("tesseract", {})
    assert parse_spec("paddleocr-vl:adapter=ckpt/a,name=x") == ("paddleocr-vl", {"adapter": "ckpt/a", "name": "x"})
