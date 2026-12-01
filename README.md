# Tamil OCR: a small local model vs Gemini, measured honestly

A fine-tuned PaddleOCR-VL-0.9B (LoRA), benchmarked on hand-labelled real Tamil documents against Tesseract, Surya, the untuned base model and Gemini.

## Status
- [x] Text normalization + grapheme segmentation (`src/tamil_ocr/text/normalize.py`)
- [x] Grapheme CER, code-point CER, WER, exact match (`src/tamil_ocr/eval/metrics.py`)
- [x] Failure modes: empty, loop, translation, hallucination; Grantha/pulli/numeral recall (`src/tamil_ocr/eval/failure_modes.py`)
- [x] Test-set manifest format (`src/tamil_ocr/data/manifest.py`)
- [x] Backends: Tesseract, Surya, PaddleOCR-VL (+LoRA), Qwen2.5-VL (+LoRA, 4-bit), Gemini (`src/tamil_ocr/infer/`)
- [x] Benchmark runner with cached/resumable predictions + markdown report (`src/tamil_ocr/eval/run_bench.py`, `report.py`)
- [x] Correctly shaped Tamil rendering with skia (`src/tamil_ocr/synth/render.py`) + smoke set (`scripts/make_smoke_set.py`)
- [ ] Real test set (150–300 images)
- [x] Synthetic data generator: Wikipedia lines + hard-case templates, 13 OFL font families, scan/photo degradations, sharded parquet (`src/tamil_ocr/synth/`)
- [ ] LoRA training on Kaggle T4
- [ ] Benchmark report, model card, vLLM script, Gradio demo

## Setup
```
uv venv --python 3.12
uv pip install -e ".[dev]"
pytest
```

Tesseract baseline: `winget install tesseract-ocr.tesseract`, then put `tam.traineddata` and `eng.traineddata` from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) in `data/tessdata_best/`. The backend uses that folder automatically, or `TESSDATA_DIR` if set. Use `tesseract:lang=tam+eng` as the headline Tesseract baseline: `tam` alone can't read English words.

## Running the benchmark
```
python scripts/make_smoke_set.py                      # 40 rendered lines, for plumbing only
python -m tamil_ocr.eval.run_bench --manifest data/smoke/manifest.jsonl \
    --backends tesseract,paddleocr-vl --split dev --out results/smoke
```
- Results go to `results/<run>/`: `preds/<backend>.jsonl` (cached, so reruns resume), `scores.jsonl`, `summary.csv`, `report.md`.
- Backend options use `name:key=value`. For example, `paddleocr-vl:adapter=checkpoints/run3`, `qwen2.5-vl:quant=4bit`, `tesseract:lang=tam+eng`, `gemini:model=gemini-2.5-flash` (needs `GEMINI_API_KEY`).
- Only score `--split test` once per final model. Tune everything on `dev`.

## Synthetic training data
```
python scripts/fetch_assets.py                                        # fonts (OFL) + Tamil Wikipedia, ~152 MB
python -m tamil_ocr.synth.corpus --wiki data/corpus/raw/*.parquet     # -> data/corpus/lines.txt, rare_words.txt
python -m tamil_ocr.synth.generate --preview 60 --out data/synth/preview   # PNGs + contact_sheet.png + manifest.jsonl
python -m tamil_ocr.synth.generate --n 300000 --out data/synth/v1          # sharded parquet, resumable
```
- Text mix: 66% Wikipedia line fragments, plus templates for the cases every baseline missed: Grantha / க்ஷ / ஸ்ரீ (8%), mixed Tamil–English form text (9%), Tamil numerals (7%), money, dates and phone numbers (7%), English-only (3%).
- Corpus lines that share a 4-word run with any test or dev transcription are dropped. List new test manifests in `--exclude`.
- Severity is clean 20%, light scan 45%, heavy phone photo 35%. Each row's `aug` column records exactly what was applied.
- `--block-p 0.3` adds multi-line blocks for the paragraph stage.
- Nirmala (Windows) is never used for training, so the smoke set measures an unseen font.

## Measurement rules
- Reference and output both go through `normalize()` (NFC, zero-width removal, whitespace) before scoring.
- CER is counted per grapheme cluster (one visible letter), not per code point. The code-point CER is reported next to it to show the difference.
- The real test set never enters training.
