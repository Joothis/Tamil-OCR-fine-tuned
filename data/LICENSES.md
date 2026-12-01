# Data and font licenses

Record every source before it is used. Anything non-commercial or unclear stays out of the released model.

| Source | Used for | License | Commercial OK? | Checked on | Notes |
|---|---|---|---|---|---|
| Real test set (own photos/scans) | test only, never train | own | n/a | | Never enters training |
| Mozhi (Tamil subset) | train | TODO | TODO | | |
| Nevidu/tamil_synthetic_ocr | train / test | TODO | TODO | | |
| IndicVisionBench-OCR | test only | TODO | TODO | | For comparison with published numbers |
| Google Fonts Tamil families: Noto Sans Tamil, Noto Serif Tamil, Mukta Malar, Catamaran, Hind Madurai, Pavanam, Arima, Meera Inimai, Kavivanar, Baloo Thambi 2, Tiro Tamil, Anek Tamil, Coiny | synth fonts | SIL OFL 1.1 (OFL.txt kept in each `data/fonts/<family>/`) | yes | 2026-11-29 | Fetched by `scripts/fetch_assets.py` from github.com/google/fonts. Rendered images are not "font software", so OFL places no limits on them |
| Nirmala UI (Windows) | smoke set only | Microsoft font EULA | not redistributed | 2026-11-29 | Deliberately kept OUT of training so the smoke set tests an unseen font |
| Tamil Wikipedia text (wikimedia/wikipedia, 20231101.ta, shard 0) | synth corpus | CC BY-SA 4.0 | yes (attribution, share-alike) | 2026-11-29 | Credit Wikipedia contributors in the model card. Whether model weights trained on it are a "derivative work" is unsettled; the usual practice is attribution |
