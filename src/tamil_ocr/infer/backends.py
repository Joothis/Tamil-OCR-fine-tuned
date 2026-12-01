"""OCR backends behind one interface.

Every backend takes a PIL image plus the item's level (line/block/page) and
returns raw text. Normalization and scoring happen elsewhere, identically
for all backends.

Backend specs on the command line look like:

    tesseract
    tesseract:lang=tam+eng
    surya
    paddleocr-vl
    paddleocr-vl:adapter=checkpoints/run3,name=paddleocr-vl-lora
    qwen2.5-vl:model=Qwen/Qwen2.5-VL-3B-Instruct
    gemini:model=gemini-2.5-flash
"""

from __future__ import annotations

import io
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

# One instruction for every general-purpose VLM (Qwen, Gemini). PaddleOCR-VL is
# trained on fixed task prompts, so it gets its native "OCR:" prompt instead.
OCR_PROMPT = (
    "Transcribe all text in this image exactly as it appears. "
    "The text is mostly Tamil and may contain English words and numbers. "
    "Keep the original script: do not translate or transliterate. "
    "Preserve line breaks. Output only the transcription, with no comments."
)


@dataclass
class Prediction:
    text: str
    meta: dict = field(default_factory=dict)  # tokens, etc.


class Backend(ABC):
    name: str = "backend"
    uses_gpu: bool = False

    def load(self) -> None:  # heavy init (weights, clients)
        pass

    @abstractmethod
    def recognize(self, image: Image.Image, level: str) -> Prediction: ...

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- Tesseract
class TesseractBackend(Backend):
    """Tesseract 5 LSTM with the tessdata_best models.

    Models are read from `tessdata` (or the TESSDATA_DIR env var), defaulting
    to the repo's data/tessdata_best/ when it exists, so results don't depend
    on which (fast vs best) models the installer shipped.
    """

    def __init__(self, lang: str = "tam", name: str | None = None, cmd: str | None = None, tessdata: str | None = None):
        self.lang = lang
        self.name = name or ("tesseract" if lang == "tam" else f"tesseract-{lang.replace('+', '_')}")
        self.cmd = cmd or os.environ.get("TESSERACT_CMD") or _default_tesseract()
        self.tessdata = tessdata or os.environ.get("TESSDATA_DIR") or _default_tessdata()

    def load(self) -> None:
        import pytesseract

        if self.cmd:
            pytesseract.pytesseract.tesseract_cmd = self.cmd
        if self.tessdata:
            # env var avoids quoting a path with spaces inside --tessdata-dir
            os.environ["TESSDATA_PREFIX"] = self.tessdata
        langs = pytesseract.get_languages(config="")
        for lang in self.lang.split("+"):
            if lang not in langs:
                raise RuntimeError(f"Tesseract language '{lang}' not installed (have: {langs})")
        self._pt = pytesseract

    def recognize(self, image: Image.Image, level: str) -> Prediction:
        psm = {"line": 7, "block": 6, "page": 3}[level]
        text = self._pt.image_to_string(image, lang=self.lang, config=f"--oem 1 --psm {psm}")
        return Prediction(text.strip())


def _default_tesseract() -> str | None:
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if os.path.exists(p):
            return p
    return None


def _default_tessdata() -> str | None:
    repo_dir = Path(__file__).resolve().parents[3] / "data" / "tessdata_best"
    return str(repo_dir) if (repo_dir / "tam.traineddata").exists() else None


# ---------------------------------------------------------------- Gemini
class GeminiBackend(Backend):
    """Hosted reference. Needs GEMINI_API_KEY in the environment."""

    def __init__(self, model: str = "gemini-2.5-flash", name: str | None = None, thinking_budget: str | None = "0", retries: int = 5):
        self.model = model
        self.name = name or model
        self.thinking_budget = None if thinking_budget in (None, "", "none") else int(thinking_budget)
        self.retries = int(retries)

    def load(self) -> None:
        from google import genai
        from google.genai import types

        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
            raise RuntimeError("set GEMINI_API_KEY to run the Gemini backend")
        self._client = genai.Client()
        cfg = {"temperature": 0.0}
        if self.thinking_budget is not None:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        self._config = types.GenerateContentConfig(**cfg)
        self._types = types

    def recognize(self, image: Image.Image, level: str) -> Prediction:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        part = self._types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
        delay = 2.0
        for attempt in range(self.retries):
            try:
                resp = self._client.models.generate_content(model=self.model, contents=[part, OCR_PROMPT], config=self._config)
                break
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(delay)
                delay *= 2
        usage = resp.usage_metadata
        meta = {
            "input_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
            "thinking_tokens": getattr(usage, "thoughts_token_count", None),
        }
        return Prediction((resp.text or "").strip(), meta)


# ---------------------------------------------------------------- registry
def _registry() -> dict[str, type[Backend]]:
    from tamil_ocr.infer import gpu_backends

    return {
        "tesseract": TesseractBackend,
        "gemini": GeminiBackend,
        "surya": gpu_backends.SuryaBackend,
        "paddleocr-vl": gpu_backends.PaddleOCRVLBackend,
        "qwen2.5-vl": gpu_backends.QwenVLBackend,
    }


def parse_spec(spec: str) -> tuple[str, dict[str, str]]:
    kind, _, rest = spec.partition(":")
    kwargs = {}
    if rest:
        for kv in rest.split(","):
            k, _, v = kv.partition("=")
            kwargs[k.strip()] = v.strip()
    return kind.strip(), kwargs


def make_backend(spec: str) -> Backend:
    kind, kwargs = parse_spec(spec)
    reg = _registry()
    if kind not in reg:
        raise KeyError(f"unknown backend {kind!r}; choose from {sorted(reg)}")
    return reg[kind](**kwargs)
