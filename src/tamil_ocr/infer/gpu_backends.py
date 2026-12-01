"""Backends that run local neural models (torch imported lazily)."""

from __future__ import annotations

from PIL import Image

from tamil_ocr.infer.backends import OCR_PROMPT, Backend, Prediction

MAX_NEW_TOKENS = {"line": 256, "block": 1024, "page": 2048}


def _device_and_dtype(dtype: str):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype == "auto":
        if device == "cuda" and torch.cuda.is_bf16_supported():
            return device, torch.bfloat16
        return device, (torch.float16 if device == "cuda" else torch.float32)
    return device, getattr(torch, dtype)


def _maybe_adapter(model, adapter: str | None, merge: bool):
    if not adapter:
        return model
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter)
    return model.merge_and_unload() if merge else model


# ---------------------------------------------------------------- PaddleOCR-VL
class PaddleOCRVLBackend(Backend):
    """PaddleOCR-VL (0.9B) with its native "OCR:" prompt.

    Uses the model class built into transformers 5.x. The repo's remote code
    (trust_remote_code) is NOT compatible with transformers 5: it silently
    drops the `mrope_section` rope setting and outputs garbage. Pass
    remote_code=true only with transformers 4.x. Pin `revision` for
    reproducible benchmarks.
    """

    uses_gpu = True

    def __init__(
        self,
        model: str = "PaddlePaddle/PaddleOCR-VL",
        adapter: str | None = None,
        name: str | None = None,
        prompt: str = "OCR:",
        dtype: str = "auto",
        revision: str | None = None,
        merge: str = "true",
        remote_code: str = "false",
    ):
        self.model_id = model
        self.adapter = adapter
        self.name = name or ("paddleocr-vl-lora" if adapter else "paddleocr-vl")
        self.prompt = prompt
        self.dtype = dtype
        self.revision = revision
        self.merge = merge.lower() == "true"
        self.remote_code = remote_code.lower() == "true"

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor

        self._torch = torch
        self.device, dt = _device_and_dtype(self.dtype)
        if self.remote_code:
            from transformers import AutoModelForCausalLM as cls
        else:
            from transformers import PaddleOCRVLForConditionalGeneration as cls
        model = cls.from_pretrained(self.model_id, trust_remote_code=self.remote_code, dtype=dt, revision=self.revision)
        model = _maybe_adapter(model, self.adapter, self.merge)
        self.model = model.to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=self.remote_code, revision=self.revision)

    def recognize(self, image: Image.Image, level: str) -> Prediction:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": self.prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS[level], do_sample=False, use_cache=True)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return Prediction(text.strip(), {"output_tokens": int(new_tokens.shape[1])})

    def close(self) -> None:
        self.model = None
        self.processor = None


# ---------------------------------------------------------------- Qwen2.5-VL
class QwenVLBackend(Backend):
    """Qwen2.5-VL family (also Nanonets-OCR2-3B). quant=4bit fits a 4 GB GPU."""

    uses_gpu = True

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        adapter: str | None = None,
        name: str | None = None,
        quant: str = "none",
        dtype: str = "auto",
        max_pixels: str = str(1280 * 28 * 28),
        merge: str = "false",
    ):
        self.model_id = model
        self.adapter = adapter
        self.name = name or (model.split("/")[-1].lower() + ("-lora" if adapter else ""))
        self.quant = quant
        self.dtype = dtype
        self.max_pixels = int(max_pixels)
        self.merge = merge.lower() == "true"

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self._torch = torch
        self.device, dt = _device_and_dtype(self.dtype)
        kwargs = {"dtype": dt}
        if self.quant == "4bit":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True
            )
            kwargs["device_map"] = {"": 0}
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        model = _maybe_adapter(model, self.adapter, self.merge and self.quant == "none")
        self.model = model if self.quant == "4bit" else model.to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id, max_pixels=self.max_pixels)

    def recognize(self, image: Image.Image, level: str) -> Prediction:
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": OCR_PROMPT}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS[level], do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return Prediction(text.strip(), {"output_tokens": int(new_tokens.shape[1])})

    def close(self) -> None:
        self.model = None
        self.processor = None


# ---------------------------------------------------------------- Surya
class SuryaBackend(Backend):
    """Surya OCR. Supports the 0.x predictor API (pure torch) and, if that is
    absent, the 2.x SuryaInferenceManager API (needs a vLLM/llama.cpp server).

    Note: Surya model weights are free for research, personal use and small
    startups only. Fine for benchmarking; do not ship them.
    """

    uses_gpu = True

    def __init__(self, name: str = "surya"):
        self.name = name

    def load(self) -> None:
        try:  # 0.x API
            from surya.foundation import FoundationPredictor
            from surya.recognition import RecognitionPredictor

            self._api = "v0"
            self._rec = RecognitionPredictor(FoundationPredictor())
            try:
                from surya.detection import DetectionPredictor

                self._det = DetectionPredictor()
            except ImportError:
                self._det = None
        except ImportError:  # server-based API (surya-ocr 0.24+ / "Surya 2")
            from surya.recognition import RecognitionPredictor

            self._api = "v2"
            # Spawns or attaches to a vLLM / llama.cpp server
            # (SURYA_INFERENCE_BACKEND, SURYA_INFERENCE_URL env vars).
            self._rec = RecognitionPredictor()

    def recognize(self, image: Image.Image, level: str) -> Prediction:
        if self._api == "v0":
            if level == "line":
                # pre-cropped line: skip detection, one box = whole image
                w, h = image.size
                res = self._rec([image], bboxes=[[[0, 0, w, h]]])
            else:
                res = self._rec([image], det_predictor=self._det)
            lines = [tl.text for tl in res[0].text_lines]
            return Prediction("\n".join(lines))
        res = self._rec([image])
        import re

        blocks = [re.sub(r"<[^>]+>", " ", b.html) for b in res[0].blocks]
        return Prediction("\n".join(" ".join(b.split()) for b in blocks))

    def close(self) -> None:
        self._rec = None
        self._det = None
