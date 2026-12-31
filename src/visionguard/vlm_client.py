"""Real local qvac/VisionPsy2-850M inference client via HuggingFace Transformers.

Follows the official Tether AI Research VisionPsy2-850M inference specification:
- Stock Qwen3_5ForConditionalGeneration via AutoModelForImageTextToText (no trust_remote_code)
- Image placed BEFORE text in the user message
- enable_thinking=False (non-thinking mode)
- Greedy decoding (do_sample=False) for deterministic, reproducible evaluations
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

from PIL import Image

DEFAULT_MODEL_ID = "qvac/VisionPsy2-850M"
PINNED_MODEL_REVISION = "f394118eec4441c9a3f3e282402778f550ca8241"


@dataclass
class VLMCallResult:
    """Verbatim response and timing telemetry for a single VisionPsy2-850M call."""

    stage: str
    prompt: str
    raw_text: str
    parsed_json: Optional[Dict[str, Any]]
    latency_sec: float
    image_size: tuple[int, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "prompt": self.prompt,
            "raw_text": self.raw_text,
            "parsed_json": self.parsed_json,
            "latency_sec": round(self.latency_sec, 3),
            "image_size": list(self.image_size),
        }


class VLMBackend(Protocol):
    """Protocol implemented by the real VisionPsy2 backend and offline test doubles."""

    model_id: str
    model_revision: str

    def query(
        self,
        image: Image.Image,
        prompt: str,
        stage: str,
        max_new_tokens: int = 160,
    ) -> VLMCallResult: ...

    def hardware_info(self) -> Dict[str, Any]: ...


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from a raw VLM string cleanly."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate balanced outer braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


class VisionPsy2Client:
    """Real local HuggingFace Transformers runtime for qvac/VisionPsy2-850M."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str = PINNED_MODEL_REVISION,
        cache_dir: Optional[str] = None,
        dtype: str = "bfloat16",
        device: str = "auto",
    ) -> None:
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.model_revision = revision
        self.cache_dir = cache_dir or os.environ.get("HF_HOME")
        self.dtype_name = dtype
        self._torch = torch
        self._transformers_version = transformers.__version__

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        torch_dtype = getattr(torch, dtype)

        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=self.cache_dir,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=self.cache_dir,
            dtype=torch_dtype,
        ).to(self.device).eval()
        self.load_time_sec = round(time.perf_counter() - t0, 3)

    def hardware_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "dtype": self.dtype_name,
            "device": self.device,
            "load_time_sec": self.load_time_sec,
            "torch_version": self._torch.__version__,
            "transformers_version": self._transformers_version,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
        }
        return info

    def query(
        self,
        image: Image.Image,
        prompt: str,
        stage: str,
        max_new_tokens: int = 160,
    ) -> VLMCallResult:
        """Run deterministic VisionPsy2-850M inference (image BEFORE text, enable_thinking=False)."""
        rgb_image = image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(self.device)

        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        raw_text = self.processor.decode(
            out[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        latency = time.perf_counter() - t0

        return VLMCallResult(
            stage=stage,
            prompt=prompt,
            raw_text=raw_text,
            parsed_json=extract_json_object(raw_text),
            latency_sec=latency,
            image_size=rgb_image.size,
        )
