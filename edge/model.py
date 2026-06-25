"""
Qwen-VL-2B inference wrapper for edge plant disease classification.
Loads a quantized (4-bit GPTQ) checkpoint and exposes a classify() method.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import structlog
from pydantic import BaseModel, Field, field_validator

logger = structlog.get_logger(__name__)

CLASSIFICATION_PROMPT = (
    "Analyze this greenhouse plant image. "
    "Classify as: healthy | watch | anomaly | critical\n"
    "If anomaly or critical, identify disease name, affected parts, severity 1-10, "
    "confidence 0.0-1.0.\n"
    "Return JSON only, no other text.\n"
    'Example: {"label": "anomaly", "confidence": 0.87, "disease_name": "botrytis", '
    '"affected_parts": ["leaves", "stem"], "severity": 7}'
)

VALID_LABELS = {"healthy", "watch", "anomaly", "critical"}


class ClassificationResult(BaseModel):
    label: str = Field(..., description="healthy | watch | anomaly | critical")
    confidence: float = Field(..., ge=0.0, le=1.0)
    disease_name: Optional[str] = None
    affected_parts: list[str] = Field(default_factory=list)
    severity: int = Field(default=0, ge=0, le=10)

    @field_validator("label")
    @classmethod
    def label_must_be_valid(cls, v: str) -> str:
        if v not in VALID_LABELS:
            raise ValueError(f"label must be one of {VALID_LABELS}, got {v!r}")
        return v


class QwenVLModel:
    """
    Wraps a quantized Qwen-VL-2B checkpoint. Model is loaded once on init
    and cached; each call to classify() passes a new image.
    """

    def __init__(self, checkpoint_path: str, device: str = "cpu") -> None:
        self._checkpoint_path = checkpoint_path
        self._device = device
        self._model = None
        self._tokenizer = None
        self._loaded = False

    def load(self) -> None:
        """Load model into memory. Call once before classify()."""
        if self._loaded:
            return

        checkpoint = Path(self._checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {self._checkpoint_path}. "
                "Run scripts/quantize.py to create it."
            )

        logger.info("loading_qwen_vl_model", path=self._checkpoint_path, device=self._device)

        try:
            from transformers import AutoProcessor, AutoModelForCausalLM
            import torch

            self._tokenizer = AutoProcessor.from_pretrained(
                self._checkpoint_path,
                trust_remote_code=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self._checkpoint_path,
                trust_remote_code=True,
                device_map=self._device,
                torch_dtype=torch.float32 if self._device == "cpu" else torch.float16,
            )
            self._model.eval()
            self._loaded = True
            logger.info("model_loaded", checkpoint=self._checkpoint_path)

        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for model inference. "
                "Install it with: pip install transformers"
            ) from exc
        except Exception as exc:
            logger.error("model_load_failed", error=str(exc))
            raise

    def classify(self, image_path: str) -> ClassificationResult:
        """
        Run inference on a single image.

        Args:
            image_path: Absolute path to the captured JPEG/PNG image.

        Returns:
            ClassificationResult with label, confidence, and optional disease info.

        Raises:
            RuntimeError: If model not loaded or inference fails.
            FileNotFoundError: If image_path does not exist.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        img = Path(image_path)
        if not img.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        logger.debug("running_inference", image=image_path)

        try:
            from transformers import TextIteratorStreamer
            from PIL import Image
            import torch

            image = Image.open(image_path).convert("RGB")

            # Build the multimodal prompt for Qwen-VL
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": CLASSIFICATION_PROMPT},
                    ],
                }
            ]

            text_input = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._tokenizer(
                text=[text_input],
                images=[image],
                return_tensors="pt",
            )
            if self._device != "cpu":
                inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )

            # Strip the prompt tokens from the output
            input_len = inputs["input_ids"].shape[1]
            generated = output_ids[0][input_len:]
            raw_text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()

            logger.debug("raw_model_output", output=raw_text[:200])
            return self._parse_output(raw_text)

        except torch.cuda.OutOfMemoryError:
            logger.error("oom_during_inference", image=image_path)
            raise RuntimeError("GPU OOM during inference — consider reducing resolution or using CPU")
        except Exception as exc:
            logger.error("inference_failed", image=image_path, error=str(exc))
            raise

    def _parse_output(self, raw: str) -> ClassificationResult:
        """
        Extract and validate JSON from model output.
        Falls back to 'watch' with low confidence on parse failure.
        """
        # Extract JSON block if the model included surrounding text
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            logger.warning("no_json_in_output", raw=raw[:100])
            return ClassificationResult(label="watch", confidence=0.0)

        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError as exc:
            logger.warning("json_parse_failed", error=str(exc), raw=raw[:100])
            return ClassificationResult(label="watch", confidence=0.0)

        try:
            return ClassificationResult(**data)
        except Exception as exc:
            logger.warning("schema_validation_failed", error=str(exc), data=data)
            # If we at least got a valid label, preserve it
            label = data.get("label", "watch")
            if label not in VALID_LABELS:
                label = "watch"
            return ClassificationResult(
                label=label,
                confidence=float(data.get("confidence", 0.0)),
            )

    def unload(self) -> None:
        """Free model memory."""
        if self._model is not None:
            try:
                import torch
                del self._model
                del self._tokenizer
                torch.cuda.empty_cache()
            except Exception:
                pass
            self._model = None
            self._tokenizer = None
            self._loaded = False
            logger.info("model_unloaded")
