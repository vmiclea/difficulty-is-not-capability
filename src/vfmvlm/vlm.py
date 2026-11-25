"""Vision-language model wrapper: one generate() call for Qwen3-VL, Qwen2.5-VL, Gemma 4 and Gemma 3."""

import re
import time
from dataclasses import dataclass

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor

from vfmvlm.utils import cuda_sync, free_gpu_memory

# Gemma 4 overrides this with AutoModelForMultimodalLM via model_class in configs/models.yaml.
DEFAULT_MODEL_CLASS = "AutoModelForImageTextToText"


@dataclass
class VLMOutput:
    text: str
    input_tokens: int      # includes the image tokens, i.e. the VLM cost of the call
    output_tokens: int
    latency_s: float
    reasoning_tokens: int = 0   # hidden thinking tokens (API models); billed as output


class VisionLanguageModel:
    """Chat VLM run with deterministic decoding and a shared precision for every model."""

    def __init__(self, key: str, spec: dict, defaults: dict):
        self.key = key
        self.spec = spec
        self.defaults = defaults
        self.model = None
        self.processor = None

    def load(self) -> "VisionLanguageModel":
        hf_id = self.spec["hf_id"]
        class_name = self.spec.get("model_class", DEFAULT_MODEL_CLASS)
        model_class = getattr(transformers, class_name, None)
        if model_class is None:
            raise ImportError(
                f"{self.key}: transformers {transformers.__version__} has no {class_name}; "
                "upgrade with `pip install -U transformers`."
            )
        self.processor = AutoProcessor.from_pretrained(hf_id, **self.spec.get("processor_kwargs", {}))
        self.model = model_class.from_pretrained(
            hf_id,
            dtype=getattr(torch, self.defaults["dtype"]),
            attn_implementation=self.defaults.get("attn_implementation", "sdpa"),
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            quantization_config=quantization_config(self.spec.get("quantization")),
        ).eval()
        return self

    def unload(self) -> None:
        self.model = None
        self.processor = None
        free_gpu_memory()

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def generate(self, images: list[Image.Image], prompt: str, max_new_tokens: int | None = None) -> VLMOutput:
        """Answer a prompt placed after one or more images (e.g. retrieved references, then the query)."""
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt})
        return self.generate_content(content, max_new_tokens)

    @torch.inference_mode()
    def generate_content(self, content: list[dict], max_new_tokens: int | None = None) -> VLMOutput:
        """Answer one user turn of interleaved {"type": "text"|"image"} items, in the given order."""
        if self.model is None:
            raise RuntimeError(f"{self.key}: call load() first")

        content = [
            {"type": "image", "image": item["image"].convert("RGB")} if item["type"] == "image" else item
            for item in content
        ]
        messages = [{"role": "user", "content": content}]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **self.spec.get("chat_template_kwargs", {}),
        ).to(self.model.device, dtype=self.model.dtype)  # dtype applies to floating tensors only
        num_input_tokens = inputs["input_ids"].shape[-1]

        cuda_sync()
        start = time.perf_counter()
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.spec.get("max_new_tokens", self.defaults.get("max_new_tokens", 32)),
            do_sample=self.defaults.get("do_sample", False),
        )
        cuda_sync()
        latency = time.perf_counter() - start

        new_tokens = output_ids[0, num_input_tokens:]
        text = self.processor.decode(new_tokens, skip_special_tokens=True).strip()
        return VLMOutput(text, num_input_tokens, int(new_tokens.shape[-1]), latency)


def quantization_config(spec: dict | None):
    """bitsandbytes config from a models.yaml `quantization` entry; None loads full-precision weights."""
    if not spec:
        return None
    from transformers import BitsAndBytesConfig

    options = dict(spec)
    if "bnb_4bit_compute_dtype" in options:
        options["bnb_4bit_compute_dtype"] = getattr(torch, options["bnb_4bit_compute_dtype"])
    return BitsAndBytesConfig(**options)


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def final_answer(text: str) -> str:
    """The part of a reasoning output that holds the answer.

    Thinking models end their trace with "</think>"; chain-of-thought prompts end with
    "Answer: <option>". Short direct answers pass through unchanged.
    """
    text = text.rsplit("</think>", 1)[-1]
    found = re.findall(r"answer\s*[:\-]\s*(.+)", text, flags=re.IGNORECASE)
    if found:
        return found[-1].strip().strip("*").strip()
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def match_label(text: str, candidates: list[str]) -> str | None:
    """Map a free-text VLM answer onto the permitted label set; None marks an invalid output.

    An exact match wins; otherwise the longest candidate contained in the answer is used,
    so that "Boeing 737-300" is not mistaken for "Boeing 737".
    """
    answer = _normalise(text)
    normalised = {_normalise(candidate): candidate for candidate in candidates}
    if answer in normalised:
        return normalised[answer]
    contained = [key for key in normalised if key and re.search(rf"\b{re.escape(key)}\b", answer)]
    if not contained:
        return None
    return normalised[max(contained, key=len)]
