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


# Answer aliases, kept tiny: a model's spelling (normalised) -> the dataset's class name (normalised).
ALIASES = {"arctic tern": "artic tern"}   # CUB-200 spells the class "Artic Tern"

THINK_END = "</think>"
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
# "Answer: X", "Answer - X", "The / final / correct / my answer is (:) X"; not prose such as "an answer is required"
_ANSWER_PHRASE = re.compile(r"(?:\b(?:the|final|correct|my)\s+answer\s+is\s*:?|\banswer\s*[:\-])\s*(.+)",
                            re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?)\]\"'*`$]\s*$")


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def thinking_unfinished(text: str, spec: dict) -> bool:
    """True if a Qwen thinking model stopped (token cap) before closing its trace, i.e. gave no answer.

    Qwen3-VL-Thinking ends its trace with "</think>" (kept by decode); without it the whole text is reasoning,
    and no option, letter or coordinate in it may be read as the answer.
    """
    return bool(spec.get("thinking")) and spec.get("family") == "qwen" and THINK_END not in text


def _final(text: str) -> tuple[str, str]:
    """(final answer, where it came from: "boxed" | "phrase" | "line" | "last_line" | "none")."""
    text = text.rsplit(THINK_END, 1)[-1].strip()
    boxed = _BOXED.findall(text)
    if boxed:
        return re.sub(r"\\text\{([^{}]*)\}", r"\1", boxed[-1]).replace("$", "").strip(), "boxed"
    found = _ANSWER_PHRASE.findall(re.split(r"\n\s*\n", text)[-1])   # in the last paragraph only
    if found:
        return found[-1].strip().strip("*$").strip(), "phrase"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "", "none"
    return lines[-1], "line" if len(lines) == 1 else "last_line"


def final_answer(text: str) -> str:
    """The part of a VLM output that states its final answer.

    The text after the last "</think>" is kept; then, in order: its last \\boxed{...} (with \\text{} removed),
    the last "answer: X" / "the (final, correct) answer is X" of its last paragraph, its last non-empty line.
    A one-line answer passes through unchanged.
    """
    return _final(text)[0]


def _match_letter(text: str, letters: list[str]) -> str | None:
    """Single-letter options (name-anonymised prompts). A bare capital must be unique in the text, so that the
    article "a" or a letter inside a word is never read as an option."""
    allowed = "".join(letters)
    m = re.fullmatch(rf"\W*(?:option\s+)?\(?([{allowed}])\)?\W*", text, re.IGNORECASE)
    if m:
        return m.group(1).upper() if m.group(1).upper() in letters else m.group(1)
    found = re.findall(rf"\boption\s+\(?([{allowed}])\b", text, re.IGNORECASE)
    if found:
        return found[-1].upper() if found[-1].upper() in letters else found[-1]
    capitals = set(re.findall(rf"\b([{allowed}])\b", text)) & set(letters)
    return capitals.pop() if len(capitals) == 1 else None


def match_label(text: str, candidates: list[str]) -> str | None:
    """Map a free-text VLM answer onto the permitted label set; None marks an invalid output.

    An exact match wins; otherwise the longest candidate contained in the answer is used,
    so that "Boeing 737-300" is not mistaken for "Boeing 737". Single-letter candidates are read with
    _match_letter; ALIASES map known misspellings. Pass a final answer (final_answer / parse_choice), not a
    whole reasoning text.
    """
    if candidates and all(len(c) == 1 for c in candidates):
        return _match_letter(text.strip(), candidates)
    answer = _normalise(text)
    normalised = {_normalise(candidate): candidate for candidate in candidates}
    for alias, canonical in ALIASES.items():
        if canonical in normalised:
            answer = re.sub(rf"\b{re.escape(alias)}\b", canonical, answer)
    if answer in normalised:
        return normalised[answer]
    contained = [key for key in normalised if key and re.search(rf"\b{re.escape(key)}\b", answer)]
    if not contained:
        return None
    return normalised[max(contained, key=len)]


def parse_choice(text: str, options: list[str], ranked: bool = False, spec: dict | None = None) -> str | None:
    """The option a VLM answer chooses, or None (invalid, scored wrong).

    Only final_answer(text) is matched (match_label), never the whole reasoning; a one-line answer is its own
    final answer. Invalid (None):
      - a Qwen thinking trace cut before "</think>" (pass the model spec);
      - a final answer starting "none of the" (for a one-line answer: the answer itself, e.g. "None of the
        above. It is an MD-11, not a Boeing 717");
      - a final answer that names several options (none nested in another), e.g. "Both 727-200 and 747-100";
      - a last line of a multi-line answer that looks cut off (more than 12 words, no closing punctuation):
        the model stopped before stating an answer.
    ranked=True (options shown as "1. name", the POC prompt): a bare rank number 1..k picks the option at that
    rank.
    """
    if spec is not None and thinking_unfinished(text, spec):
        return None
    final, source = _final(text)
    if _normalise(final).startswith("none of the"):
        return None
    if source == "last_line" and len(final.split()) > 12 and not _SENTENCE_END.search(final):
        return None
    if ranked:
        m = re.fullmatch(r"(?:option|candidate)?\s*#?\s*(\d+)\s*[.):]?", final, re.IGNORECASE)
        if m and 1 <= int(m.group(1)) <= len(options):
            return options[int(m.group(1)) - 1]
    if not all(len(o) == 1 for o in options):
        answer = _normalise(final)
        keys = [k for k in (_normalise(o) for o in options) if k and re.search(rf"\b{re.escape(k)}\b", answer)]
        if answer not in keys and len([k for k in keys if not any(k != j and k in j for j in keys)]) > 1:
            return None
    return match_label(final, options)
