"""Gemini on Vertex AI behind the VisionLanguageModel interface (the strong-reasoner end of the cost curve).

The thinking budget is the experimental variable: `thinking_budget` (tokens; Gemini 2.5, 0 = off) or
`thinking_level` (Gemini 3.x: minimal/low/medium/high) in configs/models.yaml. Thinking tokens are
billed as output and logged separately, so the cost axis comes from measured usage. Decoding is
greedy (temperature 0). Credentials come from Application Default Credentials (the VM's service
account or `gcloud auth application-default login`); the project comes from GOOGLE_CLOUD_PROJECT.
"""

import io
import os
import sys
import time

from PIL import Image

from vfmvlm.vlm import VLMOutput

RETRYABLE = ("429", "499", "CANCELLED", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE",
             "DEADLINE_EXCEEDED",
             "timed out", "Timeout", "timeout", "disconnected", "RemoteProtocolError", "Connection reset")


class GeminiVLM:
    """Same generate()/generate_content() contract as vlm.VisionLanguageModel."""

    def __init__(self, key: str, spec: dict, defaults: dict):
        self.key = key
        self.spec = spec
        self.defaults = defaults
        self.client = None

    def load(self) -> "GeminiVLM":
        from google import genai

        project = os.environ.get("GOOGLE_CLOUD_PROJECT") or self.spec.get("project")
        if not project:
            raise RuntimeError(f"{self.key}: set GOOGLE_CLOUD_PROJECT (or `project` in models.yaml)")
        # A request occasionally hangs without returning; the timeout turns it into a retryable error. It is long
        # because high-thinking requests on hard images can take minutes (a shorter one aborted and re-sent them).
        self.client = genai.Client(vertexai=True, project=project, location=self.spec.get("location", "global"),
                                   http_options=genai.types.HttpOptions(timeout=600_000))
        return self

    def unload(self) -> None:
        self.client = None

    def generate(self, images: list[Image.Image], prompt: str, max_new_tokens: int | None = None) -> VLMOutput:
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt})
        return self.generate_content(content, max_new_tokens)

    def generate_content(self, content: list[dict], max_new_tokens: int | None = None) -> VLMOutput:
        from google.genai import types

        if self.client is None:
            raise RuntimeError(f"{self.key}: call load() first")
        parts = [types.Part.from_bytes(data=_jpeg(item["image"]), mime_type="image/jpeg") if item["type"] == "image"
                 else types.Part.from_text(text=item["text"]) for item in content]
        config = types.GenerateContentConfig(
            temperature=0.0,
            # The answer itself is short; the limit must leave room for the thinking budget.
            max_output_tokens=max_new_tokens or self.spec.get("max_output_tokens", 512),
            thinking_config=_thinking_config(self.spec, types),
        )
        start = time.perf_counter()
        response = self._call(parts, config)
        latency = time.perf_counter() - start
        usage = response.usage_metadata
        return VLMOutput(
            text=(response.text or "").strip(),
            input_tokens=int(usage.prompt_token_count or 0),
            output_tokens=int(usage.candidates_token_count or 0),
            latency_s=latency,
            reasoning_tokens=int(usage.thoughts_token_count or 0),
        )

    def _call(self, parts, config, attempts: int = 12):
        for attempt in range(attempts):
            try:
                return self.client.models.generate_content(model=self.spec["hf_id"], contents=parts, config=config)
            except Exception as error:   # the SDK raises several error types; retry only transient ones
                if attempt == attempts - 1 or not any(code in str(error) for code in RETRYABLE):
                    raise
                print(f"{self.key}: retry {attempt + 1} after {str(error)[:160]}", file=sys.stderr, flush=True)
                time.sleep(min(60, 2 ** attempt * 2))
        raise AssertionError("unreachable")


def _thinking_config(spec: dict, types):
    if "thinking_budget" in spec:
        return types.ThinkingConfig(thinking_budget=int(spec["thinking_budget"]))
    if "thinking_level" in spec:
        return types.ThinkingConfig(thinking_level=spec["thinking_level"].upper())
    return None


MAX_SIDE = 2048   # Vertex rejects inline images over ~20 MB with a bare 400 INVALID_ARGUMENT


def _jpeg(image: Image.Image) -> bytes:
    image = image.convert("RGB")
    if max(image.size) > MAX_SIDE:
        image = image.copy()
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()
