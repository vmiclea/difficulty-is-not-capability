"""Model registry: build the configured VFMs and VLMs by key."""

from vfmvlm.config import load_config
from vfmvlm.vfm import VisualEncoder
from vfmvlm.vlm import VisionLanguageModel


def list_vfms(config: dict | None = None, roles: tuple[str, ...] | None = None) -> list[str]:
    """Configured encoder keys, optionally restricted to roles such as ("baseline", "image_text")."""
    vfms = (config or load_config("models"))["vfms"]
    return [key for key, spec in vfms.items() if roles is None or spec["role"] in roles]


def list_vlms(config: dict | None = None) -> list[str]:
    return list((config or load_config("models"))["vlms"])


def load_vfm(
    key: str, config: dict | None = None, load_weights: bool = True, image_size: int | None = None
) -> VisualEncoder:
    """Load one encoder; image_size overrides the configured resolution."""
    config = config or load_config("models")
    if key not in config["vfms"]:
        raise KeyError(f"Unknown VFM {key!r}; configured: {list(config['vfms'])}")
    encoder = VisualEncoder(key, config["vfms"][key], image_size=image_size)
    return encoder.load() if load_weights else encoder


def load_vlm(key: str, config: dict | None = None, load_weights: bool = True) -> VisionLanguageModel:
    """Load one VLM. Only one fits comfortably on a 40 GB GPU at a time; call unload() before the next."""
    config = config or load_config("models")
    if key not in config["vlms"]:
        raise KeyError(f"Unknown VLM {key!r}; configured: {list(config['vlms'])}")
    spec = config["vlms"][key]
    if spec.get("backend") == "gemini":
        from vfmvlm.api_vlm import GeminiVLM

        vlm = GeminiVLM(key, spec, config["vlm_defaults"])
    else:
        vlm = VisionLanguageModel(key, spec, config["vlm_defaults"])
    return vlm.load() if load_weights else vlm
