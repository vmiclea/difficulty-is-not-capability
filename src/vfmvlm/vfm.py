"""Visual foundation model wrapper: DINOv2, DINOv3, SigLIP 2 and CLIP behind one interface."""

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

from vfmvlm.utils import free_gpu_memory, get_device

POOLINGS = ("cls", "cls_patchmean")
# Families whose checkpoints carry a text tower; only their vision tower is kept.
IMAGE_TEXT_FAMILIES = ("siglip", "clip")
# Modules applied after the transformer blocks; they are trained whenever any block is.
POST_BLOCK_MODULES = ("layernorm", "norm", "post_layernorm", "head")


def encoder_tag(key: str, image_size: int) -> str:
    """Name under which results of an encoder at a given resolution are stored, e.g. "dinov2_vitb14@518"."""
    return f"{key}@{image_size}"


def parse_encoder_tag(tag: str) -> tuple[str, int]:
    key, _, size = tag.partition("@")
    if not size.isdigit():
        raise ValueError(f"Encoder tag must look like '<vfm>@<image_size>', got {tag!r}")
    return key, int(size)


class VisualEncoder:
    """Image encoder that maps PIL images to global embeddings.

    Preprocessing is defined in configs/models.yaml rather than taken from the Hugging Face
    image processors, so that the resolution is explicit and the DINOv2 baseline matches the
    pilot's square 518 px bilinear resize.
    """

    def __init__(self, key: str, spec: dict, image_size: int | None = None, device: torch.device | None = None):
        self.key = key
        self.spec = spec
        self.family = spec["family"]
        self.image_size = int(image_size or spec["image_size"])
        if self.image_size % int(spec["patch_size"]) != 0:
            raise ValueError(f"{key}: image_size {self.image_size} is not a multiple of patch_size")
        # Learned position embeddings must be resized when running away from the native resolution.
        self.interpolate = "native_size" in spec and self.image_size != int(spec["native_size"])
        self.device = device or get_device()
        self.model = None
        self.interpolation = transforms.InterpolationMode[spec.get("interpolation", "bicubic").upper()]
        self.normalize = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size), interpolation=self.interpolation),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec["mean"], std=spec["std"]),
        ])

    @property
    def tag(self) -> str:
        return encoder_tag(self.key, self.image_size)

    def load(self) -> "VisualEncoder":
        model = AutoModel.from_pretrained(self.spec["hf_id"])
        if self.family in IMAGE_TEXT_FAMILIES:
            model = model.vision_model
        self.model = model.to(self.device).eval()
        return self

    def unload(self) -> None:
        self.model = None
        free_gpu_memory()

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def preprocess(self, images: list[Image.Image]) -> torch.Tensor:
        return torch.stack([self.normalize(image.convert("RGB")) for image in images])

    def features(self, pixel_values: torch.Tensor, pooling: str = "cls") -> torch.Tensor:
        """Global embedding of a preprocessed batch, with gradients (used for fine-tuning)."""
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if self.family in IMAGE_TEXT_FAMILIES:
            # Attention-pooled (SigLIP) or post-norm CLS (CLIP) embedding before the text projection.
            outputs = self.model(pixel_values=pixel_values, interpolate_pos_encoding=self.interpolate)
            return outputs.pooler_output

        hidden = self.model(pixel_values=pixel_values).last_hidden_state
        features = hidden[:, 0]
        if pooling == "cls_patchmean":
            # DINOv3 places register tokens between CLS and the patch tokens.
            num_registers = getattr(self.model.config, "num_register_tokens", 0) or 0
            patches = hidden[:, 1 + num_registers:]
            features = torch.cat([features, patches.mean(dim=1)], dim=-1)
        return features

    @torch.inference_mode()
    def encode(self, images: list[Image.Image], pooling: str = "cls") -> torch.Tensor:
        """Return float32 embeddings of shape (N, D) on CPU, not L2-normalised."""
        if self.model is None:
            raise RuntimeError(f"{self.key}: call load() first")
        pixel_values = self.preprocess(images).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            features = self.features(pixel_values, pooling)
        return features.float().cpu()


def transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """The backbone's sequence of transformer blocks: its longest ModuleList."""
    lists = [module for module in model.modules() if isinstance(module, nn.ModuleList)]
    if not lists:
        raise ValueError(f"No ModuleList of transformer blocks found in {type(model).__name__}")
    return max(lists, key=len)


def unfreeze_last_blocks(model: nn.Module, num_blocks: int) -> int:
    """Freeze the backbone, then unfreeze its last num_blocks blocks and the modules after them.

    Returns the number of trainable backbone parameters.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False
    if num_blocks > 0:
        for block in transformer_blocks(model)[-num_blocks:]:
            block.requires_grad_(True)
        for name, module in model.named_children():
            if name in POST_BLOCK_MODULES:
                module.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
