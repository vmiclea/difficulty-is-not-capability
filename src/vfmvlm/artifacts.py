"""On-disk layout of intermediate results, shared by every script.

outputs/
  embeddings/<encoder>/<dataset>/<split>.npz      frozen features; <encoder> = "<vfm>@<size>"
  stage0/<stage0>/<dataset>/<split>.npz           class probabilities; <stage0> = "<encoder>-<head>[-s<seed>]"
  checkpoints/<stage0>/<dataset>.pt               trainable weights of fine-tuned stage-0 models
  vlm/<vlm>/<dataset>/<split>_<mode>.jsonl        one VLM answer per line (resumable)
  reports/                                        evaluation summaries
"""

import json
from pathlib import Path

import numpy as np

from vfmvlm.config import OUTPUT_DIR


def embeddings_path(encoder: str, dataset: str, split: str, root: Path = OUTPUT_DIR) -> Path:
    """encoder is a tag such as "dinov2_vitb14@518" (see vfm.encoder_tag)."""
    return root / "embeddings" / encoder / dataset / f"{split}.npz"


def stage0_path(stage0: str, dataset: str, split: str, root: Path = OUTPUT_DIR) -> Path:
    """stage0 names an encoder + head combination, e.g. "dinov2_vitb14@518-mlp"."""
    return root / "stage0" / stage0 / dataset / f"{split}.npz"


def checkpoint_path(stage0: str, dataset: str, root: Path = OUTPUT_DIR) -> Path:
    return root / "checkpoints" / stage0 / f"{dataset}.pt"


def vlm_mode(
    stage0: str | None = None, k: int = 3, retrieval: str = "none", n_refs: int = 2,
    retrieval_encoder: str | None = None, prompt_style: str = "minimal", reasoning: str = "none",
) -> str:
    """Name of a VLM decision configuration; one JSONL cache file exists per configuration.

    "direct" (all classes) or "top<k>-<stage0>" (candidates), plus "+knn<n>-<encoder>" or
    "+classaware-<encoder>" when labelled reference images are retrieved, plus "+cot" for the
    chain-of-thought prompt.
    """
    mode = "direct" if stage0 is None else f"top{k}-{stage0}"
    if retrieval == "knn":
        mode += f"+knn{n_refs}-{retrieval_encoder}"
    elif retrieval == "class_aware":
        mode += f"+classaware-{retrieval_encoder}"
    if prompt_style != "minimal":
        mode += f"+{prompt_style}"
    if reasoning != "none":
        mode += f"+{reasoning}"
    return mode


def vlm_path(vlm: str, dataset: str, split: str, mode: str, root: Path = OUTPUT_DIR) -> Path:
    """mode is "direct" or e.g. "top3-dinov2_vitb14@518-mlp" (candidates depend on the stage-0 model)."""
    return root / "vlm" / vlm / dataset / f"{split}_{mode}.jsonl"


def reports_dir(root: Path = OUTPUT_DIR) -> Path:
    return root / "reports"


def save_arrays(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the script that produces it first.")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def read_jsonl(path: Path) -> list[dict]:
    """Read all complete rows, stopping at the first malformed line."""
    if not path.is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return rows


def resume_jsonl(path: Path) -> list[dict]:
    """Return completed rows and cut the file back to them before new rows are appended.

    A Colab disconnect can leave a truncated last line; appending after it would bury
    the corruption in the middle of the file.
    """
    rows = read_jsonl(path)
    if path.is_file():
        with open(path, "w", encoding="utf-8") as file:
            file.writelines(json.dumps(row) + "\n" for row in rows)
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")
        file.flush()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the script that produces it first.")
    return json.loads(path.read_text(encoding="utf-8"))
