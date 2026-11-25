r"""Deferral-aware training, step 1: does the head's training loss trade standalone accuracy for deferral value?

Same head for every loss on frozen, L2-normalised encoder features: Linear(D -> 512) -> GELU -> classifier.
  ce        softmax cross-entropy (linear classifier with bias)
  ls        cross-entropy with label smoothing 0.1
  focal     focal loss, gamma 2
  cos       normalised softmax: s * cos(theta), s = 16
  arcface   additive angular margin, s = 32, m = 0.3 (inference logits s * cos(theta), no margin)
  cosface   additive cosine margin, s = 30, m = 0.25
Early stopping on validation accuracy. Probabilities are the softmax of the inference logits (raw), plus a
temperature fitted on validation (the standard calibration fix; it changes ECE but not the ranking).

Reported per loss on the full test split (EXPERIMENTS.md, 8 Oct): accuracy, top-3 recall, ECE raw / temperature
scaled, AUROC of top-1 probability for "head is right" (misclassification detection), and the share of test
images a perfect top-3 adjudicator could fix (top-1 wrong, true class in top-3) = headroom for a VLM.
Each head is saved as a stage-0 model "<encoder>-<loss>-s<seed>" for run_vlm.py / reasoning_curve.py.

Usage:
    python scripts/loss_sweep.py --encoder siglip2_so400m16@384 \
        --datasets fgvc_aircraft cub200 stanford_cars finegrainocr
"""

import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from vfmvlm.artifacts import embeddings_path, load_arrays, reports_dir, save_arrays, stage0_path, write_json
from vfmvlm.metrics import expected_calibration_error

LOSSES = ("ce", "ls", "focal", "cos", "arcface", "cosface")


class Head(nn.Module):
    def __init__(self, dim: int, classes: int, loss: str):
        super().__init__()
        self.loss = loss
        self.proj = nn.Sequential(nn.Linear(dim, 512), nn.GELU())
        self.weight = nn.Parameter(torch.randn(classes, 512) * 0.01)
        self.bias = nn.Parameter(torch.zeros(classes)) if loss in ("ce", "ls", "focal") else None
        self.s = {"cos": 16.0, "arcface": 32.0, "cosface": 30.0}.get(loss, 1.0)

    def cosine(self, x):
        return F.normalize(self.proj(x), dim=1) @ F.normalize(self.weight, dim=1).T

    def logits(self, x):
        """Inference logits (no margin)."""
        if self.bias is not None:
            return self.proj(x) @ self.weight.T + self.bias
        return self.s * self.cosine(x)

    def train_loss(self, x, y):
        if self.loss in ("ce", "ls", "focal"):
            z = self.logits(x)
            if self.loss == "focal":
                logp = F.log_softmax(z, dim=1).gather(1, y[:, None]).squeeze(1)
                return (-(1 - logp.exp()) ** 2 * logp).mean()
            return F.cross_entropy(z, y, label_smoothing=0.1 if self.loss == "ls" else 0.0)
        cos = self.cosine(x).clamp(-1 + 1e-7, 1 - 1e-7)
        onehot = F.one_hot(y, cos.shape[1]).bool()
        if self.loss == "arcface":
            target = torch.cos(torch.acos(cos) + 0.3)
        elif self.loss == "cosface":
            target = cos - 0.25
        else:
            target = cos
        return F.cross_entropy(self.s * torch.where(onehot, target, cos), y)


def fit(loss: str, data: dict, seed: int, epochs: int = 60, patience: int = 8) -> Head:
    torch.manual_seed(seed)
    xtr, ytr = data["train"]
    head = Head(xtr.shape[1], int(ytr.max()) + 1, loss)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            head.train_loss(xtr[idx], ytr[idx]).backward()
            opt.step()
        acc = evaluate_acc(head, *data["val"])
        if acc > best:
            best, best_state, stale = acc, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    head.load_state_dict(best_state)
    return head


@torch.no_grad()
def logits_of(head, x):
    head.eval()
    return head.logits(x)


def evaluate_acc(head, x, y) -> float:
    return float((logits_of(head, x).argmax(1) == y).float().mean())


def fit_temperature(z: torch.Tensor, y: torch.Tensor) -> float:
    grid = np.exp(np.linspace(math.log(0.05), math.log(20), 80))
    return float(min(grid, key=lambda t: float(F.cross_entropy(z / t, y))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", default="siglip2_so400m16@384")
    parser.add_argument("--datasets", nargs="+", default=["fgvc_aircraft", "cub200", "stanford_cars"])
    parser.add_argument("--losses", nargs="+", default=list(LOSSES), choices=LOSSES)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = {}
    for name in args.datasets:
        arrays = {s: load_arrays(embeddings_path(args.encoder, name, s)) for s in ("train", "val", "test")}
        data = {s: (F.normalize(torch.tensor(a["embeddings"], dtype=torch.float32), dim=1),
                    torch.tensor(a["labels"], dtype=torch.long)) for s, a in arrays.items()}
        print(f"\n== {name} ({args.encoder}): train {len(data['train'][1])}, test {len(data['test'][1])}")
        print(f"  {'loss':<9} {'acc':>6} {'top3':>6} {'ECE':>6} {'ECE-TS':>7} {'AUROC':>6} {'headroom':>9} {'T':>6}")
        report[name] = {}
        for loss in args.losses:
            head = fit(loss, data, args.seed)
            zval, yval = logits_of(head, data["val"][0]), data["val"][1]
            temp = fit_temperature(zval, yval)
            out = {}
            for split in ("val", "test"):
                z = logits_of(head, data[split][0])
                out[split] = {"raw": torch.softmax(z, 1).numpy(), "ts": torch.softmax(z / temp, 1).numpy()}
            y = data["test"][1].numpy()
            p = out["test"]["raw"]
            top1, top3 = p.argmax(1), np.argsort(-p, 1)[:, :3]
            right = top1 == y
            in3 = np.array([label in row for label, row in zip(y, top3, strict=True)])
            row = {"accuracy": float(right.mean()), "top3_recall": float(in3.mean()),
                   "ece_raw": expected_calibration_error(p, y),
                   "ece_ts": expected_calibration_error(out["test"]["ts"], y),
                   "auroc_correct": float(roc_auc_score(right, p.max(1))) if 0 < right.mean() < 1 else None,
                   "headroom_top3": float((~right & in3).mean()), "temperature": temp}
            report[name][loss] = row
            print(f"  {loss:<9} {100 * row['accuracy']:6.1f} {100 * row['top3_recall']:6.1f} "
                  f"{100 * row['ece_raw']:6.1f} {100 * row['ece_ts']:7.1f} {row['auroc_correct']:6.3f} "
                  f"{100 * row['headroom_top3']:9.1f} {temp:6.2f}")
            # Saved with temperature-scaled probabilities: deferral uses the best-calibrated version of each head.
            stage0 = f"{args.encoder}-{loss}-s{args.seed}"
            for split in ("val", "test"):
                a = arrays[split]
                save_arrays(stage0_path(stage0, name, split), probs=out[split]["ts"].astype(np.float32),
                            probs_raw=out[split]["raw"].astype(np.float32), labels=a["labels"], ids=a["ids"],
                            classes=a["classes"])
    write_json(reports_dir() / f"loss_sweep_{args.encoder}.json", report)


if __name__ == "__main__":
    main()
