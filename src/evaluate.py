"""Task 5: Model evaluation — accuracy, loss, per-class P/R/F1, confusion matrix,
error analysis, optional TTA, and dual-project W&B logging."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import (
    CLASS_DISPLAY_NAMES,
    GROUP_NAME1,
    GROUP_NAME2,
    WANDB_ENTITY,
    WANDB_PROJECTS,
    make_wandb_run_name,
)
from src.dataset import build_eval_transform
from src.model import ClothingEnsembleNet, build_model
from src.train import _predict_probs_tta
from src.utils import assert_parameter_budget, count_parameters, get_device


def plot_confusion_matrices(
    cm: np.ndarray,
    display_labels: list[str],
    split: str,
    save_path: Path,
    accuracy: float | None = None,
) -> None:
    """Plot raw counts and row-normalized (%) confusion matrices side by side."""
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    acc_str = f" — Acc: {accuracy * 100:.2f}%" if accuracy is not None else ""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)

    for ax, matrix, fmt, title in [
        (axes[0], cm, "d", f"Confusion Matrix — {split.upper()} (Counts){acc_str}"),
        (axes[1], cm_norm, ".1f", f"Confusion Matrix — {split.upper()} (Row %)"),
    ]:
        im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            xticks=np.arange(len(display_labels)),
            yticks=np.arange(len(display_labels)),
            xticklabels=display_labels,
            yticklabels=display_labels,
            xlabel="Predicted Label",
            ylabel="True Label",
            title=title,
        )
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

        thresh = matrix.max() / 2.0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                text = f"{val:{fmt}}%" if fmt != "d" else f"{int(val)}"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if val > thresh else "black",
                )

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_misclassified_grid(
    misclassified: list[dict],
    display_labels: list[str],
    split: str,
    save_path: Path,
    max_images: int = 12,
) -> None:
    """Visualize the highest-confidence misclassified images for error analysis."""
    if not misclassified:
        print("No misclassified images to plot!")
        return

    ordered = sorted(misclassified, key=lambda x: x["confidence"], reverse=True)[:max_images]
    cols = 4
    rows = math.ceil(len(ordered) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.2), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, item in zip(axes_flat, ordered):
        with Image.open(item["path"]) as im:
            ax.imshow(im.convert("RGB"))
        true_lbl = display_labels[item["true"]]
        pred_lbl = display_labels[item["pred"]]
        conf = item["confidence"] * 100.0
        fname = Path(item["path"]).name
        ax.set_title(
            f"True: {true_lbl}\nPred: {pred_lbl} ({conf:.1f}%)\n[{fname}]",
            fontsize=8.5,
            color="#b91c1c",
        )

    fig.suptitle(
        f"Top Misclassified Images ({split.upper()} split — {len(misclassified)} total errors)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Load a single model or ClothingEnsembleNet from a saved checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    classes: list[str] = ckpt["classes"]

    if cfg.get("model_name") == "ensemble":
        submodels = [
            build_model(
                model_name=spec["model_name"],
                num_classes=len(classes),
                dropout=spec.get("dropout", 0.35),
            )
            for spec in cfg["submodels"]
        ]
        model: nn.Module = ClothingEnsembleNet(
            submodels=submodels,
            weights=cfg.get("weights"),
            mode=cfg.get("ensemble_mode", "prob"),
        ).to(device)
        assert_parameter_budget(model)
    else:
        model = build_model(
            model_name=cfg["model_name"],
            num_classes=len(classes),
            dropout=cfg.get("dropout", 0.35),
            use_se=cfg.get("use_se", True),
        ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    data_dir: Path,
    split: str = "val",
    output_dir: Path | None = None,
    batch_size: int = 32,
    num_workers: int = 2,
    tta_views: int = 1,
    use_wandb: bool = False,
    wandb_projects: tuple[str, ...] = WANDB_PROJECTS,
) -> dict:
    """Evaluate a saved checkpoint on val or test and produce all Task 5 artifacts."""
    device = get_device()
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device)
    cfg = ckpt["config"]
    classes: list[str] = ckpt["classes"]
    mean = tuple(ckpt["mean"])
    std = tuple(ckpt["std"])
    param_count = count_parameters(model)
    display_labels = [CLASS_DISPLAY_NAMES.get(c, c) for c in classes]

    eval_tf = build_eval_transform(
        image_size=cfg["image_size"],
        mean=mean,
        std=std,
        resize_mode=cfg["resize_mode"],
        pre_resized=False,
    )
    dataset = datasets.ImageFolder(root=data_dir / split, transform=eval_tf)
    if dataset.classes != classes:
        raise ValueError(f"Class mismatch: checkpoint={classes}, split={dataset.classes}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_preds: list[int] = []
    all_targets: list[int] = []
    all_confs: list[float] = []
    loss_sum = 0.0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)

        if tta_views <= 1:
            logits = model(images)
            loss = F.cross_entropy(logits, labels_dev)
            probs = F.softmax(logits, dim=1)
        else:
            probs = _predict_probs_tta(model, images, tta_views=tta_views)
            loss = F.nll_loss(torch.log(probs.clamp(min=1e-7)), labels_dev)

        confs, preds = probs.max(dim=1)
        loss_sum += loss.item() * labels.size(0)
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(labels.tolist())
        all_confs.extend(confs.cpu().tolist())

    avg_loss = loss_sum / total
    acc = float(accuracy_score(all_targets, all_preds))
    report_str = classification_report(
        all_targets, all_preds, target_names=display_labels, digits=4
    )
    report_dict = classification_report(
        all_targets, all_preds, target_names=display_labels, output_dict=True
    )
    cm = confusion_matrix(all_targets, all_preds)

    misclassified: list[dict] = []
    for idx, (target, pred, conf) in enumerate(zip(all_targets, all_preds, all_confs)):
        if target != pred:
            img_path, _ = dataset.samples[idx]
            misclassified.append({
                "path": str(img_path),
                "true": target,
                "pred": pred,
                "confidence": float(conf),
            })

    out_dir = output_dir or (checkpoint_path.parent / f"eval_{split}_tta{tta_views}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cm_path = out_dir / f"confusion_matrix_{split}.png"
    misc_path = out_dir / f"misclassified_{split}.png"
    metrics_path = out_dir / f"metrics_{split}.json"

    plot_confusion_matrices(cm, display_labels, split=split, save_path=cm_path, accuracy=acc)
    plot_misclassified_grid(misclassified, display_labels, split=split, save_path=misc_path)

    metrics = {
        "split": split,
        "tta_views": tta_views,
        "checkpoint": str(checkpoint_path),
        "model_name": cfg["model_name"],
        "param_count": param_count,
        "loss": round(avg_loss, 4),
        "overall_accuracy": round(acc, 4),
        "macro_f1": round(report_dict["macro avg"]["f1-score"], 4),
        "num_samples": len(all_targets),
        "num_errors": len(misclassified),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "classes": display_labels,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n=== Evaluation on {split.upper()} (TTA={tta_views}, {checkpoint_path.name}) ===")
    print(f"Model:            {cfg['model_name']} ({param_count:,} / 800,000 params)")
    print(f"Loss:             {avg_loss:.4f}")
    print(f"Overall Accuracy: {acc * 100:.2f}% ({len(all_targets) - len(misclassified)}/{len(all_targets)})")
    print(f"Macro F1:         {report_dict['macro avg']['f1-score'] * 100:.2f}%")
    print("\nPer-class Precision / Recall / F1:")
    print(report_str)
    print(f"Saved plots & metrics to {out_dir}")

    if use_wandb:
        import wandb

        run_name = make_wandb_run_name(GROUP_NAME1, GROUP_NAME2, tag=f"eval_{split}")
        for project in wandb_projects:
            with wandb.init(
                entity=WANDB_ENTITY,
                project=project,
                name=run_name,
                config={
                    **cfg,
                    "eval_split": split,
                    "tta_views": tta_views,
                    "source_run": ckpt.get("run_name"),
                    "param_count": param_count,
                },
                job_type=f"eval_{split}",
                reinit="finish_previous",
            ) as run:
                log_payload = {
                    f"{split}/loss": avg_loss,
                    f"{split}/accuracy": acc,
                    f"{split}/macro_f1": report_dict["macro avg"]["f1-score"],
                    f"{split}/confusion_matrix": wandb.Image(str(cm_path)),
                }
                if misc_path.is_file():
                    log_payload[f"{split}/misclassified"] = wandb.Image(str(misc_path))
                for lbl in display_labels:
                    key = lbl.lower().replace("-", "_")
                    log_payload[f"{split}/f1_{key}"] = report_dict[lbl]["f1-score"]
                run.log(log_payload)
                run.summary[f"{split}_acc"] = acc
                run.summary[f"{split}_loss"] = avg_loss
                run.summary[f"{split}_macro_f1"] = report_dict["macro avg"]["f1-score"]

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained CNN checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint .pt")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tta-views", type=int, default=1, choices=(1, 2, 4))
    parser.add_argument("--use-wandb", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint.resolve(),
        data_dir=args.data_dir.resolve(),
        split=args.split,
        output_dir=args.output_dir.resolve() if args.output_dir else None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tta_views=args.tta_views,
        use_wandb=args.use_wandb,
    )
