"""Task 4: Model training with early stopping on validation loss and W&B tracking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.config import (
    GROUP_NAME1,
    GROUP_NAME2,
    TrainConfig,
    make_wandb_run_name,
)
from src.dataset import create_dataloaders
from src.model import build_model
from src.utils import count_parameters, get_device, init_wandb_run, seed_everything


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> tuple[float, float]:
    """Run one training epoch and return (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    amp_enabled = use_amp and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_loss_acc(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate average loss and accuracy without updating gradients."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


def plot_training_curves(history: dict[str, list[float]], best_epoch: int, save_path: Path) -> None:
    """Save side-by-side loss and accuracy learning curves."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    # Loss curve
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.35)

    # Accuracy curve
    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc", linewidth=2)
    axes[1].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def run_training(cfg: TrainConfig) -> Path:
    """Full training pipeline returning the path to the best saved checkpoint."""
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    device = get_device()

    run_name = make_wandb_run_name(cfg.name1, cfg.name2, tag=cfg.run_tag)
    run_dir = cfg.resolved_output_dir() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    data = create_dataloaders(
        data_dir=cfg.resolved_data_dir(),
        image_size=cfg.image_size,
        resize_mode=cfg.resize_mode,
        aug_strength=cfg.aug_strength,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
        stats_cache_path=cfg.resolved_output_dir() / "train_stats.json",
    )
    classes = data["classes"]
    mean = data["mean"]
    std = data["std"]

    model = build_model(
        model_name=cfg.model_name,
        num_classes=len(classes),
        dropout=cfg.dropout,
        use_se=cfg.use_se,
    ).to(device)
    param_count = count_parameters(model)

    print(f"Run name:    {run_name}")
    print(f"Device:      {device}")
    print(f"Model:       {cfg.model_name} ({param_count:,} / 800,000 params)")
    print(f"Classes:     {classes}")
    print(f"Train stats: mean={mean}, std={std}")
    print(f"Output dir:  {run_dir}\n")

    # Training loss can use label smoothing; validation loss is unsmoothed CrossEntropy
    # so early stopping and cross-run val_loss comparisons stay strictly comparable.
    train_criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01
        )
    elif cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4
        )
    else:
        raise ValueError(f"Unknown scheduler: {cfg.scheduler!r}")

    scaler = torch.amp.GradScaler(device="cuda", enabled=(cfg.use_amp and device.type == "cuda"))

    wandb_cfg = {
        **cfg.to_dict(),
        "param_count": param_count,
        "train_mean": list(mean),
        "train_std": list(std),
        "classes": classes,
        "device": str(device),
    }
    wandb_run = init_wandb_run(
        enabled=cfg.use_wandb,
        entity=cfg.wandb_entity,
        project=cfg.wandb_project,
        run_name=run_name,
        config=wandb_cfg,
        job_type="train",
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improve = 0
    best_ckpt_path = run_dir / "best_model.pt"

    try:
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.perf_counter()
            train_loss, train_acc = train_one_epoch(
                model=model,
                loader=data["train"],
                criterion=train_criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=cfg.use_amp,
                grad_clip=cfg.grad_clip,
            )
            val_loss, val_acc = evaluate_loss_acc(
                model=model,
                loader=data["val"],
                criterion=val_criterion,
                device=device,
            )
            current_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.perf_counter() - t0

            if cfg.scheduler == "cosine":
                scheduler.step()
            else:
                scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["lr"].append(current_lr)

            improved = val_loss < (best_val_loss - cfg.min_delta)
            if improved:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_epoch = epoch
                epochs_without_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": cfg.to_dict(),
                        "classes": classes,
                        "mean": mean,
                        "std": std,
                        "param_count": param_count,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "best_val_acc": best_val_acc,
                        "run_name": run_name,
                    },
                    best_ckpt_path,
                )
            else:
                epochs_without_improve += 1

            marker = " *" if improved else ""
            print(
                f"Epoch {epoch:03d}/{cfg.epochs:03d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc*100:5.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:5.2f}% | "
                f"lr={current_lr:.2e} ({elapsed:.1f}s){marker}"
            )

            if wandb_run is not None:
                wandb_run.log(
                    {
                        "epoch": epoch,
                        "train/loss": train_loss,
                        "train/acc": train_acc,
                        "val/loss": val_loss,
                        "val/acc": val_acc,
                        "lr": current_lr,
                    },
                    step=epoch,
                )

            if epochs_without_improve >= cfg.patience:
                print(
                    f"\nEarly stopping triggered at epoch {epoch} "
                    f"(no val_loss improvement for {cfg.patience} epochs). "
                    f"Best epoch: {best_epoch} (val_loss={best_val_loss:.4f}, "
                    f"val_acc={best_val_acc*100:.2f}%)."
                )
                break

        # Save learning curves and training history
        curves_path = run_dir / "training_curves.png"
        plot_training_curves(history, best_epoch=best_epoch, save_path=curves_path)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        print(
            f"\nFinished! Best val_loss={best_val_loss:.4f}, "
            f"best val_acc={best_val_acc*100:.2f}% at epoch {best_epoch}."
        )
        print(f"Best checkpoint: {best_ckpt_path}")

        if wandb_run is not None:
            import wandb

            wandb_run.summary["best_epoch"] = best_epoch
            wandb_run.summary["best_val_loss"] = best_val_loss
            wandb_run.summary["best_val_acc"] = best_val_acc
            wandb_run.summary["param_count"] = param_count
            wandb_run.log({"plots/training_curves": wandb.Image(str(curves_path))})
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    return best_ckpt_path


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a from-scratch CNN (<= 800k params).")
    parser.add_argument("--data-dir", type=str, default=".")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--resize-mode", choices=("pad", "crop"), default="pad")
    parser.add_argument("--aug-strength", choices=("none", "standard", "strong"), default="standard")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--model", dest="model_name", choices=("baseline_cnn", "mini_resnet"), default="baseline_cnn")
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--no-se", action="store_true", help="Disable SE blocks in mini_resnet")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=("cosine", "plateau"), default="cosine")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--name1", type=str, default=GROUP_NAME1)
    parser.add_argument("--name2", type=str, default=GROUP_NAME2)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    return TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        image_size=args.image_size,
        resize_mode=args.resize_mode,
        aug_strength=args.aug_strength,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        model_name=args.model_name,
        dropout=args.dropout,
        use_se=not args.no_se,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        scheduler=args.scheduler,
        grad_clip=args.grad_clip,
        use_amp=not args.no_amp,
        patience=args.patience,
        name1=args.name1,
        name2=args.name2,
        run_tag=args.run_tag,
        use_wandb=not args.no_wandb,
    )


if __name__ == "__main__":
    cfg = parse_args()
    run_training(cfg)
