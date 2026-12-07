"""Task 4: Model training with Model-EMA, Mixup, optional SAM, OneCycleLR,
early stopping on unsmoothed validation loss, and dual-project W&B logging."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    GROUP_NAME1,
    GROUP_NAME2,
    WANDB_ENTITY,
    WANDB_PROJECTS,
    make_wandb_run_name,
)
from src.dataset import create_dataloaders
from src.model import MODEL_REGISTRY, build_model
from src.utils import count_parameters, get_device, seed_everything


# ---------------------------------------------------------------------------
# Model EMA & Sharpness-Aware Minimization (SAM)
# ---------------------------------------------------------------------------

class ModelEMA:
    """Exponential Moving Average of model parameters & buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            v = msd[k]
            if ema_v.is_floating_point():
                ema_v.lerp_(v.detach(), 1.0 - d)
            else:
                ema_v.copy_(v)


def _disable_bn_running_stats(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.backup_momentum = m.momentum  # type: ignore[attr-defined]
            m.momentum = 0.0


def _enable_bn_running_stats(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.momentum = getattr(m, "backup_momentum", 0.1)


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (Foret et al., ICLR 2021) wrapping a base optimizer."""

    def __init__(
        self,
        params,
        base_optimizer_cls,
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs,
    ) -> None:
        assert rho >= 0.0, f"Invalid rho: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> bool:
        grad_norm = self._grad_norm()
        if not torch.isfinite(grad_norm) or grad_norm.item() == 0.0:
            if zero_grad:
                self.zero_grad(set_to_none=True)
            return False
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad(set_to_none=True)
        return True

    @torch.no_grad()
    def restore_weights(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.data = self.state[p]["old_p"]

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        self.restore_weights()
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def _grad_norm(self) -> torch.Tensor:
        shared_device = self.param_groups[0]["params"][0].device
        norms = [
            ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0, device=shared_device)
        return torch.norm(torch.stack(norms), p=2)


# ---------------------------------------------------------------------------
# Training & Evaluation helpers
# ---------------------------------------------------------------------------

def _amp_dtype(device: torch.device) -> torch.dtype:
    # Only use bfloat16 on GPUs with native hardware BF16 (Ampere/Ada sm>=8.0: L4, A100, H100).
    # On Turing (Tesla T4, sm_75), is_bf16_supported() returns True via slow emulation!
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step_per_batch: bool,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
    mixup_alpha: float = 0.25,
    mixup_prob: float = 0.5,
    ema_helper: ModelEMA | None = None,
    use_sam: bool = False,
) -> tuple[float, float]:
    """Run one training epoch and return (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0.0
    total = 0

    amp_dtype = _amp_dtype(device)
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = amp_enabled and amp_dtype == torch.float16

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        use_mixup = mixup_alpha > 0 and mixup_prob > 0 and (np.random.rand() < mixup_prob)
        if use_mixup:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(images.size(0), device=device)
            inputs = lam * images + (1.0 - lam) * images[perm]
        else:
            lam = 1.0
            perm = None
            inputs = images

        def compute_loss():
            logits = model(inputs)
            if use_mixup and perm is not None:
                loss = lam * criterion(logits, labels) + (1.0 - lam) * criterion(logits, labels[perm])
            else:
                loss = criterion(logits, labels)
            return logits, loss

        optimizer.zero_grad(set_to_none=True)

        if use_sam:
            assert isinstance(optimizer, SAM)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, loss = compute_loss()
            if use_scaler:
                # Pass 1: scale-invariant SAM perturbation (grad / ||grad|| cancels scalar factor)
                scaler.scale(loss).backward()
            else:
                loss.backward()
            perturbed = optimizer.first_step(zero_grad=True)

            if perturbed:
                _disable_bn_running_stats(model)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    _, loss2 = compute_loss()
                if use_scaler:
                    scaler.scale(loss2).backward()
                    scaler.unscale_(optimizer.base_optimizer)
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    _enable_bn_running_stats(model)
                    optimizer.restore_weights()
                    scaler.step(optimizer.base_optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                else:
                    loss2.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    _enable_bn_running_stats(model)
                    optimizer.second_step(zero_grad=True)
            else:
                if use_scaler:
                    scaler.update(max(scaler.get_scale() * 0.5, 1.0))
        else:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits, loss = compute_loss()
            if use_scaler:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

        if step_per_batch and scheduler is not None:
            scheduler.step()
        if ema_helper is not None:
            ema_helper.update(model)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.detach().argmax(dim=1)
        if use_mixup and perm is not None:
            correct += (lam * (preds == labels).float() + (1.0 - lam) * (preds == labels[perm]).float()).sum().item()
        else:
            correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_loss_acc(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    tta_views: int = 1,
) -> tuple[float, float]:
    """Evaluate average loss and accuracy (optionally with HFlip / multi-scale TTA)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if tta_views <= 1:
            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
        else:
            probs = _predict_probs_tta(model, images, tta_views=tta_views)
            log_probs = torch.log(probs.clamp(min=1e-7))
            loss = F.nll_loss(log_probs, labels)
            preds = probs.argmax(dim=1)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def _predict_probs_tta(model: nn.Module, images: torch.Tensor, tta_views: int = 2) -> torch.Tensor:
    """Average softmax probabilities across TTA views (0 extra parameters)."""
    views = [images]
    if tta_views >= 2:
        views.append(torch.flip(images, dims=[3]))
    if tta_views >= 4:
        # Mild 92% center crop resized back (slight zoom-in) + its horizontal flip
        _, _, h, w = images.shape
        ch, cw = int(h * 0.92), int(w * 0.92)
        top, left = (h - ch) // 2, (w - cw) // 2
        zoom = F.interpolate(
            images[:, :, top : top + ch, left : left + cw],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        views.append(zoom)
        views.append(torch.flip(zoom, dims=[3]))

    prob_sum = None
    for v in views[:tta_views]:
        p = F.softmax(model(v), dim=1)
        prob_sum = p if prob_sum is None else (prob_sum + p)
    return prob_sum / float(min(tta_views, len(views)))


def plot_training_curves(history: dict[str, list[float]], best_epoch: int, save_path: Path) -> None:
    """Save side-by-side loss and accuracy learning curves."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss (unsmoothed)", linewidth=2)
    axes[0].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.35)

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


def sync_history_to_wandb(
    *,
    projects: tuple[str, ...],
    entity: str,
    run_name: str,
    config: dict,
    history: dict[str, list[float]],
    summary: dict,
    images: dict[str, Path] | None = None,
    job_type: str = "train",
) -> None:
    """Log a completed training run (curves, summary, images) to one or more W&B projects."""
    import wandb

    for project in projects:
        with wandb.init(
            entity=entity,
            project=project,
            name=run_name,
            config=config,
            job_type=job_type,
            reinit="finish_previous",
        ) as run:
            n_epochs = len(history["train_loss"])
            for i in range(n_epochs):
                run.log(
                    {
                        "epoch": i + 1,
                        "train/loss": history["train_loss"][i],
                        "train/acc": history["train_acc"][i],
                        "val/loss": history["val_loss"][i],
                        "val/acc": history["val_acc"][i],
                        "lr": history["lr"][i],
                    },
                    step=i + 1,
                )
            for k, v in summary.items():
                run.summary[k] = v
            if images:
                payload = {k: wandb.Image(str(p)) for k, p in images.items() if p.is_file()}
                if payload:
                    run.log(payload)


def run_training(
    *,
    data_dir: Path,
    output_dir: Path,
    model_name: str = "fused_mbconv_net",
    image_size: int = 224,
    resize_mode: str = "pad_gray",
    aug_strength: str = "clothing_strong",
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    dropout: float = 0.35,
    epochs: int = 180,
    lr: float = 1.5e-3,
    weight_decay: float = 4e-2,
    label_smoothing: float = 0.08,
    mixup_alpha: float = 0.25,
    mixup_prob: float = 0.5,
    ema_decay: float = 0.992,
    use_sam: bool = False,
    sam_rho: float = 0.05,
    scheduler_name: str = "onecycle",
    grad_clip: float = 1.0,
    use_amp: bool = True,
    patience: int = 40,
    min_delta: float = 1e-4,
    use_wandb: bool = False,
    wandb_projects: tuple[str, ...] = WANDB_PROJECTS,
    run_tag: str | None = None,
    cache_in_ram: bool = True,
    data_bundle: dict | None = None,
) -> dict:
    """Full training pipeline returning summary dict & best checkpoint paths."""
    seed_everything(seed, deterministic=False)
    torch.backends.cudnn.benchmark = True
    device = get_device()

    run_name = make_wandb_run_name(GROUP_NAME1, GROUP_NAME2, tag=run_tag or model_name)
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    data = data_bundle or create_dataloaders(
        data_dir=data_dir,
        image_size=image_size,
        resize_mode=resize_mode,
        aug_strength=aug_strength,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        cache_in_ram=cache_in_ram,
    )
    classes = data["classes"]
    mean = data["mean"]
    std = data["std"]

    model = build_model(model_name=model_name, num_classes=len(classes), dropout=dropout).to(device)
    param_count = count_parameters(model)
    ema_helper = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()  # strictly unsmoothed for early stopping & fair comparison

    if use_sam:
        optimizer = SAM(
            model.parameters(),
            torch.optim.AdamW,
            rho=sam_rho,
            lr=lr,
            weight_decay=weight_decay,
        )
        sched_opt = optimizer.base_optimizer
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched_opt = optimizer

    step_per_batch = False
    if scheduler_name == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            sched_opt,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=len(data["train"]),
            pct_start=0.1,
            div_factor=15,
            final_div_factor=200,
        )
        step_per_batch = True
    elif scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            sched_opt, T_max=epochs, eta_min=lr * 0.01
        )
    elif scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            sched_opt, mode="min", factor=0.5, patience=6
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name!r}")

    scaler = torch.amp.GradScaler(
        device="cuda", enabled=(use_amp and device.type == "cuda" and _amp_dtype(device) == torch.float16)
    )

    cfg_dict = {
        "model_name": model_name,
        "param_count": param_count,
        "image_size": image_size,
        "resize_mode": resize_mode,
        "aug_strength": aug_strength,
        "batch_size": batch_size,
        "seed": seed,
        "dropout": dropout,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "mixup_alpha": mixup_alpha,
        "mixup_prob": mixup_prob,
        "ema_decay": ema_decay,
        "use_sam": use_sam,
        "sam_rho": sam_rho,
        "scheduler": scheduler_name,
        "patience": patience,
        "mean": list(mean),
        "std": list(std),
        "classes": classes,
    }

    print(f"=== Run: {run_name} ===")
    print(f"Model: {model_name} ({param_count:,} / 800,000 params) | Device: {device}")
    print(f"Img: {image_size} ({resize_mode}) | Aug: {aug_strength} | SAM: {use_sam} | EMA: {ema_decay}")

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }
    best_val_loss = float("inf")
    best_val_loss_acc = 0.0
    best_loss_epoch = 0
    best_val_acc = 0.0
    best_acc_loss = float("inf")
    best_acc_epoch = 0
    epochs_no_improve = 0

    best_loss_ckpt = run_dir / "best_val_loss.pt"
    best_acc_ckpt = run_dir / "best_val_acc.pt"

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model=model,
            loader=data["train"],
            criterion=train_criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            step_per_batch=step_per_batch,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip=grad_clip,
            mixup_alpha=mixup_alpha,
            mixup_prob=mixup_prob,
            ema_helper=ema_helper,
            use_sam=use_sam,
        )

        eval_net = ema_helper.ema if ema_helper is not None else model
        va_loss, va_acc = evaluate_loss_acc(eval_net, data["val"], val_criterion, device)
        current_lr = sched_opt.param_groups[0]["lr"]

        if not step_per_batch:
            if scheduler_name == "plateau":
                scheduler.step(va_loss)
            else:
                scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(current_lr)

        improved_loss = va_loss < (best_val_loss - min_delta)
        improved_acc = va_acc > best_val_acc or (va_acc == best_val_acc and va_loss < best_acc_loss)

        def _ckpt_payload(ep: int, vl: float, va: float) -> dict:
            return {
                "model_state_dict": eval_net.state_dict(),
                "config": cfg_dict,
                "classes": classes,
                "mean": mean,
                "std": std,
                "param_count": param_count,
                "best_epoch": ep,
                "best_val_loss": vl,
                "best_val_acc": va,
                "run_name": run_name,
            }

        if improved_loss:
            best_val_loss = va_loss
            best_val_loss_acc = va_acc
            best_loss_epoch = epoch
            epochs_no_improve = 0
            torch.save(_ckpt_payload(epoch, va_loss, va_acc), best_loss_ckpt)
        else:
            epochs_no_improve += 1

        if improved_acc:
            best_val_acc = va_acc
            best_acc_loss = va_loss
            best_acc_epoch = epoch
            torch.save(_ckpt_payload(epoch, va_loss, va_acc), best_acc_ckpt)

        if epoch == 1 or epoch % 10 == 0 or improved_loss or improved_acc:
            mark = ("*L" if improved_loss else "") + ("*A" if improved_acc else "")
            el = time.perf_counter() - t_start
            print(
                f"Ep {epoch:03d}/{epochs:03d} ({el:5.1f}s) | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.1f}% | "
                f"val_loss={va_loss:.4f} val_acc={va_acc*100:5.2f}% | "
                f"lr={current_lr:.1e} {mark}",
                flush=True,
            )

        # Early stopping strictly on validation loss (Task 4 requirement)
        if patience > 0 and epochs_no_improve >= patience and epoch >= int(epochs * 0.45):
            print(
                f"Early stopping at epoch {epoch} (no val_loss improvement for {patience} epochs). "
                f"Best val_loss={best_val_loss:.4f} @ ep {best_loss_epoch}."
            )
            break

    elapsed_total = time.perf_counter() - t_start

    # Evaluate best_val_loss checkpoint with 1-view, 2-view, and 4-view TTA on validation
    eval_net = build_model(model_name=model_name, num_classes=len(classes), dropout=dropout).to(device)
    ckpt_l = torch.load(best_loss_ckpt, map_location=device, weights_only=False)
    eval_net.load_state_dict(ckpt_l["model_state_dict"])
    vl_tta2, va_tta2 = evaluate_loss_acc(eval_net, data["val"], val_criterion, device, tta_views=2)
    vl_tta4, va_tta4 = evaluate_loss_acc(eval_net, data["val"], val_criterion, device, tta_views=4)

    curves_path = run_dir / "training_curves.png"
    plot_training_curves(history, best_epoch=best_loss_epoch, save_path=curves_path)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    result = {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "model_name": model_name,
        "param_count": param_count,
        "epochs_ran": len(history["train_loss"]),
        "elapsed_sec": round(elapsed_total, 1),
        "best_loss_epoch": best_loss_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_loss_acc": round(best_val_loss_acc, 4),
        "best_acc_epoch": best_acc_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "best_acc_val_loss": round(best_acc_loss, 4),
        "val_loss_tta2": round(vl_tta2, 4),
        "val_acc_tta2": round(va_tta2, 4),
        "val_loss_tta4": round(vl_tta4, 4),
        "val_acc_tta4": round(va_tta4, 4),
        "best_loss_ckpt": str(best_loss_ckpt),
        "best_acc_ckpt": str(best_acc_ckpt),
    }
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"DONE ({elapsed_total:.1f}s) | Best ValLoss={best_val_loss:.4f} (Acc={best_val_loss_acc*100:.2f}% @ep{best_loss_epoch}) "
        f"| Best ValAcc={best_val_acc*100:.2f}% (Loss={best_acc_loss:.4f} @ep{best_acc_epoch}) "
        f"| TTA2={va_tta2*100:.2f}% ({vl_tta2:.4f}) | TTA4={va_tta4*100:.2f}% ({vl_tta4:.4f})\n"
    )

    if use_wandb:
        sync_history_to_wandb(
            projects=wandb_projects,
            entity=WANDB_ENTITY,
            run_name=run_name,
            config=cfg_dict,
            history=history,
            summary=result,
            images={"plots/training_curves": curves_path},
            job_type="train",
        )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a from-scratch CNN (<= 800k params).")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model", dest="model_name", choices=MODEL_REGISTRY, default="fused_mbconv_net")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-mode", choices=("pad_gray", "pad", "crop"), default="pad_gray")
    parser.add_argument(
        "--aug-strength",
        choices=("none", "standard", "strong", "valentin", "clothing_strong"),
        default="clothing_strong",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=4e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.08)
    parser.add_argument("--mixup-alpha", type=float, default=0.25)
    parser.add_argument("--mixup-prob", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--use-sam", action="store_true")
    parser.add_argument("--sam-rho", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=("onecycle", "cosine", "plateau"), default="onecycle")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--no-ram-cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        data_dir=args.data_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        model_name=args.model_name,
        image_size=args.image_size,
        resize_mode=args.resize_mode,
        aug_strength=args.aug_strength,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        dropout=args.dropout,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        mixup_prob=args.mixup_prob,
        ema_decay=args.ema_decay,
        use_sam=args.use_sam,
        sam_rho=args.sam_rho,
        scheduler_name=args.scheduler,
        grad_clip=args.grad_clip,
        use_amp=not args.no_amp,
        patience=args.patience,
        run_tag=args.run_tag,
        use_wandb=args.use_wandb,
        cache_in_ram=not args.no_ram_cache,
    )
