"""Dataset loading, train-only normalization stats, augmentations, and DataLoaders."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

from src.utils import seed_worker


class PadToSquare:
    """Pad an image symmetrically to a square while preserving aspect ratio.

    Using edge-pixel padding avoids cutting off sleeves or pant legs (which can
    turn long-sleeves into t-shirts or pants into shorts) and never fails on
    extreme aspect ratios.
    """

    def __init__(self, padding_mode: str = "edge") -> None:
        self.padding_mode = padding_mode

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_right = max_side - w - pad_left
        pad_top = (max_side - h) // 2
        pad_bottom = max_side - h - pad_top
        return TF.pad(
            img,
            padding=[pad_left, pad_top, pad_right, pad_bottom],
            padding_mode=self.padding_mode,
        )


def _safe_exif_rgb(img: Image.Image) -> Image.Image:
    """Ensure RGB mode and apply EXIF orientation if any tags remain."""
    return ImageOps.exif_transpose(img).convert("RGB")


def build_eval_transform(
    image_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    resize_mode: str = "pad",
) -> transforms.Compose:
    """Deterministic preprocessing transform for validation and test sets."""
    ops: list = [transforms.Lambda(_safe_exif_rgb)]
    if resize_mode == "pad":
        ops.extend([
            PadToSquare(padding_mode="edge"),
            transforms.Resize((image_size, image_size)),
        ])
    elif resize_mode == "crop":
        ops.extend([
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
        ])
    else:
        raise ValueError(f"Unknown resize_mode: {resize_mode!r} (expected 'pad' or 'crop')")

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def build_train_transform(
    image_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    resize_mode: str = "pad",
    aug_strength: str = "standard",
) -> transforms.Compose:
    """Training transform with clothing-aware data augmentation."""
    if aug_strength == "none":
        return build_eval_transform(image_size, mean, std, resize_mode=resize_mode)

    ops: list = [transforms.Lambda(_safe_exif_rgb)]

    if resize_mode == "pad":
        ops.extend([
            PadToSquare(padding_mode="edge"),
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.80, 1.0),
                ratio=(0.9, 1.1),
            ),
        ])
    elif resize_mode == "crop":
        ops.append(
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.75, 1.0),
                ratio=(0.85, 1.15),
            )
        )
    else:
        raise ValueError(f"Unknown resize_mode: {resize_mode!r}")

    ops.append(transforms.RandomHorizontalFlip(p=0.5))

    if aug_strength == "standard":
        ops.extend([
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ])
    elif aug_strength == "strong":
        ops.extend([
            transforms.RandomAffine(
                degrees=20,
                translate=(0.08, 0.08),
                scale=(0.9, 1.1),
            ),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.06),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
        ])
    else:
        raise ValueError(
            f"Unknown aug_strength: {aug_strength!r} (expected 'none', 'standard', or 'strong')"
        )

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    if aug_strength == "strong":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), value="random"))

    return transforms.Compose(ops)


def compute_train_mean_std(
    train_dir: Path,
    image_size: int = 192,
    resize_mode: str = "pad",
    batch_size: int = 64,
    num_workers: int = 2,
    cache_path: Path | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute exact per-channel RGB mean and std on the training split ONLY.

    Never reads val/ or test/ to prevent data leakage.
    """
    cache_key = f"{resize_mode}_{image_size}"
    if cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_key in cached:
            entry = cached[cache_key]
            return tuple(entry["mean"]), tuple(entry["std"])

    ops: list = [transforms.Lambda(_safe_exif_rgb)]
    if resize_mode == "pad":
        ops.extend([PadToSquare(padding_mode="edge"), transforms.Resize((image_size, image_size))])
    else:
        ops.extend([transforms.Resize(int(image_size * 1.15)), transforms.CenterCrop(image_size)])
    ops.append(transforms.ToTensor())

    dataset = datasets.ImageFolder(root=train_dir, transform=transforms.Compose(ops))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for images, _ in loader:
        b, c, h, w = images.shape
        imgs_f64 = images.to(dtype=torch.float64)
        channel_sum += imgs_f64.sum(dim=(0, 2, 3))
        channel_sq_sum += (imgs_f64**2).sum(dim=(0, 2, 3))
        total_pixels += b * h * w

    mean = channel_sum / total_pixels
    var = (channel_sq_sum / total_pixels) - (mean**2)
    std = torch.sqrt(torch.clamp(var, min=1e-12))

    mean_tuple = tuple(round(x, 6) for x in mean.tolist())
    std_tuple = tuple(round(x, 6) for x in std.tolist())

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
        existing[cache_key] = {"mean": list(mean_tuple), "std": list(std_tuple)}
        cache_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    return mean_tuple, std_tuple


def create_dataloaders(
    data_dir: Path,
    *,
    image_size: int = 192,
    resize_mode: str = "pad",
    aug_strength: str = "standard",
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    stats_cache_path: Path | None = None,
) -> dict:
    """Create train, val, and test DataLoaders along with class metadata and stats."""
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if mean is None or std is None:
        mean, std = compute_train_mean_std(
            train_dir=train_dir,
            image_size=image_size,
            resize_mode=resize_mode,
            num_workers=num_workers,
            cache_path=stats_cache_path,
        )

    train_tf = build_train_transform(
        image_size=image_size,
        mean=mean,
        std=std,
        resize_mode=resize_mode,
        aug_strength=aug_strength,
    )
    eval_tf = build_eval_transform(
        image_size=image_size,
        mean=mean,
        std=std,
        resize_mode=resize_mode,
    )

    train_ds = datasets.ImageFolder(root=train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(root=val_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(root=test_dir, transform=eval_tf)

    if not (train_ds.classes == val_ds.classes == test_ds.classes):
        raise ValueError(
            f"Class mismatch across splits: train={train_ds.classes}, "
            f"val={val_ds.classes}, test={test_ds.classes}"
        )

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    train_gen = torch.Generator()
    train_gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        worker_init_fn=seed_worker,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "classes": train_ds.classes,
        "mean": mean,
        "std": std,
    }


def unnormalize(
    tensor: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> torch.Tensor:
    """Invert Normalize() for plotting tensors in [0, 1] range."""
    mean_t = torch.tensor(mean, device=tensor.device, dtype=tensor.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, device=tensor.device, dtype=tensor.dtype).view(3, 1, 1)
    return torch.clamp(tensor * std_t + mean_t, 0.0, 1.0)
