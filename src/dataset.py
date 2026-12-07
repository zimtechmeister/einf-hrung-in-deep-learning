"""Dataset loading, RAM caching, train-only normalization stats, augmentations, and DataLoaders."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

from src.utils import seed_worker

PAD_GRAY_FILL = (128, 128, 128)


class PadToSquare:
    """Pad an image symmetrically to a square while preserving aspect ratio.

    Supports either:
      - padding_mode="constant" with neutral gray fill=(128,128,128) (preserves aspect silhouette)
      - padding_mode="edge" (replicates border pixels)
    """

    def __init__(
        self,
        padding_mode: str = "constant",
        fill: tuple[int, int, int] = PAD_GRAY_FILL,
    ) -> None:
        self.padding_mode = padding_mode
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_right = max_side - w - pad_left
        pad_top = (max_side - h) // 2
        pad_bottom = max_side - h - pad_top
        if self.padding_mode == "constant":
            return TF.pad(
                img,
                padding=[pad_left, pad_top, pad_right, pad_bottom],
                fill=self.fill,
                padding_mode="constant",
            )
        return TF.pad(
            img,
            padding=[pad_left, pad_top, pad_right, pad_bottom],
            padding_mode=self.padding_mode,
        )


def _safe_exif_rgb(img: Image.Image) -> Image.Image:
    """Ensure RGB mode and apply EXIF orientation if any tags remain."""
    return ImageOps.exif_transpose(img).convert("RGB")


def _make_pre_resize(image_size: int, resize_mode: str) -> transforms.Compose:
    if resize_mode == "pad_gray":
        return transforms.Compose([
            transforms.Lambda(_safe_exif_rgb),
            PadToSquare(padding_mode="constant", fill=PAD_GRAY_FILL),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        ])
    if resize_mode == "pad":
        return transforms.Compose([
            transforms.Lambda(_safe_exif_rgb),
            PadToSquare(padding_mode="edge"),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        ])
    if resize_mode == "crop":
        return transforms.Compose([
            transforms.Lambda(_safe_exif_rgb),
            transforms.Resize(int(image_size * 1.15)),
            transforms.CenterCrop(image_size),
        ])
    raise ValueError(f"Unknown resize_mode: {resize_mode!r} (expected 'pad_gray', 'pad', or 'crop')")


class CachedImageFolder(Dataset):
    """In-RAM cached ImageFolder with deterministic pre-padding & resizing.

    Eliminates disk I/O during multi-epoch GPU training while applying stochastic
    train augmentations on the fly every epoch.
    """

    def __init__(
        self,
        root: Path,
        image_size: int = 224,
        resize_mode: str = "pad_gray",
        transform=None,
    ) -> None:
        base = datasets.ImageFolder(root=root)
        self.classes = base.classes
        self.class_to_idx = base.class_to_idx
        self.samples = base.samples
        self.transform = transform

        pre_tf = _make_pre_resize(image_size, resize_mode)
        self.images: list[Image.Image] = []
        self.labels: list[int] = []
        for path, label in self.samples:
            with Image.open(path) as im:
                self.images.append(pre_tf(im))
                self.labels.append(label)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def build_eval_transform(
    image_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    resize_mode: str = "pad_gray",
    pre_resized: bool = False,
) -> transforms.Compose:
    """Deterministic preprocessing transform for validation and test sets."""
    ops: list = []
    if not pre_resized:
        ops.append(_make_pre_resize(image_size, resize_mode))
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def build_train_transform(
    image_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    resize_mode: str = "pad_gray",
    aug_strength: str = "valentin",
    pre_resized: bool = False,
) -> transforms.Compose:
    """Training transform with silhouette-preserving clothing augmentations."""
    if aug_strength == "none":
        return build_eval_transform(
            image_size, mean, std, resize_mode=resize_mode, pre_resized=pre_resized
        )

    ops: list = []
    if not pre_resized:
        ops.append(_make_pre_resize(image_size, resize_mode))

    fill = PAD_GRAY_FILL if resize_mode == "pad_gray" else 0

    if aug_strength == "valentin":
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=18,
                translate=(0.08, 0.08),
                scale=(0.88, 1.08),
                fill=fill,
            ),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
        ])
    elif aug_strength == "clothing_strong":
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=22,
                translate=(0.08, 0.08),
                scale=(0.86, 1.10),
                fill=fill,
            ),
            transforms.RandomPerspective(distortion_scale=0.14, p=0.25, fill=fill),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.RandomGrayscale(p=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.14)),
        ])
    elif aug_strength == "standard":
        ops.extend([
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15, fill=fill),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    elif aug_strength == "strong":
        ops.extend([
            transforms.RandomResizedCrop(image_size, scale=(0.80, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=20, translate=(0.08, 0.08), scale=(0.9, 1.1), fill=fill),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.06),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.3, fill=fill),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), value="random"),
        ])
    else:
        raise ValueError(
            f"Unknown aug_strength: {aug_strength!r} "
            "(expected 'none', 'standard', 'strong', 'valentin', or 'clothing_strong')"
        )

    return transforms.Compose(ops)


def compute_train_mean_std_from_images(
    images: list[Image.Image],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute exact per-channel RGB mean and std on cached training PIL images."""
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0
    for im in images:
        t = TF.to_tensor(im).to(dtype=torch.float64)
        _, h, w = t.shape
        channel_sum += t.sum(dim=(1, 2))
        channel_sq_sum += (t**2).sum(dim=(1, 2))
        total_pixels += h * w
    mean = channel_sum / total_pixels
    var = (channel_sq_sum / total_pixels) - (mean**2)
    std = torch.sqrt(torch.clamp(var, min=1e-12))
    return (
        tuple(round(x, 6) for x in mean.tolist()),
        tuple(round(x, 6) for x in std.tolist()),
    )


def compute_train_mean_std(
    train_dir: Path,
    image_size: int = 224,
    resize_mode: str = "pad_gray",
    batch_size: int = 64,
    num_workers: int = 2,
    cache_path: Path | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute exact per-channel RGB mean and std on the training split ONLY."""
    cache_key = f"{resize_mode}_{image_size}"
    if cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_key in cached:
            entry = cached[cache_key]
            return tuple(entry["mean"]), tuple(entry["std"])

    pre_tf = transforms.Compose([_make_pre_resize(image_size, resize_mode), transforms.ToTensor()])
    dataset = datasets.ImageFolder(root=train_dir, transform=pre_tf)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    for images, _ in loader:
        b, _, h, w = images.shape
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
    image_size: int = 224,
    resize_mode: str = "pad_gray",
    aug_strength: str = "valentin",
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    stats_cache_path: Path | None = None,
    cache_in_ram: bool = True,
) -> dict:
    """Create train, val, and test DataLoaders along with class metadata and stats."""
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if cache_in_ram:
        train_ds = CachedImageFolder(train_dir, image_size=image_size, resize_mode=resize_mode)
        if mean is None or std is None:
            mean, std = compute_train_mean_std_from_images(train_ds.images)
        train_ds.transform = build_train_transform(
            image_size=image_size,
            mean=mean,
            std=std,
            resize_mode=resize_mode,
            aug_strength=aug_strength,
            pre_resized=True,
        )
        eval_tf = build_eval_transform(
            image_size=image_size,
            mean=mean,
            std=std,
            resize_mode=resize_mode,
            pre_resized=True,
        )
        val_ds = CachedImageFolder(val_dir, image_size=image_size, resize_mode=resize_mode, transform=eval_tf)
        test_ds = CachedImageFolder(test_dir, image_size=image_size, resize_mode=resize_mode, transform=eval_tf)
    else:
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
            pre_resized=False,
        )
        eval_tf = build_eval_transform(
            image_size=image_size,
            mean=mean,
            std=std,
            resize_mode=resize_mode,
            pre_resized=False,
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
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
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


class GPUClothingAugment(nn.Module):
    """Fully vectorized per-sample GPU clothing augmentation (~50x faster than PIL CPU).

    Every image in a batch receives independent random:
      - Horizontal flip (p=0.5)
      - Affine rotation (±degrees), scale, shear, and translation with neutral gray fill
      - Brightness, contrast, saturation jitter + optional grayscale
      - Normalization (train-only mean/std) + Random Erasing
    """

    def __init__(
        self,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        degrees: float = 20.0,
        translate: float = 0.08,
        scale: tuple[float, float] = (0.86, 1.10),
        shear: float = 6.0,
        jitter: float = 0.30,
        grayscale_p: float = 0.08,
        erasing_p: float = 0.25,
        fill_value: float = 128.0 / 255.0,
    ) -> None:
        super().__init__()
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.shear = shear
        self.jitter = jitter
        self.grayscale_p = grayscale_p
        self.erasing_p = erasing_p
        self.fill_value = fill_value
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        import math
        import torch.nn.functional as F

        x = x_uint8.to(dtype=torch.float32).div_(255.0)
        b, _, h, w = x.shape
        dev = x.device

        # 1. Per-sample affine + HFlip fused into one grid_sample (neutral gray fill)
        angle = (torch.rand(b, device=dev) * 2.0 - 1.0) * (self.degrees * math.pi / 180.0)
        shear_rad = (torch.rand(b, device=dev) * 2.0 - 1.0) * (self.shear * math.pi / 180.0)
        sc = torch.empty(b, device=dev).uniform_(self.scale[0], self.scale[1])
        inv_sc = 1.0 / sc
        flip_sign = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        tx = (torch.rand(b, device=dev) * 2.0 - 1.0) * (2.0 * self.translate)
        ty = (torch.rand(b, device=dev) * 2.0 - 1.0) * (2.0 * self.translate)

        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)
        tan_s = torch.tan(shear_rad)

        theta = torch.zeros(b, 2, 3, device=dev, dtype=torch.float32)
        theta[:, 0, 0] = flip_sign * inv_sc * (cos_a - sin_a * tan_s)
        theta[:, 0, 1] = inv_sc * (-sin_a)
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = flip_sign * inv_sc * (sin_a + cos_a * tan_s)
        theta[:, 1, 1] = inv_sc * cos_a
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(
            x - self.fill_value, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ) + self.fill_value

        # 2. Per-sample ColorJitter (brightness, contrast, saturation) + RandomGrayscale
        if self.jitter > 0:
            br = torch.empty(b, 1, 1, 1, device=dev).uniform_(1.0 - self.jitter, 1.0 + self.jitter)
            x = x * br

            ct = torch.empty(b, 1, 1, 1, device=dev).uniform_(1.0 - self.jitter, 1.0 + self.jitter)
            mean_c = x.mean(dim=(2, 3), keepdim=True)
            x = (x - mean_c) * ct + mean_c

            sat = torch.empty(b, 1, 1, 1, device=dev).uniform_(1.0 - self.jitter, 1.0 + self.jitter)
            if self.grayscale_p > 0:
                gray_mask = torch.rand(b, 1, 1, 1, device=dev) < self.grayscale_p
                sat = torch.where(gray_mask, torch.zeros_like(sat), sat)
            gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
            x = x * sat + gray * (1.0 - sat)

        x = x.clamp_(0.0, 1.0)
        x = (x - self.mean) / self.std

        # 3. Per-sample Random Erasing (fill with 0.0 = normalized mean)
        if self.erasing_p > 0:
            erase_mask = torch.rand(b, device=dev) < self.erasing_p
            if erase_mask.any():
                ys = torch.arange(h, device=dev).view(1, h, 1)
                xs = torch.arange(w, device=dev).view(1, 1, w)
                eh = torch.randint(int(h * 0.08), int(h * 0.34), (b, 1, 1), device=dev)
                ew = torch.randint(int(w * 0.08), int(w * 0.34), (b, 1, 1), device=dev)
                y0 = (torch.rand(b, 1, 1, device=dev) * (h - eh).clamp(min=1)).long()
                x0 = (torch.rand(b, 1, 1, device=dev) * (w - ew).clamp(min=1)).long()
                box = (ys >= y0) & (ys < y0 + eh) & (xs >= x0) & (xs < x0 + ew)
                box = box & erase_mask.view(b, 1, 1)
                x = x.masked_fill(box.unsqueeze(1), 0.0)

        return x


class GPUImageLoader:
    """Fast GPU-resident uint8 image batch loader with optional vectorized augmentation."""

    def __init__(
        self,
        images_uint8: torch.Tensor,
        labels: torch.Tensor,
        batch_size: int = 32,
        shuffle: bool = False,
        augment: GPUClothingAugment | None = None,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
    ) -> None:
        self.images = images_uint8
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.mean = (
            torch.tensor(mean, dtype=torch.float32, device=images_uint8.device).view(1, 3, 1, 1)
            if mean is not None
            else None
        )
        self.std = (
            torch.tensor(std, dtype=torch.float32, device=images_uint8.device).view(1, 3, 1, 1)
            if std is not None
            else None
        )

    def __len__(self) -> int:
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.labels)
        dev = self.images.device
        order = torch.randperm(n, device=dev) if self.shuffle else torch.arange(n, device=dev)
        for i in range(0, n, self.batch_size):
            idx = order[i : i + self.batch_size]
            xb = self.images[idx]
            yb = self.labels[idx]
            if self.augment is not None:
                xb = self.augment(xb)
            else:
                xb = xb.to(dtype=torch.float32).div_(255.0)
                if self.mean is not None and self.std is not None:
                    xb = (xb - self.mean) / self.std
            yield xb, yb


def create_gpu_dataloaders(
    data_dir: Path,
    *,
    image_size: int = 224,
    resize_mode: str = "pad_gray",
    aug_strength: str = "clothing_strong",
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict:
    """Load pre-padded uint8 tensors directly into GPU VRAM for ultra-fast training."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    def _load_split(split_dir: Path):
        ds = CachedImageFolder(split_dir, image_size=image_size, resize_mode=resize_mode)
        arr = [torch.from_numpy(__import__("numpy").array(im)).permute(2, 0, 1) for im in ds.images]
        x = torch.stack(arr, dim=0).to(dev)
        y = torch.tensor(ds.labels, dtype=torch.long, device=dev)
        return ds, x, y

    train_ds, x_tr, y_tr = _load_split(data_dir / "train")
    val_ds, x_va, y_va = _load_split(data_dir / "val")
    test_ds, x_te, y_te = _load_split(data_dir / "test")

    # Compute exact train-only RGB mean & std on uint8 tensor (zero leakage!)
    x_tr_f = x_tr.to(dtype=torch.float64) / 255.0
    mean_t = x_tr_f.mean(dim=(0, 2, 3))
    std_t = x_tr_f.std(dim=(0, 2, 3), unbiased=False).clamp(min=1e-6)
    mean = tuple(round(v, 6) for v in mean_t.tolist())
    std = tuple(round(v, 6) for v in std_t.tolist())
    del x_tr_f

    if aug_strength == "none":
        aug = None
    elif aug_strength == "valentin":
        aug = GPUClothingAugment(
            mean=mean, std=std, degrees=18.0, translate=0.08, scale=(0.88, 1.08),
            shear=0.0, jitter=0.30, grayscale_p=0.0, erasing_p=0.20,
        ).to(dev)
    else:  # clothing_strong / strong / standard
        aug = GPUClothingAugment(
            mean=mean, std=std, degrees=22.0, translate=0.08, scale=(0.85, 1.10),
            shear=6.0, jitter=0.30, grayscale_p=0.08, erasing_p=0.25,
        ).to(dev)

    return {
        "train": GPUImageLoader(x_tr, y_tr, batch_size=batch_size, shuffle=True, augment=aug, mean=mean, std=std),
        "val": GPUImageLoader(x_va, y_va, batch_size=batch_size, shuffle=False, augment=None, mean=mean, std=std),
        "test": GPUImageLoader(x_te, y_te, batch_size=batch_size, shuffle=False, augment=None, mean=mean, std=std),
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "classes": train_ds.classes,
        "mean": mean,
        "std": std,
    }
