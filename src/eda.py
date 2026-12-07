"""Task 1 & Task 2: Dataset exploration, normalization stats, and visual verification.

Generates and saves (plus optionally logs to W&B):
  1. Class counts across train / val / test (console table + bar chart)
  2. Image width, height, aspect-ratio, and color-channel distributions
  3. Sample image grid (5 samples per class)
  4. Augmented training image grid to verify preprocessing & augmentations
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import datasets

from src.config import (
    CLASS_DISPLAY_NAMES,
    GROUP_NAME1,
    GROUP_NAME2,
    WANDB_ENTITY,
    WANDB_PROJECT,
    make_wandb_run_name,
)
from src.dataset import build_train_transform, compute_train_mean_std, unnormalize
from src.utils import init_wandb_run, seed_everything

SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def collect_dataset_stats(data_dir: Path) -> dict:
    """Scan all splits and collect counts, dimensions, aspect ratios, and modes."""
    split_counts: dict[str, dict[str, int]] = {}
    widths: list[int] = []
    heights: list[int] = []
    ratios: list[float] = []
    modes: Counter[str] = Counter()

    for split in SPLITS:
        split_dir = data_dir / split
        counts: dict[str, int] = {}
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            imgs = sorted(
                p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
            )
            counts[class_dir.name] = len(imgs)
            for img_path in imgs:
                with Image.open(img_path) as im:
                    w, h = im.size
                    widths.append(w)
                    heights.append(h)
                    ratios.append(w / h)
                    modes[im.mode] += 1
        split_counts[split] = counts

    return {
        "split_counts": split_counts,
        "widths": widths,
        "heights": heights,
        "ratios": ratios,
        "modes": dict(modes),
    }


def plot_class_distribution(split_counts: dict[str, dict[str, int]], save_path: Path) -> None:
    """Bar chart comparing class counts across train, val, and test."""
    classes = sorted(split_counts["train"].keys())
    labels = [CLASS_DISPLAY_NAMES.get(c, c) for c in classes]
    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    for idx, split in enumerate(SPLITS):
        vals = [split_counts[split].get(c, 0) for c in classes]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=split.capitalize())
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 4,
                str(v),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution Across Train / Val / Test Splits")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_size_distributions(stats: dict, save_path: Path) -> None:
    """Histograms of image width, height, and aspect ratio (W / H)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150)

    axes[0].hist(stats["widths"], bins=25, color="#3b82f6", edgecolor="white")
    axes[0].set_title("Image Width (px)")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Count")

    axes[1].hist(stats["heights"], bins=25, color="#10b981", edgecolor="white")
    axes[1].set_title("Image Height (px)")
    axes[1].set_xlabel("Height (px)")

    axes[2].hist(stats["ratios"], bins=25, color="#f59e0b", edgecolor="white")
    axes[2].axvline(1.0, color="red", linestyle="--", linewidth=1, label="Square (1.0)")
    axes[2].set_title("Aspect Ratio (W / H)")
    axes[2].set_xlabel("Width / Height")
    axes[2].legend()

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Cleaned Dataset Resolution & Aspect Ratio Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_sample_grid(train_dir: Path, save_path: Path, samples_per_class: int = 5) -> None:
    """Plot a grid with one row per class showing raw training images."""
    class_dirs = sorted(p for p in train_dir.iterdir() if p.is_dir())
    n_classes = len(class_dirs)

    fig, axes = plt.subplots(
        n_classes, samples_per_class, figsize=(samples_per_class * 2.2, n_classes * 2.2), dpi=140
    )
    rng = np.random.default_rng(42)

    for row, class_dir in enumerate(class_dirs):
        imgs = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        chosen = rng.choice(len(imgs), size=min(samples_per_class, len(imgs)), replace=False)
        for col, img_idx in enumerate(chosen):
            ax = axes[row, col]
            with Image.open(imgs[img_idx]) as im:
                ax.imshow(im.convert("RGB"))
            ax.axis("off")
            if col == 0:
                ax.set_title(
                    CLASS_DISPLAY_NAMES.get(class_dir.name, class_dir.name),
                    fontsize=10,
                    fontweight="bold",
                    loc="left",
                )

    fig.suptitle("Sample Training Images per Class", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_augmented_grid(
    train_dir: Path,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    image_size: int,
    resize_mode: str,
    aug_strength: str,
    save_path: Path,
    n_examples: int = 4,
    n_views: int = 4,
) -> None:
    """Show original images side-by-side with multiple augmented versions."""
    raw_ds = datasets.ImageFolder(root=train_dir)
    train_tf = build_train_transform(
        image_size=image_size,
        mean=mean,
        std=std,
        resize_mode=resize_mode,
        aug_strength=aug_strength,
    )

    # Pick one image from each of the first `n_examples` classes
    selected_indices: list[int] = []
    seen_classes: set[int] = set()
    for idx, (_, label) in enumerate(raw_ds.samples):
        if label not in seen_classes:
            selected_indices.append(idx)
            seen_classes.add(label)
        if len(selected_indices) == n_examples:
            break

    fig, axes = plt.subplots(
        n_examples, n_views + 1, figsize=((n_views + 1) * 2.3, n_examples * 2.3), dpi=140
    )

    for row, sample_idx in enumerate(selected_indices):
        img_path, label = raw_ds.samples[sample_idx]
        class_name = CLASS_DISPLAY_NAMES.get(raw_ds.classes[label], raw_ds.classes[label])

        with Image.open(img_path) as raw_img:
            raw_rgb = raw_img.convert("RGB")
            axes[row, 0].imshow(raw_rgb)
            axes[row, 0].axis("off")
            axes[row, 0].set_title(f"{class_name}\n(Original)", fontsize=9, fontweight="bold")

            for col in range(1, n_views + 1):
                aug_tensor = train_tf(raw_rgb)
                vis = unnormalize(aug_tensor, mean, std).permute(1, 2, 0).numpy()
                axes[row, col].imshow(vis)
                axes[row, col].axis("off")
                if row == 0:
                    axes[row, col].set_title(f"Aug #{col}", fontsize=9)

    fig.suptitle(
        f"Augmented Training Examples (size={image_size}, mode={resize_mode}, aug={aug_strength})",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    data_dir: Path,
    output_dir: Path,
    image_size: int = 192,
    resize_mode: str = "pad",
    aug_strength: str = "standard",
    use_wandb: bool = True,
) -> None:
    seed_everything(42)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = collect_dataset_stats(data_dir)
    split_counts = stats["split_counts"]
    classes = sorted(split_counts["train"].keys())

    print("\n=== Dataset Class Counts ===")
    print(f"{'Class':<16} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7}")
    grand = [0, 0, 0]
    for c in classes:
        tr = split_counts["train"].get(c, 0)
        va = split_counts["val"].get(c, 0)
        te = split_counts["test"].get(c, 0)
        grand[0] += tr
        grand[1] += va
        grand[2] += te
        print(f"{c:<16} {tr:>7} {va:>7} {te:>7} {tr + va + te:>7}")
    print(f"{'TOTAL':<16} {grand[0]:>7} {grand[1]:>7} {grand[2]:>7} {sum(grand):>7}")

    print("\n=== Image Dimensions & Color Modes ===")
    print(f"Color modes:  {stats['modes']}")
    print(
        f"Width (px):   min={min(stats['widths'])}, "
        f"median={int(np.median(stats['widths']))}, max={max(stats['widths'])}"
    )
    print(
        f"Height (px):  min={min(stats['heights'])}, "
        f"median={int(np.median(stats['heights']))}, max={max(stats['heights'])}"
    )
    print(
        f"Aspect W/H:   min={min(stats['ratios']):.2f}, "
        f"median={float(np.median(stats['ratios'])):.2f}, max={max(stats['ratios']):.2f}"
    )

    mean, std = compute_train_mean_std(
        train_dir=data_dir / "train",
        image_size=image_size,
        resize_mode=resize_mode,
        cache_path=output_dir / "train_stats.json",
    )
    print(f"\nTrain-only RGB mean ({resize_mode}, {image_size}px): {mean}")
    print(f"Train-only RGB std  ({resize_mode}, {image_size}px): {std}")

    class_dist_path = output_dir / "eda_class_distribution.png"
    size_dist_path = output_dir / "eda_size_distributions.png"
    sample_grid_path = output_dir / "eda_sample_grid.png"
    aug_grid_path = output_dir / f"eda_augmented_grid_{resize_mode}_{aug_strength}.png"

    plot_class_distribution(split_counts, class_dist_path)
    plot_size_distributions(stats, size_dist_path)
    plot_sample_grid(data_dir / "train", sample_grid_path)
    plot_augmented_grid(
        train_dir=data_dir / "train",
        mean=mean,
        std=std,
        image_size=image_size,
        resize_mode=resize_mode,
        aug_strength=aug_strength,
        save_path=aug_grid_path,
    )
    print(f"\nSaved EDA figures to {output_dir}")

    if use_wandb:
        import wandb
        from src.config import WANDB_PROJECTS

        run_name = make_wandb_run_name(GROUP_NAME1, GROUP_NAME2, tag="eda")
        for project in WANDB_PROJECTS:
            with wandb.init(
                entity=WANDB_ENTITY,
                project=project,
                name=run_name,
                config={
                    "image_size": image_size,
                    "resize_mode": resize_mode,
                    "aug_strength": aug_strength,
                    "train_mean": list(mean),
                    "train_std": list(std),
                    "total_images": sum(grand),
                    "color_modes": stats["modes"],
                },
                job_type="eda",
                reinit="finish_previous",
            ) as run:
                run.log({
                    "eda/class_distribution": wandb.Image(str(class_dist_path)),
                    "eda/size_distributions": wandb.Image(str(size_dist_path)),
                    "eda/sample_grid": wandb.Image(str(sample_grid_path)),
                    "eda/augmented_grid": wandb.Image(str(aug_grid_path)),
                })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task 1 & 2 dataset EDA and save plots.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eda"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--resize-mode", choices=("pad_gray", "pad", "crop"), default="pad_gray")
    parser.add_argument(
        "--aug-strength",
        choices=("none", "standard", "strong", "valentin", "clothing_strong"),
        default="clothing_strong",
    )
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eda(
        data_dir=args.data_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        image_size=args.image_size,
        resize_mode=args.resize_mode,
        aug_strength=args.aug_strength,
        use_wandb=not args.no_wandb,
    )
