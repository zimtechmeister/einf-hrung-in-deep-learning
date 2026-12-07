"""Central configuration for Assignment 2 experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Hard assignment constraints
MAX_PARAMETERS = 800_000

# Mandatory Weights & Biases settings (from assignemnt2.pdf)
# Push final runs to both projects since the lecturer mentioned both names.
WANDB_ENTITY = "eidl-thm"
WANDB_PROJECT = "assignment2"
WANDB_PROJECTS = ("assignment2", "Haub_Zechmeister_Block1")
GROUP_NAME1 = "Haub"
GROUP_NAME2 = "Zechmeister"

# Canonical class display names keyed by folder name
CLASS_DISPLAY_NAMES = {
    "long-sleeves": "Long-Sleeves",
    "pants": "Pants",
    "shorts": "Shorts",
    "socks": "Socks",
    "t-shirts": "T-Shirts",
}


def make_wandb_run_name(
    name1: str = GROUP_NAME1,
    name2: str = GROUP_NAME2,
    tag: str | None = None,
) -> str:
    """Build the assignment-mandated W&B run name.

    Format required by assignemnt2.pdf:
        group_{NAME1}_{NAME2}_run_id_{YYYYMMDD_HHMMSS}
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"group_{name1}_{name2}_run_id_{timestamp}"
    return f"{base}_{tag}" if tag else base


@dataclass
class TrainConfig:
    """All hyperparameters and runtime paths for a training run."""

    # Paths
    data_dir: str = "."
    output_dir: str = "outputs"

    # Reproducibility
    seed: int = 42
    deterministic: bool = True

    # Data & augmentation
    image_size: int = 192
    resize_mode: str = "pad"  # "pad" (aspect-preserving) or "crop"
    aug_strength: str = "standard"  # "none", "standard", or "strong"
    batch_size: int = 32
    num_workers: int = 2

    # Model
    model_name: str = "baseline_cnn"  # "baseline_cnn" or "mini_resnet"
    dropout: float = 0.4
    use_se: bool = True  # only used by mini_resnet

    # Optimization & regularization
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    scheduler: str = "cosine"  # "cosine" or "plateau"
    grad_clip: float = 1.0
    use_amp: bool = True

    # Early stopping (strictly on validation loss per assignment)
    patience: int = 10
    min_delta: float = 1e-4

    # Weights & Biases
    use_wandb: bool = True
    wandb_entity: str = WANDB_ENTITY
    wandb_project: str = WANDB_PROJECT
    name1: str = GROUP_NAME1
    name2: str = GROUP_NAME2
    run_tag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resolved_data_dir(self) -> Path:
        return Path(self.data_dir).resolve()

    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir).resolve()
