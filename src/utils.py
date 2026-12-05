"""Reproducibility, parameter counting, device selection, and W&B helpers."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.config import MAX_PARAMETERS


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, PyTorch (CPU & CUDA), and cuDNN for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    """Deterministic worker_init_fn for multi-worker PyTorch DataLoaders."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    """Return CUDA if available, else MPS (Apple Silicon), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count total (or trainable) parameters in a PyTorch module."""
    params = (p for p in model.parameters() if (p.requires_grad or not trainable_only))
    return sum(p.numel() for p in params)


def assert_parameter_budget(model: nn.Module, max_params: int = MAX_PARAMETERS) -> int:
    """Verify the model obeys the assignment's <= 800,000 parameter limit."""
    total = count_parameters(model, trainable_only=False)
    if total > max_params:
        raise ValueError(
            f"Model has {total:,} parameters, exceeding the assignment limit of "
            f"{max_params:,} parameters by {total - max_params:,}."
        )
    return total


def init_wandb_run(
    *,
    enabled: bool,
    entity: str,
    project: str,
    run_name: str,
    config: dict[str, Any],
    job_type: str = "train",
):
    """Initialize a Weights & Biases run, or return None if disabled."""
    if not enabled:
        return None
    import wandb

    return wandb.init(
        entity=entity,
        project=project,
        name=run_name,
        config=config,
        job_type=job_type,
    )
