"""
utils.py — Utility functions for configuration, reproducibility, and device management.
"""

import os
import random
import yaml
import torch
import numpy as np


def load_config(config_path: str = "configs/default_config.yaml") -> dict:
    """Load YAML configuration file and return as a nested dictionary."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensures deterministic behavior on CUDA (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Auto-detect the best available device (CUDA > CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] Using CPU device")
    return device


def ensure_dir(path: str) -> None:
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> int:
    """Count the total number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: torch.nn.Module) -> None:
    """Print a summary of the model architecture and parameter counts."""
    print("=" * 70)
    print("MODEL SUMMARY")
    print("=" * 70)
    print(model)
    print("-" * 70)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    print("=" * 70)
