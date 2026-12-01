"""
utils.py - small helper functions used by many files.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch

from src import config


def set_seed(seed: int = config.SEED) -> None:
    """Make random numbers repeatable so results can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use the GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs() -> None:
    """Create the folders that the project writes into."""
    for folder in (config.PROCESSED_DIR, config.SAVED_MODELS_DIR,
                   config.OUTPUTS_DIR, config.GLOVE_DIR):
        Path(folder).mkdir(parents=True, exist_ok=True)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def denormalize(image_tensor: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalisation so a tensor can be displayed as a picture."""
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    return (image_tensor * std + mean).clamp(0, 1)


class ReportLogger:
    """Prints a message AND remembers it, so we can save everything to a text file."""

    def __init__(self):
        self.lines = []

    def log(self, message: str = "") -> None:
        print(message)
        self.lines.append(str(message))

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines), encoding="utf-8")
