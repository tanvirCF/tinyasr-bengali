"""Read, average and store model weights."""

from __future__ import annotations

from pathlib import Path, PosixPath

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

_QAT_MARK = ".parametrizations."
_QAT_WEIGHT = ".parametrizations.weight.original"


def load_state(path: Path) -> dict[str, Tensor]:
    """Load model weights, unwrapping the ones that QAT stores as parametrizations."""
    if path.suffix == ".safetensors":
        return load_file(path)
    # Trainer checkpoints also hold their settings, in which paths are the only custom type.
    with torch.serialization.safe_globals([PosixPath]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = {}
    for name, value in checkpoint["model"].items():
        if _QAT_MARK in name:
            if not name.endswith(_QAT_WEIGHT):
                continue
            name = name.replace(_QAT_WEIGHT, ".weight")
        state[name] = value
    return state


def average_checkpoints(paths: list[Path], target: Path) -> None:
    """Average weights in float32 and store them in the format of the upstream checkpoints."""
    total = {name: value.float().clone() for name, value in load_state(paths[0]).items()}
    for path in paths[1:]:
        state = load_state(path)
        if state.keys() != total.keys():
            raise ValueError(f"{path} holds different tensors than {paths[0]}")
        for name, value in state.items():
            total[name] += value.float()
    for name, value in total.items():
        value /= len(paths)
        if not value.isfinite().all():
            raise ValueError(f"{name} is not finite; training has diverged")
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(total, target, metadata={"format": "pt"})
