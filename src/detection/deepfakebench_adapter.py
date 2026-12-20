"""Strict adapter contract; detector construction requires verified DeepfakeBench configs."""
from __future__ import annotations
from pathlib import Path
import torch

class DetectorConfigurationError(RuntimeError):
    pass

def load_checkpoint_state(checkpoint_path: str | Path, device: str = "cpu"):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    # Only load checkpoints from a trusted source. PyTorch pickle checkpoints can execute code.
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        raise RuntimeError(
            "This PyTorch version lacks weights_only loading. Upgrade PyTorch or "
            "explicitly review and safely load this trusted checkpoint yourself."
        )

def build_detector(detector_name: str, config: dict, device: str = "cpu"):
    required = {"training_config_verified", "class_mapping"}
    if not config.get("training_config_verified") or config.get("class_mapping") is None:
        raise DetectorConfigurationError(
            f"{detector_name}: exact training YAML and verified real/fake class mapping "
            "are required before inference can be enabled."
        )
    raise NotImplementedError(
        "Connect this factory to the pinned DeepfakeBench detector constructor "
        "after importing its exact training YAML and preprocessing contract."
    )
