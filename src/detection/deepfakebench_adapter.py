"""Load pinned DeepfakeBench Xception/F3Net implementations and checkpoints."""
from __future__ import annotations
import importlib, subprocess, sys, types
from pathlib import Path
from typing import Any
import torch

class DetectorConfigurationError(RuntimeError):
    pass

def _import_detector_classes(deepfakebench_root):
    root = Path(deepfakebench_root).resolve()
    training, detectors_dir = root / "training", root / "training" / "detectors"
    if not training.is_dir() or not detectors_dir.is_dir():
        raise FileNotFoundError(f"Expected DeepfakeBench training/detectors under {root}")
    expected_commit = "f188b1c105465e2e5377eb536a95022ae0e4522d"
    try:
        actual_commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.STDOUT
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DetectorConfigurationError(
            "DeepfakeBench must be a git checkout so its source revision can be verified."
        ) from exc
    if actual_commit != expected_commit:
        raise DetectorConfigurationError(
            f"DeepfakeBench commit mismatch: expected {expected_commit}, got {actual_commit}"
        )
    for entry in (str(root), str(training)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from metrics.registry import DETECTOR
    # Match the verified notebook workaround and avoid importing optional
    # DeepfakeBench detector modules (for example SlowFast) unnecessarily.
    package = types.ModuleType("detectors")
    package.__path__ = [str(detectors_dir)]
    package.__package__ = "detectors"
    package.DETECTOR = DETECTOR
    sys.modules["detectors"] = package
    xd = importlib.import_module("detectors.xception_detector")
    fd = importlib.import_module("detectors.f3net_detector")
    return {"xception": xd.XceptionDetector, "f3net": fd.F3netDetector}

def load_checkpoint_state(checkpoint_path, device="cpu"):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError("Upgrade PyTorch; unsafe pickle loading is disabled.") from exc
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) for k in state):
        raise DetectorConfigurationError(f"Checkpoint is not a valid state dict: {path}")
    return state

def build_detector(detector_name: str, config: dict[str, Any], checkpoint_path,
                   deepfakebench_root, device="cpu"):
    """Instantiate the upstream class and strict-load the trained state dict."""
    name = detector_name.lower().strip()
    if name not in {"xception", "f3net"}:
        raise ValueError("detector_name must be xception or f3net")
    required = ("pretrained", "model_name", "backbone_name", "backbone_config",
                "loss_func", "resolution")
    missing = [key for key in required if key not in config]
    if missing:
        raise DetectorConfigurationError(f"{name} config missing keys: {missing}")
    if config["model_name"] != name:
        raise DetectorConfigurationError("Detector name does not match config model_name.")
    if not Path(config["pretrained"]).is_file():
        raise FileNotFoundError(f"ImageNet backbone weights missing: {config['pretrained']}")
    detector_class = _import_detector_classes(deepfakebench_root)[name]
    model = detector_class(config)
    state = load_checkpoint_state(checkpoint_path, device="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model
