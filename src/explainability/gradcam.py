"""Grad-CAM for the verified DeepfakeBench Xception/F3Net feature block."""
from __future__ import annotations
import cv2
import numpy as np
import torch

class GradCAMConfigurationError(RuntimeError):
    pass

def get_deepfakebench_target_layer(model):
    try:
        return model.backbone.conv4.pointwise
    except AttributeError as exc:
        raise GradCAMConfigurationError(
            "Expected model.backbone.conv4.pointwise; inspect this model revision."
        ) from exc

def generate_gradcam(model, input_tensor: torch.Tensor, target_layer=None,
                     class_index: int = 1, output_size=(256, 256)):
    """Return normalized CAM and target logit. Class index 1 is not assumed to mean fake."""
    if target_layer is None:
        target_layer = get_deepfakebench_target_layer(model)
    if input_tensor.ndim != 4 or input_tensor.shape[1] != 3 or input_tensor.shape[0] != 1:
        raise ValueError("Expected one normalized NCHW RGB face tensor (B=1, C=3).")
    captured = {}
    def hook(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise GradCAMConfigurationError("Target layer output must be a 4D feature map.")
        captured["activation"] = output
    handle = target_layer.register_forward_hook(hook)
    score = None
    try:
        model.eval()
        with torch.enable_grad():
            output = model({"image": input_tensor})
            logits = output.get("cls") if isinstance(output, dict) else None
            if logits is None or logits.ndim != 2:
                raise GradCAMConfigurationError("Detector output must contain 2D cls logits.")
            if not 0 <= class_index < logits.shape[1]:
                raise ValueError(f"class_index {class_index} outside logits width {logits.shape[1]}")
            if "activation" not in captured:
                raise GradCAMConfigurationError("Target layer did not execute.")
            score = logits[0, class_index]
            gradients = torch.autograd.grad(score, captured["activation"])[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * captured["activation"]).sum(dim=1))[0]
            cam = cam.detach().float().cpu().numpy()
    finally:
        handle.remove()
    cam = cv2.resize(cam, output_size, interpolation=cv2.INTER_LINEAR)
    cam = np.maximum(cam, 0)
    lo, hi = float(cam.min()), float(cam.max())
    cam = (cam - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(cam)
    return cam.astype(np.float32), float(score.detach().cpu())
