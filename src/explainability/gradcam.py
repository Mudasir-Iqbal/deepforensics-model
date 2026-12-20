"""Grad-CAM is intentionally gated until model-specific target layers are verified."""
class GradCAMConfigurationError(RuntimeError):
    pass

def generate_gradcam(*args, target_layer=None, class_index=None, **kwargs):
    if target_layer is None or class_index is None:
        raise GradCAMConfigurationError(
            "Specify a verified architecture-specific target layer and class index."
        )
    raise NotImplementedError(
        "Implement Grad-CAM against the exact loaded DeepfakeBench architecture; "
        "do not infer a target layer or fake/real class index."
    )
