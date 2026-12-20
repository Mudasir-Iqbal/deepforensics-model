"""DeepfakeBench dlib alignment; never silently substitute arbitrary face crops."""
from __future__ import annotations
import importlib, sys
from pathlib import Path
import dlib
import numpy as np

class FaceAlignmentNotConfigured(RuntimeError):
    pass

class DeepfakeBenchFaceAligner:
    """Use the pinned DeepfakeBench five-point alignment and 81-point predictor."""
    def __init__(self, deepfakebench_root, predictor_path):
        root = Path(deepfakebench_root).resolve()
        predictor = Path(predictor_path).resolve()
        if not predictor.is_file():
            raise FileNotFoundError(f"81-point landmark predictor not found: {predictor}")
        if not (root / "preprocessing" / "preprocess.py").is_file():
            raise FileNotFoundError(f"preprocessing/preprocess.py missing under {root}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        module = importlib.import_module("preprocessing.preprocess")
        align = getattr(module, "extract_aligned_face_dlib", None)
        if not callable(align):
            raise FaceAlignmentNotConfigured("Pinned preprocessing module lacks extract_aligned_face_dlib.")
        self._align = align
        self.face_detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(predictor))

    def __call__(self, frame_bgr: np.ndarray, resolution: int = 256):
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected an HxWx3 BGR frame from OpenCV.")
        # Upstream function accepts BGR and returns an aligned BGR face.
        face_bgr, landmarks, _ = self._align(
            self.face_detector, self.predictor, frame_bgr, res=resolution
        )
        if face_bgr is None:
            return None, None
        return face_bgr, landmarks

def extract_aligned_face(frame, alignment_callable=None, **kwargs):
    if alignment_callable is None:
        raise FaceAlignmentNotConfigured("Pass a DeepfakeBenchFaceAligner; arbitrary crops are not accepted.")
    return alignment_callable(frame, **kwargs)
