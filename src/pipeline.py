"""Face-focused video inference using verified DeepfakeBench detector instances."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch

from src.utils.hashing import sha256_file
from src.utils.validation import validate_video


def _face_tensor(face_bgr, device, resolution=256):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, (resolution, resolution), interpolation=cv2.INTER_AREA)
    image = face_rgb.astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)


def _class1_score(model, tensor):
    with torch.inference_mode():
        output = model({"image": tensor})
    if not isinstance(output, dict) or "prob" not in output or "cls" not in output:
        raise RuntimeError("Unexpected detector output; expected cls and prob keys.")
    score = float(output["prob"].reshape(-1)[0].detach().cpu())
    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise RuntimeError(f"Detector returned invalid class-1 score: {score}")
    return score


def analyze_video(video_path, xception, f3net, face_aligner, max_frames=64,
                  resolution=256, device=None):
    """Analyze evenly sampled frames; scores are class-1 outputs, not fake probabilities."""
    video = validate_video(video_path)
    device = torch.device(device or next(xception.parameters()).device)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot decode video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video contains no readable frames.")
    sample_count = min(max(1, int(max_frames)), total_frames)
    frame_indices = np.unique(np.linspace(0, total_frames - 1, sample_count, dtype=int))

    results = []
    try:
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                results.append({"frame_index": int(frame_index), "timestamp_seconds":
                                (float(frame_index / fps) if fps > 0 else None),
                                "status": "frame_read_failed"})
                continue
            face_bgr, landmarks = face_aligner(frame_bgr, resolution=resolution)
            timestamp = float(frame_index / fps) if fps > 0 else None
            if face_bgr is None:
                results.append({"frame_index": int(frame_index), "timestamp_seconds": timestamp,
                                "status": "no_face"})
                continue
            tensor = _face_tensor(face_bgr, device, resolution)
            x_score = _class1_score(xception, tensor)
            f_score = _class1_score(f3net, tensor)
            results.append({
                "frame_index": int(frame_index),
                "timestamp_seconds": timestamp,
                "status": "scored",
                "xception_class_1_score": x_score,
                "f3net_class_1_score": f_score,
                "ensemble_class_1_score": (x_score + f_score) / 2.0,
                "landmarks_detected": landmarks is not None,
            })
    finally:
        cap.release()

    scored = [row for row in results if row["status"] == "scored"]
    return {
        "schema_version": "1.0",
        "analysis_type": "face_focused_deepfake_screening",
        "video": {
            "filename": video.name,
            "sha256": sha256_file(video),
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": (total_frames / fps if fps > 0 else None),
        },
        "models": {
            "xception": "DeepfakeBench Xception",
            "f3net": "DeepfakeBench F3Net",
            "score_semantics": "class_1_score; label mapping and calibration not verified",
        },
        "sampling": {"requested_max_frames": int(max_frames),
                     "sampled_frames": int(len(frame_indices)),
                     "scored_frames": len(scored)},
        "summary": {
            "mean_ensemble_class_1_score": (
                float(np.mean([row["ensemble_class_1_score"] for row in scored]))
                if scored else None
            ),
            "max_ensemble_class_1_score": (
                float(max(row["ensemble_class_1_score"] for row in scored))
                if scored else None
            ),
            "highest_score_timestamp_seconds": (
                max(scored, key=lambda row: row["ensemble_class_1_score"])["timestamp_seconds"]
                if scored else None
            ),
        },
        "frames": results,
        "limitations": [
            "Class-1 outputs are not labeled fake probabilities because checkpoint label mapping is unverified.",
            "Scores are not calibrated probabilities and are not proof of manipulation.",
            "The detectors analyze aligned faces only; they do not localize general object or background edits.",
            "Grad-CAM visualizations show model activation, not exact manipulated pixels.",
        ],
    }
