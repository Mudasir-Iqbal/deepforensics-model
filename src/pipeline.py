"""Face-focused video inference and optional Grad-CAM evidence rendering."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import torch

from src.utils.hashing import sha256_file
from src.utils.validation import validate_video
from src.explainability.gradcam import generate_gradcam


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


def _save_gradcam_evidence(face_bgr, cam, output_path):
    """Save original, activation overlay with contour, and paired original/evidence zoom."""
    h, w = face_bgr.shape[:2]
    cam = cv2.resize(cam.astype(np.float32), (w, h))
    threshold = float(np.percentile(cam, 90))
    mask = (cam >= threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = face_bgr.copy()
    active = mask.astype(bool)
    overlay[active] = (0.5 * face_bgr[active] + 0.5 * heat[active]).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 8]
    if contours:
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)
        x, y, bw, bh = cv2.boundingRect(np.concatenate(contours))
        pad = max(8, int(max(bw, bh) * 0.25))
        x1, y1 = max(0, x-pad), max(0, y-pad)
        x2, y2 = min(w, x+bw+pad), min(h, y+bh+pad)
        original_crop = face_bgr[y1:y2, x1:x2]
        overlay_crop = overlay[y1:y2, x1:x2]
    else:
        original_crop, overlay_crop = face_bgr, overlay

    def fit(image):
        return cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    top = cv2.hconcat([fit(face_bgr), fit(overlay)])
    bottom = cv2.hconcat([fit(original_crop), fit(overlay_crop)])
    canvas = cv2.vconcat([top, bottom])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Could not save Grad-CAM evidence image: {output_path}")
    return str(output_path)


def analyze_video(video_path, xception, f3net, face_aligner, max_frames=64,
                  resolution=256, device=None, evidence_dir=None):
    """Analyze sampled frames; scores are class-1 outputs, not fake probabilities."""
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
    frame_indices = np.unique(np.linspace(
        0, total_frames - 1, min(max(1, int(max_frames)), total_frames), dtype=int
    ))
    results, face_cache = [], {}
    try:
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame_bgr = cap.read()
            timestamp = float(frame_index / fps) if fps > 0 else None
            if not ok or frame_bgr is None:
                results.append({"frame_index": int(frame_index), "timestamp_seconds": timestamp,
                                "status": "frame_read_failed"})
                continue
            face_bgr, landmarks = face_aligner(frame_bgr, resolution=resolution)
            if face_bgr is None:
                results.append({"frame_index": int(frame_index), "timestamp_seconds": timestamp,
                                "status": "no_face"})
                continue
            tensor = _face_tensor(face_bgr, device, resolution)
            x_score, f_score = _class1_score(xception, tensor), _class1_score(f3net, tensor)
            results.append({
                "frame_index": int(frame_index), "timestamp_seconds": timestamp,
                "status": "scored", "xception_class_1_score": x_score,
                "f3net_class_1_score": f_score,
                "ensemble_class_1_score": (x_score + f_score) / 2.0,
                "landmarks_detected": landmarks is not None,
            })
            face_cache[int(frame_index)] = (face_bgr.copy(), tensor.detach())
    finally:
        cap.release()

    scored = [row for row in results if row["status"] == "scored"]
    explainability = {"status": "not_generated"}
    if scored and evidence_dir is not None:
        best = max(scored, key=lambda row: row["ensemble_class_1_score"])
        face_bgr, tensor = face_cache[best["frame_index"]]
        evidence_dir = Path(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        image_paths = {}
        for name, model in (("xception", xception), ("f3net", f3net)):
            cam, target_logit = generate_gradcam(model, tensor, class_index=1)
            path = evidence_dir / f"frame_{best['frame_index']:06d}_{name}_gradcam.png"
            image_paths[name] = _save_gradcam_evidence(face_bgr, cam, path)
        explainability = {
            "status": "generated",
            "frame_index": best["frame_index"],
            "timestamp_seconds": best["timestamp_seconds"],
            "target_class_index": 1,
            "target_class_semantics": "unverified; displayed as class-1 activation",
            "images": image_paths,
            "interpretation": "Activation visualization only; not pixel-accurate manipulation segmentation.",
        }

    return {
        "schema_version": "1.0",
        "analysis_type": "face_focused_deepfake_screening",
        "video": {
            "filename": video.name, "sha256": sha256_file(video), "width": width,
            "height": height, "fps": fps, "total_frames": total_frames,
            "duration_seconds": (total_frames / fps if fps > 0 else None),
        },
        "models": {
            "xception": "DeepfakeBench Xception", "f3net": "DeepfakeBench F3Net",
            "score_semantics": "class_1_score; label mapping and calibration not verified",
        },
        "sampling": {"requested_max_frames": int(max_frames),
                     "sampled_frames": int(len(frame_indices)), "scored_frames": len(scored)},
        "summary": {
            "mean_ensemble_class_1_score": (
                float(np.mean([row["ensemble_class_1_score"] for row in scored])) if scored else None
            ),
            "max_ensemble_class_1_score": (
                float(max(row["ensemble_class_1_score"] for row in scored)) if scored else None
            ),
            "highest_score_timestamp_seconds": (
                max(scored, key=lambda row: row["ensemble_class_1_score"])["timestamp_seconds"]
                if scored else None
            ),
        },
        "explainability": explainability,
        "frames": results,
        "limitations": [
            "Class-1 outputs are not fake probabilities because checkpoint label mapping is unverified.",
            "Scores are not calibrated probabilities and are not proof of manipulation.",
            "The detectors analyze aligned faces only; they do not localize general object or background edits.",
            "Grad-CAM visualizations show model activation, not exact manipulated pixels.",
        ],
    }
