from __future__ import annotations
from pathlib import Path
import cv2

def inspect_video(path: str | Path) -> dict:
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else None
        return {
            "filename": path.name,
            "file_size_bytes": path.stat().st_size,
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_seconds": duration,
            "codec_fourcc": int(cap.get(cv2.CAP_PROP_FOURCC) or 0),
        }
    finally:
        cap.release()

def sample_frames(path: str | Path, target_fps: float = 2.0,
                  max_frames: int = 240) -> list[tuple[int, float, object]]:
    """Uniform time-based frame sampling. Returns (frame_index, timestamp_s, BGR frame)."""
    if target_fps <= 0 or max_frames <= 0:
        raise ValueError("target_fps and max_frames must be positive")
    meta = inspect_video(path)
    fps = meta["fps"]
    if fps <= 0:
        raise ValueError("Video reports invalid FPS; cannot sample reliably")
    duration = meta["duration_seconds"] or 0
    interval = 1.0 / target_fps
    times = [i * interval for i in range(min(max_frames, int(duration * target_fps) + 1))]
    cap = cv2.VideoCapture(str(path))
    results = []
    try:
        for timestamp in times:
            index = min(int(round(timestamp * fps)), max(meta["frame_count"] - 1, 0))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if ok and frame is not None:
                results.append((index, index / fps, frame))
    finally:
        cap.release()
    return results
