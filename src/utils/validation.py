from __future__ import annotations
from pathlib import Path

DEFAULT_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def validate_video(path: str | Path, max_size_mb: int = 1024,
                   allowed_extensions: set[str] | None = None) -> Path:
    video = Path(path).expanduser().resolve()
    extensions = allowed_extensions or DEFAULT_EXTENSIONS
    if not video.exists() or not video.is_file():
        raise FileNotFoundError(f"Video file not found: {video}")
    if video.suffix.lower() not in extensions:
        raise ValueError(f"Unsupported video extension: {video.suffix}")
    size_mb = video.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        raise ValueError(f"Video is {size_mb:.1f} MB; limit is {max_size_mb} MB")
    if video.stat().st_size == 0:
        raise ValueError("Video file is empty")
    return video
