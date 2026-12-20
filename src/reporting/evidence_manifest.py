from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
from src.utils.hashing import sha256_file
from src.preprocessing.video_reader import inspect_video

def build_manifest(video_path: str | Path) -> dict:
    path = Path(video_path).resolve()
    return {
        "schema_version": "0.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence": {
            "filename": path.name,
            "sha256": sha256_file(path),
            "metadata": inspect_video(path),
            "original_modified_utc": datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc
            ).isoformat(),
        },
        "analysis": {
            "status": "inspection_only",
            "deepfake_inference_completed": False,
            "interpretation": "No authenticity conclusion is produced by inspection alone."
        }
    }
