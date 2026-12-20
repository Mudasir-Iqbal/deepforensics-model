from __future__ import annotations

def group_suspicious_frames(records: list[dict], threshold: float,
                            max_gap_seconds: float = 1.0) -> list[dict]:
    """Group frame records with score >= threshold into review intervals."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    selected = sorted(
        (r for r in records if float(r["score"]) >= threshold),
        key=lambda r: float(r["timestamp_seconds"]),
    )
    segments = []
    for item in selected:
        t = float(item["timestamp_seconds"])
        if not segments or t - segments[-1]["end_seconds"] > max_gap_seconds:
            segments.append({
                "start_seconds": t, "end_seconds": t,
                "peak_score": float(item["score"]), "frame_indices": [int(item["frame_index"])]
            })
        else:
            seg = segments[-1]
            seg["end_seconds"] = t
            seg["peak_score"] = max(seg["peak_score"], float(item["score"]))
            seg["frame_indices"].append(int(item["frame_index"]))
    return segments
