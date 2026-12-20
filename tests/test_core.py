from src.detection.ensemble import mean_ensemble
from src.temporal_analysis.suspicious_segments import group_suspicious_frames
import pytest

def test_mean_ensemble():
    assert mean_ensemble([0.2, 0.4]) == pytest.approx(0.3)

def test_empty_ensemble_rejected():
    with pytest.raises(ValueError):
        mean_ensemble([])

def test_segment_grouping():
    rows = [
        {"timestamp_seconds": 1.0, "score": 0.8, "frame_index": 10},
        {"timestamp_seconds": 1.5, "score": 0.9, "frame_index": 15},
        {"timestamp_seconds": 4.0, "score": 0.7, "frame_index": 40},
    ]
    result = group_suspicious_frames(rows, threshold=0.7, max_gap_seconds=1.0)
    assert len(result) == 2
    assert result[0]["peak_score"] == pytest.approx(0.9)
