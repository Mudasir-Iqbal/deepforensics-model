from __future__ import annotations
import math

def mean_ensemble(scores: list[float]) -> float:
    if not scores:
        raise ValueError("At least one model score is required")
    if any(not math.isfinite(float(x)) for x in scores):
        raise ValueError("Scores must all be finite")
    return sum(map(float, scores)) / len(scores)
