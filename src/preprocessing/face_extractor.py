"""Face-alignment adapter boundary.

The exact DeepfakeBench alignment function and landmark predictor must be supplied
from the pinned repository/configuration. This module intentionally refuses to
silently substitute arbitrary face crops, because that changes model input semantics.
"""
from __future__ import annotations

class FaceAlignmentNotConfigured(RuntimeError):
    pass

def extract_aligned_face(frame, alignment_callable=None, **kwargs):
    if alignment_callable is None:
        raise FaceAlignmentNotConfigured(
            "Provide the verified DeepfakeBench face-alignment callable and its "
            "required landmark assets before running detector inference."
        )
    return alignment_callable(frame, **kwargs)
