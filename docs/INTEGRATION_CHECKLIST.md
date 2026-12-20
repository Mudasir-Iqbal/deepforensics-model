# Integration checklist

## Required before inference

1. Add the exact Xception and F3Net detector YAMLs used to produce the uploaded checkpoints.
2. Confirm checkpoint key structure and strict state-dict load for each architecture.
3. Verify class index mapping (real vs fake) from the training implementation.
4. Pin the DeepfakeBench commit and record it in the manifest.
5. Restore the exact face alignment callable and required landmark predictor file.
6. Confirm color order, normalization, crop size, resize/interpolation, and batch dictionary format.
7. Run real-video smoke tests and compare outputs with the existing verified notebook.
8. Calibrate thresholds on a held-out dataset. Never choose a threshold from a single sample.
9. Verify Grad-CAM target layers independently for each architecture.
10. Validate report fields and preserve the original evidence.

## Safety and interpretation

- Never use generative restoration before model inference.
- A detector score is not automatically a calibrated probability.
- Frame scores and suspicious segments are triage signals, not proof.
- Grad-CAM shows model activation, not exact edited pixels.
- Xception/F3Net face detectors do not localize arbitrary background/object edits.
