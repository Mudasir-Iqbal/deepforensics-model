# Integration checklist

## Implemented in this repository

- [x] Load upstream Xception and F3Net detector classes from DeepfakeBench source.
- [x] Use the minimal detector settings extracted from the pinned Xception/F3Net YAMLs.
- [x] Load user checkpoints with weights-only deserialization and strict state-dict matching.
- [x] Use DeepfakeBench's own five-point face alignment function.
- [x] Verify the downloaded 81-point dlib predictor against a published SHA-256.
- [x] Sample video frames and save per-frame class-1 outputs and timestamps.
- [x] Implement Grad-CAM for the target layer used in the verification notebook.

## Required runtime verification

1. Run the CLI in Colab with the pinned DeepfakeBench checkout and the actual Drive checkpoint files.
2. Confirm strict state-dict loading for both checkpoints.
3. Compare model outputs against the existing model_integration_verification notebook.
4. Confirm class index 1 label semantics from the training labels/checkpoint provenance before displaying fake/real language.
5. Verify the target layer and Grad-CAM output for both models on real frames.
6. Evaluate held-out real/fake datasets and calibrate any threshold. Never select a threshold from a single sample.
7. Validate evidence report fields and preserve original input bytes.

## Safety and interpretation

- No deblurring, denoising, generative upscaling, or restoration before inference.
- Class-1 scores are not fake probabilities until label mapping and calibration are verified.
- Suspicious segments are triage signals, not proof.
- Grad-CAM shows model activation, not exact edited pixels.
- Xception/F3Net do not localize arbitrary background/object edits.
- A generated report is an investigative aid, not a claim of court admissibility.
