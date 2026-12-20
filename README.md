# AI Video Forensics

Investigator-facing video screening built around the existing DeepfakeBench Xception and F3Net checkpoints.

## Implemented

- Video validation, metadata extraction, frame sampling and SHA-256 evidence hashing.
- DeepfakeBench Xception/F3Net adapter using the pinned upstream source layout.
- Strict checkpoint loading with PyTorch weights-only deserialization.
- DeepfakeBench five-point face alignment wrapper using the required 81-point dlib predictor.
- Frame-level Xception and F3Net class-1 scores, mean ensemble score and timestamped JSON output.
- Grad-CAM implementation targeting the verified notebook layer, `backbone.conv4.pointwise`.
- Input integrity and model limitations are recorded in the output.

## Important interpretation limits

The upstream detector code computes `softmax(logits)[:, 1]`. The class-1 score is therefore reported without calling it a fake probability because the label mapping for these particular checkpoint files has not yet been independently verified. It is also not a calibrated probability.

Xception and F3Net are face-focused deepfake detectors. They do not identify arbitrary background/object edits. Grad-CAM shows model activation, not exact manipulated pixels or proof. Suspicious scores are review candidates only. Reports are investigative aids, not claims of court admissibility.

## Colab runner

Open [notebooks/07_run_video_forensics.ipynb](notebooks/07_run_video_forensics.ipynb) in Colab. It clones the pinned DeepfakeBench source, downloads the existing checkpoints and backbone from this Hugging Face repository, verifies the 81-point landmark predictor, and runs the CLI. Edit the video path cell before running the analysis. Because this model repository is gated, add an HF_TOKEN secret in Colab (Secrets panel) if downloads return 401/403.

## Setup

Python 3.10–3.12 is recommended. Install the dependencies:

```bash
pip install -r requirements.txt
```

The code expects:
- DeepfakeBench checkout at commit `f188b1c105465e2e5377eb536a95022ae0e4522d` (or a source-compatible checkout).
- Xception ImageNet backbone file `xception-b5690688.pth`.
- User's trained `xception_best.pth` and `f3net_best.pth` checkpoints.
- DeepfakeBench `shape_predictor_81_face_landmarks.dat` in its `preprocessing/dlib_tools` folder.

Download and hash-verify the landmark predictor:

```bash
python -m src.assets.download_landmark_predictor
```

Download model weights from the project's Hugging Face repository:

```bash
hf download shikra99/deepforensics-model xception_best.pth --local-dir models/deepfake
hf download shikra99/deepforensics-model f3net_best.pth --local-dir models/deepfake
hf download shikra99/deepforensics-model xception-b5690688.pth --local-dir models/deepfake
```

## Commands

Inspect and hash a video without inference:

```bash
python -m src.cli inspect path/to/video.mp4 --output outputs/inspection.json
```

Run face-focused screening (replace paths with actual locations):

```bash
python -m src.cli analyze path/to/video.mp4 \
  --deepfakebench-root /content/DeepfakeBench \
  --predictor-path /content/DeepfakeBench/preprocessing/dlib_tools/shape_predictor_81_face_landmarks.dat \
  --backbone-path models/deepfake/xception-b5690688.pth \
  --xception-checkpoint models/deepfake/xception_best.pth \
  --f3net-checkpoint models/deepfake/f3net_best.pth \
  --max-frames 64 \
  --output outputs/video_analysis.json
```

The analyzer does not apply deblurring, denoising, generative upscaling or restoration before inference. It does not alter the original video.

## Repository map

- `configs/`: minimal detector configs from the pinned DeepfakeBench YAMLs.
- `src/detection/`: model loading and score aggregation.
- `src/preprocessing/`: face alignment.
- `src/pipeline.py`: video inference and frame-level result manifest.
- `src/explainability/`: Grad-CAM.
- `src/temporal_analysis/`: suspicious interval grouping.
- `src/reporting/`: evidence manifest.
- `tests/`: deterministic utility tests.

## Still required before a forensic-grade release

- Run the new CLI end-to-end in the user's Colab environment and compare outputs with the existing verification notebook.
- Verify the class-1 label mapping from checkpoint training labels.
- Validate thresholds/calibration on held-out real and manipulated datasets.
- Validate Grad-CAM outputs visually and against independent annotations.
- Add investigator-reviewed audio/lip-sync analysis, general editing localization and PDF report export in later phases.
