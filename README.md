# AI Video Forensics

Kaggle-GPU-first investigator-facing video screening using the existing DeepfakeBench Xception and F3Net checkpoints. This repository does not train models from scratch.

## Kaggle is the only supported execution workflow

Open the notebook [07_kaggle_video_forensics.ipynb](notebooks/07_kaggle_video_forensics.ipynb) in Kaggle.

Before running:
1. Set the Kaggle Notebook accelerator to **GPU**.
2. Turn **Internet** on.
3. Attach a Kaggle Dataset containing the test video using **Add Input**.
4. Add a Kaggle Secret named `HF_TOKEN` containing a Hugging Face read token with access to the gated model repository `shikra99/deepforensics-model`.
5. Run the notebook cells from top to bottom.

The notebook clones this repository and the pinned DeepfakeBench source, downloads the existing model checkpoints and ImageNet backbone from Hugging Face, verifies the landmark predictor SHA-256, runs inference on the Kaggle GPU, and saves results under `/kaggle/working/forensics_output/`.

## Outputs

- JSON analysis with video metadata, SHA-256, frame-level scores and timestamps.
- CSV export of every sampled frame's model scores and processing status.
- Relative within-video review-priority intervals and an ensemble score timeline (not a validated fake/real threshold).
- Xception and F3Net Grad-CAM evidence images with original/overlay and zoom comparison.
- PDF screening report with temporal intervals, score timeline, face-detection coverage, and larger evidence figures.
- Console logs showing device, model loading, and processed frame counts.

## Models and interpretation

The pipeline loads:
- `xception_best.pth`
- `f3net_best.pth`
- `xception-b5690688.pth` (ImageNet Xception backbone)

The detector implementation is pinned to DeepfakeBench commit `f188b1c105465e2e5377eb536a95022ae0e4522d`. Checkpoints are loaded with strict state-dictionary matching.

The upstream detectors return `softmax(logits)[:, 1]`. Until the class-to-label mapping for these checkpoint files is independently verified, the output is called a **class-1 score**, not a fake probability. It is also not a calibrated probability.

Xception and F3Net are face-focused deepfake detectors. They do not identify arbitrary background/object edits. Grad-CAM shows model activation, not exact manipulated pixels. Suspicious scores are review candidates only. Reports are investigative aids, not claims of court admissibility.

## Technical safeguards

- Original input video is not modified.
- No deblurring, denoising, generative upscaling, or restoration is applied before inference.
- Input video validation, metadata capture, and SHA-256 hashing are included.
- The face aligner uses DeepfakeBench's five-point alignment and its 81-point dlib predictor.
- Grad-CAM evidence is generated for the highest ensemble-scoring sampled face frame.
- Temporal review intervals use a within-video percentile to prioritize frames for human review; they are not calibrated or validated manipulation decisions.

## Repository layout

- `configs/`: minimal Xception and F3Net detector configurations based on the pinned upstream YAML files.
- `src/detection/`: DeepfakeBench model loading and score aggregation.
- `src/preprocessing/`: aligned face extraction.
- `src/pipeline.py`: sampled video inference and evidence generation.
- `src/explainability/`: Grad-CAM.
- `src/reporting/`: JSON evidence manifest and PDF report.
- `notebooks/07_kaggle_video_forensics.ipynb`: Kaggle GPU runner.

## Still to validate before stronger forensic claims

- End-to-end run in the user's Kaggle GPU session and comparison against the prior verification notebook.
- Class index label semantics from the original checkpoint training labels.
- Threshold calibration and performance on held-out real/manipulated datasets.
- Grad-CAM visual quality and agreement with independent annotations.
- General object/background editing localization and audio-video lip-sync are separate future modules.


## Interactive Kaggle UI

The Kaggle notebook now launches a Gradio browser interface on the Kaggle GPU session. Upload a video in the UI, run Xception + F3Net inference, inspect relative temporal review intervals and Grad-CAM evidence, and download the PDF, CSV, and JSON outputs.

Open [notebooks/07_kaggle_video_forensics.ipynb](notebooks/07_kaggle_video_forensics.ipynb) in Kaggle and run all cells. The notebook prints a temporary Gradio public URL after model loading. Keep the Kaggle session running while using that URL; it expires when the session stops. The UI does not move inference to Render or another service.
