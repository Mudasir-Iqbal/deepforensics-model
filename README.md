# AI Video Forensics

Investigator-facing video analysis built around the user's existing DeepfakeBench Xception and F3Net checkpoints. This repository starts with reproducible input inspection, frame sampling, integrity hashing, and a strict detector-integration boundary.

## Current status

- [x] Project package layout and configuration
- [x] Video validation, metadata extraction, deterministic frame sampling
- [x] SHA-256 evidence hashing and JSON processing manifest
- [x] Strict DeepfakeBench adapter interface (no guessed architecture/config)
- [x] CLI for evidence inspection
- [ ] Verified face alignment callable and landmark asset
- [ ] Exact training YAMLs for Xception and F3Net
- [ ] End-to-end inference and calibrated threshold
- [ ] Architecture-specific Grad-CAM
- [ ] Held-out dataset evaluation and report validation

The Xception and F3Net models are face-focused deepfake detectors. They do not identify arbitrary background/object edits. Grad-CAM is an activation visualization, not pixel-accurate manipulation segmentation or proof.

## Repository layout

```text
configs/                 Pipeline and detector config templates
src/assets/              Checkpoint download and integrity helpers
src/preprocessing/       Video validation, metadata, frame sampling, face adapter
src/detection/            DeepfakeBench detector loading and score aggregation
src/explainability/       Explainability integration boundary
src/temporal_analysis/    Suspicious interval grouping
src/reporting/            Evidence manifest and preliminary report
src/utils/                Hashing and validation
tests/                    Unit tests for deterministic utilities
notebooks/                Notebook integration notes
outputs/                  Local generated outputs (git-ignored)
```

## Quick start

Python 3.10–3.12 is recommended for compatibility with the pinned PyTorch / DeepfakeBench stack. Create an environment, install requirements, then:

```bash
pip install -r requirements.txt
python -m src.cli inspect path/to/video.mp4 --output outputs/inspection.json
```

This first command validates and inspects the input. It does **not** run deepfake inference.

## Checkpoints

The Hugging Face model repository is `shikra99/deepforensics-model`. Download only trusted checkpoint files. PyTorch checkpoint files can use pickle-based serialization; never load an untrusted `.pth` file.

```bash
python -m src.assets.download_models --repo-id shikra99/deepforensics-model --output-dir models/deepfake
```

## Forensic safeguards

- Original input is never modified.
- No deblurring, denoising, generative upscaling, or restoration is applied before inference.
- Preserve the original file and record its SHA-256.
- Scores are model outputs, not calibrated probabilities unless calibration is separately validated.
- Suspicious intervals are review candidates, not proof of manipulation.
- A generated report is an investigative aid, not a claim of court admissibility.

See [INTEGRATION_CHECKLIST.md](docs/INTEGRATION_CHECKLIST.md) before enabling inference.
