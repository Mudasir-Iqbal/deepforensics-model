# Notebooks

## 07_kaggle_video_forensics.ipynb

The only supported runtime notebook. Run it in Kaggle with a GPU accelerator and Internet enabled. Attach the input video as a Kaggle Dataset and configure the `HF_TOKEN` Kaggle Secret for the gated Hugging Face model repository.

It downloads the existing Xception/F3Net checkpoints, runs face-focused inference, produces Grad-CAM images, and writes JSON + PDF reports to `/kaggle/working/forensics_output/`.

No Colab workflow is maintained.
