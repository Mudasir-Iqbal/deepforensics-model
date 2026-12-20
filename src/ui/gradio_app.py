"""Gradio review UI for the Kaggle-hosted GPU inference session."""
from __future__ import annotations
import json
import re
from pathlib import Path
import gradio as gr
import pandas as pd
from src.pipeline import analyze_video, export_frame_scores_csv
from src.reporting.pdf_report import create_pdf_report


def launch_forensics_ui(xception, f3net, face_aligner, output_dir, device, max_frames=64):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def analyze_upload(video_path, frame_limit):
        if not video_path:
            raise gr.Error("Upload a video first.")
        source = Path(video_path)
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", source.stem)[:70] or "video"
        run_dir = output_dir / safe_stem
        run_dir.mkdir(parents=True, exist_ok=True)
        json_path = run_dir / f"{safe_stem}_analysis.json"
        pdf_path = run_dir / f"{safe_stem}_screening_report.pdf"
        csv_path = run_dir / f"{safe_stem}_frame_scores.csv"
        evidence_dir = run_dir / "evidence"
        try:
            result = analyze_video(source, xception, f3net, face_aligner,
                                   max_frames=int(frame_limit), device=device,
                                   evidence_dir=evidence_dir)
            json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            export_frame_scores_csv(result, csv_path)
            create_pdf_report(result, pdf_path)
        except Exception as exc:
            raise gr.Error(f"Analysis failed: {type(exc).__name__}: {exc}") from exc

        review = result.get("review_priority", {})
        segments = review.get("segments", [])
        rows = [[round(float(s["start_seconds"]), 3),
                 round(float(s["end_seconds"]), 3),
                 round(float(s["peak_score"]), 4),
                 len(s.get("frame_indices", []))] for s in segments]
        interval_df = pd.DataFrame(rows, columns=[
            "Start (s)", "End (s)", "Peak class-1 score", "Sampled frames"])
        timeline = result.get("score_timeline_image")
        cam_images = list(result.get("explainability", {}).get("images", {}).values())
        summary = result.get("summary", {})
        sampling = result.get("sampling", {})
        status = (
            f"### Analysis complete\n"
            f"- **Video:** {result.get('video', {}).get('filename')}\n"
            f"- **Duration:** {result.get('video', {}).get('duration_seconds')} sec\n"
            f"- **Frames scored:** {sampling.get('scored_frames')} / {sampling.get('sampled_frames')}\n"
            f"- **Face coverage:** {100 * float(sampling.get('face_detection_coverage', 0)):.1f}%\n"
            f"- **Mean class-1 score:** {summary.get('mean_ensemble_class_1_score')}\n"
            f"- **Maximum class-1 score:** {summary.get('max_ensemble_class_1_score')}\n"
            f"- **Highest-score timestamp:** {summary.get('highest_score_timestamp_seconds')} sec\n"
            f"- **Review intervals:** {len(segments)}\n\n"
            f"> Class-1 scores are not fake probabilities. Intervals prioritize human review only."
        )
        return (status, result, interval_df,
                timeline if timeline and Path(timeline).is_file() else None,
                cam_images, str(pdf_path), str(csv_path), str(json_path))

    with gr.Blocks(title="AI Video Forensics", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# AI Video Forensics\n### Kaggle GPU analysis | Xception + F3Net\nUpload a video and inspect its forensic screening evidence.")
        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.Video(label="Upload video", sources=["upload"], type="filepath")
                frame_limit = gr.Slider(16, 128, value=max_frames, step=16, label="Maximum sampled frames")
                run_button = gr.Button("Analyze video", variant="primary")
                gr.Markdown("**Safeguards**\n- Original input is not enhanced or restored.\n- Face-focused analysis only.\n- Scores are class-1 outputs, not fake probabilities.")
            with gr.Column(scale=2):
                status_output = gr.Markdown("Upload a video and press Analyze video.")
                json_output = gr.JSON(label="Structured analysis result")
        with gr.Tab("Temporal evidence"):
            intervals_output = gr.Dataframe(label="Review-priority intervals", interactive=False)
            timeline_output = gr.Image(label="Ensemble score timeline", type="filepath")
        with gr.Tab("Explainability"):
            cam_output = gr.Gallery(label="Grad-CAM evidence: original / overlay / zoom", columns=1)
        with gr.Tab("Download reports"):
            with gr.Row():
                pdf_output = gr.File(label="PDF screening report")
                csv_output = gr.File(label="Frame scores CSV")
                json_file_output = gr.File(label="JSON evidence")
        run_button.click(fn=analyze_upload, inputs=[video_input, frame_limit],
                         outputs=[status_output, json_output, intervals_output,
                                  timeline_output, cam_output, pdf_output,
                                  csv_output, json_file_output])
        gr.Markdown("---\n**Screening aid only. This is not proof of manipulation or a legal authenticity determination.**")
    return demo.launch(share=True, debug=False, show_error=True)
