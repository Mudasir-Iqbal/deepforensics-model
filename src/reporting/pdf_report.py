"""Create a readable screening report with temporal and explainability evidence."""
from __future__ import annotations
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether


def _fmt(value, digits=4):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table_style(header=True):
    commands = [
        ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#AAB4C0")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("LEFTPADDING", (0,0), (-1,-1), 6), ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]
    if header:
        commands.append(("BACKGROUND", (0,0), (-1,0), colors.HexColor("#DCE6F1")))
    return TableStyle(commands)


def create_pdf_report(result: dict, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11))
    styles.add(ParagraphStyle(name="TinyNote", parent=styles["BodyText"], fontSize=7, leading=9))
    story = [
        Paragraph("AI Video Forensics | Screening Report", styles["Title"]),
        Paragraph("Face-focused deepfake screening using DeepfakeBench Xception and F3Net", styles["Heading2"]),
        Spacer(1, 4*mm),
        Paragraph("<b>Interpretation:</b> Automated screening aid only. This report does not establish authenticity, prove manipulation, or claim court admissibility.", styles["SmallNote"]),
        Spacer(1, 5*mm),
        Paragraph("1. Evidence identity", styles["Heading2"]),
    ]
    video = result.get("video", {})
    metadata = [
        ["Filename", str(video.get("filename", "N/A"))],
        ["SHA-256", str(video.get("sha256", "N/A"))],
        ["Dimensions", f"{video.get('width','N/A')} × {video.get('height','N/A')}"],
        ["FPS / duration", f"{_fmt(video.get('fps'))} / {_fmt(video.get('duration_seconds'), 3)} seconds"],
        ["Total frames", str(video.get("total_frames", "N/A"))],
    ]
    story.append(Table(metadata, colWidths=[42*mm, 125*mm], style=_table_style(False)))
    story += [Spacer(1, 5*mm), Paragraph("2. Model screening summary", styles["Heading2"])]
    summary, sampling = result.get("summary", {}), result.get("sampling", {})
    rows = [
        ["Metric", "Value"],
        ["Frames sampled / scored", f"{sampling.get('sampled_frames','N/A')} / {sampling.get('scored_frames','N/A')}"],
        ["No-face / read-failure frames", f"{sampling.get('no_face_frames','N/A')} / {sampling.get('frame_read_failures','N/A')}"],
        ["Face detection coverage", f"{_fmt(sampling.get('face_detection_coverage') * 100, 1) if sampling.get('face_detection_coverage') is not None else 'N/A'}" + ("% " if sampling.get("face_detection_coverage") is not None else "")],
        ["Mean ensemble class-1 score", _fmt(summary.get("mean_ensemble_class_1_score"))],
        ["Maximum ensemble class-1 score", _fmt(summary.get("max_ensemble_class_1_score"))],
        ["Highest-score timestamp", f"{_fmt(summary.get('highest_score_timestamp_seconds'), 3)} seconds"],
    ]
    story.append(Table(rows, colWidths=[75*mm, 92*mm], style=_table_style(True)))
    story += [
        Spacer(1, 3*mm),
        Paragraph("Scores are softmax class-1 outputs. The checkpoint class-to-label mapping and probability calibration have not been independently verified. These values must not be interpreted as fake probabilities.", styles["SmallNote"]),
        Spacer(1, 5*mm), Paragraph("3. Temporal review-priority analysis", styles["Heading2"]),
    ]
    review = result.get("review_priority", {})
    story.append(Paragraph(
        f"Status: {review.get('status','not generated')}. Method: {review.get('method','N/A')}. "
        f"Within-video percentile: {review.get('percentile','N/A')}. "
        f"Relative threshold: {_fmt(review.get('threshold'))}.",
        styles["BodyText"]))
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(str(review.get("interpretation", "No temporal review analysis available.")), styles["SmallNote"]))
    segments = review.get("segments", [])
    if segments:
        seg_rows = [["Review interval (seconds)", "Peak class-1 score", "Sampled frames"]]
        for segment in segments:
            seg_rows.append([
                f"{_fmt(segment.get('start_seconds'), 2)} – {_fmt(segment.get('end_seconds'), 2)}",
                _fmt(segment.get("peak_score")),
                str(len(segment.get("frame_indices", []))),
            ])
        story.append(Spacer(1, 2*mm))
        story.append(Table(seg_rows, colWidths=[65*mm, 52*mm, 50*mm], style=_table_style(True)))
    else:
        story.append(Paragraph("No review intervals were produced from the available scored frames.", styles["SmallNote"]))
    timeline = result.get("score_timeline_image")
    if timeline and Path(timeline).is_file():
        story += [Spacer(1, 3*mm), Image(str(timeline), width=170*mm, height=63*mm)]
    story += [Spacer(1, 5*mm), Paragraph("4. Explainability evidence", styles["Heading2"])]
    explain = result.get("explainability", {})
    story.append(Paragraph(
        f"Status: {explain.get('status','not generated')}. Frame: {explain.get('frame_index','N/A')}. "
        f"Timestamp: {_fmt(explain.get('timestamp_seconds'), 3)} seconds. "
        "The target class is class index 1; its real/fake meaning is unverified.",
        styles["BodyText"]))
    for name, image_path in explain.get("images", {}).items():
        image_path = Path(image_path)
        if image_path.is_file():
            story += [
                Spacer(1, 3*mm),
                Paragraph(f"{name.upper()} Grad-CAM", styles["Heading3"]),
                Image(str(image_path), width=142*mm, height=142*mm),
                Paragraph("Original face, activation overlay with contour, and zoom comparison. Activation is not a pixel-level manipulation mask.", styles["TinyNote"]),
            ]
    story += [Spacer(1, 5*mm), Paragraph("5. Limitations and evidence handling", styles["Heading2"])]
    for item in result.get("limitations", []):
        story.append(Paragraph("• " + str(item), styles["SmallNote"]))
        story.append(Spacer(1, 1.5*mm))
    story.append(Paragraph(
        "No deblurring, denoising, generative upscaling, or restoration was applied before inference. "
        "Preserve the original source video separately. Human review and corroborating evidence are required.",
        styles["SmallNote"]))
    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=14*mm, bottomMargin=14*mm, title="AI Video Forensics Screening Report")
    doc.build(story)
    return output
