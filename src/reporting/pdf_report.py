"""Create a concise PDF screening report with integrity and interpretation caveats."""
from __future__ import annotations
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

def create_pdf_report(result: dict, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11))
    story = [
        Paragraph("AI Video Forensics | Screening Report", styles["Title"]),
        Paragraph("Face-focused deepfake screening using DeepfakeBench Xception and F3Net", styles["Heading2"]),
        Spacer(1, 5*mm),
        Paragraph("<b>Interpretation:</b> This is an automated screening aid. It is not a finding of authenticity, proof of manipulation, or a claim of court admissibility.", styles["SmallNote"]),
        Spacer(1, 5*mm),
        Paragraph("1. Evidence identity", styles["Heading2"]),
    ]
    video = result.get("video", {})
    metadata = [
        ["Filename", str(video.get("filename", "N/A"))],
        ["SHA-256", str(video.get("sha256", "N/A"))],
        ["Dimensions", f"{video.get('width','N/A')} x {video.get('height','N/A')}"],
        ["FPS / duration", f"{video.get('fps','N/A')} / {video.get('duration_seconds','N/A')} seconds"],
        ["Total frames", str(video.get("total_frames", "N/A"))],
    ]
    table = Table(metadata, colWidths=[42*mm, 125*mm], repeatRows=0)
    table.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(0,-1),colors.HexColor("#E9EEF5")),
        ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#AAB4C0")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("FONTSIZE",(0,0),(-1,-1),8),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    story += [table, Spacer(1,5*mm), Paragraph("2. Model screening summary", styles["Heading2"])]
    summary = result.get("summary", {})
    sampling = result.get("sampling", {})
    rows = [
        ["Metric", "Value"],
        ["Frames sampled / scored", f"{sampling.get('sampled_frames','N/A')} / {sampling.get('scored_frames','N/A')}"],
        ["Mean ensemble class-1 score", str(summary.get("mean_ensemble_class_1_score","N/A"))],
        ["Maximum ensemble class-1 score", str(summary.get("max_ensemble_class_1_score","N/A"))],
        ["Highest-score timestamp", str(summary.get("highest_score_timestamp_seconds","N/A"))],
    ]
    t = Table(rows, colWidths=[75*mm,92*mm])
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#DCE6F1")),
        ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#AAB4C0")),
        ("FONTSIZE",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    story += [t, Spacer(1,4*mm),
        Paragraph("Scores are softmax class-1 outputs. The checkpoint class-to-label mapping and probability calibration have not been independently verified. Do not interpret these values as fake probabilities.", styles["SmallNote"]),
        Spacer(1,5*mm), Paragraph("3. Explainability evidence", styles["Heading2"])]
    explain = result.get("explainability", {})
    story.append(Paragraph(
        f"Status: {explain.get('status','not generated')}. Frame: {explain.get('frame_index','N/A')}. "
        f"Timestamp: {explain.get('timestamp_seconds','N/A')} seconds.", styles["BodyText"]))
    for name, path in explain.get("images", {}).items():
        image_path = Path(path)
        if image_path.is_file():
            story += [Spacer(1,3*mm), Paragraph(f"{name.upper()} Grad-CAM", styles["Heading3"]),
                      Image(str(image_path), width=150*mm, height=75*mm, kind="proportional")]
    story += [Spacer(1,5*mm), Paragraph("4. Limitations and handling notes", styles["Heading2"])]
    for item in result.get("limitations", []):
        story.append(Paragraph("• " + str(item), styles["SmallNote"]))
        story.append(Spacer(1,1.5*mm))
    story += [Spacer(1,3*mm), Paragraph(
        "No deblurring, denoising, generative upscaling, or restoration was applied before inference. "
        "Preserve the original source video and this report separately. Any investigative conclusion "
        "requires human review and corroborating evidence.", styles["SmallNote"])]
    doc = SimpleDocTemplate(str(output), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=16*mm, bottomMargin=16*mm, title="AI Video Forensics Screening Report")
    doc.build(story)
    return output
