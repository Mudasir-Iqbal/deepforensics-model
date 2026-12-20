from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.utils.validation import validate_video
from src.reporting.evidence_manifest import build_manifest
from src.detection.deepfakebench_adapter import build_detector
from src.preprocessing.face_extractor import DeepfakeBenchFaceAligner
from src.pipeline import analyze_video, export_frame_scores_csv
from src.reporting.pdf_report import create_pdf_report


def _load_yaml(path: Path, project_root: Path, backbone_path: Path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["pretrained"] = str(backbone_path.resolve())
    return config


def main():
    parser = argparse.ArgumentParser(description="AI Video Forensics")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="Validate video and create integrity manifest")
    inspect.add_argument("video")
    inspect.add_argument("--output", default="outputs/inspection.json")

    analyze = sub.add_parser("analyze", help="Run DeepfakeBench Xception + F3Net face screening")
    analyze.add_argument("video")
    analyze.add_argument("--deepfakebench-root", required=True)
    analyze.add_argument("--predictor-path", required=True,
                         help="Path to DeepfakeBench shape_predictor_81_face_landmarks.dat")
    analyze.add_argument("--backbone-path", required=True,
                         help="Verified ImageNet Xception backbone weights")
    analyze.add_argument("--xception-checkpoint", required=True)
    analyze.add_argument("--f3net-checkpoint", required=True)
    analyze.add_argument("--xception-config", default="configs/xception.yaml")
    analyze.add_argument("--f3net-config", default="configs/f3net.yaml")
    analyze.add_argument("--max-frames", type=int, default=64)
    analyze.add_argument("--output", default="outputs/video_analysis.json")
    analyze.add_argument("--pdf-report", default="outputs/video_analysis_report.pdf")
    analyze.add_argument("--csv-output", default="outputs/frame_scores.csv")

    args = parser.parse_args()
    if args.command == "inspect":
        video = validate_video(args.video)
        manifest = build_manifest(video)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        print(f"Manifest saved: {output.resolve()}")
        return

    project_root = Path.cwd()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_path = Path(args.backbone_path)
    x_cfg = _load_yaml(Path(args.xception_config), project_root, backbone_path)
    f_cfg = _load_yaml(Path(args.f3net_config), project_root, backbone_path)

    print(f"Loading detectors on {device} ...")
    xception = build_detector("xception", x_cfg, args.xception_checkpoint,
                              args.deepfakebench_root, device)
    f3net = build_detector("f3net", f_cfg, args.f3net_checkpoint,
                           args.deepfakebench_root, device)
    aligner = DeepfakeBenchFaceAligner(args.deepfakebench_root, args.predictor_path)
    output = Path(args.output)
    evidence_dir = output.with_suffix("").with_name(output.stem + "_evidence")
    result = analyze_video(args.video, xception, f3net, aligner,
                           max_frames=args.max_frames, device=device,
                           evidence_dir=evidence_dir)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"Analysis JSON saved: {output.resolve()}")
    csv_path = export_frame_scores_csv(result, args.csv_output)
    print(f"Frame scores CSV saved: {csv_path.resolve()}")
    pdf_path = create_pdf_report(result, args.pdf_report)
    print(f"PDF report saved: {pdf_path.resolve()}")


if __name__ == "__main__":
    main()
