from __future__ import annotations
import argparse
import json
from pathlib import Path
from src.utils.validation import validate_video
from src.reporting.evidence_manifest import build_manifest

def main():
    parser = argparse.ArgumentParser(description="AI Video Forensics evidence tools")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Validate video and create integrity manifest")
    inspect.add_argument("video")
    inspect.add_argument("--output", default="outputs/inspection.json")
    args = parser.parse_args()
    if args.command == "inspect":
        video = validate_video(args.video)
        manifest = build_manifest(video)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        print(f"\nManifest saved: {output.resolve()}")

if __name__ == "__main__":
    main()
