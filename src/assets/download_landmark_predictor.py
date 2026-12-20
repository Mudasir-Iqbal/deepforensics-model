"""Fetch the DeepfakeBench 81-point dlib predictor and verify its SHA-256."""
from __future__ import annotations
import argparse
import hashlib
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "towzeur/deepfake_data_weights"
FILENAME = "detectors/dlib/shape_predictor_81_face_landmarks.dat"
EXPECTED_SHA256 = "8cae4375589dd915d9a0a881101bed1bbb4e9887e35e63b024388f1ca25ff869"

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/content/DeepfakeBench/preprocessing/dlib_tools/shape_predictor_81_face_landmarks.dat")
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cached = Path(hf_hub_download(repo_id=REPO_ID, filename=FILENAME))
    actual = sha256_file(cached)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f"Predictor SHA-256 mismatch: expected {EXPECTED_SHA256}, got {actual}")
    if output.exists() and sha256_file(output) != EXPECTED_SHA256:
        raise RuntimeError(f"Refusing to overwrite existing predictor with unexpected hash: {output}")
    if not output.exists():
        shutil.copy2(cached, output)
    print(f"Verified 81-point predictor: {output}")
    print(f"SHA-256: {EXPECTED_SHA256}")

if __name__ == "__main__":
    main()
