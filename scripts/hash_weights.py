"""Record the SHA-256 of every .safetensors file in a model folder.

    python -B -m scripts.hash_weights [--model <folder>]

Writes WEIGHTS_SHA256.json next to DOWNLOAD_INFO.json (which is not touched); run_experiment copies
it into meta.json. Without --model the folder is taken from DOCCGEN_MODEL_PATH or configs/local.json.
An existing record is never overwritten: it is checked, and a mismatch is an error.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from evaluation.run_experiment import override

NAME = "WEIGHTS_SHA256.json"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def record(folder):
    """("written" or "verified", {file name: sha256})."""
    folder = Path(folder)
    files = sorted(folder.glob("*.safetensors"), key=lambda p: p.name)
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {folder}")
    hashes = {path.name: file_sha256(path) for path in files}
    target = folder / NAME
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != hashes:
            raise ValueError(f"{target} does not match the files; the weights or the record changed")
        return "verified", hashes
    target.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    return "written", hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="model folder")
    args = parser.parse_args()
    folder = args.model or (override("model_path") or [None])[0]
    if not folder:
        parser.error("give --model, or set DOCCGEN_MODEL_PATH")
    try:
        status, hashes = record(folder)
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    for name, value in hashes.items():
        print(value, name)
    print(f"{status}: {Path(folder) / NAME}")


if __name__ == "__main__":
    main()
