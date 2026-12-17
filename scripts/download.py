"""Fetch selected Google Drive checkpoints or verify copies downloaded by hand."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import re

ROOT = Path(__file__).resolve().parents[1]


def verify_file(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Unexpected file size for {path}. Expected {record['bytes']} bytes.")
    h = hashlib.sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(part)
    if h.hexdigest() != record["sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Keep the file separate and download a fresh copy."
        )
    return h.hexdigest()


def fetch(record, directory, verify_only=False):
    dest = directory / record["filename"]
    if dest.exists():
        return dest, verify_file(dest, record)
    if verify_only:
        raise FileNotFoundError(f"Missing {dest}")
    link = record.get("url", "")
    match = re.fullmatch(
        r"https://drive\.google\.com/file/d/([A-Za-z0-9_-]+)/view(?:\?usp=sharing)?", link
    )
    if not match:
        raise ValueError("The manifest has no Google Drive file link for this model.")
    try:
        import gdown
    except ImportError as error:
        raise RuntimeError(
            "Install the optional downloader with python -m pip install gdown==5.2.0"
        ) from error

    directory.mkdir(parents=True, exist_ok=True)
    # Never expose interrupted downloads as valid checkpoints or use personal cookies.
    with TemporaryDirectory(dir=directory) as temp:
        tmp = Path(temp) / record["filename"]
        try:
            out = gdown.download(id=match[1], output=str(tmp), quiet=False, use_cookies=False)
        except Exception as error:
            raise RuntimeError(
                f"Drive download failed. Download {link} into {directory} and use --verify-only."
            ) from error
        if not out:
            raise RuntimeError(f"Download {link} into {directory} and use --verify-only.")
        checksum = verify_file(tmp, record)
        if dest.exists():
            return dest, verify_file(dest, record)
        tmp.replace(dest)
    return dest, checksum


def main():
    records = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*records, "all"])
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    parser.add_argument(
        "--verify-only", action="store_true", help="Check local files without network access"
    )
    args = parser.parse_args()
    datasets = list(records) if args.dataset == "all" else [args.dataset]
    for key in datasets:
        try:
            path, digest = fetch(records[key], args.directory, args.verify_only)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"{key}: {error}\n")
        print(f"{digest}  {path}")


if __name__ == "__main__":
    main()
