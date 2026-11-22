"""Download and safely extract the checksum-pinned ORAND-CAR-2014 dataset."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.orand.cl/orand_car/ORAND-CAR-2014.tar.gz"
SHA256 = "7c4b3d9e820bbcdfd291f5679b74013bd055b4f771dc64ebd8b8ce599ff4a61a"
NAME = "ORAND-CAR-2014"


def verify_archive(path):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SHA256:
        raise ValueError(f"SHA-256 mismatch: {path}. Expected {SHA256}, got {actual}.")


def download_archive(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    # A failed download never replaces a verified archive.
    with tempfile.TemporaryDirectory(prefix="orand-download-", dir=target.parent) as temporary:
        partial = Path(temporary) / target.name
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        verify_archive(partial)
        partial.replace(target)


def extract_archive(archive, raw_dir):
    destination = raw_dir / NAME
    existing = destination.exists()
    print(f"{'Verifying' if existing else 'Extracting'} {destination}", flush=True)
    with tempfile.TemporaryDirectory(prefix="orand-extract-", dir=raw_dir) as temporary:
        # Stream once: random access to thousands of gzip members is very slow.
        with tarfile.open(archive, "r|gz") as bundle:
            for member in bundle:
                path = Path(member.name)
                if (path.is_absolute() or ".." in path.parts or not path.parts
                        or path.parts[0] != NAME or not (member.isfile() or member.isdir())):
                    raise ValueError(f"Unexpected archive entry: {member.name}")
                if not existing:
                    bundle.extract(member, temporary, filter="data")
                    continue
                # Validate existing files instead of overwriting local changes.
                if not member.isfile():
                    continue
                target = raw_dir / member.name
                if not target.is_file() or target.stat().st_size != member.size:
                    raise ValueError(f"Incomplete dataset: {target}. Move {destination} aside and retry.")
                with bundle.extractfile(member) as original, target.open("rb") as local:
                    if hashlib.file_digest(original, "sha256").digest() != hashlib.file_digest(local, "sha256").digest():
                        raise ValueError(f"Local file differs from archive: {target}. No files overwritten.")
        if not existing:
            (Path(temporary) / NAME).rename(destination)
    print(f"Dataset {'verified' if existing else 'ready'}: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=URL, help="Alternative URL for the same checksum-pinned archive")
    parser.add_argument("--archive", type=Path, help="Use an existing archive instead of downloading")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw", help="Extraction directory")
    args = parser.parse_args()
    raw_dir = args.data_dir.resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = args.archive.resolve() if args.archive else raw_dir / f"{NAME}.tar.gz"
    if not archive.exists():
        if args.archive:
            parser.error(f"Archive does not exist: {archive}")
        download_archive(args.url, archive)
    verify_archive(archive)
    extract_archive(archive, raw_dir)
    print("Next: python scripts/merge_orand.py", flush=True)


if __name__ == "__main__":
    main()
