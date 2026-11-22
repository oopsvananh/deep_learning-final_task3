"""Download and verify the original Sonne Technology dataset."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REPO = "sonnetechnology/license-plate-text-recognition-full"
DEST = Path(__file__).resolve().parents[1] / "data/raw/sonne-license-plate-text-recognition-full"


def main():
    with urlopen(f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true", timeout=60) as response:
        entries = json.load(response)
    DEST.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if entry["type"] != "file":
            continue
        relative = entry["path"]
        target = (DEST / relative).resolve()
        if not target.is_relative_to(DEST.resolve()):
            raise ValueError(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".partial")
        print(f"Downloading {relative} ({entry['size']:,} bytes)", flush=True)
        digest = hashlib.sha256()
        size = 0
        with urlopen(f"https://huggingface.co/datasets/{REPO}/resolve/main/{relative}", timeout=120) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != entry["size"]:
            raise ValueError(f"Size mismatch: {relative}")
        expected = entry.get("lfs", {}).get("oid")
        if expected and digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {relative}")
        temporary.replace(target)
        print(f"Verified {relative}", flush=True)
    print(f"Completed: {DEST}", flush=True)


if __name__ == "__main__":
    main()
