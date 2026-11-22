"""Merge original train/val OCR samples without changing the raw dataset."""

from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/lp_ocr_dataset_vi"
DESTINATION = ROOT / "data/processed/lp_ocr_dataset_vi"


def main():
    records = []
    seen = set()
    counts = {}
    for split in ("train", "val"):
        counts[split] = 0
        for number, line in enumerate(
            (SOURCE / "labels" / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not line.strip():
                continue
            relative, label = line.split("\t", 1)
            source = (SOURCE / relative).resolve()
            if not source.is_relative_to((SOURCE / "imgs" / split).resolve()):
                raise ValueError(f"Unexpected image path: {relative}")
            if not source.is_file() or not label.strip():
                raise ValueError(f"Missing image or label: {split}:{number}")
            if source in seen:
                raise ValueError(f"Repeated image in labels: {relative}")
            seen.add(source)
            name = f"{split}_{source.name}"
            records.append((source, name, label))
            counts[split] += 1
    images = {p.resolve() for p in (SOURCE / "imgs").rglob("*") if p.is_file()}
    if images != seen:
        raise ValueError(f"Found {len(images - seen)} images without labels")
    if len({name for _, name, _ in records}) != len(records):
        raise ValueError("Duplicate destination filenames")
    if DESTINATION.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {DESTINATION}")
    (DESTINATION / "imgs").mkdir(parents=True)
    (DESTINATION / "labels").mkdir()
    for source, name, _ in records:
        shutil.copy2(source, DESTINATION / "imgs" / name)
    output = "".join(f"imgs/{name}\t{label}\n" for _, name, label in records)
    (DESTINATION / "labels/all.txt").write_text(output, encoding="utf-8")
    assert len(list((DESTINATION / "imgs").iterdir())) == len(records)
    assert (DESTINATION / "labels/all.txt").read_text(encoding="utf-8") == output
    print(f"Merged {counts} -> {len(records)} images and labels")
    print(f"Output: {DESTINATION}")


if __name__ == "__main__":
    main()
