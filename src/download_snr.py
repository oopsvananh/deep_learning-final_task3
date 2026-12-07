"""Tải đủ bốn nhóm ejeong93/SNRdataset, giữ train/test của tác giả."""
from pathlib import Path
import shutil
import urllib.request
import zipfile

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_DIR = RAW_DIR / "SNRdataset"
REVISION = "d14305098533aea882703ebdfbc003ed14a48f01"
ARCHIVE = RAW_DIR / "SNRdataset-d143050.zip"
URL = f"https://codeload.github.com/ejeong93/SNRdataset/zip/{REVISION}"


def download_snr():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix(".zip.part")
        print("Downloading SNRdataset...", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive checksum failed")
        temporary.replace(ARCHIVE)

    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts[1:]
            if not parts or member.is_dir():
                continue
            if parts[0] == "SNRdataset":
                relative = Path(*parts[1:])
            elif parts[0] in ("LICENSE", "README.md"):
                relative = Path(parts[0])
            else:
                continue
            target = (DATA_DIR / relative).resolve()
            if not target.is_relative_to(DATA_DIR.resolve()):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    print("Dataset:", DATA_DIR)
    for group in ("EUR", "JPY_1K_5K", "JPY_2K_10K", "KRW"):
        for split in ("train", "test"):
            print(group, split, len(list((DATA_DIR / group / split).glob("*.bmp"))))


if __name__ == "__main__":
    download_snr()
