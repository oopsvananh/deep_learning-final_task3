"""Merge ORAND sources and original splits; do not create new splits."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import shutil
import tarfile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/raw/ORAND-CAR-2014'
DEST = ROOT / 'data/raw/ORAND-CAR-2014-merged'


def main():
    records = []
    for gt in sorted(SOURCE.rglob('*_gt.txt')):
        image_dir = gt.parent / gt.name.replace('_gt.txt', '_images')
        for line in gt.read_text(encoding='utf-8').splitlines():
            filename, label = line.split('\t')
            image = image_dir / filename
            if not image.is_file():
                raise FileNotFoundError(image)
            records.append(dict(filename=filename, label=label,
                                source_path=image.relative_to(SOURCE).as_posix(),
                                source_subset=gt.parent.name,
                                original_split='train' if '_train_' in gt.name else 'test'))
    assert records, 'No labels found'
    assert len({r['filename'] for r in records}) == len(records), 'Filename collision'
    assert {r['source_path'] for r in records} == {p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob('*.png')}
    if DEST.exists():
        raise FileExistsError(f'Refusing to overwrite: {DEST}')
    (DEST / 'imgs').mkdir(parents=True)
    (DEST / 'labels').mkdir()
    by_path = {r['source_path']: r for r in records}
    copied = set()

    def save(relative, payload):
        record = by_path[relative]
        with Image.open(BytesIO(payload)) as image:
            rgb = image.convert('RGB')
            record['pixel_sha256'] = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        target = DEST / 'imgs' / record['filename']
        target.write_bytes(payload)
        assert target.stat().st_size == len(payload)
        copied.add(relative)

    archive = SOURCE.parent / 'ORAND-CAR-2014.tar.gz'
    if archive.exists():
        with archive.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == '7c4b3d9e820bbcdfd291f5679b74013bd055b4f771dc64ebd8b8ce599ff4a61a'
        with tarfile.open(archive, 'r|gz') as stream:
            for member in stream:
                if member.isfile() and member.name.endswith('.png'):
                    relative = Path(member.name).relative_to('ORAND-CAR-2014').as_posix()
                    save(relative, stream.extractfile(member).read())
    else:
        for relative in by_path:
            save(relative, (SOURCE / relative).read_bytes())
    assert copied == set(by_path)
    assert len(list((DEST / 'imgs').glob('*.png'))) == len(records)
    records.sort(key=lambda r: r['filename'])
    labels = ''.join(f"imgs/{r['filename']}\t{r['label']}\n" for r in records)
    (DEST / 'labels/all.txt').write_text(labels, encoding='utf-8')
    assert (DEST / 'labels/all.txt').read_text(encoding='utf-8') == labels
    (DEST / 'manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    shutil.copy2(SOURCE / 'License.txt', DEST / 'License.txt')
    shutil.copy2(SOURCE / 'README', DEST / 'SOURCE_README.txt')
    (DEST / 'README.md').write_text(
        '# ORAND-CAR-2014 merged\n\n'
        f'{len(records)} original images and labels; no new train/validation/test split.\n\n'
        '- imgs/: unchanged PNG image files, retaining a_/b_ source prefixes.\n'
        '- labels/all.txt: relative image path, TAB, digit-string label. Paths are relative to this folder.\n'
        '- manifest.json: original source and split plus decoded-pixel SHA-256 for grouping duplicates when splitting later.\n'
        '- SOURCE_README.txt and License.txt: original documentation.\n\n'
        'All original samples, including duplicate images, are retained. Raw data is unchanged.\n',
        encoding='utf-8')
    print(f'Merged and verified {len(records)} image/label pairs: {DEST}', flush=True)


if __name__ == '__main__':
    main()
