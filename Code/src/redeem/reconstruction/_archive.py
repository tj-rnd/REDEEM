"""Small standard-library-only archive helper, also run on the SSH server."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile


def _sha256(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def pack_archive(path: Path, names: list[str]) -> None:
    """Pack named siblings with their SHA-256 identities; no source deletion."""
    hashes = {}
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in names:
            with (path.parent / name).open('rb') as stream:
                hashes[name] = _sha256(stream)
            archive.write(path.parent / name, name)
        archive.writestr('manifest.json', json.dumps(hashes))


def unpack_archive(path: Path, names: list[str], max_bytes: int) -> None:
    """Verify exact allowed names, bounded sizes and hashes before use."""
    if any(Path(name).name != name or '/' in name or '\\' in name for name in names):
        raise ValueError('Archive names must be simple filenames')
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != len(names) + 1 or
                {entry.filename for entry in entries} != {*names, 'manifest.json'} or
                sum(entry.file_size for entry in entries) > max_bytes):
            raise ValueError('Unexpected archive contents or size')
        hashes = json.loads(archive.read('manifest.json'))
        if set(hashes) != set(names):
            raise ValueError('Archive manifest names do not match')
        for name in names:
            target = path.parent / name
            with archive.open(name) as source, target.open('wb') as destination:
                shutil.copyfileobj(source, destination)
            with target.open('rb') as stream:
                actual = _sha256(stream)
            if actual != hashes[name]:
                raise ValueError('Archive SHA-256 mismatch: ' + name)


if __name__ == '__main__':
    action, filename, encoded_names = sys.argv[1:4]
    names = json.loads(encoded_names)
    if action == 'pack':
        pack_archive(Path(filename), names)
    elif action == 'unpack':
        unpack_archive(Path(filename), names, int(sys.argv[4]))
    else:
        raise ValueError('Unknown archive action')
