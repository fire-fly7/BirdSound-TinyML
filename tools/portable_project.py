"""Portable metadata restore and environment/integrity checks; never downloads audio implicitly."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def restore(destination):
    destination = destination.resolve()
    snapshot = ROOT / 'reproducibility/metadata_snapshot.json.gz'
    lock = json.loads((ROOT / 'reproducibility/metadata_lock.json').read_text(encoding='utf-8'))
    if sha(snapshot) != lock['snapshot_sha256']:
        raise ValueError('Metadata snapshot checksum mismatch')
    payload = json.loads(gzip.decompress(snapshot.read_bytes()))
    restored = 0
    for name, content in payload.items():
        path = destination / name
        if not path.resolve().is_relative_to(destination) or path.suffix != '.json':
            raise ValueError('Unsafe metadata destination')
        raw = content.encode('utf-8')
        if hashlib.sha256(raw).hexdigest() != lock['files'][name]:
            raise ValueError('Metadata payload checksum mismatch')
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError(f'Refusing to overwrite different metadata: {name}')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            restored += 1
    print(json.dumps({'metadata_files': len(payload), 'restored': restored, 'audio_downloaded': False}))

def doctor():
    failures = []
    if sys.version_info[:2] != (3, 11):
        failures.append('Python 3.11 required for the validated environment')
    for line in (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines():
        if '==' not in line or line.startswith('#'):
            continue
        name, expected = line.split('==')
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = 'missing'
        if actual != expected:
            failures.append(f'{name}: expected {expected}, got {actual}')
    print(json.dumps({'python': platform.python_version(), 'status': 'passed' if not failures else 'failed',
                      'failures': failures, 'datasets_required_for_doctor': False}, indent=2))
    if failures:
        raise SystemExit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['doctor', 'restore-metadata'])
    parser.add_argument('--destination', type=Path, default=ROOT)
    args = parser.parse_args()
    doctor() if args.stage == 'doctor' else restore(args.destination)
