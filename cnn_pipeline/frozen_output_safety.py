"""Preflight and atomically publish Stage 2 files without touching input inodes."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path

def protected_paths(artifact_root, checked, source_root, *, extra=()):
    import json
    from inspect_frozen_artifacts import TRUST_PATH
    root, source = Path(artifact_root), Path(source_root)
    q = json.loads((root / 'qparams.json').read_text())
    paths = [TRUST_PATH, Path(checked['checkpoint']), root / 'artifact_manifest.json',
             *(root / n for n in checked['artifact_hashes']),
             source / q['calibration']['source_manifest']]
    for name in q['input_sha256']:
        path = Path(name)
        if path.is_absolute() and not path.exists() and 'cnn_pipeline' in path.parts:
            path = source.joinpath(*path.parts[path.parts.index('cnn_pipeline'):])
        paths.append(path if path.is_absolute() else source / path)
    paths.extend(source / 'cnn_pipeline' / n for n in q['source_sha256'])
    paths.extend(Path(p) for p in extra)
    return paths

def preflight(outputs, protected):
    destinations = [Path(p) for p in outputs]
    sources = [Path(p) for p in protected]
    # os.replace publishes into the resolved parent directory.  Resolving the
    # whole target would confuse a symlinked existing file with its destination.
    locations = [(p.parent.resolve(), p.name) for p in destinations]
    if len(set(locations)) != len(destinations):
        raise ValueError('duplicate output destination')
    for out in destinations:
        for src in sources:
            if out.resolve() == src.resolve() or (out.exists() and src.exists() and os.path.samefile(out, src)):
                raise ValueError(f'output aliases protected input: {out}')
        if out.exists() and not out.is_file():
            raise ValueError(f'output is not a regular file: {out}')

def publish_bytes(destination, payload):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.stage2-', dir=destination.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, destination)
        sync_directory(destination.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def sync_directory(path):
    directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def remove_success_manifest(path):
    path = Path(path)
    if path.is_symlink() or path.exists():
        path.unlink()
        sync_directory(path.parent)
