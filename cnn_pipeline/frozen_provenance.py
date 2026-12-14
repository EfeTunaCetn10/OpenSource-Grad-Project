"""Cross-platform, root-confined resolution of frozen input provenance paths."""

import re
from pathlib import Path, PurePosixPath, PureWindowsPath


def provenance_key(name):
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError("invalid input provenance path")
    windows = bool(re.match(r"^[A-Za-z]:", name) or name.startswith("\\") or name.startswith("//"))
    syntax = PureWindowsPath(name) if windows else PurePosixPath(name)
    if windows and not syntax.is_absolute() and (syntax.drive or syntax.root):
        raise ValueError("ambiguous Windows provenance path")
    # Reject traversal before PurePath normalizes away '.' components.
    components = re.split(r"[\\/]", name) if windows else name.split("/")
    if any(part in (".", "..") for part in components):
        raise ValueError("input provenance traversal")
    parts = list(syntax.parts)
    if syntax.anchor:
        parts = parts[1:]
    if parts.count("cnn_pipeline") != 1:
        raise ValueError("ambiguous or missing cnn_pipeline provenance root")
    if not syntax.is_absolute() and parts[0] != "cnn_pipeline":
        raise ValueError("relative input provenance outside cnn_pipeline")
    suffix = parts[parts.index("cnn_pipeline"):]
    if len(suffix) < 2 or any(not part or ":" in part for part in suffix):
        raise ValueError("invalid input provenance path")
    return "/".join(suffix)


def resolve_provenance(name, source_root):
    """Relocate a historical absolute path to source_root, retaining its full suffix."""
    root = Path(source_root).resolve()
    relative = PurePosixPath(provenance_key(name))
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root / "cnn_pipeline"):
        raise ValueError("input provenance escapes trusted source root")
    return path
