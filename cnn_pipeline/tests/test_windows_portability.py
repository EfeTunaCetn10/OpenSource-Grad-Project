"""Cross-platform frozen-path resolution and POSIX-only publishing boundary."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from frozen_provenance import provenance_key, resolve_provenance
import frozen_output_safety as safety
from test_inspect_frozen_artifacts import artifacts  # noqa: F401
import inspect_frozen_artifacts as inspector
from frozen_ptq_to_netprog import write_model


@pytest.mark.parametrize("name", [
    "/obsolete/repo/cnn_pipeline/data/sample.json",
    r"C:\obsolete\repo\cnn_pipeline\data\sample.json",
    "C:/obsolete/repo/cnn_pipeline/data/sample.json",
    r"\\server\share\repo\cnn_pipeline\data\sample.json",
    "cnn_pipeline/data/sample.json",
])
def test_relocation_syntax_and_hash(tmp_path, name):
    source = tmp_path / "cnn_pipeline/data/sample.json"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"trusted bytes")
    assert provenance_key(name) == "cnn_pipeline/data/sample.json"
    path = resolve_provenance(name, tmp_path)
    assert path == source
    digest = hashlib.sha256(b"trusted bytes").hexdigest()
    inspector.check_hash(path, digest, "input provenance")
    with pytest.raises(ValueError, match="hash mismatch"):
        inspector.check_hash(path, "0" * 64, "input provenance")
    source.unlink()
    with pytest.raises(FileNotFoundError):
        inspector.check_hash(path, digest, "input provenance")


@pytest.mark.parametrize("name", [
    "cnn_pipeline/../outside", "cnn_pipeline/./data/file",
    "/old/cnn_pipeline/../outside", r"C:\old\cnn_pipeline\..\outside",
    r"C:repo\cnn_pipeline\data\file", r"\repo\cnn_pipeline\data\file",
    "other/cnn_pipeline/data/file", "/old/cnn_pipeline/x/cnn_pipeline/file",
    "/old/file", "", "cnn_pipeline/data/evil:stream",
])
def test_ambiguous_and_unsafe_provenance_rejected(tmp_path, name):
    with pytest.raises(ValueError):
        resolve_provenance(name, tmp_path)


def test_symlink_cannot_escape_trusted_root(tmp_path):
    root = tmp_path / "source"
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "cnn_pipeline").mkdir(parents=True)
    (root / "cnn_pipeline/link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes trusted source root"):
        resolve_provenance("cnn_pipeline/link/file", root)


def test_windows_provenance_reaches_full_inspector(artifacts):
    root, ptq, q, _, save = artifacts
    old, digest = next(iter(q["input_sha256"].items()))
    suffix = str(Path(old).relative_to(root)).replace("/", "\\")
    q["input_sha256"] = {"C:\\previous\\repo\\" + suffix: digest}
    save(q)
    assert inspector.inspect(ptq, source_root=root)["checkpoint_sha256"] == digest
    protected = safety.protected_paths(ptq, inspector.inspect(ptq, source_root=root), root)
    assert root / suffix.replace("\\", "/") in protected


def test_distinct_historical_and_relocated_inputs_both_protected(artifacts, tmp_path):
    root, ptq, q, _, save = artifacts
    old, digest = next(iter(q["input_sha256"].items()))
    relocated = Path(old)
    historical = tmp_path / "previous" / relocated.relative_to(root)
    historical.parent.mkdir(parents=True)
    shutil.copyfile(relocated, historical)
    assert historical.read_bytes() == relocated.read_bytes()
    assert not os.path.samefile(historical, relocated)
    q["input_sha256"] = {str(historical): digest}
    save(q)
    checked = inspector.inspect(ptq, source_root=root)
    protected = safety.protected_paths(ptq, checked, root)
    assert historical in protected and relocated in protected
    before = (hashlib.sha256(historical.read_bytes()).hexdigest(),
              hashlib.sha256(relocated.read_bytes()).hexdigest())
    aliases = [historical, relocated]
    for index, target in enumerate((historical, relocated)):
        symlink = tmp_path / f"link-{index}"
        symlink.symlink_to(target)
        aliases.append(symlink)
        hardlink = tmp_path / f"hardlink-{index}"
        os.link(target, hardlink)
        aliases.append(hardlink)
    for output in aliases:
        with pytest.raises(ValueError, match="aliases protected input"):
            safety.preflight([output], protected)
    with pytest.raises(ValueError, match="aliases protected input"):
        write_model(ptq, historical, source_root=root)
    assert before == (hashlib.sha256(historical.read_bytes()).hexdigest(),
                      hashlib.sha256(relocated.read_bytes()).hexdigest())


def test_historical_input_does_not_replace_missing_trusted_copy(artifacts, tmp_path):
    root, ptq, q, _, save = artifacts
    old, digest = next(iter(q["input_sha256"].items()))
    relocated = Path(old)
    historical = tmp_path / "previous" / relocated.relative_to(root)
    historical.parent.mkdir(parents=True)
    shutil.copyfile(relocated, historical)
    q["input_sha256"] = {str(historical): digest}
    save(q)
    moved = tmp_path / "temporarily-moved.pt"
    relocated.rename(moved)
    try:
        with pytest.raises(FileNotFoundError):
            inspector.inspect(ptq, source_root=root)
    finally:
        moved.rename(relocated)


def test_publish_fails_clearly_without_directory_flag(tmp_path, monkeypatch):
    monkeypatch.delattr(safety.os, "O_DIRECTORY", raising=False)
    output = tmp_path / "output.json"
    with pytest.raises(OSError, match="Linux/WSL"):
        safety.publish_bytes(output, b"new")
    assert not output.exists()
    with pytest.raises(OSError, match="Linux/WSL"):
        safety.remove_success_manifest(output)


def test_native_windows_publication_guard(tmp_path, monkeypatch):
    # Exercise the os.name branch even on a POSIX test host; on Windows this
    # also verifies the native unsupported-platform decision directly.
    monkeypatch.setattr(safety, "os", SimpleNamespace(name="nt", O_DIRECTORY=0))
    output = tmp_path / "output.json"
    with pytest.raises(OSError, match="native Windows supports read-only preflight"):
        safety.publish_bytes(output, b"new")
    with pytest.raises(OSError, match="native Windows supports read-only preflight"):
        safety.remove_success_manifest(output)
    assert not output.exists()


def test_lf_attributes_cover_exact_pinned_source_inventory():
    repo = Path(__file__).resolve().parents[2]
    trust = json.loads((repo / "cnn_pipeline/frozen_seed123_identity.json").read_text())
    expected = {f"cnn_pipeline/{name} text eol=lf" for name in trust["source_sha256"]}
    actual = {line for line in (repo / ".gitattributes").read_text().splitlines()
              if line and not line.startswith("#")}
    assert actual == expected
