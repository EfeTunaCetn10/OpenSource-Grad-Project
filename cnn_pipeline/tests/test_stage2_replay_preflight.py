"""The real replay gate rejects stale or altered fixtures before simulation."""

import json
import hashlib
import os
import shutil
from pathlib import Path

import pytest

from verify_stage2_replay import validate
from test_frozen_remediation_a import PTQ, REAL

REPO = Path(__file__).resolve().parents[2]
PROGRAMS = Path(os.environ.get("STAGE2_TEST_PROGRAM_DIR",
                               str(REPO / "cnn_pipeline/outputs/stage2/program")))
GOLDEN = Path(os.environ.get("STAGE2_TEST_GOLDEN_DIR",
                             str(REPO / "cnn_pipeline/outputs/stage2/golden")))


def test_authentic_single_image_preflight():
    files = validate(PROGRAMS, GOLDEN, PTQ, REAL, 0)
    assert len(files) == 5


@pytest.mark.parametrize("target", ["program", "metadata", "expected", "manifest"])
def test_preflight_rejects_changed_fixture(tmp_path, target):
    directory = tmp_path / "program"
    shutil.copytree(PROGRAMS, directory)
    name = {"program": "stage2_real_0.prog",
            "metadata": "stage2_real_0_meta.mem",
            "expected": "stage2_real_0_exp.mem",
            "manifest": "stage2_program_manifest.json"}[target]
    path = directory / name
    if target == "manifest":
        payload = json.loads(path.read_text())
        payload["passes_per_program"] = 26
        path.write_text(json.dumps(payload))
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        validate(directory, GOLDEN, PTQ, REAL, 0)


@pytest.mark.parametrize("target", ["program", "expected"])
def test_preflight_rejects_bad_fixture_even_with_updated_hash(tmp_path, target):
    directory = tmp_path / "program"
    shutil.copytree(PROGRAMS, directory)
    name = "stage2_real_0.prog" if target == "program" else "stage2_real_0_exp.mem"
    path = directory / name
    if target == "program":
        lines = path.read_text().splitlines()
        lines.remove("W 004 00000001")
        path.write_text("\n".join(lines) + "\n")
    else:
        lines = path.read_text().splitlines()
        lines[0] = f"{int(lines[0], 16) ^ 1:016X}"
        path.write_text("\n".join(lines) + "\n")
    manifest_path = directory / "stage2_program_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["records"][0]["files_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        validate(directory, GOLDEN, PTQ, REAL, 0)
