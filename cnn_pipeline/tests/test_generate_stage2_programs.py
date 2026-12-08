"""Focused tests for the real-model program assembly contract."""

import hashlib
import json
from pathlib import Path

import pytest

from generate_stage2_programs import (generate, golden_output, input_image,
                                      read_mem, verify_program)
from fpga_model import netprog
from inspect_frozen_artifacts import inspect
from test_inspect_frozen_artifacts import artifacts  # noqa: F401


def test_dense_hwc_lane_order():
    chw = [0] * 6912
    chw[0], chw[2304], chw[4608], chw[1] = -128, -1, 7, 42
    image, words = input_image(chw)
    assert image[0][0] == [-128, -1, 7]
    assert image[0][1] == [42, 0, 0]
    assert len(words) == 864
    assert words[0] & 0xFFFFFF == 0x07FF80
    assert (words[0] >> 24) & 0xFF == 42


def test_signed_fc2_frames():
    logits = [-128, -1, 0, 1, 2, 3, 4, 127, -5, -9]
    words = golden_output(logits)
    assert len(words) == 2
    assert words[0] & 0xFFFF == 0xFF80
    assert words[1] == 0xF7FB
    with pytest.raises(ValueError, match="ten signed"):
        golden_output(logits[:-1])


@pytest.fixture
def synthetic_golden(artifacts, tmp_path):
    root, ptq, *_ = artifacts
    checked = inspect(ptq, source_root=root)
    golden_dir = tmp_path / "golden"
    golden_dir.mkdir()
    zero = [0] * 6912
    input_sha = hashlib.sha256(bytes(6912)).hexdigest()
    records = []
    for i in range(3):
        sample = {"path": f"validation/sample_{i}.jpg", "image_sha256": f"image-{i}",
                  "label": i, "class": checked["classes"][i],
                  "input_sha256": input_sha, "input_chw_int8": zero,
                  "outputs_chw_int8": {"fc2": [0] * 10},
                  "logits": [0] * 10, "argmax": 0}
        (golden_dir / f"sample_{i}.json").write_text(json.dumps(sample))
        records.append({key: sample[key] for key in
                        ("path", "image_sha256", "input_sha256", "label", "class", "logits", "argmax")})
    (golden_dir / "manifest.json").write_text(json.dumps({
        "model": checked["model"], "checkpoint_sha256": checked["checkpoint_sha256"],
        "artifact_hashes": checked["artifact_hashes"], "samples": records}))
    return root, ptq, golden_dir


def test_program_structure_metadata_and_determinism(synthetic_golden, tmp_path):
    root, ptq, golden_dir = synthetic_golden
    first = tmp_path / "first"
    second = tmp_path / "second"
    result = generate(ptq, root, golden_dir, first)
    generate(ptq, root, golden_dir, second)
    assert result["passes_per_program"] == 27
    assert result["swaps_per_program"] == 6
    assert len(result["records"]) == 3
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {
        p.name: p.read_bytes() for p in second.iterdir()}
    packed = netprog.pack_model(json.loads((first / "frozen_netprog_model.json").read_text()))
    for i in range(3):
        stem = first / f"stage2_real_{i}"
        assert len(read_mem(Path(str(stem) + "_in.mem"))) == 864
        assert read_mem(Path(str(stem) + "_exp.mem")) == [0, 0]
        assert read_mem(Path(str(stem) + "_meta.mem")) == [0x4E504D31, 1, 10, 0, 2, 10, 0]
        meta = json.loads(Path(str(stem) + "_meta.json").read_text())
        assert meta["expected_source"] == "Task 4 independent canonical golden"
        program = stem.with_suffix(".prog")
        lines = program.read_text().splitlines()
        lines[lines.index("S 0 360")] = "S 1 360"
        program.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="input frame reuse"):
            verify_program(program, packed)
        program.write_bytes((second / program.name).read_bytes())
        lines = program.read_text().splitlines()
        key = f"W {netprog.R.W_DATA:03X} "
        position = next(j for j, line in enumerate(lines) if line.startswith(key))
        lines[position] = key + "FF" if lines[position] != key + "FF" else key + "00"
        program.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="resident weight bank 0 byte"):
            verify_program(program, packed)
        program.write_bytes((second / program.name).read_bytes())


def test_expected_outputs_must_match_independent_golden(synthetic_golden, tmp_path):
    root, ptq, golden_dir = synthetic_golden
    path = golden_dir / "sample_0.json"
    sample = json.loads(path.read_text())
    sample["logits"][0] = 1
    sample["outputs_chw_int8"]["fc2"][0] = 1
    sample["argmax"] = 0
    path.write_text(json.dumps(sample))
    manifest_path = golden_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["samples"][0]["logits"] = sample["logits"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="netprog/golden logits mismatch"):
        generate(ptq, root, golden_dir, tmp_path / "bad")
