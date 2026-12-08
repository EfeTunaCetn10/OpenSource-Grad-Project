"""Independent physical geometry and publication destination regressions."""

import json

import pytest

import frozen_output_safety as safety
import generate_stage2_programs as generator
from fpga_model import netprog
from stage2_program_verifier import verify_program
from test_inspect_frozen_artifacts import artifacts  # noqa: F401
from test_generate_stage2_programs import synthetic_golden  # noqa: F401


@pytest.mark.parametrize("field,value", [
    ("c_phys", 63), ("last_rows", 1), ("k_len", 63),
    ("stored_h", 2), ("tiles", 3), ("w_base", 5959),
])
def test_shared_packer_geometry_defect_cannot_publish(synthetic_golden, tmp_path,
                                                       monkeypatch, field, value):
    root, ptq, golden = synthetic_golden
    original = netprog.pack_model

    def faulty_pack(model):
        packed = original(model)
        packed["layers"][-1][field] = value
        return packed

    monkeypatch.setattr(netprog, "pack_model", faulty_pack)
    output = tmp_path / "programs"
    with pytest.raises(ValueError):
        generator.generate(ptq, root, golden, output)
    assert not (output / "stage2_program_manifest.json").exists()


@pytest.mark.parametrize("field,value", [("c_phys", 63), ("last_rows", 1)])
def test_verifier_rejects_consistently_corrupted_model_and_program(
        synthetic_golden, tmp_path, field, value):
    root, ptq, golden = synthetic_golden
    output = tmp_path / "valid"
    generator.generate(ptq, root, golden, output)
    packed = netprog.pack_model(json.loads((output / "frozen_netprog_model.json").read_text()))
    packed["layers"][-1][field] = value
    # The stream itself can be changed to agree with the same faulty value.
    program = output / "stage2_real_0.prog"
    lines = program.read_text().splitlines()
    address = "W 018 " if field == "c_phys" else "W 014 "
    first = next(i for i, line in enumerate(lines) if line == "# pass fc2 tile 0")
    index = next(i for i in range(first + 1, len(lines)) if lines[i].startswith(address))
    if field == "c_phys":
        lines[index] = "W 018 0000003F"
    else:
        old = int(lines[index].split()[2], 16)
        lines[index] = f"W 014 {(old & ~(15 << 18)) | (1 << 18):08X}"
    changed = tmp_path / "corrupt.prog"
    changed.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="physical geometry"):
        verify_program(changed, packed)


def test_resolved_parent_alias_is_duplicate_output(tmp_path):
    directory = tmp_path / "destination"
    directory.mkdir()
    (directory / "parent").symlink_to(directory, target_is_directory=True)
    with pytest.raises(ValueError, match="duplicate output destination"):
        safety.preflight([directory / "result", directory / "parent" / "result"], [])
