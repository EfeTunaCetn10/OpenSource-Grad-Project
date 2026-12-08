"""Preflight one frozen replay fixture before passing it to XSim."""

import hashlib
import json
from pathlib import Path

from inspect_frozen_artifacts import inspect, require
from verify_frozen_weight_banks import verify as verify_banks
from stage2_program_verifier import verify_program
from stage2_geometry import validate_packed_geometry
from generate_stage2_programs import (golden_output, input_image, read_mem,
                                      validated_prediction, verify_geometry)
from fpga_model import netprog
import torch


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(program_dir: Path, golden_dir: Path, artifact_root: Path,
             source_root: Path, index: int) -> list[Path]:
    program_dir, golden_dir, artifact_root, source_root = map(
        Path, (program_dir, golden_dir, artifact_root, source_root))
    require(index in (0, 1, 2), "Stage 2 image index must be 0, 1 or 2")
    checked = inspect(artifact_root, source_root=source_root)
    manifest = json.loads((program_dir / "stage2_program_manifest.json").read_text())
    golden_path = golden_dir / "manifest.json"
    require(manifest["model"] == checked["model"] and
            manifest["checkpoint_sha256"] == checked["checkpoint_sha256"] and
            manifest["source_artifact_hashes"] == checked["artifact_hashes"] and
            manifest["golden_manifest_sha256"] == digest(golden_path) and
            manifest["passes_per_program"] == 27 and
            manifest["swaps_per_program"] == 6 and len(manifest["records"]) == 3,
            "Stage 2 success manifest/provenance mismatch")
    model_path = program_dir / "frozen_netprog_model.json"
    require(manifest["deployment_model_sha256"] == digest(model_path),
            "deployment model hash mismatch")
    packed = netprog.pack_model(model_path)
    validate_packed_geometry(packed)
    verify_banks(packed, torch.load(artifact_root / "weights_int8.pt",
                                    map_location="cpu", weights_only=True))
    verify_geometry(packed, json.loads((artifact_root / "qparams.json").read_text()))
    golden = json.loads(golden_path.read_text())
    require(golden["model"] == checked["model"] and
            golden["checkpoint_sha256"] == checked["checkpoint_sha256"] and
            golden["artifact_hashes"] == checked["artifact_hashes"] and
            len(golden["samples"]) == 3, "golden provenance mismatch")
    record = manifest["records"][index]
    name = f"stage2_real_{index}"
    require(record["name"] == name, "fixture record order mismatch")
    files = [program_dir / f"{name}.prog", *(
        program_dir / f"{name}_{suffix}" for suffix in
        ("in.mem", "exp.mem", "meta.json", "meta.mem"))]
    require(set(record["files_sha256"]) == {path.name for path in files},
            "fixture file list mismatch")
    for path in files:
        require(digest(path) == record["files_sha256"][path.name],
                f"fixture hash mismatch: {path.name}")
    summary = verify_program(files[0], packed)
    require(summary["passes"] == 27 and summary["swaps"] == 6,
            "fixture executable protocol mismatch")
    sample_path = golden_dir / f"sample_{index}.json"
    sample = json.loads(sample_path.read_text())
    item = golden["samples"][index]
    require(digest(sample_path) == record["golden_sample_sha256"] and
            sample["logits"] == item["logits"] and
            sample["argmax"] == item["argmax"] and
            sample["input_sha256"] == item["input_sha256"] == record["input_sha256"] and
            sample["image_sha256"] == item["image_sha256"] == record["image_sha256"] and
            sample["path"] == item["path"] == record["sample_path"],
            "golden sample/manifest mismatch")
    validated_prediction(sample["logits"], sample["argmax"], label=name)
    _, input_words = input_image(sample["input_chw_int8"])
    require(read_mem(files[1]) == input_words and
            read_mem(files[2]) == golden_output(sample["logits"]),
            "fixture data disagrees with canonical golden")
    meta = json.loads(files[3].read_text())
    require(meta["class_count"] == 10 and meta["expected_argmax"] == [sample["argmax"]]
            and meta["logits"] == [{"image": 0, "offset": 0, "nbeats": 2, "count": 10}]
            and meta["golden_logits"] == sample["logits"]
            and meta["input"] == {"layout": "HWC INT8", "frame_beats": 864, "offsets": [0]}
            and read_mem(files[4]) == [0x4E504D31, 1, 10, 0, 2, 10, sample["argmax"]],
            "replay metadata mismatch")
    return files
