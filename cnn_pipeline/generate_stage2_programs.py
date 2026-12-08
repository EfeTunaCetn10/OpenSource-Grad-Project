"""Emit three frozen-model RTL programs with independent Task 4 expected outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from calibration import sha256
from frozen_ptq_to_netprog import write_model
from inspect_frozen_artifacts import LAYERS, inspect, require
from frozen_output_safety import preflight, protected_paths, publish_bytes, remove_success_manifest
from verify_frozen_weight_banks import BASES, verify
import netprog
import v3_ref
from gen_netprog_vectors import write_tb_meta
import gen_netprog_vectors

NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2")
OUT = ((48, 48, 24, 24), (24, 24, 12, 12), (12, 12, 12, 12),
       (12, 12, 6, 6), (6, 6, 3, 3), (1, 1, 1, 1), (1, 1, 1, 1))
TILES = (2, 3, 4, 4, 4, 8, 2)


def input_image(chw: list[int]) -> tuple[list, list[int]]:
    require(len(chw) == 6912 and all(type(v) is int and -128 <= v <= 127 for v in chw),
            "expected 6912 signed INT8 CHW input bytes")
    flat = [chw[(c * 48 + y) * 48 + x]
            for y in range(48) for x in range(48) for c in range(3)]
    image = [[[flat[(y * 48 + x) * 3 + c] for c in range(3)]
              for x in range(48)] for y in range(48)]
    words = [sum((flat[i + lane] & 255) << (8 * lane) for lane in range(8))
             for i in range(0, 6912, 8)]
    require(len(words) == 864, "input beat count mismatch")
    return image, words


def golden_output(logits: list[int]) -> list[int]:
    require(len(logits) == 10 and all(type(v) is int and -128 <= v <= 127 for v in logits),
            "expected ten signed FC2 logits")
    return [sum((logits[c] & 255) << (8 * c) for c in range(8)),
            (logits[8] & 255) | ((logits[9] & 255) << 8)]


def verify_geometry(packed: dict, q: dict) -> None:
    require(len(packed["layers"]) == 7 and packed["weight_end"] == 6086,
            "model geometry/weight envelope mismatch")
    for i, (layer, row) in enumerate(zip(packed["layers"], q["layers"], strict=True)):
        shape = LAYERS[i][1]
        require(layer["name"] == NAMES[i] and layer["w_base"] == BASES[i]
                and layer["tiles"] == TILES[i] and
                (layer["out_h"], layer["out_w"], layer["stored_h"], layer["stored_w"]) == OUT[i]
                and layer["pool"] is LAYERS[i][3]
                and layer["pad"] == (1 if len(shape) == 4 else 0)
                and layer["c_in"] == shape[1] and layer["c_out"] == shape[0],
                f"{NAMES[i]}: geometry/flag mismatch")
        count = shape[0]
        require(layer["bias_q"][:count] == row["bias_q"]
                and layer["m0"][:count] == row["M0"]
                and layer["n"][:count] == row["n"]
                and layer["relu"][:count] == [int(LAYERS[i][2])] * count,
                f"{NAMES[i]}: qparam mismatch")


def verify_program(path: Path, packed: dict) -> None:
    lines = path.read_text(encoding="ascii").splitlines()
    passes = [i for i, line in enumerate(lines) if line.startswith("# pass ")]
    require(len(passes) == 27, "expected 27 compute passes")
    swap = f"W {netprog.R.CONTROL:03X} {netprog._field('CONTROL', LAYER_SWAP=1):08X}"
    require(lines.count(swap) == 6, "expected six layer swaps")
    require(lines.count("S 0 360") == 2, "both Conv1 passes must consume 864-beat input")
    require([line for line in lines if line.startswith("M ")] == ["M 0 1", "M 1 1"],
            "expected two signed-logit output frames")
    weight_addr = f"W {netprog.R.W_ADDR:03X} "
    weight_data = f"W {netprog.R.W_DATA:03X} "
    require(sum(line.startswith(weight_addr) for line in lines) == 8
            and sum(line.startswith(weight_data) for line in lines) == 8 * 6086,
            "resident weight load count mismatch")
    cursor = lines.index("# weights") + 1
    for bank in range(8):
        require(lines[cursor] ==
                f"W {netprog.R.W_ADDR:03X} {(bank << netprog.R.W_ADDR_BANK_LSB):08X}",
                f"resident weight bank {bank} address mismatch")
        cursor += 1
        expected_bytes = [f"W {netprog.R.W_DATA:03X} {value:02X}" for value in
                          packed["banks"][bank][:6086]]
        require(lines[cursor:cursor + 6086] == expected_bytes,
                f"resident weight bank {bank} byte mismatch")
        cursor += 6086
    expected = [(layer, tile) for layer in packed["layers"] for tile in range(layer["tiles"])]
    for start, (layer, tile) in zip(passes, expected, strict=True):
        require(lines[start] == f"# pass {layer['name']} tile {tile}", "pass order mismatch")
        config = [f"W {addr:03X} {value:08X}" for addr, value in
                  netprog.config_words(layer, tile)]
        require(lines[start + 1:start + 1 + len(config)] == config,
                f"{layer['name']} tile {tile}: register configuration mismatch")


def read_mem(path: Path) -> list[int]:
    return [int(line, 16) for line in path.read_text(encoding="ascii").splitlines()]


def verify_fixture(stem: Path, expected_input: list[int], expected_output: list[int],
                   golden_pred: int, packed: dict) -> None:
    verify_program(stem.with_suffix(".prog"), packed)
    require(read_mem(Path(str(stem) + "_in.mem")) == expected_input,
            "HWC input packing mismatch")
    require(read_mem(Path(str(stem) + "_exp.mem")) == expected_output,
            "independent expected-output mismatch")
    meta = json.loads(Path(str(stem) + "_meta.json").read_text())
    require(meta["class_count"] == 10 and meta["expected_argmax"] == [golden_pred]
            and meta["input"] == {"layout": "HWC INT8", "frame_beats": 864, "offsets": [0]}
            and meta["logits"] == [{"image": 0, "offset": 0, "nbeats": 2, "count": 10}]
            and meta["weight_bytes_per_bank"] == 6086, "JSON metadata mismatch")
    require(read_mem(Path(str(stem) + "_meta.mem")) ==
            [0x4E504D31, 1, 10, 0, 2, 10, golden_pred], "TB metadata mismatch")
    decoded = [((expected_output[c // 8] >> (8 * (c % 8))) & 255)
               for c in range(10)]
    decoded = [v - 256 if v >= 128 else v for v in decoded]
    require(decoded == meta["golden_logits"], "signed FC2 output decode mismatch")
    require(expected_output[1] >> 16 == 0, "FC2 padded lanes must be zero")


def generate(artifact_root: Path, source_root: Path, golden_dir: Path, output_dir: Path) -> dict:
    artifact_root, source_root, golden_dir, output_dir = map(
        Path, (artifact_root, source_root, golden_dir, output_dir))
    checked = inspect(artifact_root, source_root=source_root)
    source_paths = [Path(checked["checkpoint"]), artifact_root / "artifact_manifest.json",
                    *(artifact_root / name for name in checked["artifact_hashes"])]
    source_before = {str(path): sha256(path) for path in source_paths}
    golden_path = golden_dir / "manifest.json"
    golden = json.loads(golden_path.read_text())
    require(golden["model"] == checked["model"]
            and golden["checkpoint_sha256"] == checked["checkpoint_sha256"]
            and golden["artifact_hashes"] == checked["artifact_hashes"]
            and len(golden["samples"]) == 3, "Task 4 golden provenance mismatch")
    golden_files = [golden_path] + [golden_dir / f"sample_{i}.json" for i in range(3)]
    protected = protected_paths(artifact_root, checked, source_root, extra=golden_files)
    destinations = [output_dir / "frozen_netprog_model.json"]
    for i in range(3):
        name = f"stage2_real_{i}"
        destinations.extend([output_dir / f"{name}.prog", *(output_dir / f"{name}_{suffix}"
                            for suffix in ("in.mem", "exp.mem", "meta.json", "meta.mem"))])
    destinations.append(output_dir / "stage2_program_manifest.json")
    preflight(destinations, protected)
    protected_before = {str(p.resolve()): sha256(p) for p in protected}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".stage2-programs-", dir=output_dir.parent))
    try:
        result = _generate_staged(artifact_root, source_root, golden_dir, golden,
                                  checked, source_before, source_paths, stage_dir)
        preflight(destinations, protected)
        require(protected_before == {str(p.resolve()): sha256(p) for p in protected},
                "protected input changed before publication")
        # Keep a previous success manifest from certifying a partial refresh.
        remove_success_manifest(destinations[-1])
        for destination in destinations:
            publish_bytes(destination, (stage_dir / destination.name).read_bytes())
        return result
    finally:
        shutil.rmtree(stage_dir)


def _generate_staged(artifact_root, source_root, golden_dir, golden, checked,
                     source_before, source_paths, output_dir):
    golden_path = golden_dir / "manifest.json"
    model_path = output_dir / "frozen_netprog_model.json"
    model = write_model(artifact_root, model_path, source_root=source_root)
    q = json.loads((artifact_root / "qparams.json").read_text())
    canonical = torch.load(artifact_root / "weights_int8.pt", map_location="cpu", weights_only=True)
    packed = netprog.pack_model(model)
    verify(packed, canonical)
    verify_geometry(packed, q)
    ref_path = Path(netprog.__file__).with_name("requant_ref.py")
    spec = importlib.util.spec_from_file_location("stage2_fpga_requant_ref", ref_path)
    require(spec is not None and spec.loader is not None, "FPGA requant reference unavailable")
    fpga_ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fpga_ref)
    records = []
    for i, item in enumerate(golden["samples"]):
        sample_path = golden_dir / f"sample_{i}.json"
        sample = json.loads(sample_path.read_text())
        require(sample["path"] == item["path"] and sample["image_sha256"] == item["image_sha256"]
                and sample["input_sha256"] == item["input_sha256"]
                and sample["logits"] == item["logits"] and sample["argmax"] == item["argmax"]
                and sample["logits"] == sample["outputs_chw_int8"]["fc2"],
                "golden sample/manifest mismatch")
        raw_input = bytes(v & 255 for v in sample["input_chw_int8"])
        require(hashlib.sha256(raw_input).hexdigest() == sample["input_sha256"],
                "golden input hash mismatch")
        image, expected_input = input_image(sample["input_chw_int8"])
        expected_output = golden_output(sample["logits"])
        name = f"stage2_real_{i}"
        with patch.object(v3_ref, "requant_ref", fpga_ref.requant_ref):
            emitted = netprog.emit_program(model, [image], output_dir, name)
        require(emitted["logits"] == [sample["logits"]],
                f"{name}: netprog/golden logits mismatch")
        netprog._write_mem(output_dir / f"{name}_exp.mem", expected_output, 64)
        meta = emitted["meta"]
        meta["expected_argmax"] = [sample["argmax"]]
        meta["golden_logits"] = sample["logits"]
        meta["expected_source"] = "Task 4 independent canonical golden"
        meta["golden_sample_sha256"] = sha256(sample_path)
        (output_dir / f"{name}_meta.json").write_text(
            json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        with patch.object(gen_netprog_vectors, "VECTORS", output_dir):
            write_tb_meta(name, meta)
        stem = output_dir / name
        verify_fixture(stem, expected_input, expected_output, sample["argmax"], packed)
        files = [stem.with_suffix(".prog"), *(output_dir / f"{name}_{suffix}" for suffix in
                  ("in.mem", "exp.mem", "meta.json", "meta.mem"))]
        records.append({"name": name, "sample_path": sample["path"],
                        "input_sha256": sample["input_sha256"],
                        "image_sha256": sample["image_sha256"],
                        "golden_sample_sha256": sha256(sample_path),
                        "files_sha256": {p.name: sha256(p) for p in files}})
    result = {"model": checked["model"], "checkpoint_sha256": checked["checkpoint_sha256"],
              "source_artifact_hashes": checked["artifact_hashes"],
              "golden_manifest_sha256": sha256(golden_path),
              "deployment_model_sha256": sha256(model_path),
              "passes_per_program": 27, "swaps_per_program": 6,
              "records": records}
    (output_dir / "stage2_program_manifest.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    require(source_before == {str(path): sha256(path) for path in source_paths},
            "frozen source artifact changed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--golden-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = generate(args.artifact_root, args.source_root, args.golden_dir, args.output_dir)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"INVALID real-model fixture: {exc}\n")
    print(f"PASS {len(result['records'])} programs x {result['passes_per_program']} passes / "
          f"{result['swaps_per_program']} swaps -> {args.output_dir}")


if __name__ == "__main__":
    main()
