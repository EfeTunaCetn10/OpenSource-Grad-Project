"""Generate isolated one-image V2 replay programs. Does not invoke simulation."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from fpga_model import gen_netprog_vectors, netprog
from inspect_frozen_artifacts import require
import v2_ptq_to_netprog as adapter
import verify_v2_programs as verifier
from verify_v2_weight_banks import encode


def generate(root, output):
    output = Path(output).absolute()
    adapter._destination(root, output/verifier.MANIFEST)
    if output.exists():
        raise FileExistsError(output)
    require(not any(output.is_relative_to(verifier.BASE/k)
                    for k in ("golden_v1","weight_banks_v1")), "protected fixture")
    source = verifier.inputs(root)
    _, _, records, files, _ = source
    model = adapter.convert(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work)
        for i, record in enumerate(records):
            name = f"v2_real_{i}"
            prefix = record["directory"] + "/"
            image = np.frombuffer(files[prefix+"input.hwc.bin"], dtype=np.int8).reshape(48,48,3)
            emitted = netprog.emit_program(model, [image.tolist()], stage, name)
            require(emitted["logits"] == [record["logits"]], f"{name}: golden mismatch")
            with patch.object(gen_netprog_vectors, "VECTORS", stage):
                gen_netprog_vectors.write_tb_meta(name, emitted["meta"])
            with (stage/(name+"_layers.mem")).open("xb") as stream:
                for key in ("conv1","conv2","conv3","conv4","conv5","conv6","fc1"):
                    raw = files[prefix+key+".bin"]
                    for j in range(0, len(raw), 8):
                        stream.write(f"{int.from_bytes(raw[j:j+8], 'little'):016X}\n".encode("ascii"))
        report = verifier.audit(stage, source)
        output.mkdir(exist_ok=False)
        for f in stage.iterdir():
            with (output/f.name).open("xb") as dest:
                dest.write(f.read_bytes())
        with (output/verifier.MANIFEST).open("xb") as dest:
            dest.write(encode(report))
    return verifier.verify(output, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=verifier.BASE/"program_v1")
    args = parser.parse_args()
    print("PASS", generate(args.ml_root, args.output_dir))
