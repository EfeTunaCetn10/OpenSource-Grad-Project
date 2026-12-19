"""Create V2 bank initialization files only. No network program generation."""
import argparse
from pathlib import Path

from fpga_model.netprog import pack_model
import v2_ptq_to_netprog as adapter
import verify_v2_weight_banks as independent


def generate(ml_root, directory):
    directory = Path(directory).absolute()
    adapter._destination(ml_root, directory/"manifest.json")
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    manifest, tensors = independent.canonical(ml_root)
    packed = pack_model(adapter.convert(ml_root))
    independent.check_metadata(packed)
    independent.verify(packed["banks"], tensors)
    directory.mkdir(parents=True, exist_ok=False)
    for name, bank in zip(independent.FILES, packed["banks"], strict=True):
        with (directory/name).open("xb") as f:
            f.write("".join(f"{byte:02X}\n" for byte in bank).encode("ascii"))
    # Only publish a success manifest after reloading and checking all physical bytes.
    report = independent.audit(directory, manifest, tensors)
    with (directory/"manifest.json").open("xb") as f:
        f.write(independent.encode(report))
    return independent.verify_files(ml_root, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=adapter.OUTPUT_ROOT/"weight_banks_v1")
    args = parser.parse_args()
    print("PASS", generate(args.ml_root, args.output_dir))
