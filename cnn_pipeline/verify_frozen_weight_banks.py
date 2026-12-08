"""Independently check netprog bank packing against frozen canonical weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from frozen_ptq_to_netprog import convert
from inspect_frozen_artifacts import LAYERS, require, sha256
from fpga_model.netprog import pack_model

BASES = (0, 54, 486, 1350, 2502, 3654, 5958)
END = 6086
CAPACITY = 8192
NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2")


def verify(packed: dict, canonical: dict) -> dict:
    """Check every logical byte, padded lane and unused bank address."""
    banks, layers = packed["banks"], packed["layers"]
    require(len(banks) == 8 and all(len(bank) == CAPACITY for bank in banks),
            "expected eight 8192-byte banks")
    require(len(layers) == 7 and packed["weight_end"] == END, "weight envelope mismatch")
    occupied = [set() for _ in range(8)]
    logical = padded = 0
    ranges = []
    for index, ((source, shape, relu, pool), name, base) in enumerate(
            zip(LAYERS, NAMES, BASES, strict=True)):
        layer = layers[index]
        oc_count = shape[0]
        k_len = 1
        for dim in shape[1:]:
            k_len *= dim
        tiles = (oc_count + 7) // 8
        end = base + tiles * k_len
        require(layer["name"] == name and layer["w_base"] == base
                and layer["k_len"] == k_len and layer["tiles"] == tiles
                and layer["c_out"] == oc_count and end <= CAPACITY,
                f"{name}: wrong layer address or dimensions")
        weight = canonical[source + ".weight"]
        require(isinstance(weight, torch.Tensor) and tuple(weight.shape) == shape
                and weight.dtype == torch.int8, f"{name}: invalid canonical tensor")
        for oc in range(tiles * 8):
            bank, tile = oc % 8, oc // 8
            for k in range(k_len):
                addr = base + tile * k_len + k
                require(addr < CAPACITY and addr not in occupied[bank],
                        f"{name}: overlap or out-of-range address {addr} bank {bank}")
                occupied[bank].add(addr)
                if oc < oc_count:
                    if name == "fc1":
                        # HWC k maps to canonical CHW index without using adapter ordering.
                        y, rem = divmod(k, 3 * 32)
                        x, channel = divmod(rem, 32)
                        expected = int(weight[oc, channel * 9 + y * 3 + x])
                    else:
                        expected = int(weight.reshape(oc_count, k_len)[oc, k])
                    logical += 1
                else:
                    expected = 0
                    padded += 1
                require(banks[bank][addr] == (expected & 0xFF),
                        f"{name}: bank {bank} address {addr} weight mismatch")
            if oc >= oc_count:
                require(layer["bias_q"][oc] == 0 and layer["m0"][oc] == 65536
                        and layer["n"][oc] == 1 and layer["relu"][oc] == 0,
                        f"{name}: invalid padded qparams at channel {oc}")
        ranges.append((name, base, end - 1))
    require(all(positions == set(range(END)) for positions in occupied),
            "bank address gap or overlap")
    require(all(all(value == 0 for value in bank[END:]) for bank in banks),
            "nonzero weight beyond used bank addresses")
    require(logical == 48304 and padded == 384, "weight count mismatch")
    return {"logical": logical, "padded": padded, "banks": 8,
            "used_per_bank": END, "max_address": END - 1,
            "capacity_per_bank": CAPACITY, "ranges": ranges}


def verify_real(artifact_root: Path, *, source_root: Path | None = None) -> dict:
    artifact_root = Path(artifact_root)
    before = {name: sha256(artifact_root / name) for name in
              ("qparams.json", "weights_int8.pt", "artifact_manifest.json")}
    model = convert(artifact_root, source_root=source_root)
    canonical = torch.load(artifact_root / "weights_int8.pt", map_location="cpu",
                           weights_only=True)
    result = verify(pack_model(model), canonical)
    require(before == {name: sha256(artifact_root / name) for name in before},
            "frozen source changed during verification")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    try:
        result = verify_real(args.artifact_root, source_root=args.source_root)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"INVALID weight banking: {exc}\n")
    print(f"PASS {result['logical']} logical + {result['padded']} padded weights; "
          f"{result['banks']} banks x {result['used_per_bank']}/{result['capacity_per_bank']}")
    for name, first, last in result["ranges"]:
        print(f"{name}: {first}-{last}")


if __name__ == "__main__":
    main()
