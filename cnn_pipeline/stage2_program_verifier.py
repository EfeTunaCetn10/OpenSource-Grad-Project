"""Independent, ordered static verifier for one-image Stage 2 netprog files.

The driver interprets W/R/P/S/M/J in order. Comments have no execution effect.
This module checks the complete instruction stream and decodes register fields;
it never calls the program emitter or its config-word encoder.
"""

from __future__ import annotations

import re
from pathlib import Path

from fpga_model import accel_regs as R
from stage2_geometry import validate_packed_geometry


ARITY = {"W": 2, "R": 3, "P": 3, "S": 2, "M": 2, "J": 0}
# The driver parses base-16 Python integers. Accept its unsigned spellings,
# including optional 0x prefixes and digit separators, while bounding widths.
HEX = re.compile(r"\+?(?:0[xX])?[0-9A-Fa-f](?:_?[0-9A-Fa-f])*\Z")


def instructions(path: Path) -> list[tuple[int, str, tuple[int, ...]]]:
    result = []
    for line_no, raw in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        parts = raw.split("#", 1)[0].split()
        if not parts:
            continue
        op = parts[0]
        if op not in ARITY or len(parts) != ARITY[op] + 1 or any(
                HEX.fullmatch(token) is None for token in parts[1:]):
            raise ValueError(f"line {line_no}: malformed or unsupported instruction")
        args = tuple(int(token, 16) for token in parts[1:])
        if any(value > 0xFFFFFFFF for value in args):
            raise ValueError(f"line {line_no}: operand exceeds 32 bits")
        if op in ("W", "R", "P") and args[0] > 0xFFF:
            raise ValueError(f"line {line_no}: register address exceeds 12 bits")
        result.append((line_no, op, args))
    return result


def _fields(reg: str, word: int, expected: dict[str, int], location: str) -> None:
    mask = 0
    for field, want in expected.items():
        lsb = getattr(R, f"{reg}_{field}_LSB")
        width = getattr(R, f"{reg}_{field}_WIDTH")
        bits = ((1 << width) - 1) << lsb
        if want < 0 or want >= 1 << width or (word & bits) >> lsb != want:
            raise ValueError(f"{location}: {reg}.{field} mismatch")
        mask |= bits
    if word & ~mask:
        raise ValueError(f"{location}: {reg} reserved/unsupported bits set")


def verify_program(path: Path, packed: dict) -> dict[str, int]:
    """Require the complete legal seven-layer, single-image execution protocol."""
    expected_geometry = validate_packed_geometry(packed)
    stream = instructions(Path(path))
    cursor = 0
    passes = swaps = 0

    def take(op: str, *args: int, label: str = "instruction") -> None:
        nonlocal cursor
        if cursor >= len(stream):
            raise ValueError(f"{label}: premature program termination")
        line_no, actual_op, actual_args = stream[cursor]
        if (actual_op, actual_args) != (op, args):
            raise ValueError(f"{label}: line {line_no}: expected {op} {args}, got {actual_op} {actual_args}")
        cursor += 1

    def register(addr: int, reg: str, fields: dict[str, int], label: str) -> None:
        nonlocal cursor
        if cursor >= len(stream):
            raise ValueError(f"{label}: premature program termination")
        line_no, op, args = stream[cursor]
        if op != "W" or len(args) != 2 or args[0] != addr:
            raise ValueError(f"{label}: line {line_no}: register address/order mismatch")
        _fields(reg, args[1], fields, f"{label} line {line_no}")
        cursor += 1

    take("R", R.VERSION, 0xFFFF, R.REGMAP_VERSION, label="version check")
    banks = packed["banks"]
    end = packed["weight_end"]
    if len(banks) != 8 or end != 6086 or any(len(bank) != 8192 for bank in banks):
        raise ValueError("resident weight envelope mismatch")
    for bank, data in enumerate(banks):
        register(R.W_ADDR, "W_ADDR", {"ADDR": 0, "BANK": bank},
                 f"resident weight bank {bank} address")
        for address in range(end):
            register(R.W_DATA, "W_DATA", {"DATA": data[address]},
                     f"resident weight bank {bank} byte {address}")

    layers = packed["layers"]
    if len(layers) != 7:
        raise ValueError("expected seven layers")
    for index, layer in enumerate(layers):
        geometry = expected_geometry[index]
        for tile in range(layer["tiles"]):
            label = f"{layer['name']} tile {tile}"
            register(R.LAYER_CFG, "LAYER_CFG", {
                "C_IN": geometry["c_in"], "KH": geometry["kh"], "KW": geometry["kw"],
                "STRIDE": 1, "PAD": geometry["pad"], "OUT_H": geometry["out_h"],
                "OUT_W": geometry["out_w"]}, label)
            register(R.LAYER_CFG2, "LAYER_CFG2", {"C_PHYS": geometry["c_phys"]}, label)
            register(R.W_BASE, "W_BASE", {"ADDR": geometry["w_base"]}, label)
            register(R.TILE_CFG, "TILE_CFG", {
                "TILE_IDX": tile, "TILE_COUNT": geometry["tiles"], "BYPASS": 0,
                "PARAM_SRC": 0, "LAST_ROWS": geometry["last_rows"]}, label)
            register(R.DP_CFG, "DP_CFG", {
                "SRC_SEL": geometry["src_sel"], "POOL_EN": int(geometry["pool"]),
                "DST_SEL": geometry["dst_sel"]}, label)
            for bank in range(8):
                channel = tile * 8 + bank
                register(getattr(R, f"BIAS_Q{bank}"), f"BIAS_Q{bank}",
                         {"VALUE": layer["bias_q"][channel] & 0xFFFFFFFF}, label)
                register(getattr(R, f"M0_{bank}"), f"M0_{bank}",
                         {"VALUE": layer["m0"][channel]}, label)
                register(getattr(R, f"SHIFT_RELU{bank}"), f"SHIFT_RELU{bank}",
                         {"SHIFT": layer["n"][channel],
                          "RELU": layer["relu"][channel]}, label)
            take("W", R.COMMIT, 1, label=f"{label} COMMIT")
            if index == 0:
                take("S", 0, 864, label=f"{label} input frame reuse")
            if index == len(layers) - 1:
                take("M", tile, 1, label=f"{label} signed output transfer")
            take("W", R.CONTROL, 1, label=f"{label} START")
            take("P", R.STATUS, 1 << R.STATUS_DONE_LSB, 1 << R.STATUS_DONE_LSB,
                 label=f"{label} completion POLL")
            clean = (1 << R.STATUS_ERROR_LSB) | (1 << R.STATUS_ABORTED_LSB)
            take("R", R.STATUS, clean, 0, label=f"{label} status error check")
            take("W", R.STATUS, 1 << R.STATUS_DONE_LSB, label=f"{label} DONE clear")
            take("J", label=f"{label} DMA JOIN")
            passes += 1
        if index < len(layers) - 1:
            take("W", R.CONTROL, 1 << R.CONTROL_LAYER_SWAP_LSB,
                 label=f"{layer['name']} layer swap")
            swaps += 1
    take("R", R.ERROR, 0xFF, 0, label="final ERROR check")
    take("R", R.ERR_DETAIL, 0xFFFF, 0, label="final ERR_DETAIL check")
    if cursor != len(stream):
        raise ValueError(f"line {stream[cursor][0]}: unexpected trailing instruction")
    if passes != 27 or swaps != 6:
        raise ValueError("actual pass/layer-swap count mismatch")
    return {"passes": passes, "swaps": swaps, "instructions": len(stream)}
