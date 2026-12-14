"""Frozen Stage 2 hardware geometry, derived without the deployment packer."""

from inspect_frozen_artifacts import LAYERS

NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2")
ROWS = 8
BANK_DEPTH = 8192
ACT_DEPTH = 4608


def expected_layers() -> tuple[list[dict], int]:
    """Derive the physical storage contract from trusted logical layer shapes."""
    h = w = 48
    previous_channels = 3
    previous_tiles = 0
    base = 0
    result = []
    for index, (_, shape, relu, pool) in enumerate(LAYERS):
        conv = len(shape) == 4
        c_out, c_in = shape[:2]
        kh, kw = shape[2:] if conv else (1, 1)
        logical_in = previous_channels if conv else h * w * previous_channels
        if c_in != logical_in:
            raise ValueError(f"{NAMES[index]}: frozen reduction topology mismatch")
        pad = 1 if conv else 0
        out_h, out_w = (h + 2 * pad - kh + 1, w + 2 * pad - kw + 1) if conv else (1, 1)
        if pool and (out_h % 2 or out_w % 2):
            raise ValueError(f"{NAMES[index]}: invalid pooled dimensions")
        stored_h, stored_w = (out_h // 2, out_w // 2) if pool else (out_h, out_w)
        tiles = (c_out + ROWS - 1) // ROWS
        c_phys = c_in if index == 0 else ROWS * previous_tiles * (h * w if not conv else 1)
        k_len = c_in * kh * kw
        end = base + tiles * k_len
        if not (c_in <= c_phys <= 511 and k_len <= 1024 and
                tiles * stored_h * stored_w <= ACT_DEPTH and end <= BANK_DEPTH):
            raise ValueError(f"{NAMES[index]}: hardware storage envelope exceeded")
        result.append(dict(name=NAMES[index], kind="conv" if conv else "fc",
                           c_in=c_in, c_out=c_out, c_phys=c_phys,
                           kh=kh, kw=kw, pad=pad, pool=pool, relu=int(relu),
                           out_h=out_h, out_w=out_w, stored_h=stored_h, stored_w=stored_w,
                           tiles=tiles, last_rows=c_out % ROWS, k_len=k_len,
                           w_base=base, src_sel=int(index != 0),
                           dst_sel=int(index == len(LAYERS) - 1)))
        base = end
        h, w, previous_channels, previous_tiles = stored_h, stored_w, c_out, tiles
    return result, base


def validate_packed_geometry(packed: dict) -> list[dict]:
    expected, end = expected_layers()
    if packed.get("weight_end") != end or len(packed.get("layers", [])) != len(expected):
        raise ValueError("frozen weight envelope/layer count mismatch")
    for index, (actual, contract) in enumerate(zip(packed["layers"], expected, strict=True)):
        for key, value in contract.items():
            if key == "relu":
                logical = contract["c_out"]
                padded = contract["tiles"] * ROWS
                if actual.get("relu") != [value] * logical + [0] * (padded - logical):
                    raise ValueError(f"{contract['name']}.relu: physical channel mismatch")
                continue
            if actual.get(key) != value:
                raise ValueError(f"{contract['name']}.{key}: physical geometry mismatch")
    return expected
