"""Independent single-image CHW reference. No PTQ, netprog or adapter imports."""
import io

import numpy as np
from PIL import Image

NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "fc1", "fc2")
POOLS = {"conv2", "conv4", "conv5", "conv6"}


def preprocess(raw, mean, std, scale):
    with Image.open(io.BytesIO(raw)) as image:
        rgb = image.convert("RGB").resize((48, 48), Image.Resampling.BILINEAR)
    x = np.asarray(rgb, dtype=np.float32) / np.float32(255)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    scaled = x.astype(np.float64) / scale
    lower = np.floor(scaled)
    signed = np.clip(lower + (scaled - lower >= 0.5), -127, 127).astype(np.int8)
    return np.ascontiguousarray(signed.transpose(2, 0, 1))


def wrap32(x):
    return (np.asarray(x, dtype=np.int64) + 2**31) % 2**32 - 2**31


def mac(x, weights):
    if x.dtype != np.int8 or weights.dtype != np.int8:
        raise ValueError("MAC requires signed INT8")
    # K <= 1024. Exact int64 sums reduced modulo 2**32 equal per-add wrap.
    if weights.ndim == 2:
        return wrap32(weights.astype(np.int64) @ x.ravel(order="C"))
    if weights.ndim != 4 or weights.shape[2:] != (3, 3) or x.ndim != 3:
        raise ValueError("expected OI33 and CHW")
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return wrap32(np.einsum("cyxij,ocij->oyx", windows, weights, dtype=np.int64))


def requant(acc, bias, m0, shift, relu):
    if acc.dtype != np.int64 or acc.ndim not in (1, 3):
        raise ValueError("expected integer C or CHW")
    def channels(values, low, high):
        a = np.asarray(values)
        if (a.dtype.kind != "i" or a.shape != (len(acc),)
                or np.any(a < low) or np.any(a > high)):
            raise ValueError("invalid channel parameters")
        return a.astype(np.int64).reshape((-1,) + (1,) * (acc.ndim - 1))

    a = wrap32(wrap32(acc) + channels(bias, -(2**31), 2**31-1))
    product = a * channels(m0, 65536, 131071)
    n = channels(shift, 0, 63)
    # Largest rounding offset 2**62 plus a signed < 2**49 product fits int64.
    half = np.where(n == 0, 0, np.int64(1) << np.maximum(n-1, 0))
    raw = (product + half) >> n
    return raw.clip(0 if relu else -128, 127).astype(np.int8)


def pool(x):
    c, h, w = x.shape
    return x.reshape(c, h//2, 2, w//2, 2).max(axis=(2, 4))


def classify(logits):
    if logits.shape not in ((10,), (16,)) or logits.dtype != np.int8:
        raise ValueError("expected ten signed logits or two output beats")
    return int(np.argmax(logits[:10]))


def forward(image, layers, weights):
    """Return pre-pool outputs and the actual post-layer tensors in canonical order."""
    x = image
    pre, post = {}, {}
    for name, params in zip(NAMES, layers, strict=True):
        dots = mac(x, weights[params["name"]+".weight"])
        x = requant(dots, params["bias_q"], params["M0"], params["n"], name != "fc2")
        if name in POOLS:
            pre[name] = x
            x = pool(x)
        post[name] = x
    return pre, post


def activation_bytes(chw):
    """Tile, raster y/x, lane; byte zero is the least significant lane."""
    if chw.dtype != np.int8:
        raise ValueError("expected INT8 activation")
    if chw.ndim == 1:
        chw = chw[:, None, None]
    c, h, w = chw.shape
    return chw.reshape(c//8, 8, h, w).transpose(0, 2, 3, 1).tobytes()
