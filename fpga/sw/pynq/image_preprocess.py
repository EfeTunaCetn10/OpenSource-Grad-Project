"""Portable frozen CNN image-to-signed-INT8 preprocessing (Pillow + NumPy only)."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


DEFAULT_CONFIG = Path(__file__).with_name("frozen_input_config.json")
# SHA-256 of the trusted JSON object serialized with sorted keys and compact separators.
# This pins every deployment parameter without maintaining a second numeric copy.
TRUSTED_CONFIG_SHA256 = "08a7b6937a3cb2cedb03edb97dcfc483b63f6ca19e64548b7f7f8f33ebb10646"


def load_config(config=DEFAULT_CONFIG):
    """Load and validate the portable frozen-input configuration."""
    if isinstance(config, (str, Path)):
        try:
            config = json.loads(Path(config).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load input configuration: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("input configuration must be a JSON object")
    if config.get("model_version") != "v3_48_deep_pool_refine":
        raise ValueError("wrong frozen model version")
    if config.get("image_size") != [48, 48] or config.get("channels") != 3:
        raise ValueError("unsupported frozen input geometry")
    for key in ("checkpoint_sha256", "qparams_sha256"):
        digest = config.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"invalid {key}")
    for key in ("mean", "std"):
        values = config.get(key)
        if not isinstance(values, list) or len(values) != 3 or any(
            type(x) not in (float, int) or not math.isfinite(x) for x in values
        ):
            raise ValueError(f"{key} must contain three finite numbers")
        with np.errstate(over="ignore"):
            converted = np.asarray(values, dtype=np.float32)
        if not np.isfinite(converted).all():
            raise ValueError(f"{key} must remain finite in float32")
        if key == "std" and any(x <= 0 or np.float32(x) == 0 for x in values):
            raise ValueError("std must remain positive in float32")
    scale = config.get("input_scale")
    if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("input_scale must be finite and positive")
    try:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError(f"invalid input configuration: {exc}") from exc
    if hashlib.sha256(canonical).hexdigest() != TRUSTED_CONFIG_SHA256:
        raise ValueError("frozen input configuration identity mismatch")
    return config


def quantize_normalized(normalized, scale):
    """Match canonical float64 division, tie-toward-+inf rounding and clipping."""
    if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("input_scale must be finite and positive")
    values = np.asarray(normalized)
    if values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("normalized values must be finite float32")
    scaled = values.astype(np.float64) / np.float64(scale)
    if not np.isfinite(scaled).all():
        raise ValueError("non-finite scaled values")
    floors = np.floor(scaled)
    rounded = floors + (scaled - floors >= 0.5)
    return np.clip(rounded, -127, 127).astype(np.int8)


def preprocess_image(image_path, config=DEFAULT_CONFIG):
    """Return dense C-contiguous (48, 48, 3) signed INT8 RGB HWC input."""
    cfg = load_config(config)
    try:
        with open(image_path, "rb") as stream:
            with Image.open(stream) as image:
                rgb = image.convert("RGB")
                resized = rgb.resize((48, 48), Image.Resampling.BILINEAR)
                pixels = np.asarray(resized, dtype=np.uint8)
    except (OSError, TypeError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError(f"cannot decode image {image_path}: {exc}") from exc
    if pixels.shape != (48, 48, 3):
        raise ValueError("decoded image has unexpected shape")
    values = pixels.astype(np.float32)
    values = np.divide(values, np.float32(255), dtype=np.float32)
    mean = np.asarray(cfg["mean"], dtype=np.float32)
    std = np.asarray(cfg["std"], dtype=np.float32)
    values = np.subtract(values, mean, dtype=np.float32)
    values = np.divide(values, std, dtype=np.float32)
    return np.ascontiguousarray(quantize_normalized(values, cfg["input_scale"]))
