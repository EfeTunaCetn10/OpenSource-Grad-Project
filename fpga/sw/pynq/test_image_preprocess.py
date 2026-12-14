"""Portable preprocessing and frozen real-image byte-equivalence tests."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


HERE = Path(__file__).resolve().parent
STAGE2 = HERE.parents[2]
ORIGINAL = Path(os.environ.get("FROZEN_SOURCE_ROOT", STAGE2.parent / "OpenSource-Grad-Project"))
spec = importlib.util.spec_from_file_location("image_preprocess", HERE / "image_preprocess.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _fixture_paths(index):
    golden = STAGE2 / f"cnn_pipeline/outputs/stage2/golden/sample_{index}.json"
    memory = STAGE2 / f"cnn_pipeline/outputs/stage2/program/stage2_real_{index}_in.mem"
    if not golden.is_file() or not memory.is_file():
        pytest.skip("existing Stage 2 golden/program fixtures unavailable")
    sample = json.loads(golden.read_text(encoding="utf-8"))
    image = ORIGINAL / sample["path"]
    if not image.is_file():
        pytest.skip("authentic validation image unavailable")
    return sample, image, memory


def _memory_bytes(path):
    # Each ASCII hex word represents one 64-bit AXI beat; lane zero is its LSB.
    lines = path.read_text(encoding="ascii").splitlines()
    assert len(lines) == 864
    assert all(len(line) == 16 and all(c in "0123456789abcdefABCDEF" for c in line) for line in lines)
    return b"".join(int(line, 16).to_bytes(8, "little") for line in lines)


@pytest.mark.parametrize("index", range(3))
def test_authentic_stage2_input_exact(index):
    sample, image, memory = _fixture_paths(index)
    assert hashlib.sha256(image.read_bytes()).hexdigest() == sample["image_sha256"]
    result = module.preprocess_image(image)
    assert result.shape == (48, 48, 3) and result.dtype == np.int8 and result.flags.c_contiguous
    expected_chw = np.asarray(sample["input_chw_int8"], dtype=np.int8).reshape(3, 48, 48)
    expected_hwc = expected_chw.transpose(1, 2, 0)
    assert np.array_equal(result, expected_hwc)
    assert result.tobytes() == _memory_bytes(memory)
    assert hashlib.sha256(expected_chw.tobytes()).hexdigest() == sample["input_sha256"]
    assert np.array_equal(result, module.preprocess_image(image))


def test_rgb_conversion_and_hwc_order(tmp_path):
    # Mode conversion is performed before resize, as in torchvision pil_loader.
    path = tmp_path / "rgba.png"
    pixels = np.zeros((48, 48, 4), dtype=np.uint8)
    pixels[..., 0], pixels[..., 1], pixels[..., 2], pixels[..., 3] = 255, 128, 0, 1
    Image.fromarray(pixels, "RGBA").save(path)
    result = module.preprocess_image(path)
    cfg = module.load_config()
    rgb = np.asarray([255, 128, 0], dtype=np.float32) / np.float32(255)
    normalized = (rgb - np.asarray(cfg["mean"], dtype=np.float32)) / np.asarray(cfg["std"], dtype=np.float32)
    expected = module.quantize_normalized(normalized, cfg["input_scale"])
    assert result.shape == (48, 48, 3)
    assert result.dtype == np.int8 and result.flags.c_contiguous and result.nbytes == 6912
    assert np.all(result == expected)


def test_rounding_negative_ties_boundaries_and_clipping():
    x = np.asarray([-200.0, -127.6, -2.5, -1.5, -0.5, -0.49, 0.49, 0.5, 1.5, 126.5, 127.5, 200.0], dtype=np.float32)
    got = module.quantize_normalized(x, 1.0)
    assert got.tolist() == [-127, -127, -2, -1, 0, 0, 0, 1, 2, 127, 127, 127]


@pytest.mark.parametrize("change", [
    {"image_size": [32, 32]}, {"channels": 1}, {"model_version": "other"},
    {"mean": [0, 0]}, {"std": [1, 0, 1]}, {"input_scale": 0},
    {"input_scale": float("nan")}, {"qparams_sha256": "bad"},
    {"mean": [1e300, 0, 0]},
    {"mean": [0.0, 0.0, 0.0]}, {"std": [0.2, 0.2, 0.2]},
    {"input_scale": 0.05}, {"checkpoint_sha256": "0" * 64},
    {"qparams_sha256": "0" * 64},
])
def test_invalid_config(change):
    cfg = dict(module.load_config())
    cfg.update(change)
    with pytest.raises(ValueError):
        module.load_config(cfg)


def test_valid_config_interface_and_tampered_file(tmp_path):
    cfg = module.load_config()
    assert module.load_config(dict(reversed(list(cfg.items())))) == cfg
    alternate = tmp_path / "config.json"
    alternate.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    assert module.load_config(alternate) == cfg
    cfg["mean"] = [0.0, 0.0, 0.0]
    alternate.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch"):
        module.load_config(alternate)


def test_bad_path_and_bad_file(tmp_path):
    with pytest.raises(ValueError, match="cannot decode image"):
        module.preprocess_image(tmp_path / "missing.jpg")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="cannot decode image"):
        module.preprocess_image(bad)
    with pytest.raises(ValueError, match="cannot decode image"):
        module.preprocess_image(None)


def test_portable_config_tracks_frozen_sources():
    cfg = module.load_config()
    qpath = ORIGINAL / "cnn_pipeline/outputs/model_v3_48_deep_pool_refine_seed123_cpu_60epochs/insects/ptq/qparams.json"
    cpath = ORIGINAL / "cnn_pipeline/outputs/model_v3_48_deep_pool_refine_seed123_cpu_60epochs/insects/best.pt"
    if not qpath.is_file() or not cpath.is_file():
        pytest.skip("frozen source artifacts unavailable")
    assert hashlib.sha256(qpath.read_bytes()).hexdigest() == cfg["qparams_sha256"]
    assert hashlib.sha256(cpath.read_bytes()).hexdigest() == cfg["checkpoint_sha256"]
    q = json.loads(qpath.read_text(encoding="utf-8"))
    assert q["activation_scales"]["input"] == cfg["input_scale"]
    assert q["model_version"] == cfg["model_version"]
    import torch  # Offline provenance only; never imported by image_preprocess.
    checkpoint = torch.load(cpath, map_location="cpu", weights_only=False)
    assert checkpoint["model_name"] == "CompactCNNV3_48DeepPoolRefine"
    assert checkpoint["mean"] == cfg["mean"]
    assert checkpoint["std"] == cfg["std"]
    assert checkpoint["image_size"] == cfg["image_size"]
    assert checkpoint["input_channels"] == cfg["channels"]


def test_import_and_execute_with_torch_and_pynq_blocked(tmp_path):
    image = tmp_path / "rgb.png"
    Image.new("RGB", (48, 48), (1, 2, 3)).save(image)
    script = """
import builtins, importlib.util, sys
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'torchvision', 'pynq'}:
        raise ImportError('blocked dependency: ' + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
spec = importlib.util.spec_from_file_location('portable', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.preprocess_image(sys.argv[2]).shape == (48, 48, 3)
assert not any(x.split('.')[0] in {'torch', 'torchvision', 'pynq'} for x in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", script, str(HERE / "image_preprocess.py"), str(image)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
