"""Set V2_ML_ROOT to the read-only ML cnn_pipeline directory for integration tests."""
import copy
import hashlib
import os
from pathlib import Path

import pytest

import inspect_v2_artifacts as v


@pytest.fixture(scope="module")
def root():
    if not os.getenv("V2_ML_ROOT"):
        pytest.skip("V2_ML_ROOT not configured")
    return Path(os.environ["V2_ML_ROOT"])


@pytest.fixture(scope="module")
def artifacts(root):
    return v.inputs(root)


def test_valid(artifacts):
    result = v.validate(*artifacts)
    assert result["logical_weights"] == 49240
    assert result["padding"] == 384 and result["packed_bytes"] == 49624
    assert result["geometry"]["folded"] == 49450
    assert result["geometry"]["mac"] == 7903360
    assert result["geometry"]["bank"] == 6203
    assert [x["base"] for x in result["layers"]] == [0,27,171,459,891,1755,3195,6075]
    assert (result["starts"], result["swaps"]) == (27,7)


def test_bad_manifest_before_parse(tmp_path):
    (tmp_path/v.MANIFEST).write_bytes(b"not json")
    with pytest.raises(ValueError, match="hash mismatch"):
        v.inspect(tmp_path)


@pytest.mark.parametrize("mode", ["missing", "changed", "substituted"])
def test_payload_before_deserialization(root, tmp_path, mode, monkeypatch):
    # Redirect one verified path to a scratch root.
    real = v.verified
    key = v.PTQ+"weights_int8.pt"
    path = tmp_path/key
    path.parent.mkdir(parents=True)
    if mode == "changed":
        path.write_bytes((root/key).read_bytes()+b"x")
    elif mode == "substituted":
        path.write_bytes((root/(v.PTQ+"validation_logits.pt")).read_bytes())

    def lookup(base, name, digest):
        return real(tmp_path if name == key else base, name, digest)

    monkeypatch.setattr(v, "verified", lookup)
    monkeypatch.setattr(v.torch, "load", lambda *a, **kw: pytest.fail("premature load"))
    with pytest.raises((FileNotFoundError, ValueError), match="weights_int8.pt"):
        v.inspect(root)


@pytest.mark.parametrize("key", ["../outside","a/../x","./x","/abs","C:/x","a\\x","a//x"])
def test_confined(tmp_path, key):
    with pytest.raises(ValueError, match="unsafe path"):
        v.verified(tmp_path, key, "x")


@pytest.mark.parametrize("kind", ["file", "directory", "hardlink"])
def test_alias(tmp_path, kind):
    base = tmp_path/"base"
    base.mkdir()
    target = tmp_path/"outside"
    target.write_bytes(b"valid")
    if kind == "directory":
        (base/"alias").symlink_to(tmp_path, target_is_directory=True)
        key = "alias/outside"
    else:
        key = "alias"
        if kind == "file":
            (base/key).symlink_to(target)
        else:
            (base/key).hardlink_to(target)
    with pytest.raises(ValueError, match="alias"):
        v.verified(base, key, hashlib.sha256(b"valid").hexdigest())


@pytest.mark.parametrize("field,error", [
    ("class","class order"), ("pool","topology"), ("fc","topology"),
    ("mean","mean"), ("scale","scales"), ("M0","requant"), ("n","requant"),
    ("bias_q","linkage"), ("weight","linkage"), ("row","hardware profile"),
    ("arith","arithmetic"), ("stats","activation statistics"),
])
def test_semantics(artifacts, field, error):
    m, q, ck, weights, stats = copy.deepcopy(artifacts)
    first = q["layers"][0]
    if field == "class":
        q["classes"].reverse()
    elif field == "pool":
        first["pool_after"] = True
    elif field == "fc":
        q["layers"][6]["shape"][1] = 288
    elif field == "mean":
        ck["config"]["mean"][0] = 0
    elif field == "scale":
        first["s_y"] = -1
    elif field in ("M0", "n", "bias_q"):
        first[field][0] += 1
    elif field == "weight":
        weights["0.weight"].flatten()[0] ^= 1
    elif field == "row":
        m["hardware"]["layers"][0]["row"] = 513
    elif field == "arith":
        m["arithmetic"] = "ties to even"
    elif field == "stats":
        stats["activations"]["input"]["samples"] -= 1
    with pytest.raises(ValueError, match=error):
        v.validate(m, q, ck, weights, stats)


@pytest.mark.parametrize("width", [7, 16, 24, 136])
def test_invalid_profile(width):
    # Misalignment, excessive next input row, activation storage, tile count.
    with pytest.raises(ValueError, match="unsupported geometry|storage overflow"):
        v.geometry((("C1",0,0,width,False), *v.V2[1:]))
