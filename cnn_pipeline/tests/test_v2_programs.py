"""Use V2_ML_ROOT and the real V2 replay directory. Mutations are private copies."""
import json
import os
from pathlib import Path
import shutil

import pytest

import generate_v2_programs as gen
import verify_v2_programs as v

PROGRAMS = Path(os.environ.get("V2_PROGRAM_DIR", v.BASE/"program_v1"))


@pytest.fixture(scope="module")
def source():
    if not os.getenv("V2_ML_ROOT"):
        pytest.skip("set V2_ML_ROOT for V2 replay tests")
    return v.inputs(Path(os.environ["V2_ML_ROOT"]))


def test_real_programs(source):
    assert v.verify(PROGRAMS, source)
    reports = json.loads((PROGRAMS/v.MANIFEST).read_bytes())["records"]
    assert len(reports) == 10
    for r in reports:
        assert (r["starts"], r["swaps"], r["instructions"]) == (27,7,50590)
        assert [t["read"] for t in r["trace"]] == ["axis",0,1,0,1,0,1,0]
        assert [t["write"] for t in r["trace"]] == [0,1,0,1,0,1,0,"axis"]


@pytest.mark.parametrize("fault", [
    "missing_start", "extra_start", "missing_swap", "misplaced_swap", "layer", "tile",
    "weight_address", "weight_byte", "base", "reserved", "stride", "kernel", "pad",
    "pool", "source", "destination", "last_rows", "bias", "multiplier", "shift", "relu",
    "commit", "poll", "clean", "clear", "join", "input_length", "output_length",
    "offset", "trailing", "bad_hex"])
def test_semantic_mutations(fault, source):
    raw = (PROGRAMS/"v2_real_0.prog").read_bytes()
    start = b"W 004 00000001\n"
    swap = b"W 004 00000008\n"
    removals = dict(missing_start=start, missing_swap=swap, commit=b"W 0C0 00000001\n",
                    poll=b"P 008 00000004 00000004\n", clean=b"R 008 00000028 00000000\n",
                    clear=b"W 008 00000004\n", join=b"J\n")
    flips = dict(weight_address=(40,1), weight_byte=(44,1), base=(28,1), reserved=(16,1<<31),
                 stride=(16,1<<15), kernel=(16,1<<9), pad=(16,1<<17), pool=(32,2),
                 source=(32,1), destination=(32,4), last_rows=(20,1<<18),
                 bias=(64,1), multiplier=(68,1), shift=(72,1), relu=(72,256))
    if fault in removals:
        bad = raw.replace(removals[fault], b"", 1)
    elif fault in flips:
        addr, mask = flips[fault]
        token = f"W {addr:03X} ".encode()
        at = raw.index(token)+len(token)
        end = raw.index(b"\n",at)
        bad = raw[:at]+f"{int(raw[at:end],16)^mask:08X}".encode()+raw[end:]
    elif fault in ("layer","tile"):
        blocks = raw.split(b"# pass ")
        a,b = (2,4) if fault == "layer" else (2,3)
        blocks[a],blocks[b] = blocks[b],blocks[a]
        bad = b"# pass ".join(blocks)
    elif fault == "misplaced_swap":
        bad = raw.replace(swap,b"",1).replace(start,swap+start,1)
    elif fault == "extra_start":
        bad = raw.replace(start,start*2,1)
    elif fault == "trailing":
        bad = raw + b"J\n"
    else:
        before,after = dict(input_length=(b"S 0 360",b"S 0 35F"), output_length=(b"M 1 1",b"M 1 2"),
                            offset=(b"M 1 1",b"M 0 1"), bad_hex=(start,b"W 004 XXXXXXXX\n"))[fault]
        bad = raw.replace(before,after,1)
    assert bad != raw
    with pytest.raises(ValueError):
        v.verify_program(bad, source[1], source[-1])


@pytest.mark.parametrize("suffix", ["_in.mem","_exp.mem","_meta.mem","_layers.mem","_meta.json"])
def test_fixture_mutations(suffix, source):
    name = "v2_real_0"
    p = {s:(PROGRAMS/(name+s)).read_bytes() for s in v.SUFFIXES}
    if suffix == "_meta.json":
        meta = json.loads(p[suffix])
        meta["logits"][0]["nbeats"] = 1
        p[suffix] = json.dumps(meta).encode()
    else:
        p[suffix] = p[suffix][:-17] if suffix != "_meta.mem" else p[suffix][:-9]
    with pytest.raises(ValueError):
        v.fixture(name, p, source[2][0], source[3])


def test_manifest_and_overwrite(tmp_path, source):
    folder = tmp_path/"replay"
    shutil.copytree(PROGRAMS,folder)
    with pytest.raises(FileExistsError):
        gen.generate(tmp_path/"ml",folder)
    p = folder/v.MANIFEST
    meta = json.loads(p.read_bytes())
    meta["banks_sha256"] = "0"*64
    p.write_bytes(v.banks.encode(meta))
    with pytest.raises(ValueError, match="manifest"):
        v.verify(folder,source)


def test_rehashed_bad_program(tmp_path, source):
    folder = tmp_path/"replay"
    shutil.copytree(PROGRAMS,folder)
    prog = folder/"v2_real_0.prog"
    raw = prog.read_bytes().replace(b"M 1 1\n",b"M 1 2\n")
    prog.write_bytes(raw)
    p = folder/v.MANIFEST
    meta = json.loads(p.read_bytes())
    meta["records"][0]["files"][prog.name] = v.banks.sha(raw)
    p.write_bytes(v.banks.encode(meta))
    with pytest.raises(ValueError, match="expected M"):
        v.verify(folder,source)
