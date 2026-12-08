"""Golden metadata and executable protocol mutation regressions."""

import hashlib
import json
from pathlib import Path

import pytest

from fpga_model import netprog
from generate_stage2_programs import generate, golden_output, validated_prediction, verify_program
from test_inspect_frozen_artifacts import artifacts  # noqa: F401
from test_generate_stage2_programs import synthetic_golden  # noqa: F401


@pytest.mark.parametrize("prediction", [10, -1, True, "0", 0.0, 1])
def test_invalid_argmax(prediction):
    with pytest.raises(ValueError, match="argmax"):
        validated_prediction([1] + [0] * 9, prediction, label="sample")


@pytest.mark.parametrize("logits", [[0] * 9, [0] * 11, [128] + [0] * 9,
                                     [-129] + [0] * 9, [True] + [0] * 9,
                                     [0.0] + [0] * 9, ["0"] + [0] * 9, None])
def test_invalid_raw_logits(logits):
    with pytest.raises(ValueError, match="ten signed"):
        golden_output(logits)


def test_first_maximum_and_negative_logits():
    assert validated_prediction([-7, -3, -3] + [-9] * 7, 1, label="tie") == 1
    assert golden_output([-128] * 10)[1] == 0x8080
    logits = [-9] * 8 + [-1, -4]
    assert validated_prediction(logits, 8, label="signed FC2") == 8
    assert golden_output(logits)[1] >> 16 == 0  # Six padded lanes cannot win argmax.
    with pytest.raises(ValueError, match="argmax"):
        validated_prediction([-7, -3, -3] + [-9] * 7, 2, label="tie")


@pytest.mark.parametrize("location", ["manifest", "sample"])
def test_all_argmax_ten_rejected(synthetic_golden, tmp_path, location):
    root, ptq, golden = synthetic_golden
    for i in range(3):
        path = golden / ("manifest.json" if location == "manifest" else f"sample_{i}.json")
        payload = json.loads(path.read_text())
        if location == "manifest":
            for item in payload["samples"]:
                item["argmax"] = 10
            path.write_text(json.dumps(payload))
            break
        payload["argmax"] = 10
        path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="argmax"):
        generate(ptq, root, golden, tmp_path / "invalid")


def test_emitter_prediction_disagreement(synthetic_golden, tmp_path, monkeypatch):
    root, ptq, golden = synthetic_golden
    original = netprog.emit_program

    def wrong_prediction(*args, **kwargs):
        result = original(*args, **kwargs)
        result["meta"]["expected_argmax"] = [1]
        return result

    monkeypatch.setattr(netprog, "emit_program", wrong_prediction)
    with pytest.raises(ValueError, match="argmax"):
        generate(ptq, root, golden, tmp_path / "invalid")


def test_complete_ordered_program_mutations(synthetic_golden, tmp_path):
    root, ptq, golden = synthetic_golden
    out = tmp_path / "valid"
    generate(ptq, root, golden, out)
    packed = netprog.pack_model(json.loads((out / "frozen_netprog_model.json").read_text()))
    original = (out / "stage2_real_0.prog").read_text().splitlines()
    assert verify_program(out / "stage2_real_0.prog", packed)["passes"] == 27

    def at(lines, prefix, occurrence=0):
        return [i for i, line in enumerate(lines) if line.startswith(prefix)][occurrence]

    def remove(lines, prefix, occurrence=0):
        lines.pop(at(lines, prefix, occurrence))

    def replace(lines, prefix, value, occurrence=0):
        lines[at(lines, prefix, occurrence)] = value

    cases = {
        "all START removed": lambda x: x.__setitem__(slice(None), [s for s in x if s != "W 004 00000001"]),
        "all COMMIT removed": lambda x: x.__setitem__(slice(None), [s for s in x if s != "W 0C0 00000001"]),
        "all POLL removed": lambda x: x.__setitem__(slice(None), [s for s in x if not s.startswith("P ")]),
        "all JOIN removed": lambda x: x.__setitem__(slice(None), [s for s in x if s != "J"]),
        "one START removed": lambda x: remove(x, "W 004 00000001"),
        "one COMMIT removed": lambda x: remove(x, "W 0C0"),
        "one POLL removed": lambda x: remove(x, "P "),
        "one JOIN removed": lambda x: remove(x, "J"),
        "duplicate START": lambda x: x.insert(at(x, "W 004 00000001"), "W 004 00000001"),
        "unexpected control": lambda x: x.insert(at(x, "W 004 00000001"), "W 004 00000000"),
        "reordered control": lambda x: x.insert(at(x, "W 0C0"), x.pop(at(x, "W 004 00000001"))),
        "premature end": lambda x: x.__delitem__(slice(-8, None)),
        "wrong POLL mask": lambda x: replace(x, "P ", "P 008 00000008 00000008"),
        "wrong status check": lambda x: replace(x, "R 008", "R 008 00000008 00000000"),
        "wrong register address": lambda x: replace(x, "W 010", "W 011 00000000"),
        "wrong geometry": lambda x: replace(x, "W 010", "W 010 00000000"),
        "wrong qparam": lambda x: replace(x, "W 044", "W 044 00010001"),
        "wrong weight base": lambda x: replace(x, "W 01C", "W 01C 00000001"),
        "missing layer swap": lambda x: remove(x, "W 004 00000008"),
        "extra layer swap": lambda x: x.insert(at(x, "W 004 00000008"), "W 004 00000008"),
        "wrong activation routing": lambda x: replace(x, "W 020", "W 020 00000007"),
        "wrong input length": lambda x: replace(x, "S ", "S 0 35F"),
        "wrong input reuse": lambda x: replace(x, "S ", "S 1 360", 1),
        "wrong FC2 output route": lambda x: replace(x, "M ", "M 2 1"),
        "wrong FC2 output length": lambda x: replace(x, "M ", "M 0 2"),
        "fake pass comments": lambda x: (remove(x, "W 004 00000001"), x.append("# pass fake tile 99")),
        "unknown command": lambda x: x.append("X 0"),
        "malformed command": lambda x: replace(x, "P ", "P 008 4"),
        "trailing command": lambda x: x.append("J"),
    }
    for label, mutation in cases.items():
        lines = original.copy()
        mutation(lines)
        path = tmp_path / "stage2_real_0.prog"
        path.write_text("\n".join(lines) + "\n")
        if label == "all START removed":
            # Simulate an adversary updating the adjacent success manifest too.
            manifest = json.loads((out / "stage2_program_manifest.json").read_text())
            updated_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest["records"][0]["files_sha256"]["stage2_real_0.prog"] = updated_hash
            rewritten = tmp_path / "rewritten_manifest.json"
            rewritten.write_text(json.dumps(manifest))
            assert json.loads(rewritten.read_text())["records"][0]["files_sha256"][
                "stage2_real_0.prog"] == updated_hash
        with pytest.raises(ValueError, match="."):
            verify_program(path, packed)
