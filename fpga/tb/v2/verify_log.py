"""Read-only XSim evidence check. No Vivado or simulator dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

GOLD_SHA = "b6a1c33300ea18dbcff7821ef159b77faecb152c6fcbfe784cb2b3b12aff5e6b"
WORDS = (2304, 1152, 1152, 432, 144, 45, 8)


def check(log, image, runs, golden):
    if runs < 1 or not 0 <= image < 10:
        raise ValueError("invalid run count or image")
    raw = (golden / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != GOLD_SHA:
        raise ValueError("golden manifest identity")
    manifest = json.loads(raw)
    record = manifest["records"][image]
    name = record["directory"] + "/fc2.bin"
    data = (golden / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["files"][name]["sha256"]:
        raise ValueError("FC2 identity")
    logits = list(struct.unpack("10b", data))
    pred = logits.index(max(logits))
    if logits != record["logits"] or pred != record["argmax"]:
        raise ValueError("inconsistent golden logits")

    text = log.read_text()
    if re.search(r"FAIL|Fatal:|ERROR:", text, re.I):
        raise ValueError(f"{log}: failure diagnostic")
    if re.findall(r"^# xsim .*?-testplusarg V2_IMAGE=(\S+)", text, re.M) != [str(image)]:
        raise ValueError(f"{log}: fixture selection")
    expected = [f"V2_LAYER index={i} words={n} mismatches=0" for i, n in enumerate(WORDS)]
    for i, word in enumerate(struct.unpack("<QQ", data + bytes(6))):
        expected.append(f"OBSERVED tb_v2_replay M offset={i} beat=0 data={word:016x} expected={word:016x}")
    # Poll count may vary, but at least 30 reads and 27 polls must complete.
    expected.append("COUNTS")
    expected.extend(f"V2_LOGIT class={i} signed={v}" for i, v in enumerate(logits))
    expected.extend([f"PASS tb_v2_replay image={image} predicted={pred} logits=10 mismatches=0", "FINISH"])
    lines = [line for line in text.splitlines()
             if line.startswith(("V2_", "OBSERVED ", "PASS ", "$finish"))]
    if len(lines) != runs * len(expected):
        raise ValueError(f"{log}: missing or extra records")
    reads = []
    for i, line in enumerate(lines):
        target = expected[i % len(expected)]
        if target == "COUNTS":
            match = re.fullmatch(
                r"V2_COUNTS aw=50503 w=50503 b=50503 ar=(\d+) r=\1 loads=49624 writes=49624 "
                r"inputs=864 starts=27 go=27 done=27 swaps=7 words=5237 outputs=2 stalls=6", line)
            if match and int(match[1]) >= 57:
                reads.append(int(match[1]))
                continue
        elif target == "FINISH":
            if line.startswith("$finish called at time") and 'tb_v2_replay.sv"' in line:
                continue
        elif line == target:
            continue
        raise ValueError(f"{log}: record {i}, expected {target}, got {line}")
    return dict(image=image, runs=runs, reads=reads, prediction=pred, logits=logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("image", type=int)
    parser.add_argument("runs", type=int, nargs="?", default=1)
    parser.add_argument("--golden", type=Path,
                        default=Path(__file__).resolve().parents[3] / "cnn_pipeline/outputs/v2/golden_v1")
    args = parser.parse_args()
    print(json.dumps(check(args.log, args.image, args.runs, args.golden)))
