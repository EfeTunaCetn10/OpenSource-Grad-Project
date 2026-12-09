#!/usr/bin/env python3
"""XSim regression runner (ADR-009 Katman 1 + Katman 2).

Compiles every source under rtl/ and tb/. By default it runs tests compatible
with the runtime RTL interface. Historical static-interface POC tests remain
available via --legacy (or together with current tests via --all). A test passes when XSim exits 0, its
output contains a PASS line, and it contains no error/failure marker.

Why XSim and not cocotb+Icarus: ADR-009 chose cocotb+Icarus because Vivado
was assumed absent and cocotb does not support XSim. Vivado 2025.1 is
installed on this machine and XSim runs the whole contract -- including
SystemVerilog assertions and encrypted Xilinx IP, which Icarus cannot do.
One simulator now covers both verification layers.

Usage:
    python sim/run_tests.py                # run everything
    python sim/run_tests.py tb_pe_os       # run named tests only
    python sim/run_tests.py --list         # list discovered tests
    python sim/run_tests.py --keep         # keep build dir on success

Vivado location is taken from $VIVADO_BIN, else $XILINX_VIVADO/bin, else a
short list of default install paths.
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
RTL_DIR = PROJECT / "rtl"
TB_DIR = PROJECT / "tb"
BUILD = PROJECT / "sim" / "build"

# These Person A POC tops instantiate the pre-runtime RTL parameter/port API.
# Keep their sources and expose them explicitly; they are not current RTL tests.
LEGACY_TOPS = {
    "tb_v3_pool_poc", "tb_maxpool2d_directed",
    "tb_v3_conv1_poc", "tb_v3_conv2_poc", "tb_v3_conv2_reader",
    "tb_v3_conv3_poc", "tb_v3_fc1_poc", "tb_v3_fc2_poc",
    "tb_v3_conv3_reader", "tb_v3_padding",
}

# A test is only green if it says so. Absence of failure is not success:
# an XSim run that ends early still exits 0.
PASS_RE = re.compile(r"\bPASS\b")
REPLAY_RE = re.compile(
    r"^PASS (\S+): images=(\d+) passes=(\d+) swaps=(\d+) completed=(\d+) "
    r"beats compared=(\d+) logits=(\d+) programs=(\d+) predicted classes=", re.M)
LAYER_RE = re.compile(
    r"^LAYER (\S+): index=(\d+) compared=(\d+) mismatches=(\d+) max_abs=(\d+) words=(\d+)$", re.M)
STAGE2_LAYER_VALUES = (9216, 3456, 4608, 1152, 288, 64)
STAGE2_LAYER_WORDS = (1152, 432, 576, 144, 36, 8)
FAIL_RE = re.compile(
    r"\bFAIL\b|\bFAILED\b|\bMISMATCH\b"
    r"|Error:|ERROR:"
    r"|\$error|\$fatal"
    r"|Assertion .* failed"
    r"|\bUNRESOLVED\b",
    re.IGNORECASE,
)

DEFAULT_VIVADO_DIRS = [
    r"C:\Vivado\2025.1\Vivado\bin",
    r"C:\Xilinx\Vivado\2025.1\bin",
    r"C:\Xilinx\Vivado\2024.2\bin",
    r"/tools/Xilinx/Vivado/2025.1/bin",
]


def find_vivado_bin() -> Path:
    env = os.environ.get("VIVADO_BIN")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
        raise SystemExit(f"VIVADO_BIN is set but not a directory: {env}")

    xv = os.environ.get("XILINX_VIVADO")
    if xv and (Path(xv) / "bin").is_dir():
        return Path(xv) / "bin"

    for cand in DEFAULT_VIVADO_DIRS:
        if Path(cand).is_dir():
            return Path(cand)

    on_path = shutil.which("xvlog")
    if on_path:
        return Path(on_path).parent

    raise SystemExit(
        "Could not locate Vivado. Set VIVADO_BIN to the directory holding "
        "xvlog/xelab/xsim."
    )


def tool(bin_dir: Path, name: str) -> str:
    """xvlog on Windows is a .bat wrapper; bare name has no exec bit."""
    bat = bin_dir / f"{name}.bat"
    if bat.exists():
        return str(bat)
    return str(bin_dir / name)


def ascii_guard() -> None:
    """Vivado silently mangles non-ASCII path characters into '?'.

    Observed 2026-09-26: a source under a directory named with an emoji is
    reported as "Can not find file" with the character replaced. Fail loudly
    here instead of debugging a phantom missing file later.
    """
    try:
        str(PROJECT).encode("ascii")
    except UnicodeEncodeError:
        raise SystemExit(
            f"Project path contains non-ASCII characters and Vivado cannot read it:\n"
            f"  {PROJECT}\n"
            f"Move or clone the repository to an ASCII-only path."
        )


# Each generator is paired with one file it must produce.  Checking a per
# generator sentinel rather than "any *.mem exists" matters: the requant
# vectors alone used to satisfy that test, so a second generator would have
# been skipped and its testbench would then fail on a missing file.
VECTOR_GENERATORS = [
    ("gen_requant_vectors.py", "req_y.mem"),
    ("gen_conv1_vectors.py", "c1_y.mem"),
    ("gen_act_buffer_vectors.py", "actbuf_frame0.mem"),
    ("gen_pool_vectors.py", "p1_y.mem"),
    ("gen_fc_vectors.py", "fc1_y.mem"),
    ("gen_v3_e2e_vectors.py", "v3e_img0_pred.mem"),
    ("gen_sys_vectors.py", "sys_ovf_done.mem"),
    ("gen_netprog_vectors.py", "np_v3_meta.json"),
    ("gen_prog_diag_vectors.py", "diag_axis_lane_meta.mem"),
    # Must stay LAST: lenet_ref imports pool_ref and fc_ref, so this entry
    # composes the other lanes' references instead of standing alone.
    ("gen_lenet_vectors.py", "lenet_pred.mem"),
]


def ensure_vectors() -> None:
    """Regenerate the $readmemh vectors if they are missing.

    They are deterministic (seeded) and several MB, so they are gitignored
    rather than committed -- which means a fresh clone has none and the tests
    that read them would fail on a missing file instead of a real defect.
    """
    vec_dir = PROJECT / "sim" / "vectors"
    for gen_name, sentinel in VECTOR_GENERATORS:
        gen = PROJECT / "model" / gen_name
        if not gen.exists():
            continue
        if (vec_dir / sentinel).exists():
            continue
        print(f"[vectors] generating vectors with {gen_name}")
        proc = subprocess.run(
            [sys.executable, str(gen)], cwd=str(PROJECT),
            capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise SystemExit(
                f"{gen_name} failed:\n{proc.stdout}\n{proc.stderr}"
            )


def sources() -> list[Path]:
    rtl = sorted(RTL_DIR.glob("*.sv"))
    tb = sorted(TB_DIR.glob("*.sv"))
    if not rtl:
        raise SystemExit(f"No RTL sources found under {RTL_DIR}")
    return rtl + tb


def discover_tests() -> list[str]:
    tops: list[str] = []
    for f in sorted(TB_DIR.glob("*.sv")):
        for m in re.finditer(r"^\s*module\s+(tb_\w+)", f.read_text(encoding="utf-8", errors="replace"), re.M):
            tops.append(m.group(1))
    return tops


def run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace"
    )
    return proc.returncode, proc.stdout + proc.stderr


def replay_acceptance(top: str, output: str, stage2: bool = False) -> bool:
    """Require an exact replay completion line with nonzero measured coverage."""
    matches = [m for m in REPLAY_RE.finditer(output) if m.group(1) == top]
    if len(matches) != 1:
        return False
    images, passes, swaps, completed, beats, logits, programs = map(int, matches[0].groups()[1:])
    if not (images > 0 and programs > 0 and passes > 0 and completed == passes
            and beats >= images and logits >= images):
        return False
    if not stage2:
        return True
    if (images, passes, swaps, completed, beats, logits, programs) != (1, 27, 6, 27, 2, 10, 1):
        return False
    layers = [m for m in LAYER_RE.finditer(output) if m.group(1) == top]
    return len(layers) == 6 and all(
        tuple(map(int, match.groups()[1:])) == (index, values, 0, 0, words)
        for index, (match, values, words) in enumerate(zip(
            layers, STAGE2_LAYER_VALUES, STAGE2_LAYER_WORDS, strict=True)))


def preflight_stage2(program_dir: Path, index: int, *, source_root: Path | None = None,
                     artifact_root: Path | None = None,
                     golden_dir: Path | None = None) -> None:
    """Validate frozen identity, success hashes, golden data and program protocol."""
    repo = PROJECT.parent
    pipeline = repo / "cnn_pipeline"
    sys.path.insert(0, str(pipeline))
    try:
        verifier = importlib.import_module("verify_stage2_replay")
        source_root = source_root or repo.with_name("OpenSource-Grad-Project")
        artifact_root = artifact_root or (source_root / "cnn_pipeline/outputs/"
                                          "model_v3_48_deep_pool_refine_seed123_cpu_60epochs/insects/ptq")
        golden_dir = golden_dir or pipeline / "outputs/stage2/golden"
        files = verifier.validate(program_dir, golden_dir, artifact_root, source_root, index)
        intermediate = importlib.import_module("stage2_intermediate")
        layer_fixture = intermediate.fixture_bytes(golden_dir / f"sample_{index}.json")
    finally:
        sys.path.remove(str(pipeline))
    vector_dir = PROJECT / "sim/vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        shutil.copyfile(path, vector_dir / path.name)
    (vector_dir / f"stage2_real_{index}_layers.mem").write_bytes(layer_fixture)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*", help="test tops to run (default: all)")
    ap.add_argument("--list", action="store_true", help="list tests and exit")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--legacy", action="store_true", help="run historical static-interface POC tests")
    group.add_argument("--all", action="store_true", help="run current and historical tests")
    ap.add_argument("--keep", action="store_true", help="keep build dir")
    ap.add_argument("--verbose", "-v", action="store_true", help="always show output")
    ap.add_argument("--stage2-program-dir", type=Path,
                    help="preflight real frozen fixtures and replay exactly one selected image")
    ap.add_argument("--stage2-image", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--stage2-source-root", type=Path)
    ap.add_argument("--stage2-artifact-root", type=Path)
    ap.add_argument("--stage2-golden-dir", type=Path)
    args = ap.parse_args()

    if not args.stage2_program_dir and any((args.stage2_source_root,
                                            args.stage2_artifact_root,
                                            args.stage2_golden_dir)):
        ap.error("Stage 2 source paths require --stage2-program-dir")

    ascii_guard()

    all_tests = discover_tests()
    if args.list:
        for t in all_tests:
            print(f"{t}  {'legacy' if t in LEGACY_TOPS else 'current'}")
        return 0

    current = [t for t in all_tests if t not in LEGACY_TOPS]
    legacy = [t for t in all_tests if t in LEGACY_TOPS]
    selected = ([f"stage2_replay_{args.stage2_image}"] if args.stage2_program_dir else
                args.tests or (legacy if args.legacy else all_tests if args.all else current))
    if args.stage2_program_dir and args.tests:
        ap.error("--stage2-program-dir selects the one-image Stage 2 replay itself")
    if not args.tests and not args.legacy and not args.all:
        print(f"[suite] current: {len(current)} tests; historical legacy: {len(legacy)} excluded (use --legacy or --all)")
    unknown = [t for t in selected if t not in all_tests and not
               (args.stage2_program_dir and t == f"stage2_replay_{args.stage2_image}")]
    if unknown:
        print(f"Unknown test(s): {', '.join(unknown)}")
        print(f"Available: {', '.join(all_tests) or '(none)'}")
        return 2
    if not selected:
        print("No tb_* modules found -- nothing to run.")
        return 2

    bin_dir = find_vivado_bin()
    ensure_vectors()
    if args.stage2_program_dir:
        try:
            preflight_stage2(args.stage2_program_dir, args.stage2_image,
                             source_root=args.stage2_source_root,
                             artifact_root=args.stage2_artifact_root,
                             golden_dir=args.stage2_golden_dir)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            print(f"FAIL Stage 2 fixture preflight: {exc}")
            return 1
    BUILD.mkdir(parents=True, exist_ok=True)

    srcs = sources()
    rel = [os.path.relpath(s, BUILD) for s in srcs]
    print(f"[xvlog] compiling {len(rel)} file(s)")
    rc, out = run([tool(bin_dir, "xvlog"), "-sv", "--incr", *rel], BUILD)
    if rc != 0 or "ERROR" in out:
        print(out)
        print("FAIL: compilation failed")
        return 1

    results: list[tuple[str, bool, str]] = []
    for top in selected:
        snap = f"{top}_snap"
        rc, out = run(
            [tool(bin_dir, "xelab"), "-debug", "off", "-top", top, "-snapshot", snap],
            BUILD,
        )
        if rc != 0 or "ERROR" in out:
            results.append((top, False, f"elaboration failed\n{out}"))
            continue

        rc, out = run([tool(bin_dir, "xsim"), snap, "-runall"], BUILD)
        replay = top in {"tb_prog_e2e", "tb_axis_lane", "tb_fc1_order"} or top.startswith("stage2_replay_")
        ok = (rc == 0 and bool(PASS_RE.search(out)) and not FAIL_RE.search(out)
              and (not replay or replay_acceptance(top if top != "tb_axis_lane" and
                  top != "tb_fc1_order" else ("T_AXI_LANE_001" if top == "tb_axis_lane"
                  else "T_FC1_ORDER_001"), out, top.startswith("stage2_replay_"))))
        results.append((top, ok, out))

    print()
    width = max(len(t) for t, _, _ in results)
    failed = 0
    for top, ok, out in results:
        print(f"  {top.ljust(width)}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failed += 1
        if args.verbose or not ok:
            for line in out.splitlines():
                print(f"      | {line}")

    total = len(results)
    print(f"\n{total - failed}/{total} passed")

    if failed == 0 and not args.keep:
        shutil.rmtree(BUILD, ignore_errors=True)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
