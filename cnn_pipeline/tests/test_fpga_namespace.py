"""The historical ML oracle and deployment reference coexist in one interpreter."""

import subprocess
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("first", ["ml", "fpga"])
def test_import_order_and_independent_arithmetic(first):
    code = f"""
import importlib, sys
if {first!r} == 'ml':
    import requant_ref as ml
    import fpga_model.requant_ref as fpga
else:
    import fpga_model.requant_ref as fpga
    import requant_ref as ml
import candidate_requant_params
import integer_layer_ref
import fpga_model.v3_ref as v3
import fpga_model.netprog as netprog
import generate_frozen_golden
import generate_stage2_programs
assert ml.__name__ == 'requant_ref'
assert fpga.__name__ == 'fpga_model.requant_ref'
assert ml.__file__ != fpga.__file__
assert v3.requant_ref is fpga.requant_ref
assert integer_layer_ref.requant_ref is ml.requant_ref
assert netprog.requant_layer is v3.requant_layer
assert sys.modules['requant_ref'] is ml
assert sys.modules['fpga_model.requant_ref'] is fpga
assert str((__import__('pathlib').Path.cwd().parent / 'fpga/model').resolve()) not in sys.path
for acc in (-2**31, -1001, -5, -1, 0, 1, 5, 1001, 2**31-1):
    for shift in (0, 1, 15, 31, 63):
        for relu in (False, True):
            assert ml.requant_ref(acc, 65537, shift, relu=relu) == fpga.requant_ref(acc, 65537, shift, relu)
assert ml.requant_raw(2**32 + 1, 65537, 16) == ml.requant_raw(1, 65537, 16)
try:
    fpga.requant_raw_ref(2**32 + 1, 65537, 16)
except ValueError:
    pass
else:
    raise AssertionError('FPGA reference unexpectedly adopted ML wrap policy')
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=HERE,
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("script", ["frozen_ptq_to_netprog.py", "verify_frozen_weight_banks.py",
                                     "generate_frozen_golden.py", "generate_stage2_programs.py"])
def test_stage2_cli_help(script):
    result = subprocess.run([sys.executable, script, "--help"], cwd=HERE,
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_fpga_direct_cli_help():
    script = HERE.parent / "fpga/model/netprog.py"
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=HERE,
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
