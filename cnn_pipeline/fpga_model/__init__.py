"""Explicit namespace for the sibling FPGA model when run from cnn_pipeline.

The historical ML sources remain importable by their original top-level names.
Only the package search path is extended; the process-wide import path is not.
"""

from pathlib import Path

_fpga = Path(__file__).resolve().parents[2] / "fpga"
__path__ = [str(_fpga / "model"), str(_fpga / "sw" / "common")]
