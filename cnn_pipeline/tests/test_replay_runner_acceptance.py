"""Runner must not accept generic PASS text or incomplete replay coverage."""

import importlib.util
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[2] / "fpga/sim/run_tests.py"
spec = importlib.util.spec_from_file_location("stage2_sim_runner", RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_replay_acceptance_requires_coverage():
    assert not runner.replay_acceptance("tb_prog_e2e", "PASS tb_prog_e2e")
    zero = "PASS tb_prog_e2e: images=1 passes=0 swaps=0 completed=0 beats compared=0 logits=0 programs=1 predicted classes=0"
    assert not runner.replay_acceptance("tb_prog_e2e", zero)
    valid = "PASS tb_prog_e2e: images=3 passes=54 swaps=12 completed=54 beats compared=6 logits=30 programs=2 predicted classes=0,1,2"
    assert runner.replay_acceptance("tb_prog_e2e", valid)
    stage = "PASS stage2_replay_0: images=1 passes=27 swaps=6 completed=27 beats compared=2 logits=10 programs=1 predicted classes=0"
    layers = "".join(
        f"\nLAYER stage2_replay_0: index={i} compared={values} mismatches=0 max_abs=0 words={words}"
        for i, (values, words) in enumerate(zip(
            runner.STAGE2_LAYER_VALUES, runner.STAGE2_LAYER_WORDS, strict=True)))
    assert runner.replay_acceptance("stage2_replay_0", stage + layers, True)
    assert not runner.replay_acceptance("stage2_replay_0", stage, True)
    assert not runner.replay_acceptance("stage2_replay_0", stage + layers + layers, True)
    assert not runner.replay_acceptance("stage2_replay_0", stage + layers.split("\nLAYER stage2_replay_0: index=5")[0], True)
    assert not runner.replay_acceptance("stage2_replay_0", stage + layers.replace("compared=9216", "compared=9215"), True)
    assert not runner.replay_acceptance("stage2_replay_0", stage + layers.replace("mismatches=0", "mismatches=1", 1), True)
    assert not runner.replay_acceptance("stage2_replay_0", stage.replace("logits=10", "logits=9") + layers, True)
