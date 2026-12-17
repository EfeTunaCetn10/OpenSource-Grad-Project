"""Reuse E0 inference with the four completed E1 selections."""
from unittest.mock import patch
from pathlib import Path
import evaluate_v2_e0 as e0
from train_v2_e1 import BASE, E0, t, require, read


def run():
    with patch.object(e0,"BASE",BASE):
        for rec in e0.selection():
            f=f"F{rec['fold']}"
            require(rec["runner"]==t.sha(t.ROOT/"train_v2_e1.py") and
                    rec["updates"]==read(E0/f/"selected.json")["updates"] and
                    read(BASE/f/"V4-A/config.json")==read(E0/f/"V4-A/config.json"),"E0 mismatch")
        e0.run()
    t.save_json(BASE/"evaluation/runner.json",dict(script=t.sha(Path(__file__)),
                identity=t.sha(BASE/"evaluation/identity.json")))


if __name__=="__main__":
    run()
