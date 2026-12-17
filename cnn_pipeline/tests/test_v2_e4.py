import pytest
import torch
import evaluate_v2_e4 as ev
import train_v2_e4 as kd


def test_v4b_and_proposed_geometry():
    net=kd.t.model(48)
    assert net[-4].weight.shape==(64,864)
    full=ev.geometry(kd.t.WIDTHS)
    assert full["mac"]==66079360 and full["max_cin"]>511
    g=ev.geometry((8,16,16,24,32,40))
    assert [r["K"] for r in g["layers"]]==[27,72,144,144,216,288,360,64]
    assert [r["end"] for r in g["layers"]]==[27,171,459,891,1755,3195,6075,6203]
    assert g["weights"]+6*64==g["packed"]==49624
    assert g["max_row"]==384 and g["max_words"]==2304 and g["max_tiles"]==8
    assert g["folded"]==49450 and g["mac"]==7903360


def test_transfer():
    assert ev.ratio(.8,.9,.85)==pytest.approx(.5)
    assert ev.ratio(.8,.8,.85) is None


@pytest.mark.parametrize("i",range(1,5))
def test_original_training_cache_only(i):
    rows,val,cfg=kd.split(i)
    meta=kd.read(kd.E3/f"F{i}/V4-A/config.json")["teacher"]
    assert meta["classes"]==cfg["classes"]
    logits=kd.cached(i,rows,meta)
    assert logits.shape==(len(rows),10) and torch.isfinite(logits).all()
    with pytest.raises(ValueError):
        kd.cached(i,val,meta)
    with pytest.raises(ValueError):
        kd.cached(i,rows,dict(meta,fold=0))
