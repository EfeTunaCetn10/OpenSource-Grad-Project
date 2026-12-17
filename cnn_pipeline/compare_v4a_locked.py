"""Retrospective only. Both input ledgers must already be finalized."""
import csv
import torch
from evaluate_v4a_locked import OUT, summarize, transitions
from freeze_v4a import check, ptq, read, require, save_json

FINAL = "e5c880761d1e9ba34b1c5b7e7ce5daecb8a02863b6d5380431290c5b6539c07c"
OLD = "7f04fd18665dd8965dc2eb2babc80457f8ff433914b03e91cf3f152e01af5363"


def rows(path):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    result = {(r["path"],r["image_sha256"],r["label"],r["class_name"]):r for r in records}
    require(len(result)==len(records)==1624,"Sample identities")
    return result


def compare():
    check(OUT/"final.json",FINAL)
    for name,h in read(OUT/"final.json")["sha256"].items():
        check(OUT/name,h)
    new = rows(OUT/"predictions.csv")
    old_path = ptq.STAGE/"stage2-locked-test-evaluation/per_sample_predictions.csv"
    check(old_path,OLD)
    old = rows(old_path)
    require(new.keys()==old.keys(),"Different populations")
    y = torch.tensor([int(k[2]) for k in new])
    report = dict(new_receipt=FINAL,old_predictions=OLD,matched=len(new))
    for key in ("fp32","int8"):
        a,b = [torch.tensor([int(data[k][key+"_prediction"]) for k in new]) for data in (old,new)]
        ref,now = [summarize(y,torch.nn.functional.one_hot(z,10)) for z in (a,b)]
        require(now==read(OUT/"metrics.json")[key],"Prediction replay")
        report[key] = dict(refine=ref,transitions=transitions(y,a,b),
                           delta={m:now[m]-ref[m] for m in ("accuracy","macro_recall",
                                  "macro_precision","macro_f1","minimum_recall")})
    save_json(OUT/"retrospective.json",report)


if __name__=="__main__":
    compare()
