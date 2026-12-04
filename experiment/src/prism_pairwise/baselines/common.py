# baseline helpers: load a split with labels and folds, write predictions
import math

from ..util import read_jsonl, write_jsonl


def load_split(bench_dir,split,with_labels=False):
    """loads one benchmark split."""
    targets=read_jsonl(bench_dir/f"targets_{split}.jsonl")
    if not with_labels:
        return targets
    labels=labels_for(bench_dir,split)
    folds={r["target_id"]:r.get("fold") for r in read_jsonl(bench_dir/f"provenance_{split}.jsonl")}
    for t in targets:
        lab=labels[t["target_id"]]; t["label"]=lab
        t["chosen"],t["rejected"]=(t["answer_a"],t["answer_b"]) if lab=="A" else (t["answer_b"],t["answer_a"])
        t["fold"]=folds.get(t["target_id"])
    return targets


def labels_for(bench_dir,split):
    """labels of the given split."""
    return {r["target_id"]:r["label"] for r in read_jsonl(bench_dir/f"labels_{split}.jsonl")}


def sigmoid(x):
    """logistic function."""
    return 1.0/(1.0+math.exp(-max(-60.0,min(60.0,x))))


def pred_row(target_id,method,*,p_a=None,score_a=None,score_b=None,status="ok",**extra):
    """one prediction row in the shared format."""
    row={"target_id":target_id,"method":method,"p_a":p_a,"score_a":score_a,"score_b":score_b,"status":status}
    row.update(extra); return row


def write_predictions(path,rows):
    """writes the prediction rows of a method."""
    return write_jsonl(path,rows)
