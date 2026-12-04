# v2 scorer: no-intercept logistic regression on [base logit, history verdict features]
import numpy as np

from .proposed import load_features
from .scorer import fit_logistic,predict_proba,rms_scale
from .util import read_json,read_jsonl,stable_hash


def _users(cfg,split):
    return {r["target_id"]:r["user_id"] for r in read_jsonl(cfg.run_dir/"benchmark"/f"provenance_{split}.jsonl")}


def base_logits_oof(cfg):
    """base logits z0 from weights fit on the other 4 user folds."""
    d=cfg.run_dir/"proposed"/"empty"; lock=read_json(d/"scorer.json"); ids,X,_=load_features(d/"train")
    labels={r["target_id"]:r["label"] for r in read_jsonl(cfg.run_dir/"benchmark"/"labels_train.jsonl")}
    y=np.array([labels[i]=="A" for i in ids],dtype=int); users=_users(cfg,"train"); k=cfg["proposed_v2"]["oof_folds"]
    fold=np.array([int(stable_hash("oof",users[i])[:8],16)%k for i in ids]); z=np.zeros(len(ids))
    for f in range(k):
        tr=fold!=f; te=fold==f; scale=rms_scale(X[tr])
        w=fit_logistic(X[tr],y[tr],lock["C"],scale,cfg["scorer"]["max_iter"]); z[te]=(X[te]/scale)@w
    return dict(zip(ids,z))


def base_logits_locked(cfg,split):
    """base logits z0 from the locked weights."""
    d=cfg.run_dir/"proposed"/"empty"; wz=np.load(d/"scorer_weights.npz"); ids,X,_=load_features(d/split)
    return dict(zip(ids,(X/wz["scale"])@wz["w"]))


def stack(base,ids,F):
    """fits the combining weights on [z0, f] (eq. 5)."""
    return np.column_stack([np.array([base[i] for i in ids]),F])


def stacked_proba(S,w,scale):
    """teacher probability p_T."""
    return predict_proba(S,w,scale)
