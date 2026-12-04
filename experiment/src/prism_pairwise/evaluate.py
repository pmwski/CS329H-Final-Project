# accuracy, user-bootstrap 95% CIs, paired differences, log loss, ties
#   prism-pairwise evaluate --split primary_test|secondary_test [--methods ...] [--allow-missing]
import csv
import logging
import math
from pathlib import Path

import numpy as np

from .util import read_jsonl, write_json, write_jsonl

log=logging.getLogger(__name__)

PUBLISHED_TABLE11={
    "vpl":{"primary_test":60.4,"secondary_test":59.1},
    "plus":{"primary_test":62.9,"secondary_test":59.7},
    "btl":{"primary_test":59.8,"secondary_test":62.9}}


def decide(row,tie_rule):
    """predicted choice from a margin (ties go to A)."""
    if row is None or row.get("status","ok")!="ok":
        return None,False,None
    p=row.get("p_a")
    if p is not None and not (isinstance(p,float) and math.isnan(p)):
        if p>0.5:
            return "A",False,float(p)
        if p<0.5:
            return "B",False,float(p)
        return tie_rule,True,float(p)
    sa,sb=row.get("score_a"),row.get("score_b")
    if sa is None or sb is None:
        return None,False,None
    if sa>sb:
        return "A",False,None
    if sa<sb:
        return "B",False,None
    return tie_rule,True,None


def evaluate_split(bench_dir,split,pred_files,out_dir,*,tie_rule="A",B=5000,seed=0,reference="proposed_full",
                   allow_missing=False,history_pairs=None):
    """accuracy, paired differences and user-bootstrap CIs for all methods on a split."""
    targets=read_jsonl(bench_dir/f"targets_{split}.jsonl")
    labels={r["target_id"]:r["label"] for r in read_jsonl(bench_dir/f"labels_{split}.jsonl")}
    tids=[t["target_id"] for t in targets]; users=[t["user_id"] for t in targets]
    uniq_users=sorted(set(users)); pos={u:i for i,u in enumerate(uniq_users)}
    uidx=np.array([pos[u] for u in users],dtype=int); y=np.array([labels[t] for t in tids]); N=len(tids)
    methods=[m for m in pred_files if pred_files[m] is not None and Path(pred_files[m]).exists()]
    absent=[m for m in pred_files if m not in methods]

    per_method,combined={},[]
    for m in methods:
        rows={r["target_id"]:r for r in read_jsonl(pred_files[m])}; extra_ids=sorted(set(rows)-set(tids))
        correct=np.zeros(N); avail=np.zeros(N,dtype=bool); p_true=np.full(N,np.nan); ties=0; status={}
        for i,t in enumerate(tids):
            r=rows.get(t); pred,tie,pa=decide(r,tie_rule); st="missing" if r is None else r.get("status","ok")
            status[st]=status.get(st,0)+1
            if pred is None:
                combined.append({"target_id":t,"user_id":users[i],"method":m,"label":y[i],"pred":None,"correct":False,"status":st})
                continue
            avail[i]=True; ties+=tie; correct[i]=pred==y[i]
            if pa is not None:
                p_true[i]=pa if y[i]=="A" else 1-pa
            row={"target_id":t,"user_id":users[i],"method":m,"label":y[i],"pred":pred,"correct":bool(correct[i]),
                 "tie":bool(tie),"p_a":pa,"status":st}
            row.update({k:v for k,v in (r or {}).items() if k not in row and k not in ("score_a","score_b")})
            if r and r.get("score_a") is not None:
                row["score_a"],row["score_b"]=r["score_a"],r["score_b"]
            combined.append(row)
        per_method[m]={"correct":correct,"avail":avail,"p_true":p_true,"ties":ties,"status":status,"extra_ids":extra_ids}
        if not avail.all():
            msg=f"{split}/{m}: {int((~avail).sum())} of {N} targets lack a usable prediction ({status})"
            if not allow_missing:
                raise RuntimeError(msg+" -- re-run/retry the method, or pass --allow-missing to score them as incorrect")
            log.warning(msg)

    rng=np.random.default_rng(seed); U=len(uniq_users)
    counts=np.stack([np.bincount(rng.integers(0,U,U),minlength=U) for _ in range(B)])
    n_per_user=np.bincount(uidx,minlength=U).astype(float)

    def boot_mean(v):
        return (counts@np.bincount(uidx,weights=v,minlength=U))/(counts@n_per_user)

    def ci(a):
        return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]

    def acc(m):
        return per_method[m]["correct"].mean()

    results={"split":split,"n_targets":N,"n_users":U,"bootstrap_samples":B,"seed":seed,"tie_rule":tie_rule,
             "methods":{},"paired_differences_vs_"+reference:{},"absent_methods":absent}
    boots={}
    for m,d in per_method.items():
        acc_b=boot_mean(d["correct"]); boots[m]=acc_b
        r={"correct":int(d["correct"].sum()),"total":N,"accuracy_pct":100*float(d["correct"].mean()),
           "ci95_pct":[100*x for x in ci(acc_b)],"ties":int(d["ties"]),"missing_or_failed":int((~d["avail"]).sum()),
           "status_counts":d["status"],"unexpected_prediction_ids":len(d["extra_ids"])}
        if np.isfinite(d["p_true"]).all():
            ll=-np.log(np.clip(d["p_true"],1e-12,1.0))
            r["log_loss"]=float(ll.mean()); r["log_loss_ci95"]=ci(boot_mean(ll))
        else:
            r["log_loss"]=None
        results["methods"][m]=r
    if reference in per_method:
        for m in per_method:
            if m==reference:
                continue
            both=per_method[m]["avail"]&per_method[reference]["avail"]; diff_b=100*(boots[reference]-boots[m])
            results["paired_differences_vs_"+reference][m]={
                "difference_pp":100*float(acc(reference)-acc(m)),
                "ci95_pp":ci(diff_b),"pairs":N,"pairs_with_both_predictions":int(both.sum()),
                "p_bootstrap_diff_le_0":float(np.mean(diff_b<=0))}
    results["history_effects"]={}
    for with_h,without_h in history_pairs or []:
        if with_h in per_method and without_h in per_method:
            diff_b=100*(boots[with_h]-boots[without_h])
            results["history_effects"][with_h]={"without":without_h,"pairs":N,
                "difference_pp":100*float(acc(with_h)-acc(without_h)),"ci95_pp":ci(diff_b)}
    out_dir.mkdir(parents=True,exist_ok=True); write_json(out_dir/"metrics.json",results)
    write_jsonl(out_dir/"predictions_all_methods.jsonl",combined); _write_table(out_dir,results,reference)
    return results


def _write_table(out_dir,res,reference):
    """writes the results table."""
    split=res["split"]; diffs=res["paired_differences_vs_"+reference]
    hdr=["method","correct / total","accuracy (%)","95% CI (%)",f"diff vs {reference} (pp)","95% CI (pp)",
         "log loss","ties","missing","published Table 11 (%)"]
    rows=[]
    for m,r in res["methods"].items():
        d=diffs.get(m)
        rows.append([m,f"{r['correct']} / {r['total']}",f"{r['accuracy_pct']:.1f}",
                     f"[{r['ci95_pct'][0]:.1f}, {r['ci95_pct'][1]:.1f}]",
                     "" if d is None else f"{d['difference_pp']:+.1f}",
                     "" if d is None else f"[{d['ci95_pp'][0]:+.1f}, {d['ci95_pp'][1]:+.1f}]",
                     "" if r.get("log_loss") is None else f"{r['log_loss']:.4f}",str(r["ties"]),
                     str(r["missing_or_failed"]),str(PUBLISHED_TABLE11.get(m,{}).get(split,""))])
    with open(out_dir/"table.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(hdr); w.writerows(rows)
    md=[f"### {split} - {res['n_targets']} targets, {res['n_users']} users","",
        "| "+" | ".join(hdr)+" |","|"+"---|"*len(hdr)]
    md+=["| "+" | ".join(r)+" |" for r in rows]
    md+=["",f"Differences are {reference} minus the method on the same pairs. Intervals: 2.5th/97.5th percentiles of "
            f"{res['bootstrap_samples']} bootstraps over test users (all methods resampled together). "
            "Published Table 11 values come from the authors' own split and are not paired with these predictions."]
    if res.get("history_effects"):
        md+=["","History effect (with history minus without, same pairs):","",
             "| method | without-history variant | difference (pp) | 95% CI (pp) |","|---|---|---|---|"]
        md+=[f"| {m} | {h['without']} | {h['difference_pp']:+.1f} | [{h['ci95_pp'][0]:+.1f}, {h['ci95_pp'][1]:+.1f}] |"
             for m,h in res["history_effects"].items()]
    if res["absent_methods"]:
        md+=["","Missing comparisons (no prediction file): "+", ".join(res["absent_methods"])]
    (out_dir/"table.md").write_text("\n".join(md)+"\n",encoding="utf-8")
