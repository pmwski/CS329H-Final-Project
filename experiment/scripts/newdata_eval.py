# final tables for the other datasets. only place test labels are read
#   python -P scripts/newdata_eval.py arena|multipref|openai|ufp2|ufp4
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(HERE/"src"))
from prism_pairwise.util import judge_subsample

RUN_DIR=HERE.parent/"runs"/"prism-pairwise-v1"; DATASET=sys.argv[1]; DS_RUN_DIR=RUN_DIR/"newdata_runs"/DATASET; OUT_DIR=RUN_DIR/"results"/DATASET
sys.stdout.reconfigure(encoding="utf-8")

def rj(p):
    """reads a jsonl file."""
    return [json.loads(l) for l in open(p,encoding="utf-8")]

def main():
    """accuracy tables with bootstrap CIs for one dataset (Table 1, other datasets)."""
    lab={r["row_id"]:r for r in rj(RUN_DIR/"newdata"/DATASET/"labels_compact.jsonl")}
    ids=sorted(i for i,r in lab.items() if r["split"]=="test"); y=np.array([lab[i]["label"]=="A" for i in ids],float)
    users=lab[ids[0]]["user_id"] is not None; unit="users" if users else "pairs"
    clus=np.array([lab[i]["user_id"] if users else lab[i]["pair_id"] for i in ids])
    held=np.array([bool(lab[i]["heldout_user"]) for i in ids]); ts=DATASET!="arena"
    spec=[("ours, no history, 1-epoch schedule"+(" (post-hoc)" if DATASET in ("multipref","openai") else ""),"ours1ep"),
          ("PLUS stand-in (released summarizer, reward model retrained)","standin_plus_hist") if ts
          else ("PLUS stand-in (BTL recipe, PLUS template, empty summary)","standin_plus_empty_template"),
          ("zero-shot: PRISM PLUS (released summarizer + PRISM PLUS RM), user's real history","prism_plus_empty_plus_hist") if ts
          else ("zero-shot: PRISM PLUS RM, empty history","prism_plus_empty_plus_empty"),
          ("zero-shot: PRISM student (v2-distilled)","prism_student"),
          ("zero-shot: PRISM teacher (locked v2: 3B ranker + 14B judge on the user's 3 past choices)" if ts
           else "zero-shot: PRISM teacher (locked v2; no user ids, so no history)","prism_teacher")]
    rows={}
    for name,f in spec:
        p=DS_RUN_DIR/f"preds_{f}.json"
        if not p.exists():
            print("missing",f); continue
        pr=json.loads(p.read_text(encoding="utf-8"))["test"]; m=np.array([pr.get(i,np.nan) for i in ids])
        rows[name]={"m":m,"sub":bool(np.isnan(m).any())}
    ref=next((k for k in rows if k.startswith("PLUS stand-in")),None); groups=[("all test rows",np.ones(len(y),bool))]
    if users:
        groups+=[("seen users",~held),("held-out users",held)]
    if DATASET in ("multipref","openai"):
        sub={r["row_id"] for r in judge_subsample(rj(RUN_DIR/"newdata"/DATASET/"test.jsonl"))}
        groups+=[("* judge subsample (all users)",np.array([i in sub for i in ids]))]
    acc=lambda m: np.where(m==0,0.5,((m>0)==(y==1)).astype(float)) # margin>0 means A; an exact tie counts as half right
    res={"dataset":DATASET,"test_rows":len(ids),"bootstrap_unit":"user" if users else "pair","tables":{}}
    L=[f"# {DATASET}: reward models on a new human-preference dataset (test opened once)","",
       f"Same 0.5B backbone everywhere. Test rows: {len(ids)}. 95% intervals bootstrap {unit} "
       "(5,000 draws). Differences are paired against the PLUS stand-in. Rows marked * are on the 2,000-row judge subsample, "
       "where every row of that table is re-scored on the same subsample.",""]
    rng=np.random.default_rng(20260)
    for g,gm in groups:
        uu,ui=np.unique(clus[gm],return_inverse=True); n=len(uu)
        W=np.array([np.bincount(rng.integers(0,n,n),minlength=n)[ui] for _ in range(5000)],float) # resample users (or pairs): W[b,i] = times row i's cluster was drawn
        boot=lambda v: [float(v.mean()),*np.percentile(W@v/W.sum(1),[2.5,97.5]).tolist()]
        L+=[f"## {g} ({int(gm.sum())} rows, {n} {unit})","",
            "| model | accuracy % [95% CI] | acc − PLUS stand-in (pp) [95% CI] |","|---|---|---|"]
        tab={}
        for name,r in rows.items():
            if r["sub"] and not g.startswith("*"):
                continue
            a=acc(r["m"])[gm]; A=boot(a); D=boot(a-acc(rows[ref]["m"])[gm]) if ref and name!=ref else None
            tab[name]={"acc":A,"acc_minus_standin":D}
            L.append(f"| {name}{' *' if r['sub'] else ''} | {100*A[0]:.1f} [{100*A[1]:.1f}, {100*A[2]:.1f}] | "
                     +("—" if D is None else f"{100*D[0]:+.1f} [{100*D[1]:+.1f}, {100*D[2]:+.1f}]")+" |")
        res["tables"][g]=tab; L.append("")
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    (OUT_DIR/"test_metrics.json").write_text(json.dumps(res,indent=1),encoding="utf-8")
    (OUT_DIR/"TABLE.md").write_text("\n".join(L)+"\n",encoding="utf-8"); print("\n".join(L))

main()
