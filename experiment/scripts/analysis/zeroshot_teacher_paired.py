# zero-shot teacher vs student and PRISM PLUS, on the rows the teacher scored
#   python -P scripts/analysis/zeroshot_teacher_paired.py <runs dir> <ds...>
import json
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8"); RUN_DIR=sys.argv[1]
MODELS=[("PLUS, real history","prism_plus_empty_plus_hist"),("PLUS, empty history","prism_plus_empty_plus_empty"),
   ("teacher (locked v2, 3 past choices)","prism_teacher"),("student (v2-distilled)","prism_student")]
for ds in sys.argv[2:]:
    lab={}
    for l in open(f"{RUN_DIR}/newdata/{ds}/labels_compact.jsonl",encoding="utf-8"):
        r=json.loads(l); lab[r["row_id"]]=r
    P={}
    for nm,f in MODELS:
        if nm=="PLUS, empty history" and "PLUS, real history" in P:
            continue
        try:
            P[nm]=json.load(open(f"{RUN_DIR}/newdata_runs/{ds}/preds_{f}.json",encoding="utf-8"))
        except FileNotFoundError:
            pass
    tkey="teacher (locked v2, 3 past choices)"
    ids=sorted(i for i,r in lab.items() if r["split"]=="test" and (tkey not in P or i in P[tkey]["test"]))
    y=np.array([lab[i]["label"]=="A" for i in ids])
    cl=np.array([lab[i]["user_id"] or lab[i]["pair_id"] for i in ids]); _,ui=np.unique(cl,return_inverse=True)
    n=ui.max()+1; rng=np.random.default_rng(20260)
    W=np.array([np.bincount(rng.integers(0,n,n),minlength=n)[ui] for _ in range(5000)],float)
    bt=lambda v: (100*v.mean(),*(100*np.percentile(W@v/W.sum(1),[2.5,97.5]))); A={}
    for nm,pr in P.items():
        m=np.array([pr["test"][i] for i in ids]); A[nm]=np.where(m==0,0.5,((m>0)==y).astype(float))
    ref="PLUS, real history" if "PLUS, real history" in A else "PLUS, empty history"
    print(f"\n## {ds} ({len(ids)} test rows{', C2 subsample' if ds=='openai' else ''}; reference: {ref})\n")
    print("| PRISM-trained, zero-shot | acc % [95% CI] | − PLUS (pp) [95% CI] |")
    print("|---|---|---|")
    for nm in A:
        a=bt(A[nm])
        d="—" if nm==ref else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*bt(A[nm]-A[ref]))
        print(f"| {nm} | {a[0]:.1f} [{a[1]:.1f}, {a[2]:.1f}] | {d} |")
