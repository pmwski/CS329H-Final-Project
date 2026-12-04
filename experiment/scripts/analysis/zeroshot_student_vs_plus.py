# paired student - PRISM PLUS accuracy, same bootstrap as newdata_eval.py
#   python -P scripts/analysis/zeroshot_student_vs_plus.py <runs dir>
import json,sys
import numpy as np
RUN_DIR=sys.argv[1]; read_rows=lambda p: [json.loads(l) for l in open(p,encoding="utf-8")]
for ds,sub in (("openai",True),("ufp2",False),("ufp4",False),("multipref",False),("openai",False)):
    lab={r["row_id"]:r for r in read_rows(f"{RUN_DIR}/newdata/{ds}/labels_compact.jsonl")}
    P=lambda k: json.load(open(f"{RUN_DIR}/newdata_runs/{ds}/preds_{k}.json",encoding="utf-8"))["test"]
    st,pl=P("prism_student"),P("prism_plus_empty_plus_hist")
    ids=sorted(P("prism_teacher")) if sub else sorted(i for i,r in lab.items() if r["split"]=="test")
    y=np.array([lab[i]["label"]=="A" for i in ids],float)
    acc=lambda m: np.where(m==0,0.5,((m>0)==(y==1)).astype(float))
    a_s,a_p=acc(np.array([st[i] for i in ids])),acc(np.array([pl[i] for i in ids]))
    users=lab[ids[0]]["user_id"] is not None
    cl=np.array([lab[i]["user_id"] if users else lab[i]["pair_id"] for i in ids])
    uu,ui=np.unique(cl,return_inverse=True); n=len(uu); rng=np.random.default_rng(20260)
    W=np.array([np.bincount(rng.integers(0,n,n),minlength=n)[ui] for _ in range(5000)],float)
    b=lambda v: (100*v.mean(),*(100*np.percentile(W@v/W.sum(1),[2.5,97.5])))
    f=lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"; g=lambda t: f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"
    print(f"{ds}{' 2,000-row subsample' if sub else ' full test'} ({len(ids)} rows, {n} {'users' if users else 'pairs'}): "
          f"student {g(b(a_s))} | PLUS {g(b(a_p))} | student - PLUS {f(b(a_s-a_p))}")
