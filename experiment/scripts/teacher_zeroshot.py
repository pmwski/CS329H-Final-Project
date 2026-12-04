# locked v2 teacher, zero-shot on the other datasets. nothing refit, no test labels read
#   python -P scripts/teacher_zeroshot.py --ds multipref --stage base|v2|predict [--util 0.40]
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(HERE/"src"))
from prism_pairwise.config import load_config
from prism_pairwise.util import judge_subsample,read_json,read_jsonl,sha256_file,write_json

ap=argparse.ArgumentParser()
ap.add_argument("--ds",required=True,choices=("arena","multipref","openai","ufp2","ufp4"))
ap.add_argument("--stage",required=True,choices=("base","v2","predict"))
ap.add_argument("--util",type=float,default=0.40); args=ap.parse_args()
cfg=load_config(str(HERE/"configs/experiment.toml")); cfg.data["proposed"]["vllm_gpu_memory_utilization"]=args.util
cfg.data["proposed_v2"]["vllm_gpu_memory_utilization"]=args.util
RUN_DIR=cfg.run_dir; DATA_DIR=RUN_DIR/"newdata"/args.ds; DS_RUN_DIR=RUN_DIR/"newdata_runs"/args.ds; OUT_DIR=DS_RUN_DIR/"teacher"; N_HIST=3
sys.stdout.reconfigure(encoding="utf-8")


def targets():
    """test targets of the dataset with up to 3 past choices each."""
    rows=read_jsonl(DATA_DIR/"test.jsonl")
    if args.ds=="openai":
        keep={r["row_id"] for r in judge_subsample(rows)}; rows=[r for r in rows if r["row_id"] in keep]
        assert len(rows)==len(keep)==2000,(len(rows),len(keep))
    nt={r["row_id"]:r for r in read_jsonl(DATA_DIR/"nontest_rows.jsonl")} if args.ds in ("multipref","openai") else {}
    out=[]
    for r in rows:
        if r.get("history_inline"):
            hist=[{"memory_id":f"{r['row_id']}#m{k}","prompt":m["prompt"],"chosen":m["chosen"],"rejected":m["rejected"]}
                  for k,m in enumerate(r["history_inline"][:N_HIST])]
        else:
            hist=[{"memory_id":h,"prompt":nt[h]["prompt"],"chosen":nt[h]["chosen"],"rejected":nt[h]["rejected"]}
                  for h in r["history"][:N_HIST]]
        p,a,b=r["prompt"],r["response_a"],r["response_b"]
        if isinstance(p,list):
            tail=lambda resp:"".join(f"\n\n[User] {u}\n\n[Assistant] {x}" for u,x in zip(p[1:],resp[1:]))
            p,a,b=p[0],a[0]+tail(a),b[0]+tail(b)
        out.append({"target_id":r["row_id"],"prompt":p,"answer_a":a,"answer_b":b,"history":hist})
    return out


def stage_base():
    """teacher base score features on the dataset (3B)."""
    from prism_pairwise.cli import _runner
    from prism_pairwise.proposed import ProposedPipeline,save_features
    ts=targets(); runner=_runner(cfg); pipe=ProposedPipeline(cfg,runner,"empty")
    lock=read_json(RUN_DIR/"proposed"/"empty"/"scorer.json")
    if pipe.identity()!=lock["identity"]:
        raise SystemExit(f"base pipeline differs from the PRISM lock:\n{pipe.identity()}\n{lock['identity']}")
    print(f"{args.ds}: base on {len(ts)} targets",flush=True); t0=time.time(); traces,eo,es=pipe.run(ts)
    sec=time.time()-t0
    save_features(OUT_DIR/"base",[t["target_id"] for t in ts],eo,es,traces,pipe.identity())
    write_json(OUT_DIR/"base"/"run_summary.json",{"targets":len(ts),"seconds":sec})
    print(f"wrote {OUT_DIR/'base'} in {sec/60:.1f} min",flush=True)


def stage_v2():
    """14B verdict features for targets that have history."""
    from prism_pairwise.cli import _pipeline_v2
    from prism_pairwise.proposed_v2 import save_v2
    ts=[t for t in targets() if t["history"]]
    if not ts:
        print(f"{args.ds}: no target has history; the teacher is the base alone"); return
    pipe=_pipeline_v2(cfg); lock=read_json(RUN_DIR/"proposed"/"v2"/"scorer.json")
    if pipe.identity()!=lock["identity"]:
        raise SystemExit(f"v2 pipeline differs from the PRISM lock:\n{pipe.identity()}\n{lock['identity']}")
    print(f"{args.ds}: v2 on {len(ts)} targets, {sum(len(t['history']) for t in ts)*2} judge calls",flush=True)
    t0=time.time(); traces,F=pipe.run(ts); sec=time.time()-t0
    save_v2(OUT_DIR/"v2",[t["target_id"] for t in ts],F,traces,pipe.identity())
    write_json(OUT_DIR/"v2"/"run_summary.json",{"targets":len(ts),"seconds":sec})
    print(f"wrote {OUT_DIR/'v2'} in {sec/60:.1f} min",flush=True)


def stage_predict():
    """teacher margins from the locked PRISM weights."""
    from prism_pairwise.proposed import load_features
    from prism_pairwise.proposed_v2 import FEATURES,load_v2
    de=RUN_DIR/"proposed"/"empty"; dv=RUN_DIR/"proposed"/"v2"; lb=read_json(de/"scorer.json"); lv=read_json(dv/"scorer.json")
    for d,lk in ((de,lb),(dv,lv)):
        if sha256_file(d/"scorer_weights.npz")!=lk["weights_sha256"]:
            raise SystemExit(f"{d} weights do not match the lock")
    zb=np.load(de/"scorer_weights.npz"); zv=np.load(dv/"scorer_weights.npz"); ids,X,ident=load_features(OUT_DIR/"base")
    assert ident==lb["identity"]; base=(X/zb["scale"])@zb["w"]; F=np.zeros((len(ids),len(FEATURES)))
    if (OUT_DIR/"v2"/"features_v2.npz").exists():
        vids,Fv,identv=load_v2(OUT_DIR/"v2"); assert identv==lv["identity"]; pos={i:k for k,i in enumerate(ids)}
        for k,i in enumerate(vids):
            F[pos[i]]=Fv[k]
    margin=(np.column_stack([base,F])/zv["scale"])@zv["w"] # eq. 5 logit; rows with no history keep f=0
    common={"val":{},"source":"locked PRISM v2 teacher, zero-shot","n_test":len(ids)}
    write_json(DS_RUN_DIR/"preds_prism_teacher.json",{**common,"test":dict(zip(ids,margin.tolist())),
                                              "hist_feature_means":dict(zip(FEATURES,F.mean(0).round(4).tolist()))})
    if args.ds!="arena":
        write_json(DS_RUN_DIR/"preds_prism_teacher_base.json",{**common,"test":dict(zip(ids,(base*zv["w"][0]/zv["scale"][0]).tolist()))})
    print(f"{args.ds}: wrote teacher preds for {len(ids)} rows")


{"base":stage_base,"v2":stage_v2,"predict":stage_predict}[args.stage]()
