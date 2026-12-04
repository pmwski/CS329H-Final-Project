# entry point: prism-pairwise [--config configs/experiment.toml] <command>. --help lists the commands
import argparse
import copy
import json
import logging
import platform
import sys
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

from .config import Config,load_config
from .util import git_commit,git_dirty,read_json,read_jsonl,sha256_file,write_json

SPLITS=("train","primary_test","secondary_test"); TEST_SPLITS=("primary_test","secondary_test")


def cmd_check_assets(cfg,args):
    """checks the downloaded data and weights against the pins."""
    pins=cfg["pins"]; ws=cfg.workspace; out={"checked_at":datetime.now(timezone.utc).isoformat()}
    out["prism_revision"]={"pinned":pins["prism_revision"],"recorded":(ws/"sources/prism-revision.txt").read_text().strip()}
    plus=cfg.p("plus_data")
    out["plus_prepared_prism"]={f:{"sha256":sha256_file(plus/f),"pinned":pins[f"plus_{f.split('.')[0]}_sha256"]}
                                for f in ("train.jsonl","test.jsonl")}
    actor=cfg.p("plus_summarizer"); shards={}
    if not (actor/"config.json").exists():
        out["plus_summarizer"]={"dir":str(actor),"status":"not present on this machine (needed only for the PLUS baseline)"}
    else:
        if not args.skip_weights:
            for name,want in pins["plus_summarizer_shard_sha256"].items():
                shards[name]={"sha256":sha256_file(actor/name),"pinned":want}
        ac=read_json(actor/"config.json")
        out["plus_summarizer"]={"dir":str(actor),"config":ac.get("_name_or_path"),"architectures":ac.get("architectures"),
                                "shards":shards,"status":"released author checkpoint (PRISM summarizer actor)"}
    out["plus_reward_model"]={"status":"not published by the authors -> locally trained (see plus-train-rm)"}
    code=cfg.p("plus_code")
    out["code"]={"plus":{"commit":git_commit(code),"pinned":pins["plus_commit"],"dirty":git_dirty(code)}}; problems=[]
    if out["prism_revision"]["pinned"]!=out["prism_revision"]["recorded"]:
        problems.append("prism revision")
    problems+=[f for f,v in out["plus_prepared_prism"].items() if v["sha256"]!=v["pinned"]]
    problems+=[n for n,v in shards.items() if v["sha256"]!=v["pinned"]]
    problems+=[k for k,v in out["code"].items() if v["commit"]!=v["pinned"]]; out["problems"]=problems
    write_json(cfg.sub("manifest")/"asset_check.json",out); print(json.dumps(out,indent=1))
    if problems:
        raise SystemExit(f"asset check failed: {problems}")


def cmd_manifest(cfg,args):
    """records the environment and config."""
    import importlib.metadata as md
    pkgs={}
    for p in ("numpy","scikit-learn","torch","transformers","accelerate","vllm","deepspeed","safetensors"):
        try:
            pkgs[p]=md.version(p)
        except md.PackageNotFoundError:
            pkgs[p]=None
    write_json(cfg.sub("manifest")/f"environment_{datetime.now():%Y%m%d_%H%M%S}.json",{
        "python":sys.version,"platform":platform.platform(),"packages":pkgs,"config":cfg.data,
        "config_sha256":sha256_file(cfg.path),"prompt_sha256":{p.name:sha256_file(p) for p in sorted(cfg.p("prompts").glob("*.txt"))},
        "experiment_code_commit":git_commit(cfg.workspace/"experiment"),"argv":sys.argv})


def cmd_build_benchmark(cfg,args):
    """builds the PRISM benchmark."""
    from .benchmark import BenchmarkBuilder
    rep=BenchmarkBuilder(cfg,allow_unpinned=args.allow_unpinned).build(); print(json.dumps(rep["splits"],indent=1))
    print("boundary checks:",rep["checks"]["boundaries"])


def _proposed_dir(cfg,history):
    """output dir of the teacher base for a history mode."""
    return cfg.sub("proposed",history)


def _runner(cfg):
    """the 3B qwen runner."""
    from .cache import KVCache
    from .llm import QwenRunner
    pc=cfg["proposed"]; mid,rev=cfg.model_ref(pc["model"])
    return QwenRunner(mid,rev,dtype=pc["dtype"],device=pc["device"],attn_implementation=pc["attn_implementation"],
                      backend=pc["generation_backend"],max_model_len=pc.get("vllm_max_model_len",16384),
                      vllm_gpu_memory_utilization=pc.get("vllm_gpu_memory_utilization",0.80),vllm_chunk=pc.get("vllm_chunk",2048),
                      gen_cache=KVCache(cfg.sub("cache")/"proposed_generations.sqlite"),
                      emb_cache=KVCache(cfg.sub("cache")/"proposed_embeddings.sqlite"))


def _check_lock(cfg,history,identity):
    """refuses to run if the locked scorer does not match the current config."""
    lock_path=_proposed_dir(cfg,history)/"scorer.json"
    if not lock_path.exists():
        raise SystemExit(f"scorer for history={history} is not locked yet; run `proposed-fit --history {history}` "
                         "on the training split before touching test splits")
    lock=read_json(lock_path)
    if lock["identity"]!=identity:
        raise SystemExit(f"prompts/config changed after the scorer was locked:\n locked={lock['identity']}\n now={identity}")
    return lock


def cmd_proposed_run(cfg,args):
    """teacher base features for a split (3B notes + embeddings)."""
    from .baselines.common import load_split
    from .proposed import ProposedPipeline,save_features
    targets=load_split(cfg.sub("benchmark"),args.split)
    sub=args.split if not args.limit else f"{args.split}_first{args.limit}"
    if args.limit:
        targets=targets[:args.limit]
    runner=_runner(cfg); pipe=ProposedPipeline(cfg,runner,args.history)
    if args.split in TEST_SPLITS:
        _check_lock(cfg,args.history,pipe.identity())
    traces,eo,es=pipe.run(targets); out=_proposed_dir(cfg,args.history)/sub
    save_features(out,[t["target_id"] for t in targets],eo,es,traces,pipe.identity()); st={}
    for tr in traces:
        for v in tr["views"].values():
            st[v["rank_status"]]=st.get(v["rank_status"],0)+1
    trunc=sum(v["embedding_input"]["body_left_truncated"] for tr in traces for v in tr["views"].values())
    write_json(out/"run_summary.json",{"targets":len(targets),"rank_status_counts":st,"embedding_left_truncated":trunc})
    print(f"wrote {out} ({len(targets)} targets); ranking status: {st}")


def cmd_proposed_fit(cfg,args):
    """fits and locks the base score weights on train (eq. 2)."""
    from .baselines.common import labels_for
    from .proposed import load_features
    from .scorer import bootstrap_weights,fit_logistic,rms_scale,select_C
    sc=cfg["scorer"]; d=_proposed_dir(cfg,args.history); ids,X,identity=load_features(d/"train")
    bench=cfg.sub("benchmark"); labels=labels_for(bench,"train")
    prov={r["target_id"]:r for r in read_jsonl(bench/"provenance_train.jsonl")}
    y=np.array([labels[i]=="A" for i in ids],dtype=int)
    fold=np.array([prov[i]["fold"] for i in ids]); users=np.array([prov[i]["user_id"] for i in ids])
    fit=fold=="fit"; val=fold=="val"
    C,table=select_C(X[fit],y[fit],X[val],y[val],sc["C_grid"],sc["rms_scale"],sc["selection_metric"],sc["max_iter"])
    scale=rms_scale(X) if sc["rms_scale"] else np.ones(X.shape[1]); w=fit_logistic(X,y,C,scale,sc["max_iter"])
    W=bootstrap_weights(X,y,users,C,scale,sc["bootstrap_refits"],sc["bootstrap_seed"],sc["max_iter"])
    np.savez(d/"scorer_weights.npz",w=w,scale=scale,W_boot=W)
    lock={"locked_at":datetime.now(timezone.utc).isoformat(),"history_mode":args.history,"C":C,"selection":table,
          "n_train":int(len(y)),"n_fit":int(fit.sum()),"n_val":int(val.sum()),"bootstrap_refits":int(len(W)),
          "identity":identity,"train_features_sha256":sha256_file(d/"train"/"features.npz"),
          "weights_sha256":sha256_file(d/"scorer_weights.npz"),
          "note":"Prompts and scorer are locked: test-split feature extraction refuses to run if they change."}
    write_json(d/"scorer.json",lock); print(json.dumps({k:lock[k] for k in ("C","n_train","n_fit","n_val")},indent=1))


def _boot_interval(X,z):
    P=1.0/(1.0+np.exp(-np.clip((X/z["scale"])@z["W_boot"].T,-60,60)))
    return np.percentile(P,2.5,axis=1),np.percentile(P,97.5,axis=1)


def cmd_proposed_predict(cfg,args):
    """base-score predictions on a test split."""
    from .baselines.common import pred_row,write_predictions
    from .proposed import load_features
    from .scorer import predict_proba
    d=_proposed_dir(cfg,args.history); lock=read_json(d/"scorer.json")
    if sha256_file(d/"scorer_weights.npz")!=lock["weights_sha256"]:
        raise SystemExit("scorer weights do not match the lock")
    z=np.load(d/"scorer_weights.npz"); ids,X,identity=load_features(d/args.split)
    if identity!=lock["identity"]:
        raise SystemExit("test features were not produced with the locked prompts/config")
    p=predict_proba(X,z["w"],z["scale"]); lo,hi=_boot_interval(X,z)
    traces={t["target_id"]:t for t in read_jsonl(d/args.split/"traces.jsonl")}; method=f"proposed_{args.history}"
    rows=[]
    for i,tid in enumerate(ids):
        tr=traces[tid]["views"]
        rows.append(pred_row(tid,method,p_a=float(p[i]),scorer_fit_interval_95=[float(lo[i]),float(hi[i])],
                             ranked_memory_ids={v:tr[v]["ranked_memory_ids"] for v in tr},
                             rank_status={v:tr[v]["rank_status"] for v in tr},
                             evidence_notes={v:tr[v]["evidence_notes"] for v in tr}))
    path=cfg.sub("predictions",args.split)/f"{method}.jsonl"; write_predictions(path,rows)
    write_json(path.with_suffix(".meta.json"),{"scorer_lock":lock,"interval_label":
               "per-pair 95% interval from refitting only the scorer on bootstrapped training users; Qwen outputs and "
               "the observed history are held fixed"})
    print(f"wrote {path}")


def _runner_v2(cfg,alias=None,section="proposed_v2"):
    from .cache import KVCache
    from .llm import QwenRunner
    pc=cfg["proposed"]; vc=cfg[section]; mid,rev=cfg.model_ref(alias or pc["model"])
    return QwenRunner(mid,rev,dtype=pc["dtype"],device=pc["device"],attn_implementation=pc["attn_implementation"],
                      backend=pc["generation_backend"],max_model_len=pc.get("vllm_max_model_len",16384),
                      vllm_gpu_memory_utilization=vc["vllm_gpu_memory_utilization"],vllm_chunk=vc["vllm_chunk"],
                      vllm_prefix_caching=True,
                      gen_cache=KVCache(cfg.sub("cache")/"proposed_v2_generations.sqlite"),
                      emb_cache=KVCache(cfg.sub("cache")/"proposed_v2_scores.sqlite"))


def _planted(t,flipped=False):
    c,r=(t["rejected"],t["chosen"]) if flipped else (t["chosen"],t["rejected"])
    return {"memory_id":"PLANTED","prompt":t["prompt"],"chosen":c,"rejected":r}


def _vinfo(cfg,section):
    vc=cfg[section]; return vc.get("output_dir","v2"),vc.get("method","proposed_v2")


def _pipeline_v2(cfg,section="proposed_v2"):
    """the teacher history pipeline (3B ranker + 14B judge)."""
    from .proposed_v2 import V2Pipeline
    runner=_runner_v2(cfg,section=section); judge_alias=cfg[section].get("verdict_model",cfg["proposed"]["model"])
    judge=None if judge_alias==cfg["proposed"]["model"] else _runner_v2(cfg,judge_alias,section)
    return V2Pipeline(cfg,runner,judge,section)


def cmd_v2_diagnose(cfg,args):
    """answer-key check on validation; test runs are blocked until it passes."""
    from .baselines.common import load_split
    from .proposed_v2 import FEATURES
    from .scorer_v2 import base_logits_oof,stacked_proba
    section=args.section; vdir,_=_vinfo(cfg,section); file_vc=dict(cfg[section])
    if args.judge:
        cfg=Config(path=cfg.path,data=copy.deepcopy(cfg.data)); cfg.data[section]["verdict_model"]=args.judge
    official=cfg[section]==file_vc
    items=[t for t in load_split(cfg.sub("benchmark"),"train",with_labels=True) if t["fold"]=="val"]
    if args.limit:
        items=items[:args.limit]
    all_variants={"real":lambda t:t["history"],"key_plus":lambda t:[_planted(t)]+t["history"],
                  "key_only":lambda t:[_planted(t)],"key_flipped":lambda t:[_planted(t,True)]}
    variants={k:v for k,v in all_variants.items() if not args.variants or k in args.variants}
    jobs=[dict(t,target_id=f"{t['target_id']}#{n}",history=fn(t),_variant=n,_orig=t["target_id"])
          for n,fn in variants.items() for t in items]
    pipe=_pipeline_v2(cfg,section); traces,F=pipe.run(jobs); p=None
    if (_proposed_dir(cfg,vdir)/"scorer.json").exists():
        z=np.load(_proposed_dir(cfg,vdir)/"scorer_weights.npz"); base=base_logits_oof(cfg)
        S=np.column_stack([np.array([base[j["_orig"]] for j in jobs]),F]); p=stacked_proba(S,z["w"],z["scale"])
    res={}
    for n in variants:
        idx=[i for i,j in enumerate(jobs) if j["_variant"]==n]; lab_a=np.array([jobs[i]["label"]=="A" for i in idx])
        r={"n":len(idx)}
        if n!="real":
            implied_a=~lab_a if n=="key_flipped" else lab_a
            d=np.array([(traces[i]["views"]["orig"]["memories"][0]["s"]-traces[i]["views"]["swap"]["memories"][0]["s"])/2 for i in idx])
            r["planted_verdict_correct"]=float(np.mean(np.where(implied_a,d>0,d<0)))
            r["planted_verdict_undecided"]=float(np.mean(d==0)); r["planted_mean_abs_score"]=float(np.mean(np.abs(d)))
            r["planted_ranked_first"]=float(np.mean([traces[i]["views"]["orig"]["ranking_labels"][:1]==["H1"] for i in idx]))
        if p is not None:
            pa=p[idx]; r["accuracy_vs_user"]=float(np.mean((pa>.5)==lab_a))
            r["mean_p_user_choice"]=float(np.mean(np.where(lab_a,pa,1-pa)))
            if n!="real":
                r["predictions_follow_planted"]=float(np.mean((pa>.5)==implied_a))
        r["feature_means"]=dict(zip(FEATURES,F[idx].mean(0).round(4).tolist())); res[n]=r
    vc=cfg[section]; gate=vc["gate_min_verdict_accuracy"]
    passed="key_only" in res and res["key_only"]["planted_verdict_correct"]>=gate
    mode,judge=vc.get("verdict_mode"),vc.get("verdict_model")
    out={"identity":pipe.identity(),"n_val_targets":len(items),"results":res,"gate_min_verdict_accuracy":gate,
         "gate_passed":bool(passed and not args.limit and official),"limit":args.limit,
         "candidate":{"verdict_mode":mode,"verdict_model":judge},"official_config":official}
    write_json(cfg.sub("diagnostics")/f"{vdir}_gate_{mode}_{judge}.json",out)
    if official:
        write_json(cfg.sub("diagnostics")/f"{vdir}_gate.json",out)
    print(json.dumps(out,indent=1))
    print(f"GATE {'PASSED' if passed else 'FAILED'} [{mode}/{judge}]"
          +("" if official else " (candidate comparison, not recorded as the gate)")+(" (limited run)" if args.limit else ""))


def cmd_v2_run(cfg,args):
    """14B verdict features for a split."""
    from .baselines.common import load_split
    from .proposed_v2 import save_v2
    section=args.section; vdir,_=_vinfo(cfg,section); targets=load_split(cfg.sub("benchmark"),args.split)
    sub=args.split if not args.limit else f"{args.split}_first{args.limit}"
    if args.limit:
        targets=targets[:args.limit]
    pipe=_pipeline_v2(cfg,section)
    if args.split in TEST_SPLITS:
        gate_path=cfg.run_dir/"diagnostics"/f"{vdir}_gate.json"
        gate=read_json(gate_path) if gate_path.exists() else {}
        if not gate.get("gate_passed") or gate.get("identity")!=pipe.identity():
            raise SystemExit("v2 answer-key gate has not passed for the current prompts/config; run `v2-diagnose` first")
        lock_path=_proposed_dir(cfg,vdir)/"scorer.json"; lock=read_json(lock_path) if lock_path.exists() else None
        if lock is None or lock["identity"]!=pipe.identity():
            raise SystemExit("v2 scorer is not locked for the current prompts/config; run `v2-fit` first")
    if args.rank_only:
        pipe._rank(targets); print(f"ranked {len(targets)} targets (cached)"); return
    traces,F=pipe.run(targets); out=_proposed_dir(cfg,vdir)/sub
    save_v2(out,[t["target_id"] for t in targets],F,traces,pipe.identity())
    print(f"wrote {out} ({len(targets)} targets)")


def cmd_v2_fit(cfg,args):
    """fits and locks the combining weights (eq. 5) with out-of-fold base logits."""
    from .baselines.common import labels_for
    from .proposed_v2 import FEATURES,load_v2
    from .scorer import bootstrap_weights,fit_logistic,rms_scale,select_C
    from .scorer_v2 import base_logits_oof,stack
    section=args.section; vdir,_=_vinfo(cfg,section); d=_proposed_dir(cfg,vdir); ids,F,identity=load_v2(d/"train")
    labels=labels_for(cfg.sub("benchmark"),"train")
    prov={r["target_id"]:r for r in read_jsonl(cfg.sub("benchmark")/"provenance_train.jsonl")}
    y=np.array([labels[i]=="A" for i in ids],dtype=int)
    fold=np.array([prov[i]["fold"] for i in ids]); users=np.array([prov[i]["user_id"] for i in ids])
    S=stack(base_logits_oof(cfg),ids,F); fit=fold=="fit"; val=fold=="val"; vc=cfg[section]; sc=cfg["scorer"]
    C,table=select_C(S[fit],y[fit],S[val],y[val],vc["stack_C_grid"],True,"log_loss",sc["max_iter"])
    scale=rms_scale(S); w=fit_logistic(S,y,C,scale,sc["max_iter"])
    W=bootstrap_weights(S,y,users,C,scale,vc["bootstrap_refits"],sc["bootstrap_seed"],sc["max_iter"])
    np.savez(d/"scorer_weights.npz",w=w,scale=scale,W_boot=W); names=["base_logit_no_history"]+list(FEATURES)
    lock={"locked_at":datetime.now(timezone.utc).isoformat(),"C":C,"selection":table,"identity":identity,
          "feature_names":names,"weights_scaled":dict(zip(names,w.round(4).tolist())),
          "weights_bootstrap_ci95":{n:[float(np.percentile(W[:,k],2.5)),float(np.percentile(W[:,k],97.5))] for k,n in enumerate(names)},
          "n_train":int(len(y)),"n_fit":int(fit.sum()),"n_val":int(val.sum()),
          "base_scorer_lock_sha256":sha256_file(_proposed_dir(cfg,"empty")/"scorer.json"),
          "weights_sha256":sha256_file(d/"scorer_weights.npz")}
    write_json(d/"scorer.json",lock)
    print(json.dumps({k:lock[k] for k in ("C","weights_scaled","weights_bootstrap_ci95","n_fit","n_val")},indent=1))


def cmd_v2_predict(cfg,args):
    """teacher predictions on a test split."""
    from .baselines.common import pred_row,write_predictions
    from .proposed_v2 import load_v2
    from .scorer_v2 import base_logits_locked,stack,stacked_proba
    section=args.section; vdir,method=_vinfo(cfg,section); d=_proposed_dir(cfg,vdir); lock=read_json(d/"scorer.json")
    if sha256_file(d/"scorer_weights.npz")!=lock["weights_sha256"]:
        raise SystemExit("v2 scorer weights do not match the lock")
    ids,F,identity=load_v2(d/args.split)
    if identity!=lock["identity"]:
        raise SystemExit("test features were not produced with the locked v2 prompts/config")
    z=np.load(d/"scorer_weights.npz"); S=stack(base_logits_locked(cfg,args.split),ids,F)
    p=stacked_proba(S,z["w"],z["scale"]); lo,hi=_boot_interval(S,z)
    traces={t["target_id"]:t for t in read_jsonl(d/args.split/"traces_v2.jsonl")}; rows=[]
    for i,tid in enumerate(ids):
        tr=traces[tid]; vs=tr["views"]
        rows.append(pred_row(tid,method,p_a=float(p[i]),scorer_fit_interval_95=[float(lo[i]),float(hi[i])],
                             base_logit_no_history=float(S[i,0]),history_features=tr["features"],
                             ranked_memory_labels={v:vs[v]["ranking_labels"] for v in vs},
                             memory_verdicts={v:[{"probs":m["probs"],"reasoning":m["reasoning"]} for m in vs[v]["memories"]] for v in vs}))
    path=cfg.sub("predictions",args.split)/f"{method}.jsonl"; write_predictions(path,rows)
    write_json(path.with_suffix(".meta.json"),{"scorer_lock":lock,"label":f"proposed model, {section} (post-diagnostic revision)"})
    print(f"wrote {path}")


def cmd_plus(cfg,args):
    """PLUS baseline: summarize, train-rm or predict."""
    from .baselines import plus
    if args.plus_cmd=="summarize" and not (args.split and args.which):
        raise SystemExit("plus summarize needs --split and --which")
    if args.plus_cmd=="predict" and args.split not in TEST_SPLITS:
        raise SystemExit("plus predict needs --split primary_test|secondary_test")
    if args.plus_cmd=="summarize":
        print("wrote",plus.summarize(cfg,args.split,args.which,history=args.history))
    elif args.plus_cmd=="train-rm":
        meta=plus.train_rm(cfg)
        print(json.dumps({k:meta[k] for k in ("n_train","steps","truncated_pairs")},indent=1))
    else:
        print("wrote",plus.predict(cfg,args.split,history=args.history))


def cmd_evaluate(cfg,args):
    """accuracy tables with user-bootstrap CIs for a test split."""
    from .evaluate import evaluate_split
    ev=cfg["evaluate"]; methods=args.methods or ev["methods"]
    files={m:cfg.run_dir/"predictions"/args.split/f"{m}.jsonl" for m in methods}
    evaluate_split(cfg.sub("benchmark"),args.split,files,cfg.sub("results",args.split),tie_rule=ev["tie_rule"],
                   B=ev["bootstrap_samples"],seed=ev["bootstrap_seed"],reference=ev["reference_method"],
                   allow_missing=args.allow_missing,history_pairs=ev.get("history_pairs"))
    print((cfg.run_dir/"results"/args.split/"table.md").read_text(encoding="utf-8"))


def _answer(metrics,ref,other,question):
    d=metrics.get(f"paired_differences_vs_{ref}",{}).get(other)
    if d is None:
        return f"- {question}: not answerable (no paired predictions for `{other}`)."
    lo,hi=d["ci95_pp"]
    verdict=("yes - the interval excludes zero" if lo>0 else "no - the interval is entirely below zero" if hi<0
             else "not resolved - the interval includes zero")
    return (f"- {question}: {ref} minus {other} = {d['difference_pp']:+.1f} pp on the same {d['pairs']} pairs "
            f"(95% CI {lo:+.1f} to {hi:+.1f}); {verdict}.")


def cmd_report(cfg,args):
    """writes the results report."""
    r=cfg.run_dir; bench=r/"benchmark"; ref=cfg["evaluate"]["reference_method"]
    lines=["# PRISM pairwise head-to-head - results","",f"Run: `{r}`",""]
    for s in TEST_SPLITS:
        mpath=r/"results"/s/"metrics.json"
        if not mpath.exists():
            lines+=[f"## {s}","","_not evaluated yet_",""]
            continue
        m=read_json(mpath)
        lines+=[f"## {s}","",(r/"results"/s/"table.md").read_text(encoding="utf-8"),""]
        for other in m["methods"]:
            if other==ref:
                continue
            q=("Did access to personal history help?" if other=="proposed_empty"
               else f"Did the proposed model pick the user's answer more often than {other}?")
            lines.append(_answer(m,ref,other,q))
        lines.append("")
    ids={"split_files_sha256":{p.name:sha256_file(p) for p in sorted(bench.glob("*.jsonl"))} if bench.exists() else {},
         "benchmark_counts":read_json(bench/"benchmark_report.json")["splits"] if (bench/"benchmark_report.json").exists() else None}
    for name,p in {"asset_check":r/"manifest/asset_check.json","proposed_full_lock":r/"proposed/full/scorer.json",
                   "proposed_empty_lock":r/"proposed/empty/scorer.json","plus_rm":r/"plus/rm/plus_rm_meta.json"}.items():
        if p.exists():
            d=read_json(p)
            ids[name]={k:d[k] for k in d if k not in ("selection","history","lr_selection","final_training")}
    write_json(r/"results"/"identifiers.json",ids)
    lines+=["## Identifiers","","Split files, checkpoints, locks and pins: `results/identifiers.json`.","",
            "## Reproduce","","```bash","bash experiment/scripts/setup_envs.sh",
            "experiment/.venv-main/Scripts/python -m prism_pairwise.cli report","```",""]
    (r/"results").mkdir(parents=True,exist_ok=True)
    (r/"results"/"REPORT.md").write_text("\n".join(lines),encoding="utf-8"); print(f"wrote {r/'results'/'REPORT.md'}")


def cmd_status(cfg,args):
    """prints which stages are done."""
    r=cfg.run_dir; paths=["benchmark/benchmark_report.json"]
    for h in ("full","empty"):
        paths+=[f"proposed/{h}/{s}/features.npz" for s in SPLITS]+[f"proposed/{h}/scorer.json"]
    paths+=["plus/rm/plus_rm_meta.json","plus/summaries_train_train.jsonl"]+[f"plus/summaries_{s}_eval.jsonl" for s in TEST_SPLITS]
    for s in TEST_SPLITS:
        paths+=[f"predictions/{s}/{m}.jsonl" for m in cfg["evaluate"]["methods"]]+[f"results/{s}/table.md"]
    for p in paths:
        print(("[x] " if (r/p).exists() else "[ ] ")+p)


def main(argv=None):
    """command-line entry point."""
    ap=argparse.ArgumentParser(prog="prism-pairwise")
    ap.add_argument("--config",default=str(Path(__file__).resolve().parents[2]/"configs"/"experiment.toml"))
    ap.add_argument("-v","--verbose",action="store_true"); sp=ap.add_subparsers(dest="cmd",required=True)
    a=sp.add_parser("check-assets"); a.add_argument("--skip-weights",action="store_true"); sp.add_parser("manifest")
    a=sp.add_parser("build-benchmark"); a.add_argument("--allow-unpinned",action="store_true")
    for name in ("proposed-run","proposed-fit","proposed-predict"):
        a=sp.add_parser(name); a.add_argument("--history",choices=("full","empty"),required=True)
        if name!="proposed-fit":
            a.add_argument("--split",choices=SPLITS if name=="proposed-run" else TEST_SPLITS,required=True)
        if name=="proposed-run":
            a.add_argument("--limit",type=int,default=0,help="smoke test on the first N targets (separate output dir)")
    a=sp.add_parser("plus"); a.add_argument("plus_cmd",choices=("summarize","train-rm","predict"))
    a.add_argument("--split",choices=SPLITS); a.add_argument("--which",choices=("train","eval"))
    a.add_argument("--history",choices=("full","empty"),default="full",help="summarize/predict: empty = no past conversations")
    a=sp.add_parser("evaluate"); a.add_argument("--split",choices=TEST_SPLITS,required=True)
    a.add_argument("--allow-missing",action="store_true"); a.add_argument("--methods",nargs="*")
    a=sp.add_parser("v2-diagnose"); a.add_argument("--limit",type=int,default=0); a.add_argument("--section",default="proposed_v2")
    a.add_argument("--judge",help="model alias, e.g. qwen_7b")
    a.add_argument("--variants",nargs="*",choices=("real","key_plus","key_only","key_flipped"))
    a=sp.add_parser("v2-run"); a.add_argument("--split",choices=SPLITS,required=True); a.add_argument("--limit",type=int,default=0)
    a.add_argument("--section",default="proposed_v2")
    a.add_argument("--rank-only",action="store_true",help="only compute (and cache) step-1 rankings")
    a=sp.add_parser("v2-fit"); a.add_argument("--section",default="proposed_v2")
    a=sp.add_parser("v2-predict"); a.add_argument("--split",choices=TEST_SPLITS,required=True); a.add_argument("--section",default="proposed_v2")
    sp.add_parser("status"); sp.add_parser("report"); args=ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg=load_config(args.config)
    {"check-assets":cmd_check_assets,"manifest":cmd_manifest,"build-benchmark":cmd_build_benchmark,
     "proposed-run":cmd_proposed_run,"proposed-fit":cmd_proposed_fit,"proposed-predict":cmd_proposed_predict,
     "plus":cmd_plus,"evaluate":cmd_evaluate,"status":cmd_status,"report":cmd_report,
     "v2-diagnose":cmd_v2_diagnose,"v2-run":cmd_v2_run,"v2-fit":cmd_v2_fit,"v2-predict":cmd_v2_predict}[args.cmd](cfg,args)


if __name__=="__main__":
    main()
