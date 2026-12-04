# best-of-4 on PRISM opening turns (users rated 4 answers per prompt). PLUS side uses baselines/plus.py
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
#   python -P scripts/analysis/prism_best_of_4.py export     # inputs, no ratings
#   python -P scripts/analysis/prism_best_of_4.py score      # GPU, never reads ratings
#   python -P scripts/analysis/prism_best_of_4.py evaluate
#   python -P scripts/analysis/prism_best_of_4.py pairwise
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[2]; ROOT=HERE.parent; sys.path.insert(0,str(HERE/"src"))
from prism_pairwise.util import read_json,read_jsonl,write_json

RUN_DIR=ROOT/"runs"/"prism-pairwise-v1"; RAW_CONVERSATIONS=ROOT/"data"/"prism"/"raw"/"conversations.jsonl"; OUT_DIR=RUN_DIR/"results"/"best_of_4"
MODEL,MODEL_REV="Qwen/Qwen2.5-0.5B-Instruct","7ae557604adf67be50417f59c2c2f167def9a775"; NAMES=("student","plus")
sys.stdout.reconfigure(encoding="utf-8")

def opening_turns(with_ratings=False):
    """PRISM primary-test opening turns where the user rated 4 answers."""
    conv={}
    for l in open(RAW_CONVERSATIONS,encoding="utf-8"):
        c=json.loads(l); conv[c["conversation_id"]]=c
    T={t["target_id"]:t for t in read_jsonl(RUN_DIR/"benchmark"/"targets_primary_test.jsonl")}; items=[]
    for p in read_jsonl(RUN_DIR/"benchmark"/"provenance_primary_test.jsonl"):
        k=p["target_turn_keys"]
        if len(k)!=1 or k[0][1]!=0:
            continue
        resp=[h for h in conv[k[0][0]]["conversation_history"] if h["turn"]==0 and h["role"]=="model"]
        if len(resp)!=4:
            continue
        t=T[p["target_id"]]; x=[h["content"] for h in resp]
        it={"target_id":t["target_id"],"user_id":t["user_id"],"conversation_id":k[0][0],"prompt":t["prompt"],"answers":x,
            "idx_a":x.index(t["answer_a"]) if t["answer_a"] in x else None,
            "idx_b":x.index(t["answer_b"]) if t["answer_b"] in x else None,
            "memory_temporal":sorted(set(p["memory_temporal"].values()))}
        if with_ratings:
            it["ratings"]=[h["score"] for h in resp]
        items.append(it)
    return items

def stage_score():
    """scores all 4 answers with the student and with PLUS (GPU, never reads ratings)."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel,AutoModelForSequenceClassification,AutoTokenizer
    from prism_pairwise.baselines.plus import _rm_reward,_rm_tokenize

    f_in=OUT_DIR/"inputs_no_ratings.jsonl"; items=read_jsonl(f_in) if f_in.exists() else opening_turns()
    summ={r["target_id"]:r["summary"] for r in read_jsonl(RUN_DIR/"plus"/"summaries_primary_test_eval.jsonl")}
    tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REV)
    out={"n":len(items),"items":[{k:v for k,v in it.items() if k not in ("prompt","answers")} for it in items],
         "scores":{},"seconds":{}}

    class Student(nn.Module):
        def __init__(self,ck):
            super().__init__()
            self.lm=AutoModel.from_pretrained(MODEL,revision=MODEL_REV,torch_dtype=torch.float32,attn_implementation="sdpa")
            self.score=nn.Linear(self.lm.config.hidden_size,1,bias=False)
            sd=torch.load(ck,map_location="cpu",weights_only=True)
            self.lm.load_state_dict(sd["lm"]); self.score.load_state_dict(sd["score"])

        def forward(self,ids):
            x=torch.tensor([ids],device="cuda")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                h=self.lm(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state
            return float(self.score(h[:,-1].float()).squeeze())

    for name in NAMES:
        if name=="plus":
            m=AutoModelForSequenceClassification.from_pretrained(RUN_DIR/"plus"/"rm",torch_dtype=torch.bfloat16).cuda().eval()
            f=lambda ids: float(_rm_reward(m,ids).item())
        else:
            m=Student(RUN_DIR/"proposed"/"distill"/"soft"/"best.pt").cuda().eval(); f=m
        sc,t0={},time.time()
        with torch.inference_mode():
            for it in items:
                s=summ[it["target_id"]] if name=="plus" else None
                sc[it["target_id"]]=[f(_rm_tokenize(tok,s,it["prompt"],a,8192 if name=="plus" else 4096)[0]) for a in it["answers"]]
        out["scores"][name],out["seconds"][name]=sc,time.time()-t0
        print(name,len(sc),f"{time.time()-t0:.1f}s",flush=True); del m; torch.cuda.empty_cache()
    OUT_DIR.mkdir(parents=True,exist_ok=True); write_json(OUT_DIR/"scores.json",out)

def stage_evaluate(B=5000,seed=20260):
    """top-rated rate and mean user rating of each model's pick, user bootstrap (Table 3)."""
    S=read_json(OUT_DIR/"scores.json"); items=opening_turns(with_ratings=True); assert len(items)==S["n"]
    ids=[it["target_id"] for it in items]; ar=np.arange(len(ids)); rat=np.array([it["ratings"] for it in items],float)
    best=rat.max(1,keepdims=True); pick={n:np.array([int(np.argmax(S["scores"][n][i])) for i in ids]) for n in NAMES}
    hit={n:(rat[ar,pick[n]]==best[:,0]).astype(float) for n in NAMES}; val={n:rat[ar,pick[n]] for n in NAMES}
    hit["random"],val["random"]=(rat==best).mean(1),rat.mean(1)
    hit["oracle"],val["oracle"]=np.ones(len(ids)),best[:,0]

    rng=np.random.default_rng(seed); idx=rng.integers(0,len(ids),size=(B,len(ids)))
    ci=lambda x: [float(np.percentile(x[idx].mean(1),2.5)),float(np.percentile(x[idx].mean(1),97.5))]
    res={"n_prompts":len(ids),"n_users":len({it["user_id"] for it in items}),
         "top_rating_tied":int(((rat==best).sum(1)>1).sum()),
         "targets_with_later_conversation_memory":int(sum("later_conversation" in it["memory_temporal"] for it in items)),
         "models":{},"paired":{}}
    for n in hit:
        res["models"][n]={"top_rated_pct":100*hit[n].mean(),"top_rated_ci":[100*v for v in ci(hit[n])],
                          "mean_rating":val[n].mean(),"mean_rating_ci":ci(val[n])}
    dh,dv=hit["student"]-hit["plus"],val["student"]-val["plus"]
    res["paired"]["student-plus"]={"top_rated_pp":100*dh.mean(),"top_rated_ci":[100*v for v in ci(dh)],
                                   "rating":dv.mean(),"rating_ci":ci(dv),
                                   "same_pick_pct":100*float((pick["student"]==pick["plus"]).mean())}
    stored={"student":read_json(RUN_DIR/"proposed"/"distill"/"preds_soft.json")["primary_test"],
            "plus":{r["target_id"]:r["p_a"] for r in read_jsonl(RUN_DIR/"predictions"/"primary_test"/"plus.jsonl")}}
    for n,P in stored.items():
        agree=tot=0
        for it in items:
            if it["idx_a"] is None or it["idx_b"] is None:
                continue
            s=S["scores"][n][it["target_id"]]
            agree+=(s[it["idx_a"]]>s[it["idx_b"]])==(P[it["target_id"]]>=0.5); tot+=1
        res[f"sanity_{n}_pairwise_decision_agreement"]=f"{agree}/{tot}"
    tm=read_json(RUN_DIR/"results"/"timing"/"score_prism.json")
    su=read_json(RUN_DIR/"results"/"timing"/"sum_vllm_prism.json")["s_per_summary"]*1000
    st,pl=tm["target only (ours)"]["throughput_ms_per_target"]/2,tm["with_summary (PLUS RM)"]["throughput_ms_per_target"]/2
    res["h200_ms_per_prompt_best_of_4"]={"student":4*st,"plus_cached_summary":4*pl,"plus_fresh_summary":su+4*pl}
    res["h200_prompts_per_s_best_of_4"]={k:1000/v for k,v in res["h200_ms_per_prompt_best_of_4"].items()}
    if (OUT_DIR/"timing_h200.json").exists():
        th=read_json(OUT_DIR/"timing_h200.json")
        res["h200_measured_best_of_4"]={"ms_per_prompt":th["ms_per_prompt"],"prompts_per_s":th["prompts_per_s"]}
    write_json(OUT_DIR/"best_of_4.json",res); print(json.dumps(res,indent=1))

def stage_pairwise(B=5000,seed=20260):
    """pairwise accuracy on all untied answer pairs and the two subsets (Table 4)."""
    S=read_json(OUT_DIR/"scores.json"); items=opening_turns(with_ratings=True); rows=[]
    for u,it in enumerate(items):
        r=it["ratings"]; tgt={it["idx_a"],it["idx_b"]}; sc={n:S["scores"][n][it["target_id"]] for n in NAMES}
        for i in range(4):
            for j in range(i+1,4):
                if r[i]==r[j]:
                    continue
                hi,lo=(i,j) if r[i]>r[j] else (j,i)
                rows.append((u,abs(r[i]-r[j]),{i,j}==tgt,{n:float(sc[n][hi]>sc[n][lo]) for n in NAMES}))
    U=len(items); rng=np.random.default_rng(seed); W=rng.multinomial(U,[1/U]*U,size=B)
    pct=lambda bs: [100*float(np.percentile(bs,2.5)),100*float(np.percentile(bs,97.5))]

    def summarize(sel):
        uid=np.array([rows[k][0] for k in sel]); cnt=np.bincount(uid,minlength=U).astype(float); den=W@cnt
        out={"pairs":len(sel),"users":int((cnt>0).sum())}; C={}
        for n in NAMES:
            C[n]=np.bincount(uid,weights=[rows[k][3][n] for k in sel],minlength=U)
            out[n]={"acc":100*C[n].sum()/cnt.sum(),"ci":pct((W@C[n])/den)}
        d=C["student"]-C["plus"]; out["student-plus"]={"pp":100*d.sum()/cnt.sum(),"ci":pct((W@d)/den)}; return out

    allk=list(range(len(rows)))
    res={"all_untied_pairs":summarize(allk),
         "gap_ge_20":summarize([k for k in allk if rows[k][1]>=20]),
         "excluding_the_benchmark_target_pair":summarize([k for k in allk if not rows[k][2]])}
    write_json(OUT_DIR/"pairwise_from_ratings.json",res); print(json.dumps(res,indent=1))

def stage_export():
    """writes the best-of-4 inputs without ratings."""
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUT_DIR/"inputs_no_ratings.jsonl","w",encoding="utf-8") as f:
        for it in opening_turns():
            f.write(json.dumps({"target_id":it["target_id"],"prompt":it["prompt"],"answers":it["answers"]},ensure_ascii=False)+"\n")

if __name__=="__main__":
    {"score":stage_score,"evaluate":stage_evaluate,"export":stage_export,"pairwise":stage_pairwise}[sys.argv[1]]()
