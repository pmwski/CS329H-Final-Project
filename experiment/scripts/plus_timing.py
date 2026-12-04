# cost per target on one H200: PLUS summarizer + 0.5B scoring vs the 0.5B alone. PLUS side uses baselines/plus.py
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
#   python -I scripts/plus_timing.py prep <ufp4 train.jsonl> <episodes.jsonl> <out.jsonl>   # 500 dev-row contexts
#   python -P scripts/plus_timing.py sum --data ufp4|prism     # GPU
#   python -P scripts/plus_timing.py score --data ufp4|prism   # GPU
#   python -P scripts/plus_timing.py report
import json
import random
import sys
import time
from pathlib import Path

def prep():
    """builds 500 UF-P4 dev contexts for the timing run."""
    raw,eps,out=sys.argv[2],sys.argv[3],sys.argv[4]
    outer=sorted({r["row"] for r in map(json.loads,open(eps,encoding="utf-8")) if r["role"]=="outer"})
    pick=set(random.Random(6).sample(outer,500)); rows=[]
    with open(raw,encoding="utf-8") as f:
        for n,l in enumerate(f):
            if n in pick:
                r=json.loads(l)
                rows.append({"id":f"uf{n}","context":r["context"],"prompt":r["reward_prompt"],"a":r["chosen"],"b":r["rejected"],
                             "n_memories":r["context"].count("The prompt was: `")})
    with open(out,"w",encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(len(rows),"UF-P4 timing inputs")

if len(sys.argv)>1 and sys.argv[1]=="prep":
    prep(); sys.exit(0)

import argparse

import numpy as np

HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(HERE/"src"))
from prism_pairwise.config import load_config
from prism_pairwise.util import read_json,read_jsonl,write_json

ap=argparse.ArgumentParser(); ap.add_argument("stage",choices=("sum","score","report"))
ap.add_argument("--data",default="ufp4",choices=("ufp4","prism")); args=ap.parse_args()
cfg=load_config(str(HERE/"configs/experiment.toml")); RUN_DIR=cfg.run_dir
OUT_DIR=RUN_DIR/"proposed"/"timing"; RESULTS_DIR=RUN_DIR/"results"/"timing"
OUT_DIR.mkdir(parents=True,exist_ok=True); RESULTS_DIR.mkdir(parents=True,exist_ok=True)
Q05,Q05_REV="Qwen/Qwen2.5-0.5B-Instruct","7ae557604adf67be50417f59c2c2f167def9a775"
sys.stdout.reconfigure(encoding="utf-8")

def items():
    """timing inputs: (id, context, prompt, answer a, answer b) for the chosen dataset."""
    if args.data=="ufp4":
        return [(r["id"],r["context"],r["prompt"],r["a"],r["b"]) for r in read_jsonl(OUT_DIR/"ufp4_timing_inputs.jsonl")]
    from prism_pairwise.baselines.plus import contexts_for
    prov={r["target_id"]:r for r in read_jsonl(RUN_DIR/"benchmark"/"provenance_train.jsonl")}
    ts=[t for t in read_jsonl(RUN_DIR/"benchmark"/"targets_train.jsonl") if prov[t["target_id"]]["fold"]=="val"]
    return [(t["target_id"],c,t["prompt"],t["answer_a"],t["answer_b"]) for t,c in zip(ts,contexts_for(cfg,ts))]

def sum_vllm():
    """PLUS summarizer throughput with vLLM, saves the summaries."""
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    from prism_pairwise.baselines.plus import extract_summary
    pc=cfg["plus"]; src=str(cfg.p("plus_summarizer")); tok=AutoTokenizer.from_pretrained(src)
    eos=tok.convert_tokens_to_ids("<|im_end|>"); its=items()
    ids=[tok(tok.apply_chat_template([{"role":"user","content":c}],tokenize=False,add_generation_prompt=True),
             add_special_tokens=False)["input_ids"][:pc["summarizer_prompt_max_len"]] for _,c,*_ in its]
    t0=time.perf_counter()
    llm=LLM(model=src,dtype="bfloat16",seed=pc["summary_seed"],max_model_len=pc["summarizer_prompt_max_len"]+1024,
            gpu_memory_utilization=0.85)
    t_load=time.perf_counter()-t0
    sp=lambda i: SamplingParams(temperature=pc["summary_temperature"],top_p=pc["summary_top_p"],top_k=-1,
                                repetition_penalty=pc["summary_repetition_penalty"],min_tokens=1,max_tokens=1024,
                                stop_token_ids=[eos],seed=1000+i)
    llm.generate([{"prompt_token_ids":x} for x in ids[:8]],[sp(i) for i in range(8)],use_tqdm=False)
    torch.cuda.synchronize(); t0=time.perf_counter()
    outs=llm.generate([{"prompt_token_ids":x} for x in ids],[sp(i) for i in range(len(ids))],use_tqdm=False)
    torch.cuda.synchronize(); wall=time.perf_counter()-t0; gen=[len(o.outputs[0].token_ids) for o in outs]
    with open(OUT_DIR/f"summaries_{args.data}.jsonl","w",encoding="utf-8") as f:
        for (i,*_),x,o,g in zip(its,ids,outs,gen):
            r={"id":i,"summary":extract_summary(tok.decode(x,skip_special_tokens=True)+o.outputs[0].text),"gen_tokens":g,"ctx_tokens":len(x)}
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    res={"n":len(ids),"engine_load_s":t_load,"wall_s":wall,"s_per_summary":wall/len(ids),
         "mean_ctx_tokens":float(np.mean([len(x) for x in ids])),"mean_gen_tokens":float(np.mean(gen)),
         "p90_gen_tokens":float(np.percentile(gen,90)),"gen_tok_per_s":float(sum(gen)/wall),"backend":"vLLM, all requests at once"}
    write_json(RESULTS_DIR/f"sum_vllm_{args.data}.json",res); print(json.dumps(res,indent=1))

def score():
    """batched 0.5B scoring with and without a summary."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel,AutoTokenizer
    from prism_pairwise.baselines.plus import _rm_tokenize
    tok=AutoTokenizer.from_pretrained(Q05,revision=Q05_REV)
    lm=AutoModel.from_pretrained(Q05,revision=Q05_REV,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    head=nn.Linear(lm.config.hidden_size,1,bias=False).cuda().to(torch.bfloat16)
    summ={r["id"]:r["summary"] for r in read_jsonl(OUT_DIR/f"summaries_{args.data}.jsonl")}; its=items()

    def seqs(with_summary):
        out=[]
        for i,_,p,a,b in its:
            s=summ[i] if with_summary else None
            out+=[_rm_tokenize(tok,s,p,a,16384)[0],_rm_tokenize(tok,s,p,b,16384)[0]]
        return out

    def run_batched(S,budget=64000):
        order=sorted(range(len(S)),key=lambda k: len(S[k])); k=0
        while k<len(order):
            j=k+1
            while j<len(order) and (j-k+1)*len(S[order[j]])<=budget:
                j+=1
            b=[S[o] for o in order[k:j]]; L=max(len(x) for x in b)
            ids=torch.zeros(len(b),L,dtype=torch.long); am=torch.zeros_like(ids)
            for r,x in enumerate(b):
                ids[r,:len(x)]=torch.tensor(x); am[r,:len(x)]=1
            ids,am=ids.cuda(),am.cuda(); h=lm(input_ids=ids,attention_mask=am).last_hidden_state
            head(h[torch.arange(len(b),device="cuda"),am.sum(1)-1]); k=j

    res={}
    with torch.inference_mode():
        for name,ws in (("with_summary (PLUS RM)",True),("target only (ours)",False)):
            S=seqs(ws); run_batched(S[:64])
            torch.cuda.synchronize(); t0=time.perf_counter(); run_batched(S); torch.cuda.synchronize()
            thr=(time.perf_counter()-t0)/len(its)
            res[name]={"mean_tokens_per_sequence":float(np.mean([len(x) for x in S])),"throughput_ms_per_target":1000*thr}
    write_json(RESULTS_DIR/f"score_{args.data}.json",res); print(json.dumps(res,indent=1))

def report():
    """answer pairs per second for each setting (Table 2)."""
    L=["# Item 6: measured cost per target on one H200 (nothing else running)",""]
    for d in ("ufp4","prism"):
        sv,sc=RESULTS_DIR/f"sum_vllm_{d}.json",RESULTS_DIR/f"score_{d}.json"
        if not (sv.exists() and sc.exists()):
            continue
        sv,sc=read_json(sv),read_json(sc)
        rm,ours=sc["with_summary (PLUS RM)"]["throughput_ms_per_target"],sc["target only (ours)"]["throughput_ms_per_target"]
        tot=1000*sv["s_per_summary"]+rm; tot10=100*sv["s_per_summary"]+rm
        L+=[f"## {'UF-P4' if d=='ufp4' else 'PRISM'}","",
            f"Summarizer input {sv['mean_ctx_tokens']:.0f} tokens, output {sv['mean_gen_tokens']:.0f} tokens on average (p90 {sv['p90_gen_tokens']:.0f}).","",
            "| per target | throughput (batched), ms |","|---|---:|",
            f"| PLUS summary (3B) | {1000*sv['s_per_summary']:.1f} |",
            f"| PLUS 0.5B RM with summary | {rm:.2f} |",
            f"| **PLUS total, summary used once** | {tot:.1f} |",
            f"| PLUS total, summary reused for 10 targets | {tot10:.1f} |",
            f"| **Ours: 0.5B scorer, target only** | {ours:.2f} |","",
            f"Throughput ratio, PLUS / ours: {tot/ours:.0f}x with a fresh summary per target, "
            f"{tot10/ours:.1f}x with one summary per 10 targets.",""]
    (RESULTS_DIR/"README.md").write_text("\n".join(L)+"\n",encoding="utf-8"); print("\n".join(L))

{"sum":sum_vllm,"score":score,"report":report}[args.stage]()
