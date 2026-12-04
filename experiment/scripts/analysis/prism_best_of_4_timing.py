# H200 wall-clock for best-of-4 on the 451 PRISM prompts. PLUS side uses baselines/plus.py
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
#   python -P scripts/analysis/prism_best_of_4_timing.py <inputs_no_ratings.jsonl> [B]   # B = re-timings for CIs
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(HERE/"src"))
from prism_pairwise.config import load_config
from prism_pairwise.util import read_jsonl,write_json

cfg=load_config(str(HERE/"configs/experiment.toml")); RUN_DIR=cfg.run_dir
Q05,Q05_REV="Qwen/Qwen2.5-0.5B-Instruct","7ae557604adf67be50417f59c2c2f167def9a775"
sys.stdout.reconfigure(encoding="utf-8")

def main():
    """times PLUS (summary + scoring) and the student on the 451 prompts (Table 3 ms/prompt)."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel,AutoTokenizer
    from vllm import LLM,SamplingParams
    from prism_pairwise.baselines.plus import _rm_tokenize,contexts_for

    inp=read_jsonl(sys.argv[1]); T={t["target_id"]:t for t in read_jsonl(RUN_DIR/"benchmark"/"targets_primary_test.jsonl")}
    ts=[T[r["target_id"]] for r in inp]
    summ={r["target_id"]:r["summary"] for r in read_jsonl(RUN_DIR/"plus"/"summaries_primary_test_eval.jsonl")}
    res={"n_prompts":len(inp),"answers_per_prompt":4}

    pc=cfg["plus"]; src=str(cfg.p("plus_summarizer")); stok=AutoTokenizer.from_pretrained(src)
    eos=stok.convert_tokens_to_ids("<|im_end|>")
    ids=[stok(stok.apply_chat_template([{"role":"user","content":c}],tokenize=False,add_generation_prompt=True),
              add_special_tokens=False)["input_ids"][:pc["summarizer_prompt_max_len"]] for c in contexts_for(cfg,ts)]
    llm=LLM(model=src,dtype="bfloat16",seed=pc["summary_seed"],max_model_len=pc["summarizer_prompt_max_len"]+1024,
            gpu_memory_utilization=0.45,enable_prefix_caching=False)
    sp=lambda i: SamplingParams(temperature=pc["summary_temperature"],top_p=pc["summary_top_p"],top_k=-1,
                                repetition_penalty=pc["summary_repetition_penalty"],min_tokens=1,max_tokens=1024,
                                stop_token_ids=[eos],seed=1000+i)
    llm.generate([{"prompt_token_ids":x} for x in ids[:8]],[sp(i) for i in range(8)],use_tqdm=False)
    torch.cuda.synchronize(); t0=time.perf_counter()
    outs=llm.generate([{"prompt_token_ids":x} for x in ids],[sp(i) for i in range(len(ids))],use_tqdm=False)
    torch.cuda.synchronize(); wall=time.perf_counter()-t0; gen=[len(o.outputs[0].token_ids) for o in outs]
    res["summary"]={"ms_per_prompt":1000*wall/len(ids),"mean_ctx_tokens":float(np.mean([len(x) for x in ids])),
                    "mean_gen_tokens":float(np.mean(gen))}
    print("summary",res["summary"],flush=True)

    tok=AutoTokenizer.from_pretrained(Q05,revision=Q05_REV)
    lm=AutoModel.from_pretrained(Q05,revision=Q05_REV,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    head=nn.Linear(lm.config.hidden_size,1,bias=False).cuda().to(torch.bfloat16)

    def seqs(with_summary,pair=False):
        return [_rm_tokenize(tok,summ[r["target_id"]] if with_summary else None,r["prompt"],a,16384)[0]
                for r in inp for a in ((T[r["target_id"]]["answer_a"],T[r["target_id"]]["answer_b"]) if pair else r["answers"])]

    def run_batched(S,budget=64000):
        order=sorted(range(len(S)),key=lambda k: len(S[k])); k=0
        while k<len(order):
            j=k+1
            while j<len(order) and (j-k+1)*len(S[order[j]])<=budget:
                j+=1
            b=[S[o] for o in order[k:j]]; L=max(len(x) for x in b)
            x=torch.zeros(len(b),L,dtype=torch.long); am=torch.zeros_like(x)
            for r,s in enumerate(b):
                x[r,:len(s)]=torch.tensor(s); am[r,:len(s)]=1
            x,am=x.cuda(),am.cuda(); h=lm(input_ids=x,attention_mask=am).last_hidden_state
            head(h[torch.arange(len(b),device="cuda"),am.sum(1)-1]); k=j

    with torch.inference_mode():
        for name,ws,pr in (("plus_rm_4_answers",True,False),("student_4_answers",False,False),
                           ("plus_rm_pair",True,True),("student_pair",False,True)):
            S=seqs(ws,pr); run_batched(S[:256]); reps=[]
            for _ in range(3):
                torch.cuda.synchronize(); t0=time.perf_counter(); run_batched(S); torch.cuda.synchronize()
                reps.append(time.perf_counter()-t0)
            res[name]={"ms_per_prompt":1000*float(np.median(reps))/len(inp),"reps_s":reps,
                       "mean_tokens_per_sequence":float(np.mean([len(s) for s in S]))}
            print(name,res[name],flush=True)
    st,rm,su=res["student_4_answers"]["ms_per_prompt"],res["plus_rm_4_answers"]["ms_per_prompt"],res["summary"]["ms_per_prompt"]
    res["ms_per_prompt"]={"student":st,"plus_cached_summary":rm,"plus_fresh_summary":su+rm}
    res["prompts_per_s"]={k:1000/v for k,v in res["ms_per_prompt"].items()}
    stp,rmp=res["student_pair"]["ms_per_prompt"],res["plus_rm_pair"]["ms_per_prompt"]
    res["pairwise_ms_per_pair"]={"student":stp,"plus_cached_summary":rmp,"plus_fresh_summary":su+rmp}

    B=int(sys.argv[2]) if len(sys.argv)>2 else 0
    if B:
        rng=np.random.default_rng(20260); S_plus,S_stud=seqs(True),seqs(False)
        P_plus,P_stud=seqs(True,True),seqs(False,True)
        bt={"summary":[],"plus_rm":[],"student":[],"plus_rm_pair":[],"student_pair":[]}
        for b in range(B):
            idx=rng.integers(0,len(inp),len(inp)); torch.cuda.synchronize(); t0=time.perf_counter()
            llm.generate([{"prompt_token_ids":ids[i]} for i in idx],[sp(10000*(b+1)+k) for k in range(len(idx))],use_tqdm=False)
            torch.cuda.synchronize(); bt["summary"].append(1000*(time.perf_counter()-t0)/len(idx))
            with torch.inference_mode():
                for key,S,m in (("plus_rm",S_plus,4),("student",S_stud,4),("plus_rm_pair",P_plus,2),("student_pair",P_stud,2)):
                    sub=[S[m*i+k] for i in idx for k in range(m)]
                    torch.cuda.synchronize(); t0=time.perf_counter(); run_batched(sub); torch.cuda.synchronize()
                    bt[key].append(1000*(time.perf_counter()-t0)/len(idx))
            print("boot",b,{k:round(v[-1],3) for k,v in bt.items()},flush=True)
        su_,rm_,st_,rp_,sp_=(np.array(bt[k]) for k in ("summary","plus_rm","student","plus_rm_pair","student_pair"))
        draws={"student":st_,"plus_cached_summary":rm_,"plus_fresh_summary":su_+rm_}
        dpair={"student":sp_,"plus_cached_summary":rp_,"plus_fresh_summary":su_+rp_}
        pct=lambda x: [float(np.percentile(x,2.5)),float(np.percentile(x,97.5))]
        res["bootstrap"]={"B":B,"seed":20260,"raw_ms":bt,
                          "ms_per_prompt_ci":{k:pct(v) for k,v in draws.items()},
                          "prompts_per_s_ci":{k:pct(1000/v) for k,v in draws.items()},
                          "ratio_vs_student_ci":{k:pct(v/st_) for k,v in draws.items() if k!="student"},
                          "pair_ms_ci":{k:pct(v) for k,v in dpair.items()},
                          "pairs_per_s_ci":{k:pct(1000/v) for k,v in dpair.items()},
                          "pair_ratio_vs_student_ci":{k:pct(v/sp_) for k,v in dpair.items() if k!="student"}}
        print(json.dumps(res["bootstrap"]["ms_per_prompt_ci"]),json.dumps(res["bootstrap"]["ratio_vs_student_ci"]),flush=True)
    out=RUN_DIR/"results"/"best_of_4"; out.mkdir(parents=True,exist_ok=True)
    write_json(out/("timing_h200_boot.json" if B else "timing_h200.json"),res)
    print(json.dumps(res["ms_per_prompt"]),json.dumps(res["prompts_per_s"]),flush=True)

if __name__=="__main__":
    main()
