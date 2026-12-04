# reward models on the other datasets, same 0.5B backbone. 'btl' recipe = PLUS README RM hyperparameters (loop is ours)
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
#   python -P scripts/pref_rm.py train --ds <ds> --recipe ours --epochs 1 --input plain --tag ours1ep
#   python -P scripts/pref_rm.py predict --ds <ds> --tag ours1ep
#   python -P scripts/pref_rm.py summarize --ds <ds> --kind hist
#   python -P scripts/pref_rm.py train --ds <ds> --recipe btl --input plus --tag standin
#   python -P scripts/pref_rm.py predict --ds <ds> --input plus --summaries hist --tag standin
#   python -P scripts/pref_rm.py zeroshot --ds <ds> --model prism_student
#   python -P scripts/pref_rm.py zeroshot --ds <ds> --model prism_plus_empty --input plus --summaries hist
import argparse,json,math,random,sys,time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(HERE/"src")); ap=argparse.ArgumentParser()
ap.add_argument("stage",choices=("summarize","train","predict","zeroshot"))
ap.add_argument("--ds",required=True,choices=("arena","multipref","openai","ufp2","ufp4"))
ap.add_argument("--recipe",default="ours",choices=("btl","ours"))
ap.add_argument("--input",default="plain",choices=("plain","plus","plus_empty_template"))
ap.add_argument("--summaries",default="hist"); ap.add_argument("--kind",default="hist",choices=("hist","empty"))
ap.add_argument("--model",default=""); ap.add_argument("--tag",default="")
ap.add_argument("--max_train",type=int,default=40000); ap.add_argument("--epochs",type=int,default=0)
ap.add_argument("--max_val",type=int,default=4000); ap.add_argument("--max_len",type=int,default=4096)
ap.add_argument("--tok_budget",type=int,default=48000); ap.add_argument("--mem_frac",type=float,default=0.16)
ap.add_argument("--vllm_util",type=float,default=0.30); args=ap.parse_args(); RUN_DIR=HERE.parent/"runs"/"prism-pairwise-v1"
DATA_DIR=RUN_DIR/"newdata"/args.ds; OUT_DIR=RUN_DIR/"newdata_runs"/args.ds
Q05,Q05_REV="Qwen/Qwen2.5-0.5B-Instruct","7ae557604adf67be50417f59c2c2f167def9a775"
WRAP=("Here is the summary of my preferences based on previous conversations: {summary} In the following conversation, "
      "keep this in mind to personalize your response.\n\n")
sys.stdout.reconfigure(encoding="utf-8")


def rjsonl(p):
    """reads a jsonl file."""
    with open(p,encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def capped(rows,n,salt):
    if n<=0 or len(rows)<=n:
        return rows
    import hashlib
    pairs=sorted({r["pair_id"] for r in rows},key=lambda p:hashlib.sha256(f"{salt}|{p}".encode()).hexdigest())
    keep,cnt,byp=set(),0,{}
    for r in rows:
        byp[r["pair_id"]]=byp.get(r["pair_id"],0)+1
    for p in pairs:
        if cnt>=n:
            break
        keep.add(p); cnt+=byp[p]
    return [r for r in rows if r["pair_id"] in keep]


def split_rows(name):
    """rows of one split of the current dataset."""
    rows=rjsonl(DATA_DIR/f"{name}.jsonl")
    if name=="train":
        return capped(rows,args.max_train,"train-cap")
    if name=="val":
        return capped(rows,args.max_val,"val-cap")
    return rows


def summary_path(split,kind):
    """where the PLUS summaries for this dataset and kind are stored."""
    return OUT_DIR/"summaries"/f"{split}_{kind}.jsonl"


def stage_summarize():
    """writes PLUS summaries with the released summarizer (vLLM)."""
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    import hashlib
    from prism_pairwise.text import build_plus_context
    tpl=json.loads((RUN_DIR/"benchmark"/"plus_context_template.json").read_text(encoding="utf-8"))
    nt={r["row_id"]:r for r in rjsonl(DATA_DIR/"nontest_rows.jsonl")} if args.kind=="hist" else {}
    src=str(HERE.parent/"weights/plus/prism_summarizer/eps0ppo_0602_v0_actor"); tok=AutoTokenizer.from_pretrained(src)
    eos=tok.convert_tokens_to_ids("<|im_end|>"); jobs=[]
    for split in (("train","val","test") if args.kind=="hist" else ("test",)):
        sf=summary_path(split,args.kind); done={r["row_id"] for r in rjsonl(sf)} if sf.exists() else set()
        for r in split_rows(split):
            if r["row_id"] in done:
                continue
            if args.kind!="hist":
                mems=[]
            elif r.get("history_inline"):
                mems=r["history_inline"][:3]
            else:
                mems=[{"prompt":nt[h]["prompt"],"chosen":nt[h]["chosen"],"rejected":nt[h]["rejected"]} for h in r["history"][:3]]
            ctx=build_plus_context(tpl["header"],mems,tpl["footer"])
            ids=tok(tok.apply_chat_template([{"role":"user","content":ctx}],tokenize=False,add_generation_prompt=True),
                    add_special_tokens=False)["input_ids"][-16000:]
            jobs.append((split,r["row_id"],ids,len(mems)))
    print(f"{len(jobs)} summaries to generate ({args.kind})",flush=True)
    if not jobs:
        return
    llm=LLM(model=src,dtype="bfloat16",seed=42,max_model_len=16000+1024,gpu_memory_utilization=args.vllm_util,
            enable_prefix_caching=True)
    t0=time.time()
    for s in range(0,len(jobs),4096):
        chunk=jobs[s:s+4096]
        params=[SamplingParams(temperature=1.0,top_p=1.0,top_k=-1,repetition_penalty=1.05,min_tokens=1,
                               max_tokens=1024 if sp=="test" else 256,stop_token_ids=[eos],
                               seed=int(hashlib.sha256(f"{rid}|{args.kind}".encode()).hexdigest()[:8],16)) for sp,rid,_,_ in chunk]
        outs=llm.generate([{"prompt_token_ids":x} for _,_,x,_ in chunk],params,use_tqdm=False); by={}
        for (sp,rid,x,nm),o in zip(chunk,outs):
            full=tok.decode(x,skip_special_tokens=True)+o.outputs[0].text
            by.setdefault(sp,[]).append({"row_id":rid,"summary":full.split("##Summary")[-1].strip().removeprefix("assistant").strip(),
                                         "ctx_tokens":len(x),"gen_tokens":len(o.outputs[0].token_ids),"n_memories":nm})
        for sp,rs in by.items():
            p=summary_path(sp,args.kind); p.parent.mkdir(parents=True,exist_ok=True)
            with open(p,"a",encoding="utf-8") as f:
                for r in rs:
                    f.write(json.dumps(r,ensure_ascii=False)+"\n")
        print(f"  {min(s+4096,len(jobs))}/{len(jobs)} summaries, {(time.time()-t0)/60:.1f} min",flush=True)


def load_summaries(split):
    """loads the saved PLUS summaries."""
    if args.input!="plus":
        return {}
    kind="hist" if split in ("train","val") else args.summaries
    return {r["row_id"]:r["summary"] for r in rjsonl(summary_path(split,kind))}


def encode(tok,row,side,summary):
    """tokenizes one (prompt, answer) input in the chosen input format."""
    resp=row["response_a"] if side=="a" else row["response_b"]
    pre="" if summary is None else WRAP.format(summary=summary.strip())
    if isinstance(row["prompt"],list):
        msgs=[]
        for k,(u,a) in enumerate(zip(row["prompt"],resp)):
            msgs+=[{"role":"user","content":(pre if k==0 else "")+u},{"role":"assistant","content":a}]
    else:
        msgs=[{"role":"user","content":pre+row["prompt"]},{"role":"assistant","content":resp}]
    ids=tok(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False),add_special_tokens=True)["input_ids"]
    return ids[-args.max_len:],len(ids)>args.max_len


def encode_rows(tok,rows,split):
    """tokenizes both answers of every row, returns items and the truncation count."""
    S=load_summaries(split); out,trunc=[],0
    for r in rows:
        s=None
        if args.input=="plus":
            s=S[r["row_id"]]
        elif args.input=="plus_empty_template":
            s=""
        a,ta=encode(tok,r,"a",s); b,tb=encode(tok,r,"b",s); trunc+=ta or tb
        out.append((r["row_id"],a,b,(1.0 if r["label"]=="A" else 0.0) if split!="test" else None))
    return out,trunc


def build_rm():
    """0.5B qwen with a linear reward head."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class RM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm=AutoModel.from_pretrained(Q05,revision=Q05_REV,torch_dtype=torch.float32,attn_implementation="sdpa")
            self.lm.config.use_cache=False; H=self.lm.config.hidden_size; self.score=nn.Linear(H,1,bias=False)
            nn.init.normal_(self.score.weight,std=1/(H+1))

        def forward(self,ids,am):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                h=self.lm(input_ids=ids,attention_mask=am,use_cache=False).last_hidden_state
            return self.score(h[torch.arange(len(ids),device=ids.device),am.sum(1)-1].float()).squeeze(-1)
    return RM()


def pad(seqs):
    """right-pads a batch of token ids."""
    import torch
    L=max(len(s) for s in seqs); ids=torch.zeros(len(seqs),L,dtype=torch.long); am=torch.zeros_like(ids)
    for r,s in enumerate(seqs):
        ids[r,:len(s)]=torch.tensor(s); am[r,:len(s)]=1
    return ids.cuda(non_blocking=True),am.cuda(non_blocking=True)


def margins(fwd,items,budget=96000):
    """reward(a) - reward(b) for every item."""
    import torch
    seqs=sorted([(i,w,s) for i,a,b,_ in items for w,s in (("a",a),("b",b))],key=lambda x:len(x[2])); sc,k={},0
    with torch.no_grad():
        while k<len(seqs):
            j=k+1
            while j<len(seqs) and (j-k+1)*len(seqs[j][2])<=budget:
                j+=1
            r=fwd(*pad([s for _,_,s in seqs[k:j]])).float().cpu().numpy()
            for (i,w,_),v in zip(seqs[k:j],r):
                sc[(i,w)]=float(v)
            k=j
    return {i:sc[(i,"a")]-sc[(i,"b")] for i,_,_,_ in items}


def val_metrics(M,items):
    """validation accuracy and log loss."""
    m=np.array([M[i] for i,*_ in items]); y=np.array([t for *_,t in items]); p=1/(1+np.exp(-m))
    return float(np.mean((p>=0.5)==(y==1))),float(np.mean(np.logaddexp(0,-(2*y-1)*m)))


def tag():
    return args.tag or f"{args.recipe}_{args.input}"


def stage_train():
    """trains a reward model on the dataset (ours or the PLUS 'btl' recipe)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    torch.cuda.set_per_process_memory_fraction(args.mem_frac); tok=AutoTokenizer.from_pretrained(Q05,revision=Q05_REV)
    tr,ttr=encode_rows(tok,split_rows("train"),"train"); va,tva=encode_rows(tok,split_rows("val"),"val")
    batch,epochs=(128,1) if args.recipe=="btl" else (64,3); epochs=args.epochs or epochs; torch.manual_seed(0)
    model=build_rm().cuda()
    model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False}); model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=9e-6,betas=(0.9,0.95),weight_decay=0.0,fused=True)
    spe=len(tr)//batch; total=spe*epochs; warm=max(1,math.ceil(0.03*total))
    lr_at=lambda s: 9e-6*((s+1)/warm if s<warm else 0.1+0.9*0.5*(1+math.cos(math.pi*(s-warm)/max(1,total-warm))))
    evals={total} if args.recipe=="btl" else {round(spe*q/2)+e*spe for e in range(epochs) for q in (1,2)}; d=OUT_DIR/tag()
    d.mkdir(parents=True,exist_ok=True)
    log={"args":vars(args),"train_rows":len(tr),"val_rows":len(va),"truncated":{"train":ttr,"val":tva},
         "steps_per_epoch":spe,"steps":total,"evals":[]}
    print(f"[{args.ds}/{tag()}] {len(tr)} train rows, {len(va)} val, {spe} steps/epoch, {total} steps; truncated {ttr}/{tva}",flush=True)
    t0,step,best=time.time(),0,None; fwd=lambda ids,am: model(ids,am)
    for ep in range(epochs):
        order=list(range(len(tr))); random.Random(f"pref|{args.ds}|{ep}").shuffle(order)
        for s in range(spe):
            B=sorted([tr[i] for i in order[s*batch:(s+1)*batch]],key=lambda x:max(len(x[1]),len(x[2]))); m0=0
            while m0<len(B):
                m1=m0+1
                while m1<len(B) and 2*(m1-m0+1)*max(len(B[m1][1]),len(B[m1][2]))<=args.tok_budget:
                    m1+=1
                mb=B[m0:m1]; r=model(*pad([x for _,a,b,_ in mb for x in (a,b)]))
                y=torch.tensor([t for *_,t in mb],device="cuda")
                (F.binary_cross_entropy_with_logits(r[0::2]-r[1::2],y,reduction="sum")/len(B)).backward(); m0=m1
            torch.nn.utils.clip_grad_norm_(params,1.0)
            for g in opt.param_groups:
                g["lr"]=lr_at(step)
            opt.step(); opt.zero_grad(set_to_none=True); step+=1
            if step%50==0:
                print(f"  step {step}/{total} {(time.time()-t0)/60:.1f} min",flush=True)
            if step in evals:
                model.eval(); acc,ll=val_metrics(margins(fwd,va),va); model.train()
                rec={"step":step,"epoch":round(step/spe,2),"val_acc":acc,"val_ll":ll,"min":(time.time()-t0)/60}
                log["evals"].append(rec); print(f"  EVAL {rec}",flush=True)
                if best is None or args.recipe=="btl" or ll<best["val_ll"]:
                    best=rec
                    torch.save({"lm":model.lm.state_dict(),"score":model.score.state_dict(),"rec":rec,"input":args.input},d/"best.pt")
                log["best"]=best; (d/"train_log.json").write_text(json.dumps(log,indent=1),encoding="utf-8")
    print(f"[{args.ds}/{tag()}] DONE best {best}",flush=True)


def load_fwd(which):
    """loads a trained or PRISM checkpoint and returns its forward function."""
    import torch
    if which=="prism_plus_empty":
        from transformers import AutoModelForSequenceClassification
        m=AutoModelForSequenceClassification.from_pretrained(str(RUN_DIR/"plus"/"rm"),torch_dtype=torch.bfloat16).cuda().eval()

        def fwd(ids,am):
            h=m.model(input_ids=ids,attention_mask=am).last_hidden_state
            return m.score(h[torch.arange(len(ids),device=ids.device),am.sum(1)-1]).squeeze(-1)
        return fwd
    ck=RUN_DIR/"proposed"/"distill"/"soft"/"best.pt" if which=="prism_student" else OUT_DIR/which/"best.pt"
    model=build_rm().cuda().eval(); sd=torch.load(ck,map_location="cpu",weights_only=True)
    model.lm.load_state_dict(sd["lm"]); model.score.load_state_dict(sd["score"]); return lambda ids,am: model(ids,am)


def stage_predict(which,splits):
    """writes test margins for one model."""
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(Q05,revision=Q05_REV); fwd=load_fwd(which)
    out={"model":which,"input":args.input,"summaries":args.summaries if args.input=="plus" else None}
    for sp in splits:
        items,trunc=encode_rows(tok,split_rows(sp),sp); t0=time.time(); M=margins(fwd,items)
        out[sp]={i:M[i] for i,*_ in items}
        out[f"{sp}_seconds"]=time.time()-t0; out[f"{sp}_truncated"]=trunc
        print(f"[{args.ds}/{which}] {sp}: {len(items)} rows, {time.time()-t0:.0f}s",flush=True)
    name=f"preds_{which}"+(f"_{args.input}" if args.input!="plain" else "")+(f"_{args.summaries}" if args.input=="plus" else "")
    OUT_DIR.mkdir(parents=True,exist_ok=True); (OUT_DIR/f"{name}.json").write_text(json.dumps(out),encoding="utf-8")
    print("wrote",OUT_DIR/f"{name}.json",flush=True)


if args.stage=="summarize":
    stage_summarize()
elif args.stage=="train":
    stage_train()
elif args.stage=="predict":
    stage_predict(tag(),("val","test"))
else:
    stage_predict(args.model,("test",))
