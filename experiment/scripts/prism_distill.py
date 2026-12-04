# distills the locked v2 teacher into the history-free 0.5B student. input = PLUS RM chat format, empty summary
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
#   python -P scripts/prism_distill.py teacher                 # CPU
#   python -P scripts/prism_distill.py train --labels soft     # GPU
#   python -P scripts/prism_distill.py predict --labels soft   # GPU
#   python -P scripts/prism_distill.py evaluate
import argparse,math,random,sys,time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(HERE/"src"))
from prism_pairwise.config import load_config
from prism_pairwise.util import read_json,read_jsonl,write_json

ap=argparse.ArgumentParser(); ap.add_argument("stage",choices=("teacher","train","predict","evaluate"))
ap.add_argument("--labels",default="soft",choices=("soft",))
ap.add_argument("--model",default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--rev",default="7ae557604adf67be50417f59c2c2f167def9a775")
ap.add_argument("--epochs",type=int,default=3); ap.add_argument("--lr",type=float,default=9e-6)
ap.add_argument("--batch",type=int,default=64); ap.add_argument("--tok_budget",type=int,default=48000)
ap.add_argument("--max_len",type=int,default=4096); ap.add_argument("--evals_per_epoch",type=int,default=2)
ap.add_argument("--mem_frac",type=float,default=0.12)
ap.add_argument("--config",default=str(HERE/"configs/experiment.toml")); args=ap.parse_args()
cfg=load_config(args.config)
RUN_DIR=cfg.run_dir; BENCH=RUN_DIR/"benchmark"; OUT_DIR=RUN_DIR/"proposed"/"distill"; RESULTS_DIR=RUN_DIR/"results"/"distill"
sys.stdout.reconfigure(encoding="utf-8"); NAME=args.labels


def stage_teacher():
    """teacher probabilities p_T on the training targets (out-of-fold base weights)."""
    from prism_pairwise.proposed_v2 import load_v2
    from prism_pairwise.scorer_v2 import base_logits_oof,stack,stacked_proba
    ids,F,_=load_v2(RUN_DIR/"proposed"/"v2"/"train"); z=np.load(RUN_DIR/"proposed"/"v2"/"scorer_weights.npz")
    p=stacked_proba(stack(base_logits_oof(cfg),ids,F),z["w"],z["scale"]); OUT_DIR.mkdir(parents=True,exist_ok=True)
    write_json(OUT_DIR/"teacher_train.json",{"source":"locked v2 stacker, out-of-fold base logit","p_a":dict(zip(ids,map(float,p)))})
    print(len(ids),"teacher probabilities; mean |p-0.5| =",float(np.abs(p-0.5).mean()))


def tokenizer():
    """the 0.5B qwen tokenizer at the pinned revision."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(args.model,revision=args.rev)


def encode(tok,t):
    """tokenizes one (prompt, answer) in the PLUS RM chat format with an empty summary."""
    from prism_pairwise.baselines.plus import _rm_tokenize
    a,ta=_rm_tokenize(tok,None,t["prompt"],t["answer_a"],args.max_len)
    b,tb=_rm_tokenize(tok,None,t["prompt"],t["answer_b"],args.max_len); return a,b,ta or tb


def build_model():
    """0.5B qwen with a linear reward head (the student)."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class RM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm=AutoModel.from_pretrained(args.model,revision=args.rev,torch_dtype=torch.float32,attn_implementation="sdpa")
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


def margins(model,items,budget=96000):
    """student reward(a) - reward(b) for every item."""
    import torch
    seqs=sorted([(i,w,s) for i,a,b in items for w,s in (("a",a),("b",b))],key=lambda x:len(x[2])); sc,k={},0
    model.eval()
    with torch.no_grad():
        while k<len(seqs):
            j=k+1
            while j<len(seqs) and (j-k+1)*len(seqs[j][2])<=budget:
                j+=1
            r=model(*pad([s for _,_,s in seqs[k:j]])).cpu().numpy()
            for (i,w,_),v in zip(seqs[k:j],r):
                sc[(i,w)]=float(v)
            k=j
    model.train(); return {i:sc[(i,"a")]-sc[(i,"b")] for i,_,_ in items}


def split_targets():
    """training targets minus those with memories from validation conversations."""
    prov={r["target_id"]:r for r in read_jsonl(BENCH/"provenance_train.jsonl")}
    ts=read_jsonl(BENCH/"targets_train.jsonl")
    return [t for t in ts if prov[t["target_id"]]["fold"]=="fit"],[t for t in ts if prov[t["target_id"]]["fold"]=="val"]


def stage_train():
    """distills p_T into the student with soft cross-entropy (eq. 7)."""
    import torch
    import torch.nn.functional as F
    torch.cuda.set_per_process_memory_fraction(args.mem_frac); tok=tokenizer(); fit,val=split_targets()
    lab={r["target_id"]:float(r["label"]=="A") for r in read_jsonl(BENCH/"labels_train.jsonl")}
    teach=read_json(OUT_DIR/"teacher_train.json")["p_a"]; target={t["target_id"]:teach[t["target_id"]] for t in fit}
    ef=[encode(tok,t) for t in fit]; ev=[encode(tok,t) for t in val]
    enc_fit=[(t["target_id"],a,b) for t,(a,b,_) in zip(fit,ef)]
    enc_val=[(t["target_id"],a,b) for t,(a,b,_) in zip(val,ev)]; trunc=sum(x[2] for x in ef+ev)
    yv=np.array([lab[i] for i,_,_ in enc_val]); tv=np.array([teach[i] for i,_,_ in enc_val]); torch.manual_seed(0)
    model=build_model().cuda()
    model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False}); model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=args.lr,betas=(0.9,0.95),weight_decay=0.0,fused=True)
    spe=len(enc_fit)//args.batch; total=spe*args.epochs; warm=max(1,math.ceil(0.03*total))
    lr_at=lambda s: args.lr*((s+1)/warm if s<warm else 0.1+0.9*0.5*(1+math.cos(math.pi*(s-warm)/max(1,total-warm))))
    eval_at=sorted({round(spe*q/args.evals_per_epoch)+e*spe for e in range(args.epochs) for q in range(1,args.evals_per_epoch+1)})
    d=OUT_DIR/NAME; d.mkdir(parents=True,exist_ok=True)
    log={"args":vars(args),"fit":len(enc_fit),"val":len(enc_val),"truncated_targets":int(trunc),"spe":spe,"evals":[]}
    print(f"{len(enc_fit)} fit targets, {len(enc_val)} val, {spe} steps/epoch, {total} steps, {trunc} truncated",flush=True)
    best,t0,step=None,time.time(),0
    for ep in range(args.epochs):
        order=list(range(len(enc_fit))); random.Random(f"distill|{ep}").shuffle(order) # seeded per epoch
        for s in range(spe):
            B=sorted([enc_fit[i] for i in order[s*args.batch:(s+1)*args.batch]],key=lambda x:max(len(x[1]),len(x[2])))
            tot,m0=0.0,0
            while m0<len(B):
                m1=m0+1 # grow the micro-batch until it hits the token budget (gradients accumulate over the batch)
                while m1<len(B) and 2*(m1-m0+1)*max(len(B[m1][1]),len(B[m1][2]))<=args.tok_budget:
                    m1+=1
                mb=B[m0:m1]; r=model(*pad([x for _,a,b in mb for x in (a,b)]))
                y=torch.tensor([target[i] for i,_,_ in mb],device="cuda")
                loss=F.binary_cross_entropy_with_logits(r[0::2]-r[1::2],y,reduction="sum")/len(B); loss.backward() # eq. 7: y = teacher prob p_T, logit = r(a)-r(b)
                tot+=float(loss); m0=m1
            torch.nn.utils.clip_grad_norm_(params,1.0)
            for g in opt.param_groups:
                g["lr"]=lr_at(step)
            opt.step(); opt.zero_grad(set_to_none=True); step+=1
            if step%20==0:
                print(f"step {step}/{total} loss {tot:.4f} {(time.time()-t0)/60:.1f} min",flush=True)
            if step in eval_at:
                M=margins(model,enc_val); m=np.array([M[i] for i,_,_ in enc_val]); p=1/(1+np.exp(-m))
                acc=float(np.mean((p>=0.5)==(yv==1)))
                ll=float(np.mean(-(yv*np.log(np.clip(p,1e-12,1))+(1-yv)*np.log(np.clip(1-p,1e-12,1)))))
                agree=float(np.mean((p>=0.5)==(tv>=0.5)))
                rec={"step":step,"epoch":round(step/spe,2),"val_acc":acc,"val_ll":ll,"val_agree_with_teacher":agree}
                log["evals"].append(rec); print(f"EVAL {rec}",flush=True)
                if best is None or ll<best["val_ll"]:
                    best=rec
                    torch.save({"lm":model.lm.state_dict(),"score":model.score.state_dict(),"rec":rec},d/"best.pt")
                log["best"]=best; write_json(RESULTS_DIR/f"train_{NAME}.json",log)
    print("DONE best",best,flush=True)


def stage_predict():
    """student margins on val and both test splits (inputs only)."""
    import torch
    tok=tokenizer(); model=build_model().cuda()
    ck=torch.load(OUT_DIR/NAME/"best.pt",map_location="cpu",weights_only=True)
    model.lm.load_state_dict(ck["lm"]); model.score.load_state_dict(ck["score"]); _,val=split_targets()
    out={"checkpoint":ck["rec"],"labels":args.labels,"summary":"none"}
    for name,ts in (("val",val),("primary_test",read_jsonl(BENCH/"targets_primary_test.jsonl")),
                    ("secondary_test",read_jsonl(BENCH/"targets_secondary_test.jsonl"))):
        t0=time.time(); M=margins(model,[(t["target_id"],*encode(tok,t)[:2]) for t in ts])
        out[name]={i:float(1/(1+math.exp(-m))) for i,m in M.items()}; out[f"{name}_seconds"]=time.time()-t0
        print(name,len(M),f"{time.time()-t0:.1f}s",flush=True)
    write_json(OUT_DIR/f"preds_{NAME}.json",out)


def stage_evaluate():
    """student accuracy vs PLUS with the user bootstrap (Table 1, PRISM rows)."""
    ec=cfg["evaluate"]
    lines=["# Item 5: v2 distilled into a history-free 0.5B scorer","",
           "Student reads only the target (no history, no judge), trained on v2's probabilities. Checkpoint chosen on the "
           "341 validation targets (log loss). Each test split opened once. 95% user-bootstrap.",""]
    res={}
    for split in ("primary_test","secondary_test"):
        L={r["target_id"]:r["label"] for r in read_jsonl(BENCH/f"labels_{split}.jsonl")}
        user={t["target_id"]:t["user_id"] for t in read_jsonl(BENCH/f"targets_{split}.jsonl")}; ids=sorted(L)
        y=np.array([L[i]=="A" for i in ids],float); P={}; f=OUT_DIR/"preds_soft.json"
        if f.exists():
            d=read_json(f)[split]; P["student, v2-distilled (soft)"]=np.array([d[i] for i in ids])
        for m,name in (("proposed_v2","v2 (teacher)"),("plus","PLUS")):
            pr={r["target_id"]:r["p_a"] for r in read_jsonl(RUN_DIR/"predictions"/split/f"{m}.jsonl")}
            P[name]=np.array([pr[i] for i in ids])
        uu=sorted(set(user[i] for i in ids)); ui=np.array([uu.index(user[i]) for i in ids])
        rng=np.random.default_rng(ec["bootstrap_seed"])
        W=np.array([np.bincount(rng.integers(0,len(uu),len(uu)),minlength=len(uu))[ui] for _ in range(ec["bootstrap_samples"])],float)
        boot=lambda v: [float(v.mean()),*np.percentile(W@v/W.sum(1),[2.5,97.5]).tolist()]
        acc=lambda p: ((p>=0.5)==(y==1)).astype(float)
        ll=lambda p: -(y*np.log(np.clip(p,1e-12,1))+(1-y)*np.log(np.clip(1-p,1e-12,1)))
        rows={n:{"acc":boot(acc(p)),"ll":boot(ll(p))} for n,p in P.items()}
        for n in P:
            rows[n]["minus_plus_pp"]=[100*x for x in boot(acc(P[n])-acc(P["PLUS"]))]
        res[split]=rows
        lines+=[f"## {split} ({len(ids)} targets, {len(uu)} users)","","| method | accuracy % | log loss | acc − PLUS (pp) |","|---|---|---|---|"]
        for n,r in rows.items():
            a,l,d=r["acc"],r["ll"],r["minus_plus_pp"]
            lines.append(f"| {n} | {100*a[0]:.1f} [{100*a[1]:.1f}, {100*a[2]:.1f}] | {l[0]:.4f} | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] |")
        lines.append("")
    RESULTS_DIR.mkdir(parents=True,exist_ok=True); write_json(RESULTS_DIR/"test_metrics.json",res)
    (RESULTS_DIR/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8"); print("\n".join(lines))


{"teacher":stage_teacher,"train":stage_train,"predict":stage_predict,"evaluate":stage_evaluate}[args.stage]()
