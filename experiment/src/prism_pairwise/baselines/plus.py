# PLUS baseline: released PRISM summarizer writes the summaries, our 0.5B RM reads them. copied code marked ADAPTED FROM
# PLUS (Nam et al. 2025) https://github.com/nam630/pluralistic_user_summary_public @0f99332f, Apache-2.0, built on
# OpenRLHF https://github.com/OpenRLHF/OpenRLHF (Apache-2.0). see THIRD_PARTY.md
#   prism-pairwise plus summarize --split train --which train
#   prism-pairwise plus summarize --split primary_test --which eval [--history empty]
#   prism-pairwise plus train-rm
#   prism-pairwise plus predict --split primary_test [--history empty]
import logging,math,random,re
from copy import deepcopy

import numpy as np

from ..text import build_plus_context
from ..util import git_commit,read_json,read_jsonl,seed_int,sha256_file,write_json,write_jsonl
from .common import load_split,pred_row,sigmoid,write_predictions

log=logging.getLogger(__name__)
# ADAPTED FROM PLUS: openrlhf/trainer/ppo_utils/personalized_experience_maker.py L243, reward-model prompt copied verbatim
RM_TEMPLATE=("User: Here is the summary of my preferences based on previous conversations: {summary} In the following "
             "conversation, keep this in mind to personalize your response.\n\n")


def contexts_for(cfg,items):
    """PLUS-format history context for each target."""
    tpl=read_json(cfg.sub("benchmark")/"plus_context_template.json")
    return [build_plus_context(tpl["header"],t["history"],tpl["footer"]) for t in items]


# ADAPTED FROM PLUS: personalized_experience_maker.py L677, same split/strip that cuts the summary after "##Summary"
def extract_summary(decoded_full):
    """cuts the summary out of the summarizer output."""
    return decoded_full.split("##Summary")[-1].strip().removeprefix("assistant").strip()


# ADAPTED FROM PLUS: personalized_experience_maker.py L241-251, the User:/Assistant: split loop is copied.
# change: summary=None gives the no-history form "User: "+prompt (commented out upstream), used by the student
def rm_chat(summary,prompt,answer):
    """PLUS reward-model chat input for (summary, prompt, answer)."""
    cur=(RM_TEMPLATE.format(summary=summary.strip()) if summary is not None else "User: ")+prompt
    parts=re.split(r"(User:|Assistant:)",cur); chat=[]
    for i in range(1,len(parts),2):
        chat.append({"role":parts[i].lower().replace(":","").strip(),"content":parts[i+1].strip()})
    chat.append({"role":"assistant","content":answer}); return deepcopy(chat)


def summaries_path(cfg,split,which,history="full"):
    """where the PLUS summaries for a split are stored."""
    return cfg.sub("plus")/f"summaries_{split}_{which}{'' if history=='full' else '_emptyhist'}.jsonl"


def summarize(cfg,split,which,history="full"):
    """writes PLUS summaries for a split with the released summarizer."""
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    pc=cfg["plus"]; out=summaries_path(cfg,split,which,history)
    done={r["target_id"]:r for r in read_jsonl(out)} if out.exists() else {}
    items=load_split(cfg.sub("benchmark"),split)
    if history=="empty":
        items=[dict(t,history=[]) for t in items]
    todo=[(t,c) for t,c in zip(items,contexts_for(cfg,items)) if t["target_id"] not in done]
    if todo and pc.get("summary_backend","hf")=="vllm":
        write_jsonl(out,list(done.values())+_summarize_vllm(cfg,todo,which,history)); return out
    if todo:
        src=str(cfg.p("plus_summarizer")); tok=AutoTokenizer.from_pretrained(src); tok.padding_side="left"
        model=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16).to(cfg["proposed"]["device"]).eval()
        eos=tok.convert_tokens_to_ids("<|im_end|>")
        gen=GenerationConfig(do_sample=True,temperature=pc["summary_temperature"],top_p=pc["summary_top_p"],top_k=None,
                             repetition_penalty=pc["summary_repetition_penalty"],min_new_tokens=1,
                             max_new_tokens=pc[f"summary_max_new_tokens_{which}"],eos_token_id=eos,pad_token_id=tok.pad_token_id)
        bs=pc["summary_batch_size"]; rows=list(done.values())
        for s in range(0,len(todo),bs):
            chunk=todo[s:s+bs]
            prompts=[tok.apply_chat_template([{"role":"user","content":c}],tokenize=False,add_generation_prompt=True) for _,c in chunk]
            enc=tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False,truncation=True,
                    max_length=pc["summarizer_prompt_max_len"]).to(model.device)
            torch.manual_seed(seed_int(pc["summary_seed"],which,[t["target_id"] for t,_ in chunk]))
            with torch.inference_mode():
                seq=model.generate(**enc,generation_config=gen)
            full=tok.batch_decode(seq.cpu(),skip_special_tokens=True)
            new=tok.batch_decode(seq[:,enc["input_ids"].shape[1]:].cpu(),skip_special_tokens=True)
            for (t,c),f,n,L in zip(chunk,full,new,enc["attention_mask"].sum(-1).tolist()):
                rows.append({"target_id":t["target_id"],"summary":extract_summary(f),"generation":n,
                             "has_summary_marker":"##Summary" in n,"context_tokens":int(L),"history_used":len(t["history"])})
            write_jsonl(out,rows); log.info("summaries %s/%s: %d/%d",split,which,len(rows),len(items))
        del model; torch.cuda.empty_cache()
    return out


def _summarize_vllm(cfg,todo,which,history):
    """summarizer generation with vLLM."""
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    pc=cfg["plus"]; src=str(cfg.p("plus_summarizer")); tok=AutoTokenizer.from_pretrained(src)
    eos=tok.convert_tokens_to_ids("<|im_end|>")
    mx=pc[f"summary_max_new_tokens_{which}"]; L=pc["summarizer_prompt_max_len"]
    ids=[tok(tok.apply_chat_template([{"role":"user","content":c}],tokenize=False,add_generation_prompt=True),
             add_special_tokens=False)["input_ids"][:L] for _,c in todo]
    llm=LLM(model=src,dtype="bfloat16",seed=pc["summary_seed"],max_model_len=L+mx,
            gpu_memory_utilization=pc.get("summary_vllm_gpu_memory_utilization",0.85))
    params=[SamplingParams(temperature=pc["summary_temperature"],top_p=pc["summary_top_p"],top_k=-1,
                           repetition_penalty=pc["summary_repetition_penalty"],min_tokens=1,max_tokens=mx,
                           stop_token_ids=[eos],seed=seed_int(pc["summary_seed"],which,history,t["target_id"])) for t,_ in todo]
    outs=llm.generate([{"prompt_token_ids":x} for x in ids],params); rows=[]
    for (t,_),x,o in zip(todo,ids,outs):
        g=o.outputs[0].text; full=tok.decode(x,skip_special_tokens=True)+g
        rows.append({"target_id":t["target_id"],"summary":extract_summary(full),"generation":g,"has_summary_marker":"##Summary" in g,
                     "context_tokens":len(x),"history_used":len(t["history"]),"backend":"vllm","summarizer":"released"})
    return rows


def _rm_tokenize(tok,summary,prompt,answer,max_len):
    """tokenizes the reward-model inputs."""
    text=tok.apply_chat_template(rm_chat(summary,prompt,answer),tokenize=False,add_generation_prompt=False)
    ids=tok(text,add_special_tokens=True)["input_ids"]; return ids[:max_len],len(ids)>max_len


# reimplements (no code copied) OpenRLHF RewardModel pooling, openrlhf/models/model.py L226-227: the reward is the value
def _rm_reward(model,ids):
    """reward at the last non-padding token."""
    import torch
    x=torch.tensor([ids],device=model.device)
    h=model.model(input_ids=x,attention_mask=torch.ones_like(x)).last_hidden_state
    return model.score(h[:,-1,:]).squeeze(-1).float()


def train_rm(cfg):
    """trains the 0.5B PLUS reward model on PRISM train with summaries."""
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup
    pc=cfg["plus"]; mid,rev=cfg.model_ref(pc["rm_model"]); bench=cfg.sub("benchmark")
    items=load_split(bench,"train",with_labels=True)
    summ={r["target_id"]:r["summary"] for r in read_jsonl(summaries_path(cfg,"train","train"))}
    miss=[t["target_id"] for t in items if t["target_id"] not in summ]
    if miss:
        raise RuntimeError(f"{len(miss)} training targets lack summaries; run `plus summarize --split train --which train`")
    random.seed(pc["seed"]); np.random.seed(pc["seed"]); torch.manual_seed(pc["seed"])
    tok=AutoTokenizer.from_pretrained(mid,revision=rev)
    model=AutoModelForSequenceClassification.from_pretrained(mid,revision=rev,num_labels=1,torch_dtype=torch.bfloat16)
    model.config.pad_token_id=tok.pad_token_id
    if pc["rm_gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False}); model.config.use_cache=False
    model.to(cfg["proposed"]["device"]).train(); data,trunc=[],0
    for t in items:
        s=summ[t["target_id"]]; c,tc=_rm_tokenize(tok,s,t["prompt"],t["chosen"],pc["rm_max_len"])
        r,tr=_rm_tokenize(tok,s,t["prompt"],t["rejected"],pc["rm_max_len"]); trunc+=tc or tr; data.append((c,r))
    order=list(range(len(data))); random.Random(pc["seed"]).shuffle(order)
    accum=max(1,pc["rm_batch_size"]//pc["rm_micro_batch_size"]); steps=math.ceil(len(order)*pc["rm_epochs"]/accum)
    lr=pc["rm_learning_rate"]
    opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=tuple(pc["rm_adam_betas"]),weight_decay=pc["rm_weight_decay"])
    # ADAPTED FROM OpenRLHF: openrlhf/cli/train_rm.py L102-106 schedule (cosine_with_min_lr)
    sched=get_cosine_with_min_lr_schedule_with_warmup(opt,math.ceil(pc["rm_warmup_ratio"]*steps),steps,min_lr=0.1*lr)
    hist,k,run_loss,run_acc=[],0,0.0,0.0
    for _ in range(pc["rm_epochs"]):
        for n,i in enumerate(order):
            c,r=data[i]; rc,rr=_rm_reward(model,c),_rm_reward(model,r)
            loss=-torch.nn.functional.logsigmoid(rc-rr).mean() # ADAPTED FROM OpenRLHF: openrlhf/models/loss.py L159-171 PairWiseLoss (no margin)
            (loss/accum).backward(); run_loss+=loss.item(); run_acc+=float(rc.item()>rr.item())
            if (n+1)%accum==0 or n+1==len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); k+=1
                seen=accum if (n+1)%accum==0 else (n+1)%accum
                hist.append({"step":k,"loss":run_loss/seen,"train_acc":run_acc/seen,"lr":sched.get_last_lr()[0]})
                log.info("RM step %d/%d loss=%.4f acc=%.3f",k,steps,hist[-1]["loss"],hist[-1]["train_acc"])
                run_loss=run_acc=0.0
    out=cfg.run_dir/"plus"/"rm"; out.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(str(out)) #keys model.* + score.weight, loadable by OpenRLHF get_llm_for_sequence_regression
    tok.save_pretrained(str(out))
    meta={"label":"locally trained Qwen2.5-0.5B-Instruct reward model on released-summarizer summaries "
                  "(the authors' matched PRISM RM is not published)",
          "variant":"plus","summarizer":"released","summarizer_source":(str(cfg.p("plus_summarizer")),None),
          "base_model":mid,"base_revision":rev,"n_train":len(data),"truncated_pairs":trunc,"steps":k,
          "history":hist[-20:],"config":pc,"plus_upstream_commit":git_commit(cfg.p("plus_code")),
          "train_targets_sha256":sha256_file(bench/"targets_train.jsonl")}
    write_json(out/"plus_rm_meta.json",meta); return meta


def predict(cfg,split,history="full"):
    """PLUS margins for a test split."""
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    pc=cfg["plus"]; method="plus" if history=="full" else "plus_empty"; rm_dir=cfg.run_dir/"plus"/"rm"
    tok=AutoTokenizer.from_pretrained(rm_dir)
    model=AutoModelForSequenceClassification.from_pretrained(rm_dir,torch_dtype=torch.bfloat16).to(cfg["proposed"]["device"]).eval()
    items=load_split(cfg.sub("benchmark"),split); spath=summaries_path(cfg,split,"eval",history)
    summ={r["target_id"]:r for r in read_jsonl(spath)}; rows=[]
    with torch.inference_mode():
        for t in items:
            s=summ.get(t["target_id"])
            if s is None:
                rows.append(pred_row(t["target_id"],method,status="missing_summary")); continue
            ia,ta=_rm_tokenize(tok,s["summary"],t["prompt"],t["answer_a"],pc["rm_max_len"])
            ib,tb=_rm_tokenize(tok,s["summary"],t["prompt"],t["answer_b"],pc["rm_max_len"])
            ra,rb=_rm_reward(model,ia).item(),_rm_reward(model,ib).item()
            rows.append(pred_row(t["target_id"],method,p_a=sigmoid(ra-rb),score_a=ra,score_b=rb,summary=s["summary"],
                                 truncated=bool(ta or tb),history_used=0 if history=="empty" else len(t["history"])))
    path=cfg.sub("predictions",split)/f"{method}.jsonl"; write_predictions(path,rows)
    write_json(path.with_suffix(".meta.json"),read_json(rm_dir/"plus_rm_meta.json")|{"summaries":spath.name,"history_at_test":history})
    return path
