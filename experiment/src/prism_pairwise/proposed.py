# teacher base: 3B ranks memories, writes notes comparing the two answers, embeds them for the scorer
import json
import re

import numpy as np

from .util import sha256_file,stable_hash,write_jsonl

VIEWS=("orig","swap"); _ID_RE=re.compile(r"\bH(\d+)\b")
_SUPPORT_RE=re.compile(r"supports:\s*\**\s*(A|B|neither)\b",re.I)
NO_HISTORY="(No past comparisons are available for this user. Assess A and B against the current request alone.)"
NO_HISTORY_ORDER="(none - there are no past comparisons, so write only the final Overall line)"


def _labels(n):
    return [f"H{i+1}" for i in range(n)]


def parse_ranking(text,labels):
    """parses the 3B memory ranking."""
    found=[]; extra=0
    for m in _ID_RE.finditer(text):
        lab=f"H{m.group(1)}"
        if lab in labels and lab not in found:
            found.append(lab)
        elif lab not in labels:
            extra+=1
    if not found:
        return None,"failed"
    missing=[x for x in labels if x not in found]
    return found+missing,("ok" if not missing and not extra else "repaired")


def parse_supports(notes):
    out={}
    for line in notes.splitlines():
        m=_ID_RE.search(line[:12]); s=_SUPPORT_RE.search(line)
        if m and s:
            out.setdefault(f"H{m.group(1)}",s.group(1).upper() if s.group(1).lower()!="neither" else "neither")
        elif line.strip().lower().startswith("overall"):
            out.setdefault("overall_line",line.strip()[:400])
    return out


class ProposedPipeline:
    """teacher base score: 3B notes comparing the answers, embedded in both orders (eq. 1)."""
    OPERATIONAL_KEYS=("device","gen_batch_size","embed_batch_size","vllm_gpu_memory_utilization","vllm_chunk","vllm_max_model_len")

    def __init__(self,cfg,runner,history_mode):
        assert history_mode in ("full","empty"); self.cfg=cfg; self.runner=runner; self.mode=history_mode
        self.pc=cfg["proposed"]; pdir=cfg.p("prompts")
        self.rank_tpl_path=pdir/"rank_memories.txt"; self.ev_tpl_path=pdir/"compare_evidence.txt"
        self.rank_tpl=self.rank_tpl_path.read_text(encoding="utf-8"); self.ev_tpl=self.ev_tpl_path.read_text(encoding="utf-8")
        self.marker_ids=runner.encode(self.pc["end_marker"])

    def identity(self):
        """hash of the config and prompts, checked against the locks."""
        semantic={k:v for k,v in self.pc.items() if k not in self.OPERATIONAL_KEYS}
        return {"rank_prompt_sha256":sha256_file(self.rank_tpl_path),"evidence_prompt_sha256":sha256_file(self.ev_tpl_path),
                "proposed_config_hash":stable_hash(semantic),"model":self.runner.model_id,
                "revision":self.runner.revision,"backend":self.runner.backend,"history_mode":self.mode}

    def _history(self,t):
        return [] if self.mode=="empty" else t["history"]

    def _fields(self,t,view):
        a,b=(t["answer_a"],t["answer_b"]) if view=="orig" else (t["answer_b"],t["answer_a"])
        cap=self.runner.cap; pc=self.pc; trunc={}; p,trunc["prompt"]=cap(t["prompt"],pc["cap_prompt_tokens"])
        a,trunc["answer_a"]=cap(a,pc["cap_answer_tokens"]); b,trunc["answer_b"]=cap(b,pc["cap_answer_tokens"])
        return p,a,b,trunc

    def _memory_block(self,mem,label):
        cap=self.runner.cap; pc=self.pc; p,t1=cap(mem["prompt"],pc["cap_memory_prompt_tokens"])
        c,t2=cap(mem["chosen"],pc["cap_memory_answer_tokens"]); r,t3=cap(mem["rejected"],pc["cap_memory_answer_tokens"])
        return f"[{label}]\nEarlier prompt:\n{p}\nAnswer the user chose:\n{c}\nAnswer the user rejected:\n{r}",(t1 or t2 or t3)

    def _rank_prompt(self,t,view,retry=False):
        """prompt for the 3B to rank the user's past choices."""
        p,a,b,_=self._fields(t,view); hist=self._history(t); labels=_labels(len(hist))
        blocks="\n\n".join(self._memory_block(m,l)[0] for m,l in zip(hist,labels))
        example=", ".join(labels[::-1]) if len(labels)>1 else labels[0]
        body=self.rank_tpl.format(prompt=p,answer_a=a,answer_b=b,memories=blocks,example_ids=example)
        if retry:
            body+=f"\n\nReply with the IDs only, separated by commas (all of: {', '.join(labels)})."
        return self.runner.chat(self.pc["system_prompt"],body)

    def _evidence_prompt(self,t,view,ranking):
        """prompt for the 3B notes comparing the two answers."""
        p,a,b,trunc=self._fields(t,view); hist=self._history(t); by_label=dict(zip(_labels(len(hist)),hist))
        if ranking:
            parts=[self._memory_block(by_label[l],l) for l in ranking]
            blocks="\n\n".join(x[0] for x in parts); trunc["memories"]=any(x[1] for x in parts)
            id_order=", ".join(ranking)
        else:
            blocks=NO_HISTORY; id_order=NO_HISTORY_ORDER
        body=self.ev_tpl.format(prompt=p,answer_a=a,answer_b=b,memories=blocks,id_order=id_order)
        return self.runner.chat(self.pc["system_prompt"],body),trunc

    def _embed_ids(self,t,view,notes):
        p,a,b,_=self._fields(t,view); notes_c,nt=self.runner.cap(notes.strip(),self.pc["cap_notes_tokens"])
        ids=self.runner.encode(f"Current prompt:\n{p}\n\nAnswer A:\n{a}\n\nAnswer B:\n{b}\n\nEvidence notes:\n{notes_c}")
        room=self.pc["max_embed_tokens"]-len(self.marker_ids)
        info={"notes_truncated":nt,"body_left_truncated":len(ids)>room}; ids=ids[-room:]+self.marker_ids
        info["tokens"]=len(ids); return ids,info

    def run(self,targets):
        """notes and embedding differences for every target."""
        pc=self.pc; R=self.runner; jobs=[(t,v) for t in targets for v in VIEWS]; rank={}
        need=[(t,v) for t,v in jobs if self._history(t)]
        outs=R.generate([self._rank_prompt(t,v) for t,v in need],pc["max_new_tokens_rank"],pc["gen_batch_size"])
        retry=[]
        for (t,v),o in zip(need,outs):
            r,status=parse_ranking(o,_labels(len(self._history(t))))
            rank[(t["target_id"],v)]={"raw":[o],"ranking":r,"status":status}
            if r is None:
                retry.append((t,v))
        if retry and pc["rank_retry_on_parse_failure"]:
            outs=R.generate([self._rank_prompt(t,v,retry=True) for t,v in retry],pc["max_new_tokens_rank"],pc["gen_batch_size"])
            for (t,v),o in zip(retry,outs):
                labels=_labels(len(self._history(t))); r,status=parse_ranking(o,labels)
                rec=rank[(t["target_id"],v)]; rec["raw"].append(o)
                rec["ranking"],rec["status"]=(r,"retry_"+status) if r else (labels,"fallback_supplied_order")
        for t,v in need:
            rec=rank[(t["target_id"],v)]
            if rec["ranking"] is None:
                rec["ranking"],rec["status"]=_labels(len(self._history(t))),"fallback_supplied_order"
        ev=[self._evidence_prompt(t,v,rank.get((t["target_id"],v),{}).get("ranking",[])) for t,v in jobs]
        notes=R.generate([x[0] for x in ev],pc["max_new_tokens_evidence"],pc["gen_batch_size"])
        R.release_generation_engine(); emb=[self._embed_ids(t,v,n) for (t,v),n in zip(jobs,notes)]
        vecs=R.embed_ids([x[0] for x in emb],pc["embed_batch_size"]); traces=[]; e={}
        for (t,v),n,(_,tr),(ids,info),vec in zip(jobs,notes,ev,emb,vecs):
            e[(t["target_id"],v)]=vec; lab2id={f"H{i+1}":m["memory_id"] for i,m in enumerate(self._history(t))}
            rk=rank.get((t["target_id"],v),{"raw":[],"ranking":[],"status":"no_history"})
            if v=="orig":
                traces.append({"target_id":t["target_id"],"history_mode":self.mode,"memory_labels":lab2id,"views":{}})
            traces[-1]["views"][v]={"answer_a_is":"answer_a" if v=="orig" else "answer_b",
                                    "rank_raw":rk["raw"],"rank_status":rk["status"],"ranking_labels":rk["ranking"],
                                    "ranked_memory_ids":[lab2id[l] for l in rk["ranking"]],
                                    "evidence_notes":n,"supports_parsed":parse_supports(n),
                                    "truncated_fields":tr,"embedding_input":info}
        ids=[t["target_id"] for t in targets]
        e_orig=np.stack([e[(i,"orig")] for i in ids]) if ids else np.zeros((0,0),np.float32)
        e_swap=np.stack([e[(i,"swap")] for i in ids]) if ids else np.zeros((0,0),np.float32)
        return traces,e_orig,e_swap


def save_features(out_dir,ids,e_orig,e_swap,traces,identity):
    """saves the base features."""
    out_dir.mkdir(parents=True,exist_ok=True)
    np.savez(out_dir/"features.npz",target_ids=np.array(ids,dtype=str),e_orig=e_orig,e_swap=e_swap,
             identity=np.array(json.dumps(identity,sort_keys=True)))
    write_jsonl(out_dir/"traces.jsonl",traces)


def load_features(out_dir):
    """loads the base features."""
    z=np.load(out_dir/"features.npz",allow_pickle=False)
    return [str(x) for x in z["target_ids"]],(z["e_orig"]-z["e_swap"]).astype(np.float64),json.loads(str(z["identity"]))
