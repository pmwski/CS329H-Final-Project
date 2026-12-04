# teacher v2: one 14B verdict per memory, stacked with the locked no-history base logit
import json

import numpy as np

from .proposed import VIEWS,ProposedPipeline,parse_ranking
from .util import sha256_file,stable_hash,write_jsonl

FEATURES=("hist_mean","hist_top","hist_sum")
TEMPLATE="memory_verdict.txt"; STOP="Verdict:"; CLASSES=("A","B","neither")
SURFACE={"A":[" A","A"],"B":[" B","B"],"neither":[" neither"," Neither","neither","Neither"]}


class V2Pipeline:
    """teacher history part: 14B verdict per past choice + 3B ranking (eqs. 3-4)."""
    OPERATIONAL_KEYS=("vllm_gpu_memory_utilization","vllm_chunk")

    def __init__(self,cfg,runner,judge=None,section="proposed_v2"):
        self.cfg=cfg; self.runner=runner; self.judge=judge or runner; self.base=ProposedPipeline(cfg,runner,"full")
        self.vc=cfg[section]; self.mode=self.vc.get("verdict_mode","pairwise")
        if self.mode!="pairwise":
            raise ValueError(f"only the pairwise verdict mode is kept, got {self.mode!r}")
        self.tpl_path=cfg.p("prompts")/TEMPLATE; self.tpl=self.tpl_path.read_text(encoding="utf-8")
        ids={c:sorted({self.judge.encode(s)[0] for s in SURFACE[c]}) for c in CLASSES}
        flat=[i for c in CLASSES for i in ids[c]]
        if len(set(flat))!=len(flat):
            raise RuntimeError(f"verdict candidate tokens collide: {ids}")
        self.cand_ids=flat; self.cand_class=[c for c in CLASSES for _ in ids[c]]

    def identity(self):
        """hash of the config and prompts, checked against the locks."""
        semantic={k:v for k,v in self.vc.items() if k not in self.OPERATIONAL_KEYS}; b=self.base.identity()
        return {"rank_prompt_sha256":b["rank_prompt_sha256"],"verdict_prompt_sha256":sha256_file(self.tpl_path),
                "proposed_config_hash":b["proposed_config_hash"],"v2_config_hash":stable_hash(semantic),
                "model":self.runner.model_id,"revision":self.runner.revision,"backend":self.runner._backend_tag,
                "judge_model":self.judge.model_id,"judge_revision":self.judge.revision,"verdict_mode":self.mode}

    def _pairwise_prompt(self,t,view,mem):
        """14B prompt for one past choice vs the current pair."""
        J=self.judge; pc=self.cfg["proposed"]; p,a,b,_=self.base._fields(t,view)
        mp=J.cap(mem["prompt"],pc["cap_memory_prompt_tokens"])[0]
        mc=J.cap(mem["chosen"],pc["cap_memory_answer_tokens"])[0]; mr=J.cap(mem["rejected"],pc["cap_memory_answer_tokens"])[0]
        body=self.tpl.format(memory_prompt=mp,memory_chosen=mc,memory_rejected=mr,prompt=p,answer_a=a,answer_b=b)
        return J.chat(pc["system_prompt"],body)

    def _class_probs(self,lp):
        """P(A) and P(B) from the judge's verdict token."""
        lse={}
        for c in CLASSES:
            vals=np.array([v for v,k in zip(lp,self.cand_class) if k==c],dtype=np.float64); m=vals.max()
            lse[c]=m+np.log(np.exp(vals-m).sum()) if m>-1e29 else -np.inf
        top=max(lse.values())
        if not np.isfinite(top):
            return {c:(1.0 if c=="neither" else 0.0) for c in CLASSES}
        ex={c:float(np.exp(v-top)) if np.isfinite(v) else 0.0 for c,v in lse.items()}; z=sum(ex.values())
        return {c:ex[c]/z for c in CLASSES}

    def _verdicts(self,prompts):
        """d_j for every past choice, both answer orders."""
        J=self.judge
        reasons=J.generate(prompts,self.vc["max_new_tokens_reasoning"],self.cfg["proposed"]["gen_batch_size"],stop=[STOP])
        lps=J.next_token_logprobs([p+r.rstrip()+"\n"+STOP for p,r in zip(prompts,reasons)],self.cand_ids)
        return reasons,[self._class_probs(lp) for lp in lps]

    def _rank(self,targets):
        """top-ranked past choice in each answer order."""
        R=self.runner; pc=self.cfg["proposed"]; ranks={}; need=[]
        for t in targets:
            for v in VIEWS:
                n=len(t["history"])
                if n==1:
                    ranks[(t["target_id"],v)]=(["H1"],"single_memory")
                elif n>1:
                    need.append((t,v))
        outs=R.generate([self.base._rank_prompt(t,v) for t,v in need],pc["max_new_tokens_rank"],pc["gen_batch_size"])
        retry=[]
        for (t,v),o in zip(need,outs):
            r,st=parse_ranking(o,[f"H{i+1}" for i in range(len(t["history"]))]); ranks[(t["target_id"],v)]=(r,st)
            if r is None:
                retry.append((t,v))
        if retry and pc["rank_retry_on_parse_failure"]:
            outs=R.generate([self.base._rank_prompt(t,v,retry=True) for t,v in retry],pc["max_new_tokens_rank"],pc["gen_batch_size"])
            for (t,v),o in zip(retry,outs):
                labels=[f"H{i+1}" for i in range(len(t["history"]))]; r,st=parse_ranking(o,labels)
                ranks[(t["target_id"],v)]=(r,"retry_"+st) if r else (labels,"fallback_supplied_order")
        if self.judge is not self.runner:
            R.release_generation_engine()
        return ranks

    def run(self,targets):
        """history features f for every target."""
        ranks=self._rank(targets); calls=[(t,v,i) for t in targets for v in VIEWS for i in range(len(t["history"]))]
        reasons,probs=self._verdicts([self._pairwise_prompt(t,v,t["history"][i]) for t,v,i in calls]); per={}
        for (t,v,i),r,pr in zip(calls,reasons,probs):
            per.setdefault((t["target_id"],v),{})[i]={"reasoning":r.strip(),"probs":pr,"s":pr["A"]-pr["B"]}
        self.judge.release_generation_engine(); F=np.zeros((len(targets),len(FEATURES))); traces=[]
        for k,t in enumerate(targets):
            n=len(t["history"]); tid=t["target_id"]
            tr={"target_id":tid,"memory_ids":[m["memory_id"] for m in t["history"]],"views":{}}
            if n:
                so=np.array([per[(tid,"orig")][i]["s"] for i in range(n)])
                ss=np.array([per[(tid,"swap")][i]["s"] for i in range(n)]); d=(so-ss)/2.0
                top_o=int(ranks[(tid,"orig")][0][0][1:])-1; top_s=int(ranks[(tid,"swap")][0][0][1:])-1
                F[k]=[d.mean(),(so[top_o]-ss[top_s])/2.0,d.sum()]
            for v in VIEWS:
                rk=ranks.get((tid,v),([],"no_history"))
                tr["views"][v]={"ranking_labels":rk[0],"rank_status":rk[1],
                                "memories":[per[(tid,v)][i] for i in range(n)] if n else []}
            tr["features"]=dict(zip(FEATURES,F[k].tolist())); traces.append(tr)
        return traces,F


def save_v2(out_dir,ids,F,traces,identity):
    """saves the history features."""
    out_dir.mkdir(parents=True,exist_ok=True)
    np.savez(out_dir/"features_v2.npz",target_ids=np.array(ids,dtype=str),F=F,identity=np.array(json.dumps(identity,sort_keys=True)))
    write_jsonl(out_dir/"traces_v2.jsonl",traces)


def load_v2(out_dir):
    """loads the history features."""
    z=np.load(out_dir/"features_v2.npz",allow_pickle=False)
    return [str(x) for x in z["target_ids"]],z["F"].astype(np.float64),json.loads(str(z["identity"]))
