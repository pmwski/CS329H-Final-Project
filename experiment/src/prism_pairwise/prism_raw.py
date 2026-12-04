# maps released PRISM pairs back to (conversation, turn) in the raw release
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .text import clean_response, norm, plus_memory_prompt, plus_target_prompt
from .util import iter_jsonl


class Turn:
    """one turn of a raw PRISM conversation."""
    def __init__(self,conversation_id,turn,user_id,user_prompt):
        self.conversation_id=conversation_id; self.turn=turn; self.user_id=user_id; self.user_prompt=user_prompt
        self.responses=[]

    @property
    def chosen(self):
        return [r for r in self.responses if r["if_chosen"]]

    def two_answer_pair(self):
        if len(self.responses)!=2:
            return None
        a,b=self.responses
        if norm(a["content"])==norm(b["content"]):
            return None
        if bool(a["if_chosen"])==bool(b["if_chosen"]):
            return None
        c,r=(a,b) if a["if_chosen"] else (b,a); return c["content"],r["content"]


class RawPrism:
    """index over the raw PRISM release."""
    def __init__(self,raw_dir):
        raw_dir=Path(raw_dir); self.conversations={}; self.turns={}; self.user_convs=defaultdict(list)
        for c in iter_jsonl(raw_dir/"conversations.jsonl"):
            cid=c["conversation_id"]; self.conversations[cid]=c; self.user_convs[c["user_id"]].append(cid)
            for h in c["conversation_history"]:
                key=(cid,int(h["turn"])); t=self.turns.get(key)
                if h["role"]=="user":
                    if t is None:
                        self.turns[key]=Turn(cid,key[1],c["user_id"],h["content"])
                    else:
                        t.user_prompt=h["content"]
                else:
                    if t is None:
                        t=self.turns[key]=Turn(cid,key[1],c["user_id"],"")
                    t.responses.append({"content":h["content"],"if_chosen":bool(h.get("if_chosen")),"within_turn_id":h.get("within_turn_id")})
        for uid,cids in self.user_convs.items():
            cids.sort(key=lambda cid: (self.conv_time(cid),cid))
        self._conv_turns=defaultdict(list)
        for (cid,t) in self.turns:
            self._conv_turns[cid].append(t)
        for v in self._conv_turns.values():
            v.sort()
        self.survey={s["user_id"]:s for s in iter_jsonl(raw_dir/"survey.jsonl")}; self.resp_index=defaultdict(list)
        for key,t in self.turns.items():
            for r in t.responses:
                for txt in {norm(r["content"]),norm(clean_response(r["content"]))}:
                    self.resp_index[(t.user_id,txt)].append((key[0],key[1],r["if_chosen"]))
        self.user_prompt_norm={k:norm(t.user_prompt) for k,t in self.turns.items()}

    def conv_time(self,cid):
        v=self.conversations[cid].get("generated_datetime")
        try:
            return datetime.fromisoformat(str(v))
        except (TypeError,ValueError):
            return datetime.max

    def conv_turns(self,cid):
        return list(self._conv_turns.get(cid,[]))

    def _dialogue(self,cid,turn):
        out=[]
        for t in range(turn+1):
            tt=self.turns.get((cid,t))
            if tt is None:
                raise KeyError((cid,t))
            if t<turn:
                ch=tt.chosen
                if not ch:
                    raise KeyError(("no chosen response",cid,t))
                out.append((tt.user_prompt,ch[0]["content"]))
            else:
                out.append((tt.user_prompt,None))
        return out

    def target_prompt(self,cid,turn):
        return plus_target_prompt(self._dialogue(cid,turn))

    def memory_prompt(self,cid,turn):
        return plus_memory_prompt(self._dialogue(cid,turn))

    def locate_pair(self,user_id,prompt,chosen,rejected):
        """finds the conversation and turn of a released pair."""
        cs={(c,t) for (c,t,ch) in self.resp_index.get((user_id,norm(chosen)),[]) if ch}
        rs={(c,t) for (c,t,ch) in self.resp_index.get((user_id,norm(rejected)),[]) if not ch}; keys=cs&rs
        if len(keys)>1:
            p=norm(prompt); narrowed={k for k in keys if p.endswith(self.user_prompt_norm[k])}
            if narrowed:
                keys=narrowed
        status="unique" if len(keys)==1 else ("ambiguous" if keys else "unmapped"); return sorted(keys),status
