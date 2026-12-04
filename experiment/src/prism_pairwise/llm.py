# frozen qwen: greedy generation, next-token log-probs, last-layer embeddings
import logging

import numpy as np

from .util import stable_hash

log=logging.getLogger(__name__)


class QwenRunner:
    """frozen qwen with cached generation, next-token log-probs and embeddings."""
    def __init__(self,model_id,revision,*,dtype="bfloat16",device="cuda",attn_implementation="sdpa",backend="hf",
                 gen_cache=None,emb_cache=None,max_model_len=16384,vllm_gpu_memory_utilization=0.80,vllm_chunk=2048,
                 vllm_prefix_caching=False):
        from transformers import AutoTokenizer
        self.model_id=model_id; self.revision=revision
        self.dtype=dtype; self.device=device; self.attn=attn_implementation; self.backend=backend
        self.gen_cache=gen_cache; self.emb_cache=emb_cache
        self.max_model_len=max_model_len; self.vllm_chunk=vllm_chunk
        self.vllm_gpu_memory_utilization=vllm_gpu_memory_utilization; self.vllm_prefix_caching=vllm_prefix_caching
        self.tok=AutoTokenizer.from_pretrained(model_id,revision=revision); self.tok.padding_side="left"
        self._hf=None; self._vllm=None
        eos=(self.tok.convert_tokens_to_ids("<|im_end|>"),self.tok.eos_token_id,self.tok.convert_tokens_to_ids("<|endoftext|>"))
        self.eos_ids=sorted({i for i in eos if isinstance(i,int) and i>=0})

    def encode(self,text):
        return self.tok.encode(text,add_special_tokens=False)

    def decode(self,ids):
        return self.tok.decode(list(ids),skip_special_tokens=False)

    def cap(self,text,max_tokens):
        ids=self.encode(text)
        if len(ids)<=max_tokens:
            return text,False
        head=(2*max_tokens)//3; tail=max_tokens-head; omitted=len(ids)-head-tail
        return self.decode(ids[:head])+f"\n[... {omitted} tokens omitted ...]\n"+self.decode(ids[-tail:]),True

    def chat(self,system,user):
        msgs=[{"role":"system","content":system},{"role":"user","content":user}]
        return self.tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)

    @property
    def hf(self):
        if self._hf is None:
            import torch
            from transformers import AutoModelForCausalLM
            log.info("loading %s@%s (HF, %s)",self.model_id,self.revision,self.dtype)
            dt={"bfloat16":torch.bfloat16,"float16":torch.float16,"float32":torch.float32}[self.dtype]
            self._hf=AutoModelForCausalLM.from_pretrained(self.model_id,revision=self.revision,torch_dtype=dt,
                                                          attn_implementation=self.attn).to(self.device).eval()
        return self._hf

    def release_generation_engine(self):
        if self._vllm is not None:
            import gc
            import torch
            self._vllm=None; gc.collect(); torch.cuda.empty_cache()

    @property
    def _backend_tag(self):
        return self.backend+("+apc" if self.vllm_prefix_caching else "")

    def _gen_key(self,prompt,max_new_tokens,stop=None):
        parts=[self.model_id,self.revision,self._backend_tag,self.dtype,"greedy",max_new_tokens,prompt]
        if stop:
            parts.append(sorted(stop))
        return "gen:"+stable_hash(*parts)

    def generate(self,prompts,max_new_tokens,batch_size=4,stop=None):
        """greedy generations for many prompts (cached)."""
        keys=[self._gen_key(p,max_new_tokens,stop) for p in prompts]
        out=[self.gen_cache.get_text(k) if self.gen_cache is not None else None for k in keys]
        todo=sorted({i for i,o in enumerate(out) if o is None},key=lambda i:(len(prompts[i]),keys[i])); uniq={}
        for i in todo:
            uniq.setdefault(keys[i],[]).append(i)
        order=[v[0] for v in uniq.values()]
        if order:
            log.info("generating %d new completions (%d cached)",len(order),len(prompts)-len(todo))
        step=batch_size if self.backend=="hf" else self.vllm_chunk
        for s in range(0,len(order),step):
            idx=order[s:s+step]; texts=self._gen_batch([prompts[i] for i in idx],max_new_tokens,stop); items=[]
            for i,t in zip(idx,texts):
                for j in uniq[keys[i]]:
                    out[j]=t
                items.append((keys[i],t.encode("utf-8")))
            if self.gen_cache is not None:
                self.gen_cache.put_many(items)
        return [o if o is not None else "" for o in out]

    def _engine(self):
        from vllm import LLM
        if self._vllm is None:
            self._vllm=LLM(model=self.model_id,revision=self.revision,dtype=self.dtype,seed=0,max_model_len=self.max_model_len,
                           gpu_memory_utilization=self.vllm_gpu_memory_utilization,enable_prefix_caching=self.vllm_prefix_caching)
        return self._vllm

    def _gen_batch(self,prompts,max_new_tokens,stop=None):
        if self.backend=="vllm":
            from vllm import SamplingParams
            outs=self._engine().generate(prompts,SamplingParams(temperature=0.0,max_tokens=max_new_tokens,
                                                                stop_token_ids=self.eos_ids,stop=stop or None))
            return [o.outputs[0].text for o in outs]
        texts=self._hf_generate(prompts,max_new_tokens)
        if stop:
            cut=[]
            for t in texts:
                pos=[t.find(s) for s in stop if s in t]; cut.append(t[:min(pos)] if pos else t)
            texts=cut
        return texts

    def next_token_logprobs(self,prompts,candidate_ids,batch_size=4):
        """log-probs of the given next tokens (cached)."""
        keys=["ntl:"+stable_hash(self.model_id,self.revision,self._backend_tag,self.dtype,list(candidate_ids),p) for p in prompts]
        out=[self.emb_cache.get_array(k) if self.emb_cache is not None else None for k in keys]
        todo=[i for i,o in enumerate(out) if o is None]
        if todo:
            log.info("scoring next-token candidates for %d prompts (%d cached)",len(todo),len(prompts)-len(todo))
        step=batch_size if self.backend=="hf" else self.vllm_chunk
        for s in range(0,len(todo),step):
            idx=todo[s:s+step]; vals=self._ntl_batch([prompts[i] for i in idx],candidate_ids)
            for i,v in zip(idx,vals):
                out[i]=v
            if self.emb_cache is not None:
                self.emb_cache.put_many([(keys[i],np.asarray(v,np.float32).tobytes()) for i,v in zip(idx,vals)])
        return [np.asarray(o,dtype=np.float32) for o in out]

    def _ntl_batch(self,prompts,candidate_ids):
        if self.backend=="vllm":
            from vllm import SamplingParams
            outs=self._engine().generate(prompts,SamplingParams(temperature=0.0,max_tokens=1,logprobs=20)); res=[]
            for o in outs:
                lp=o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                res.append(np.array([lp[c].logprob if c in lp else -1e30 for c in candidate_ids],dtype=np.float32))
            return res
        import torch
        res=[]
        for p in prompts:
            ids=torch.tensor([self.tok.encode(p,add_special_tokens=False)],device=self.device)
            with torch.inference_mode():
                logits=self.hf(input_ids=ids).logits[0,-1].float()
            lp=torch.log_softmax(logits,-1); res.append(lp[candidate_ids].cpu().numpy().astype(np.float32))
        return res

    def _hf_generate(self,prompts,max_new_tokens):
        import torch
        from transformers import GenerationConfig
        enc=self.tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(self.device)
        gc=GenerationConfig(do_sample=False,max_new_tokens=max_new_tokens,temperature=None,top_p=None,top_k=None,
                            repetition_penalty=1.0,pad_token_id=self.tok.pad_token_id,eos_token_id=self.eos_ids)
        with torch.inference_mode():
            seq=self.hf.generate(**enc,generation_config=gc)
        return self.tok.batch_decode(seq[:,enc["input_ids"].shape[1]:],skip_special_tokens=True)

    def _emb_key(self,ids):
        return "emb:"+stable_hash(self.model_id,self.revision,self.dtype,"last_hidden_last_token",list(ids))

    def embed_ids(self,id_lists,batch_size=1):
        """final-layer hidden state at the last token (cached)."""
        keys=[self._emb_key(ids) for ids in id_lists]
        out=[self.emb_cache.get_array(k) if self.emb_cache is not None else None for k in keys]
        todo=[i for i,o in enumerate(out) if o is None]; todo.sort(key=lambda i:(len(id_lists[i]),keys[i]))
        if todo:
            log.info("embedding %d new sequences (%d cached)",len(todo),len(id_lists)-len(todo))
        for s in range(0,len(todo),batch_size):
            idx=todo[s:s+batch_size]; vecs=self._embed_batch([id_lists[i] for i in idx])
            for i,v in zip(idx,vecs):
                out[i]=v
            if self.emb_cache is not None:
                self.emb_cache.put_many([(keys[i],np.asarray(v,dtype=np.float32).tobytes()) for i,v in zip(idx,vecs)])
        return [np.asarray(o,dtype=np.float32) for o in out]

    def _embed_batch(self,id_lists):
        import torch
        pad=self.tok.pad_token_id; L=max(len(x) for x in id_lists)
        ids=torch.full((len(id_lists),L),pad,dtype=torch.long); mask=torch.zeros((len(id_lists),L),dtype=torch.long)
        for r,x in enumerate(id_lists):
            ids[r,L-len(x):]=torch.tensor(x); mask[r,L-len(x):]=1
        pos=(mask.cumsum(-1)-1).clamp(min=0)
        ids=ids.to(self.device); mask=mask.to(self.device); pos=pos.to(self.device)
        with torch.inference_mode():
            h=self.hf.get_decoder()(input_ids=ids,attention_mask=mask,position_ids=pos).last_hidden_state[:,-1,:]
        return [v for v in h.float().cpu().numpy()]
