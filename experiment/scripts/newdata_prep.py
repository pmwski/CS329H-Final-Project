# raw arena / multipref / openai / uf-p files -> one jsonl format. uf-p files are from the PLUS release (data only)
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
#   python -I scripts/newdata_prep.py arena|multipref|openai|ufp2|ufp4 <raw dir> <out dir>
import collections,csv,hashlib,json,sys
from pathlib import Path

DATASET,RAW_DIR,OUT_DIR=sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]); SEED="newdata-v1"
H=lambda *s: hashlib.sha256("\x00".join(map(str,s)).encode("utf-8")).hexdigest()
norm=lambda s: " ".join(str(s).split()).lower(); bucket=lambda key: int(H(SEED,key)[:8],16)%100
sys.stdout.reconfigure(encoding="utf-8"); skipped=collections.Counter()


def canon(a,b,label):
    ka=json.dumps(a,ensure_ascii=False) if isinstance(a,list) else a
    kb=json.dumps(b,ensure_ascii=False) if isinstance(b,list) else b
    return (a,b,label) if ka<=kb else (b,a,"B" if label=="A" else "A")


def load():
    """loads the raw rows of one dataset."""
    rows=[]
    if DATASET=="arena":
        csv.field_size_limit(10**9)
        for r in csv.DictReader(open(RAW_DIR/"train.csv",encoding="utf-8")):
            if r["winner_tie"]=="1":
                skipped["tie"]+=1; continue
            p,a,b=(json.loads(r[k]) for k in ("prompt","response_a","response_b"))
            p,a,b=([x or "" for x in v] for v in (p,a,b))
            if not (len(p)==len(a)==len(b)) or not any(a) or not any(b):
                skipped["malformed"]+=1; continue
            a,b,lab=canon(a,b,"A" if r["winner_model_a"]=="1" else "B")
            rows.append({"pair_id":"arena:"+r["id"],"user_id":None,"prompt":p,"response_a":a,"response_b":b,
                         "label":lab,"group":norm(json.dumps(p,ensure_ascii=False)),"meta":{"turns":len(p)}})
    elif DATASET=="multipref":
        import pyarrow.parquet as pq
        for r in pq.read_table(RAW_DIR/"data"/"train-00000-of-00001.parquet").to_pylist():
            normal,expert=r["normal_worker_annotations"] or [],r["expert_worker_annotations"] or []
            for k,an in enumerate(normal+expert):
                pref=an["overall_pref"]
                if pref=="Tie":
                    skipped["tie"]+=1; continue
                a,b,lab=canon(r["completion_a"],r["completion_b"],"A" if pref.startswith("A") else "B")
                rows.append({"pair_id":"mp:"+r["comparison_id"],"user_id":"mp:"+an["evaluator"],"prompt":r["text"],
                             "response_a":a,"response_b":b,"label":lab,"group":norm(r["text"]),
                             "meta":{"annotator":"expert" if k>=len(normal) else "normal",
                                     "strength":"clearly" if "clearly" in pref else "slightly",
                                     "source":r["source"],"category":r["category"]}})
    elif DATASET=="openai":
        import pyarrow.parquet as pq
        for part in ("train","validation"):
            for r in pq.read_table(RAW_DIR/"comparisons"/part/"0000.parquet").to_pylist():
                info=r["info"]
                if not info.get("post"):
                    skipped["not_reddit"]+=1; continue
                s0,s1=(s["text"].strip() for s in r["summaries"])
                if s0==s1:
                    skipped["identical_summaries"]+=1; continue
                prompt=(f"Summarize this Reddit post.\n\nSUBREDDIT: r/{info.get('subreddit') or ''}\n"
                        f"TITLE: {info.get('title') or ''}\nPOST: {info['post'].strip()}")
                a,b,lab=canon(s0,s1,"A" if int(r["choice"])==0 else "B")
                rows.append({"pair_id":"oa:"+H(info["id"],a,b)[:20],"user_id":"oa:"+r["worker"],"prompt":prompt,
                             "response_a":a,"response_b":b,"label":lab,"group":norm(info["post"]),
                             "meta":{"part":part,"batch":r["batch"],"confidence":(r.get("extra") or {}).get("confidence")}})
    elif DATASET in ("ufp2","ufp4"):
        import re
        PAT=re.compile(r"The prompt was: `(.*?)`\n\nI chose this response: `(.*?)`\n\nI rejected this response: `(.*?)`"
                       r"(?=\n\n(?:The prompt was:|Based on this information))",re.S)
        TEST_T={8:"helpfulness",4:"honesty",2:"instruction_following",1:"truthfulness"}
        for part in ("train","test"):
            for n,line in enumerate(open(RAW_DIR/f"{part}.jsonl",encoding="utf-8")):
                r=json.loads(line); lab=int(r["label"])
                if DATASET=="ufp4" and part=="train":
                    t={1:"truthfulness",2:"instruction_following"}.get(lab) or ("honesty" if n<10000 else "helpfulness")
                else:
                    t=TEST_T[lab]
                a,b,lb=canon(r["chosen"],r["rejected"],"A")
                mems=[{"prompt":p,"chosen":c,"rejected":j} for p,c,j in PAT.findall(r["context"])]
                rows.append({"pair_id":f"{DATASET}:"+H(r["reward_prompt"],a,b)[:20],"user_id":None,"prompt":r["reward_prompt"],
                             "response_a":a,"response_b":b,"label":lb,"group":norm(r["reward_prompt"]),
                             "history_inline":mems,"meta":{"type":t,"part":part,"raw_row":n,"n_memories":len(mems)},
                             "fixed_split":"test" if part=="test" else None})
    return rows


rows=load(); seen=collections.Counter()
for r in rows:
    rid=f"{r['pair_id']}|{r['user_id']}" if DATASET not in ("ufp2","ufp4") else f"{r['pair_id']}|{r['meta']['part']}{r['meta']['raw_row']}"
    seen[rid]+=1; r["row_id"]=rid if seen[rid]==1 else f"{rid}|{seen[rid]}"; b=bucket("split:"+r["group"])
    if r.get("fixed_split")=="test":
        r["split"]="test"
    elif DATASET in ("ufp2","ufp4"):
        r["split"]="train" if b<90 else "val"
    else:
        r["split"]="train" if b<80 else "val" if b<90 else "test"
users=sorted({r["user_id"] for r in rows if r["user_id"]}); held={u for u in users if bucket("user:"+u)<20}
for r in rows:
    r["heldout_user"]=r["user_id"] in held
nontest=[r for r in rows if r["split"]!="test"]; by_user=collections.defaultdict(list)
for r in nontest:
    if r["user_id"]:
        by_user[r["user_id"]].append(r)
pair_count={u:collections.Counter(h["pair_id"] for h in hs) for u,hs in by_user.items()}
for u in by_user:
    by_user[u].sort(key=lambda h: H("hist",u,h["row_id"]))
for r in rows:
    if not r["user_id"]:
        r["history"]=[]; continue
    hs,out=by_user.get(r["user_id"],[]),[]
    for h in hs:
        if h["pair_id"]!=r["pair_id"]:
            out.append(h["row_id"])
            if len(out)==64:
                break
    r["history"]=out; r["n_history_available"]=len(hs)-pair_count.get(r["user_id"],{}).get(r["pair_id"],0)

OUT_DIR.mkdir(parents=True,exist_ok=True)
keys=("row_id","pair_id","user_id","prompt","response_a","response_b","label","history","split","heldout_user","meta","history_inline")


def wj(name,rs,extra=()):
    """writes rows as jsonl."""
    with open(OUT_DIR/name,"w",encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps({k:r.get(k) for k in keys+tuple(extra)},ensure_ascii=False)+"\n")


wj("train.jsonl",[r for r in rows if r["split"]=="train" and not r["heldout_user"]],("n_history_available",))
wj("val.jsonl",[r for r in rows if r["split"]=="val" and not r["heldout_user"]],("n_history_available",))
wj("test.jsonl",[r for r in rows if r["split"]=="test"],("n_history_available",))
with open(OUT_DIR/"nontest_rows.jsonl","w",encoding="utf-8") as f:
    for r in nontest:
        ch,rj=(r["response_a"],r["response_b"]) if r["label"]=="A" else (r["response_b"],r["response_a"])
        f.write(json.dumps({"row_id":r["row_id"],"pair_id":r["pair_id"],"user_id":r["user_id"],"prompt":r["prompt"],
                            "chosen":ch,"rejected":rj,"split":r["split"],"heldout_user":r["heldout_user"]},ensure_ascii=False)+"\n")

txt=lambda v: norm(json.dumps(v,ensure_ascii=False)) if isinstance(v,list) else norm(v)
S={s:[r for r in rows if r["split"]==s] for s in ("train","val","test")}
P={s:{txt(r["prompt"]) for r in S[s]} for s in S}
RS={s:{txt(x) for r in S[s] for x in (r["response_a"],r["response_b"])} for s in S}
pairs={s:{r["pair_id"] for r in S[s]} for s in S}; test_ids={r["row_id"] for r in S["test"]}
audit={
    "prompt_overlap":{"train-test":len(P["train"]&P["test"]),"val-test":len(P["val"]&P["test"]),"train-val":len(P["train"]&P["val"])},
    "response_text_overlap":{"train-test":len(RS["train"]&RS["test"]),"val-test":len(RS["val"]&RS["test"])},
    "test_pairs_in_train_or_val":len(pairs["test"]&(pairs["train"]|pairs["val"])),
    "test_rows_inside_any_history":sum(h in test_ids for r in rows for h in r["history"]),
    "heldout_user_rows_in_train_or_val_files":0,
    "test_history_from_test_pairs":sum(h.split("|")[0] in pairs["test"] for r in S["test"] for h in r["history"]),
}
for name in ("train.jsonl","val.jsonl"):
    audit["heldout_user_rows_in_train_or_val_files"]+=sum(json.loads(l)["heldout_user"] for l in open(OUT_DIR/name,encoding="utf-8"))
summary={
    "dataset":DATASET,"seed":SEED,"skipped":dict(skipped),"rows_total":len(rows),
    "rows":{s:len([r for r in S[s] if not (s!="test" and r["heldout_user"])]) for s in S},
    "removed_heldout_rows_from_train_val":sum(r["heldout_user"] for r in nontest),
    "pairs":{s:len(pairs[s]) for s in S},"prompt_groups":{s:len(P[s]) for s in S},
    "users":len(users),"heldout_users":len(held),
    "test_rows_seen_users":sum((not r["heldout_user"]) and r["user_id"] is not None for r in S["test"]),
    "test_rows_heldout_users":sum(r["heldout_user"] for r in S["test"]),
    "label_A_share":{s:round(sum(r["label"]=="A" for r in S[s])/max(1,len(S[s])),4) for s in S},
    "mean_history_len_test":round(sum(len(r["history"]) for r in S["test"])/max(1,len(S["test"])),2),
    "test_rows_with_ge3_history":sum(len(r["history"])>=3 for r in S["test"]),
    "audit":audit,
}
json.dump(summary,open(OUT_DIR/"summary.json","w",encoding="utf-8"),indent=1); print(json.dumps(summary,indent=1))
