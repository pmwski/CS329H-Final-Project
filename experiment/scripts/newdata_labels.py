# writes newdata/<ds>/labels_compact.jsonl (id, split, label per row) for newdata_eval.py. run after newdata_prep.py
#   python -I scripts/newdata_labels.py arena|multipref|openai|ufp2|ufp4 ../runs/prism-pairwise-v1/newdata/<ds>
import json,sys

DATASET,DATA_DIR=sys.argv[1],sys.argv[2]; rows=lambda sp:(json.loads(l) for l in open(f"{DATA_DIR}/{sp}.jsonl",encoding="utf-8"))
key=lambda v:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v; out=[]
if DATASET in ("multipref","openai"):
    for r in rows("nontest_rows"):
        lab="A" if key(r["chosen"])<=key(r["rejected"]) else "B"
        out.append({"row_id":r["row_id"],"pair_id":r["pair_id"],"user_id":r["user_id"],"label":lab,"split":r["split"],"heldout_user":r["heldout_user"]})
    for r in rows("test"):
        out.append({"row_id":r["row_id"],"pair_id":r["pair_id"],"user_id":r["user_id"],"label":r["label"],"split":"test","heldout_user":r["heldout_user"]})
else:
    for sp in ("val","test"):
        for r in rows(sp):
            o={"row_id":r["row_id"],"pair_id":r["pair_id"],"user_id":None,"label":r["label"],"split":sp,"heldout_user":False}
            if DATASET!="arena":
                o["type"]=r["meta"]["type"]
            out.append(o)
with open(f"{DATA_DIR}/labels_compact.jsonl","w",encoding="utf-8",newline="\n") as f:
    for o in out:
        f.write(json.dumps(o)+"\n")
print(DATASET,len(out),"rows")
