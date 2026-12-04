# i/o, hashing and seeding helpers
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path


def read_jsonl(path):
    """reads a jsonl file into a list."""
    with open(path,encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path):
    """iterates over a jsonl file."""
    with open(path,encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path,rows):
    """writes rows as jsonl (atomic)."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp"); n=0
    with open(tmp,"w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n"); n+=1
    os.replace(tmp,path); return n


def write_json(path,obj):
    """writes json (atomic)."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    with open(tmp,"w",encoding="utf-8",newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,indent=1,default=str); f.write("\n")
    os.replace(tmp,path)


def read_json(path):
    """reads a json file."""
    with open(path,encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    """sha256 of a file."""
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(*parts):
    """sha256 of json-serialized parts."""
    blob=json.dumps(parts,sort_keys=True,ensure_ascii=False,default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def seeded_rng(*parts):
    """random.Random seeded from parts."""
    return random.Random(int(stable_hash(*parts)[:16],16))


def judge_subsample(rows,n=2000,k=6):
    """the 2,000-row openai/multipref subsample the teacher was run on."""
    h=lambda s:hashlib.sha256(s.encode("utf-8")).hexdigest()
    return sorted([r for r in rows if r["user_id"] and r.get("n_history_available",0)>=k],key=lambda r:h(f"c2-test|{r['row_id']}"))[:n]


def seed_int(*parts,bits=31):
    """integer seed from parts."""
    return int(stable_hash(*parts)[:16],16)%(1<<bits)


def git_commit(path):
    """HEAD commit of a repo, or None."""
    try:
        out=subprocess.run(["git","-C",str(path),"rev-parse","HEAD"],capture_output=True,text=True,check=True)
        return out.stdout.strip()
    except Exception:
        return None


def git_dirty(path):
    try:
        out=subprocess.run(["git","-C",str(path),"status","--porcelain"],capture_output=True,text=True,check=True)
        return bool(out.stdout.strip())
    except Exception:
        return None
