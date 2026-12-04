# builds the benchmark into <run>/benchmark/ from the PLUS PRISM split files (data only)
# PLUS https://github.com/nam630/pluralistic_user_summary_public @0f99332f (Apache-2.0, built on OpenRLHF). see THIRD_PARTY.md
#   prism-pairwise build-benchmark [--allow-unpinned]
import json
import logging
from collections import Counter, defaultdict

from .prism_raw import RawPrism
from .text import build_plus_context, clean_response, norm, split_plus_context
from .util import read_jsonl, seeded_rng, sha256_file, stable_hash, write_json, write_jsonl

log=logging.getLogger(__name__)

FIELDSETS={"reward":("reward_prompt","chosen","rejected"),
           "train":("train_prompt","train_chosen","train_rejected"),
           "eval":("eval_prompt","eval_chosen","eval_rejected")}


def memory_id(user_id,prompt,chosen,rejected):
    """stable id of one past comparison."""
    return "m_"+stable_hash(user_id,norm(prompt),norm(chosen),norm(rejected))[:16]


def a_is_chosen(ab_seed,target_id):
    return int(stable_hash("ab",ab_seed,target_id)[:8],16)%2==0


def _tk(keys):
    return set(map(tuple,keys))


class BenchmarkBuilder:
    """builds the PRISM benchmark splits from the PLUS release + raw PRISM."""
    def __init__(self,cfg,allow_unpinned=False):
        self.cfg=cfg; self.b=cfg["benchmark"]; self.allow_unpinned=allow_unpinned
        self.report={"checks":{},"splits":{}}

    def _verify_inputs(self):
        """checks the input files against the pinned hashes."""
        plus=self.cfg.p("plus_data"); pins=self.cfg["pins"]
        found={"train.jsonl":sha256_file(plus/"train.jsonl"),"test.jsonl":sha256_file(plus/"test.jsonl")}
        ok=found=={"train.jsonl":pins["plus_train_sha256"],"test.jsonl":pins["plus_test_sha256"]}
        rev_file=self.cfg.workspace/"sources"/"prism-revision.txt"
        rev=rev_file.read_text().strip() if rev_file.exists() else None; rev_ok=rev==pins["prism_revision"]
        info={"plus_files_sha256":found,"plus_files_match_pins":ok,"prism_revision_recorded":rev,"prism_revision_matches_pin":rev_ok}
        if not (ok and rev_ok) and not self.allow_unpinned:
            raise RuntimeError(f"input pins do not match: {info}")
        return info

    def _memory(self,user,prompt,chosen,rejected,source):
        keys,status=self.raw.locate_pair(user,prompt,chosen,rejected)
        return {"memory_id":memory_id(user,prompt,chosen,rejected),"prompt":prompt,"chosen":chosen,"rejected":rejected,
                "_keys":keys,"_status":status,"_source":source}

    def _memories(self,uid,fname,i,mems):
        return [self._memory(uid,m["prompt"],m["chosen"],m["rejected"],{"file":fname,"line":i,"position":j}) for j,m in enumerate(mems)]

    def _filter_history(self,target,memories,forbidden_keys=frozenset(),forbidden_convs=frozenset()):
        tkeys=_tk(target["_keys"]); tpair={norm(target["chosen"]),norm(target["rejected"])}
        ttexts=[x for x in tpair if len(x)>=self.b["answer_leak_min_chars"]]; kept,removed,seen=[],[],set()
        for m in memories:
            mk=_tk(m["_keys"]); mconvs={c for c,_ in mk}
            if m["memory_id"] in seen:
                reason="duplicate_memory"
            elif mk&tkeys:
                reason="same_turn_as_target"
            elif any(c==tc and t>tt for (c,t) in mk for (tc,tt) in tkeys):
                reason="later_turn_of_target_conversation"
            elif {norm(m["chosen"]),norm(m["rejected"])}==tpair:
                reason="identical_pair_text"
            elif any(x in norm(m["prompt"]) for x in ttexts):
                reason="prompt_contains_target_answer"
            elif mk&forbidden_keys or mconvs&forbidden_convs:
                reason="outside_split_boundary"
            else:
                reason=None
            if reason:
                removed.append({"memory_id":m["memory_id"],"reason":reason})
            else:
                kept.append(m); seen.add(m["memory_id"])
        return kept,removed

    def _temporal(self,target,m):
        if m["_status"]=="unmapped" or target["_status"]=="unmapped":
            return "unknown"
        tconvs={c for c,_ in target["_keys"]}; mconvs={c for c,_ in m["_keys"]}
        if mconvs&tconvs:
            return "same_conversation_earlier_turn"
        tt=min(self.raw.conv_time(c) for c in tconvs); mt=min(self.raw.conv_time(c) for c in mconvs)
        return "earlier_conversation" if mt<tt else "later_conversation"

    def _target(self,tid,split,user,prompt,chosen,rejected,keys,status,source):
        return {"target_id":tid,"split":split,"user_id":user,"prompt":prompt,"chosen":chosen,"rejected":rejected,
                "_keys":keys,"_status":status,"_source":source}

    def build(self):
        """writes all splits and the boundary checks."""
        cfg,b=self.cfg,self.b; out_dir=cfg.sub("benchmark"); self.report["checks"]["inputs"]=self._verify_inputs()
        log.info("loading raw PRISM"); self.raw=raw=RawPrism(cfg.p("raw_prism")); plus_dir=cfg.p("plus_data")
        train_rows=read_jsonl(plus_dir/"train.jsonl"); test_rows=read_jsonl(plus_dir/"test.jsonl")

        headers,footers,parse_fail=Counter(),Counter(),Counter(); parsed={}
        for fname,rows in (("train.jsonl",train_rows),("test.jsonl",test_rows)):
            for i,r in enumerate(rows):
                try:
                    h,mems,f=split_plus_context(r["context"]); headers[h]+=1; footers[f]+=1; parsed[(fname,i)]=mems
                except ValueError as e:
                    parse_fail[f"{fname}: {e}"]+=1; parsed[(fname,i)]=[]
                if r["context_messages"][-1]["content"]!=r["context"]:
                    parse_fail[f"{fname}: context_messages differs from context"]+=1
        if any(k.startswith("test.jsonl") for k in parse_fail):
            raise RuntimeError(f"cannot parse supplied test histories exactly: {dict(parse_fail)}")
        header,footer=headers.most_common(1)[0][0],footers.most_common(1)[0][0]
        write_json(out_dir/"plus_context_template.json",{"header":header,"footer":footer})
        self.report["checks"]["context_parse_failures"]=dict(parse_fail)
        self.report["checks"]["context_template_variants"]={"headers":len(headers),"footers":len(footers),
            "records_with_most_common_header":headers[header],"records_with_most_common_footer":footers[footer]}

        primary=[]; test_keys=defaultdict(set); test_convs=defaultdict(set); test_pairs=defaultdict(set)
        consistency=Counter()
        for i,r in enumerate(test_rows):
            uid=r["user_id"]; p,c,rj=r["reward_prompt"],r["chosen"],r["rejected"]
            same=all(r[FIELDSETS[fs][0]]==p and r[FIELDSETS[fs][1]]==c and r[FIELDSETS[fs][2]]==rj for fs in ("train","eval"))
            consistency["fieldsets_identical" if same else "fieldsets_differ"]+=1
            consistency["degenerate_pair" if norm(c)==norm(rj) else "distinct_pair"]+=1
            keys,status=raw.locate_pair(uid,p,c,rj)
            t=self._target(f"P:{i:04d}:{uid}","primary_test",uid,p,c,rj,keys,status,{"file":"plus/test.jsonl","line":i,"fieldset":"reward"})
            t["_memories"]=self._memories(uid,"plus/test.jsonl",i,parsed[("test.jsonl",i)])
            t["_history_source"]="supplied_context"; primary.append(t)
            test_keys[uid]|=_tk(keys); test_convs[uid]|={k[0] for k in keys}
            test_pairs[uid].add(frozenset({norm(c),norm(rj)}))
        for t in primary:
            t["_kept"],t["_removed"]=self._filter_history(t,t["_memories"])
            t["_context_reproduced"]=build_plus_context(header,t["_kept"],footer)==test_rows[t["_source"]["line"]]["context"]
        self.report["checks"]["primary_test_fieldsets"]=dict(consistency)

        occ={}; degenerate=Counter()
        for i,r in enumerate(train_rows):
            for fs,(pk,ck,rk) in FIELDSETS.items():
                p,c,rj=r[pk],r[ck],r[rk]
                if norm(c)==norm(rj):
                    degenerate[fs]+=1; continue
                occ.setdefault((r["user_id"],norm(p),norm(c),norm(rj)),[]).append((i,fs))
        train=[]; drop=Counter()
        for key,lst in occ.items():
            uid=key[0]
            if b["duplicate_target_context"]=="first":
                i,fs=lst[0]
            else:
                i,fs=lst[seeded_rng(b["seed"],"context-choice",key).randrange(len(lst))]
            r=train_rows[i]; pk,ck,rk=FIELDSETS[fs]; p,c,rj=r[pk],r[ck],r[rk]; keys,status=raw.locate_pair(uid,p,c,rj)
            if _tk(keys)&test_keys[uid] or {k[0] for k in keys}&test_convs[uid]:
                drop["target_in_primary_test_conversation"]+=1; continue
            if frozenset({norm(c),norm(rj)}) in test_pairs[uid]:
                drop["same_pair_text_as_primary_test_target"]+=1; continue
            t=self._target(f"T:{uid}:{stable_hash(key)[:12]}","train",uid,p,c,rj,keys,status,
                           {"file":"plus/train.jsonl","line":i,"fieldset":fs,"occurrences":len(lst)})
            t["_memories"]=self._memories(uid,"plus/train.jsonl",i,parsed[("train.jsonl",i)])
            t["_history_source"]="supplied_context"
            t["_kept"],t["_removed"]=self._filter_history(t,t["_memories"],frozenset(test_keys[uid]),frozenset(test_convs[uid]))
            train.append(t)
        train=self._cap_train(train); self._assign_folds(train)

        plus_users={r["user_id"] for r in train_rows}|{r["user_id"] for r in test_rows}
        secondary=self._build_secondary(plus_users,train_rows,test_rows,parsed)

        for split,items in (("train",train),("primary_test",primary),("secondary_test",secondary)):
            self._write_split(out_dir,split,items)
        self._boundary_checks(train,primary,secondary)
        self.report["train_construction"]={
            "plus_train_records":len(train_rows),"distinct_comparisons":len(occ),
            "degenerate_pairs_skipped_by_fieldset":dict(degenerate),"dropped":dict(drop),
            "occurrences_per_distinct_comparison":dict(sorted(Counter(len(v) for v in occ.values()).items())),
            "context_choice":b["duplicate_target_context"]}
        write_json(out_dir/"benchmark_report.json",self.report)
        (out_dir/"benchmark_report.md").write_text(render_report_md(self.report),encoding="utf-8"); return self.report

    def _cap_train(self,train):
        b=self.b; by_user=defaultdict(list)
        for t in train:
            by_user[t["user_id"]].append(t)
        users=sorted(by_user)
        if b["max_train_users"]:
            users=sorted(seeded_rng(b["seed"],"train-users").sample(users,min(b["max_train_users"],len(users))))
        out=[]; cap=b["max_train_instances_per_user"]
        for u in users:
            items=sorted(by_user[u],key=lambda t: t["target_id"])
            if cap and len(items)>cap:
                items=seeded_rng(b["seed"],"per-user",u).sample(items,cap)
            out.extend(sorted(items,key=lambda t: t["target_id"]))
        self.report["train_caps"]={"users_before":len(by_user),"users_after":len(users),"instances_before":len(train),"instances_after":len(out)}
        return out

    def _assign_folds(self,train):
        """assigns training users to 5 folds."""
        b=self.b; users=sorted({t["user_id"] for t in train})
        val_users=set(seeded_rng(b["seed"],"val-users").sample(users,round(b["validation_user_fraction"]*len(users))))
        val_conv={}
        for u in sorted(val_users):
            convs=sorted({k[0] for t in train if t["user_id"]==u and t["_status"]!="unmapped" for k in t["_keys"]})
            if convs:
                val_conv[u]=seeded_rng(b["seed"],"val-conv",u).choice(convs)
        for t in train:
            u=t["user_id"]
            if u not in val_conv:
                t["_fold"]="fit"; continue
            vc=val_conv[u]; tconvs={k[0] for k in t["_keys"]}; mconvs={k[0] for m in t["_kept"] for k in m["_keys"]}
            if t["_status"]=="unmapped" or any(m["_status"]=="unmapped" for m in t["_kept"]):
                t["_fold"]="unverifiable"
            elif vc in tconvs:
                t["_fold"]="val"
            elif vc in mconvs:
                t["_fold"]="embargo"
            else:
                t["_fold"]="fit"
            t["_val_conversation"]=vc
        self.report["validation_design"]={"val_users":len(val_conv),"fold_counts":dict(Counter(t["_fold"] for t in train)),
            "note":"Regularisation is selected on 'val' after fitting on 'fit'; the locked scorer is refit on all training instances."}

    def _build_secondary(self,plus_users,train_rows,test_rows,parsed):
        raw,b=self.raw,self.b; skip=Counter(); eligible=[]
        for u,cids in sorted(raw.user_convs.items()):
            s=raw.survey.get(u)
            if u in plus_users:
                skip["in_plus_release"]+=1
            elif len(cids)!=6:
                skip["not_six_conversations"]+=1
            elif s is None or s.get("survey_only") or s.get("num_completed_conversations") not in (6,None):
                skip["survey_incomplete_or_inconsistent"]+=1
            else:
                eligible.append(u)
        order=sorted(eligible); seeded_rng(b["seed"],"holdout-shuffle").shuffle(order)
        chosen_users=order[:b["holdout_users_requested"]]; plus_texts=set()
        for rows,fname in ((train_rows,"train.jsonl"),(test_rows,"test.jsonl")):
            for i,r in enumerate(rows):
                for fs in FIELDSETS.values():
                    plus_texts.update({norm(r[fs[1]]),norm(r[fs[2]])})
                for m in parsed[(fname,i)]:
                    plus_texts.update({norm(m["chosen"]),norm(m["rejected"])})
        targets=[]; turn_skip=Counter(); overlap_users=0
        for u in sorted(chosen_users):
            cids=raw.user_convs[u]; target_cid,earlier=cids[-1],cids[:-1]; pool=[]
            for cid in earlier:
                for t in raw.conv_turns(cid):
                    pair=raw.turns[(cid,t)].two_answer_pair()
                    if pair is None:
                        continue
                    c,r=clean_response(pair[0]),clean_response(pair[1])
                    if norm(c)==norm(r):
                        continue
                    try:
                        prompt=raw.memory_prompt(cid,t)
                    except KeyError:
                        turn_skip["memory_dialogue_incomplete"]+=1; continue
                    pool.append({"memory_id":memory_id(u,prompt,c,r),"prompt":prompt,"chosen":c,"rejected":r,
                                 "_keys":[(cid,t)],"_status":"unique","_source":{"raw":[cid,t]}})
            user_texts={norm(x["content"]) for cid in cids for t in raw.conv_turns(cid) for x in raw.turns[(cid,t)].responses}
            if any(len(x)>=b["answer_leak_min_chars"] and x in plus_texts for x in user_texts):
                overlap_users+=1
            for t in raw.conv_turns(target_cid):
                turn=raw.turns[(target_cid,t)]; pair=turn.two_answer_pair()
                if pair is None:
                    n=len(turn.responses)
                    turn_skip["not_exactly_two_distinct_answers_with_one_choice"+("" if n==2 else f"_n{n}")]+=1; continue
                c,r=clean_response(pair[0]),clean_response(pair[1])
                if norm(c)==norm(r):
                    turn_skip["identical_after_cleaning"]+=1; continue
                tid=f"S:{u}:{target_cid}:t{t}"
                try:
                    tprompt=raw.target_prompt(target_cid,t)
                except KeyError:
                    turn_skip["target_dialogue_incomplete"]+=1; continue
                tg=self._target(tid,"secondary_test",u,tprompt,c,r,[(target_cid,t)],"unique",{"raw":[target_cid,t]})
                rng=seeded_rng(b["seed"],"secondary-history",tid)
                tg["_memories"]=rng.sample(pool,min(b["secondary_max_history"],len(pool)))
                tg["_history_source"]="reconstructed_from_earlier_conversations"
                tg["_kept"],tg["_removed"]=self._filter_history(tg,tg["_memories"]); targets.append(tg)
        self.report["secondary_construction"]={
            "users_with_conversations":len(raw.user_convs),"eligible_users":len(eligible),
            "ineligible_by_reason":dict(skip),"requested_holdout_users":b["holdout_users_requested"],
            "used_holdout_users":len(chosen_users),
            "users_with_at_least_one_target":len({t["user_id"] for t in targets}),
            "skipped_target_turns":dict(turn_skip),
            "holdout_users_with_text_found_in_plus_release":overlap_users,
            "rule":"users with six conversations and the survey, outside the 1,000 PLUS users; last conversation by "
                   "timestamp is held out; turns with exactly two distinct answers and one recorded choice; up to "
                   "three seeded memories from strictly earlier conversations"}
        return targets

    def _write_split(self,out_dir,split,items):
        """writes one split."""
        ab_seed=self.b["ab_seed"]; targets,labels,prov=[],[],[]
        hist_n,removed_reasons,temporal,mstatus=Counter(),Counter(),Counter(),Counter()
        for t in items:
            a_chosen=a_is_chosen(ab_seed,t["target_id"])
            a,bb=(t["chosen"],t["rejected"]) if a_chosen else (t["rejected"],t["chosen"])
            history=[{k:m[k] for k in ("memory_id","prompt","chosen","rejected")} for m in t["_kept"]]
            targets.append({"target_id":t["target_id"],"split":split,"user_id":t["user_id"],"prompt":t["prompt"],
                            "answer_a":a,"answer_b":bb,"history":history,"history_source":t["_history_source"]})
            labels.append({"target_id":t["target_id"],"label":"A" if a_chosen else "B"})
            temps={m["memory_id"]:self._temporal(t,m) for m in t["_kept"]}
            prov.append({"target_id":t["target_id"],"user_id":t["user_id"],"source":t["_source"],
                         "target_turn_keys":[list(k) for k in t["_keys"]],"mapping_status":t["_status"],
                         "fold":t.get("_fold"),"val_conversation":t.get("_val_conversation"),
                         "history_supplied":len(t["_memories"]),"history_kept":len(t["_kept"]),"removed":t["_removed"],
                         "memory_turn_keys":{m["memory_id"]:[list(k) for k in m["_keys"]] for m in t["_kept"]},
                         "memory_mapping_status":{m["memory_id"]:m["_status"] for m in t["_kept"]},
                         "memory_temporal":temps,"context_reproduced_exactly":t.get("_context_reproduced")})
            hist_n[len(history)]+=1; removed_reasons.update(x["reason"] for x in t["_removed"])
            temporal.update(temps.values()); mstatus.update(m["_status"] for m in t["_kept"])
        write_jsonl(out_dir/f"targets_{split}.jsonl",targets); write_jsonl(out_dir/f"labels_{split}.jsonl",labels)
        write_jsonl(out_dir/f"provenance_{split}.jsonl",prov)
        self.report["splits"][split]={
            "targets":len(targets),"users":len({t["user_id"] for t in targets}),
            "label_A_share":round(sum(l["label"]=="A" for l in labels)/max(1,len(labels)),4),
            "target_mapping_status":dict(Counter(t["_status"] for t in items)),
            "history_supplied_distribution":dict(sorted(Counter(len(t["_memories"]) for t in items).items())),
            "history_kept_distribution":dict(sorted(hist_n.items())),
            "history_removed_by_reason":dict(removed_reasons),
            "kept_memory_mapping_status":dict(mstatus),
            "kept_memory_timing_relative_to_target":dict(temporal),
            "context_reproduced_exactly":sum(bool(t.get("_context_reproduced")) for t in items) if split=="primary_test" else None}

    def _boundary_checks(self,train,primary,secondary):
        """checks no test conversation or user leaks into training."""
        def keys(items,with_memories=False):
            s=set()
            for t in items:
                s|={(t["user_id"],*k) for k in map(tuple,t["_keys"])}
                if with_memories:
                    for m in t["_kept"]:
                        s|={(t["user_id"],*k) for k in map(tuple,m["_keys"])}
            return s
        own=sum(1 for t in train+primary+secondary for m in t["_kept"]
                if _tk(m["_keys"])&_tk(t["_keys"]) or {norm(m["chosen"]),norm(m["rejected"])}=={norm(t["chosen"]),norm(t["rejected"])})
        fit=[t for t in train if t["_fold"]=="fit"]; val=[t for t in train if t["_fold"]=="val"]
        sec_users={t["user_id"] for t in secondary}
        checks={"target_turn_in_own_history":own,
                "primary_test_target_turns_in_train_targets_or_history":len(keys(primary)&keys(train,True)),
                "secondary_users_in_train":len(sec_users&{t["user_id"] for t in train}),
                "secondary_users_in_primary_test":len(sec_users&{t["user_id"] for t in primary}),
                "val_target_turns_in_fit_targets_or_history":len(keys(val)&keys(fit,True))}
        self.report["checks"]["boundaries"]=checks; bad={k:v for k,v in checks.items() if v}
        if bad:
            raise RuntimeError(f"benchmark boundary checks failed: {bad}")


def render_report_md(rep):
    """benchmark summary as markdown."""
    lines=["# Benchmark report",""]
    for split,s in rep["splits"].items():
        lines+=[f"## {split}","","| item | value |","|---|---|"]
        lines+=[f"| {k} | {v} |" for k,v in s.items()]; lines.append("")
    for sec in ("train_construction","train_caps","validation_design","secondary_construction","checks"):
        if sec in rep:
            lines+=[f"## {sec}","","```json",json.dumps(rep[sec],indent=1,default=str),"```",""]
    return "\n".join(lines)
