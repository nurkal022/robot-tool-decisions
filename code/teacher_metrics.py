import json, random
from collections import defaultdict
from evalkit import parse_qwen_output, score_example, macro_f1, decision_of
from run_eval import _fam_guess
rows={}
for sp in ["id","ood_tool","ood_schema"]:
    for l in open(f"data/test_{sp}.jsonl"):
        r=json.loads(l); rows[r["id"]]=r
def key(calls,tools):
    sch={t["function"]["name"]:t["function"]["parameters"] for t in tools}
    return sorted((c["name"],str((c.get("arguments") or {}).get("intent"))) for c in calls)
co=lambda d:"act" if d in("call","multi_call") else d
def load(n):
    pred={}
    for l in open(f"predictions/{n}.preds.jsonl"):
        j=json.loads(l); pred[j["id"]]=j["output"]
    out={}
    for i,r in rows.items():
        calls,_=parse_qwen_output(pred[i],r["tools"]); g=r["messages"][2]["tool_calls"]
        s=score_example(calls,g,r["tools"],_fam_guess(r))
        out[i]=dict(exact=float(s["exact"]),loose=float(key(calls,r["tools"])==key(g,r["tools"])),nf1=s["name_f1"],
                    pd=co(s["pred_decision"]),fa=co(s["pred_decision"])=="act",valid=float(s["valid"]))
    return out
names=["e1_base_2b","e1_2b_s1","e1_base_4b","e1_4b_s1","e1_4b_s2","e1_4b_s3","e1_base_9b","e1_9b_s1","e3_noact_s1","e5_nokk_s1"]+[f"e2_{a}3600_s{s}" for a in ("random","fixed") for s in (1,2,3)]
R={n:load(n) for n in names}
SP=["test_id","test_ood_tool","test_ood_schema"]
ids={sp:[i for i,r in rows.items() if r["split"]==sp] for sp in SP}
def metric(n,I,m):
    x=R[n]
    if m=="f14": return macro_f1([x[i]["pd"] for i in I],[co(rows[i]["decision"]) for i in I])
    if m=="far":
        P=[i for i in I if rows[i]["decision"] in("wait","ask","refuse")]; return sum(x[i]["fa"] for i in P)/len(P)
    return sum(x[i][m] for i in I)/len(I)
table={n:{sp:{m:round(metric(n,ids[sp],m),4) for m in ("f14","nf1","far","exact","loose","valid")} for sp in SP} for n in names}
# kk
for n in ("e1_4b_s1","e1_4b_s2","e1_4b_s3","e5_nokk_s1","e2_random3600_s1"):
    table[n]["kk"]={sp:{m:round(metric(n,[i for i in ids[sp] if rows[i]["lang"]=="kk"],m),4) for m in ("f14","exact","loose")} for sp in SP}
json.dump(table,open("predictions/summary_table.json","w"),indent=1)
def mean(g,I,m): return sum(metric(f"e2_{g}3600_s{s}",I,m) for s in (1,2,3))/3
diff={}
rng=random.Random(0)
for sp in SP:
    by=defaultdict(list)
    for i in ids[sp]: by[rows[i]["meta"]["scene_id"]].append(i)
    sc=list(by)
    boots=[[i for s in (rng.choice(sc) for _ in sc) for i in by[s]] for _ in range(500)]
    for m in ("exact","loose","f14","far","nf1"):
        v=sorted(mean("random",b,m)-mean("fixed",b,m) for b in boots)
        r_,f_=mean("random",ids[sp],m),mean("fixed",ids[sp],m)
        seeds=lambda g:[round(table[f"e2_{g}3600_s{s}"][sp][m],3) for s in (1,2,3)]
        diff[f"{sp}.{m}"]=dict(random=round(r_,4),fixed=round(f_,4),diff=round(r_-f_,4),ci=[round(v[12],4),round(v[486],4)],rs=seeds("random"),fs=seeds("fixed"))
# отказ отдельно: где у фиксированной базы особенность дизайна
for sp in SP:
    for d in ("ask","wait","refuse"):
        I=[i for i in ids[sp] if rows[i]["decision"]==d]
        diff[f"{sp}.acted_on_{d}"]={g:round(sum(sum(R[f"e2_{g}3600_s{s}"][i]["fa"] for i in I) for s in (1,2,3))/(3*len(I)),4) for g in ("random","fixed")}
json.dump(diff,open("predictions/e2_diff.json","w"),indent=1)
for n in names:
    print("%-18s"%n, " | ".join("%s f14=%.3f nf1=%.3f far=%.3f ex=%.3f loose=%.3f"%(sp[5:],*[table[n][sp][m] for m in ("f14","nf1","far","exact","loose")]) for sp in SP))
print()
for k,v in diff.items(): print(k,v)
for n in ("e1_4b_s1","e1_4b_s2","e1_4b_s3","e5_nokk_s1"): print(n,"kk",table[n]["kk"])
