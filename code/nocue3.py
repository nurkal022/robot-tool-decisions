"""4B + LoRA без полей-подсказок (e10_nocue_s1..3) против исходной (e1_4b_s1..3), по 3 seed'а.
Основные метрики по сплитам (против учителя), метки людей, аргументы. -> evals/nocue3.json
Run from the release root: python3 code/nocue3.py"""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
import review_checks as rc
from evalkit import decision_of, score_example, macro_f1, TYPES
from run_eval import _fam_guess

rows = rc.rows
fams = {i: _fam_guess(r) for i, r in rows.items()}
co = lambda d: "act" if d in ("call", "multi_call") else d
SP = ("test_id", "test_ood_tool", "test_ood_schema")
GROUPS = {"with_cues": [f"e1_4b_s{s}" for s in (1, 2, 3)], "no_cues": [f"e10_nocue_s{s}" for s in (1, 2, 3)]}


def loose_key(calls):
    return sorted((c["name"], str((c.get("arguments") or {}).get("intent"))) for c in calls)


def per_item(name):
    P = rc.load(name)
    out = {}
    for i, r in rows.items():
        calls, g = P[i]["calls"], rc.gold_calls(i)
        s = score_example(calls, g, r["tools"], fams[i])
        out[i] = {"d": s["pred_decision"], "exact": float(s["exact"]), "nf1": s["name_f1"],
                  "loose": float(loose_key(calls) == loose_key(g)), "halluc": float(s["hallucinated"]), "calls": calls}
    return out


def split_metrics(x, I):
    passive = [i for i in I if rows[i]["decision"] in ("wait", "ask", "refuse")]
    return {"f1_4": macro_f1([co(x[i]["d"]) for i in I], [co(rows[i]["decision"]) for i in I]),
            "false_action": sum(co(x[i]["d"]) == "act" for i in passive) / len(passive),
            "tool_f1": sum(x[i]["nf1"] for i in I) / len(I), "exact": sum(x[i]["exact"] for i in I) / len(I),
            "loose": sum(x[i]["loose"] for i in I) / len(I), "invented_tool": sum(x[i]["halluc"] for i in I) / len(I),
            "recall_wait": sum(co(x[i]["d"]) == "wait" for i in I if rows[i]["decision"] == "wait") /
                           sum(rows[i]["decision"] == "wait" for i in I)}


def human_metrics(x):
    H = sorted(rc.gold_h)
    g = rc.gold_h
    passive = [i for i in H if g[i] in ("wait", "ask", "refuse")]
    return {"f1_4": macro_f1([co(x[i]["d"]) for i in H], [co(g[i]) for i in H]),
            "f1_5": macro_f1([x[i]["d"] for i in H], [g[i] for i in H], TYPES),
            "acc4": sum(co(x[i]["d"]) == co(g[i]) for i in H) / len(H),
            "false_action": sum(co(x[i]["d"]) == "act" for i in passive) / len(passive)}


def args_metrics(x, I):
    I = [i for i in I if rows[i]["decision"] in ("call", "multi_call")]
    res = [rc.arg_check(i, x[i]["calls"]) for i in I]
    named = [r for r in res if r]
    return {"same_tool_names": len(named) / len(I), "cat_given_names": sum(r["cat"] for r in named) / max(1, len(named))}


def main():
    X = {n: per_item(n) for ns in GROUPS.values() for n in ns}
    mean = lambda ns, f: {k: round(sum(f(X[n])[k] for n in ns) / len(ns), 4) for k in f(X[ns[0]])}
    sd = lambda ns, f, k: round((sum((f(X[n])[k] - mean(ns, f)[k]) ** 2 for n in ns) / (len(ns) - 1)) ** 0.5, 4)
    ids = {sp: [i for i in rows if rows[i]["split"] == sp] for sp in SP}
    out = {}
    for g, ns in GROUPS.items():
        out[g] = {sp: mean(ns, lambda x, I=ids[sp]: split_metrics(x, I)) for sp in SP}
        out[g]["f1_4_sd"] = {sp: sd(ns, lambda x, I=ids[sp]: split_metrics(x, I), "f1_4") for sp in SP}
        out[g]["human"] = mean(ns, human_metrics)
        out[g]["args"] = {sp: mean(ns, lambda x, I=ids[sp]: args_metrics(x, I)) for sp in SP}
    rng = random.Random(0)
    by = defaultdict(list)
    for i in rows:
        by[rows[i]["meta"]["scene_id"]].append(i)
    sc = list(by)
    for key in ("f1_4", "false_action"):
        vals = []
        for _ in range(300):
            I = [i for q in (rng.choice(sc) for _ in sc) for i in by[q]]
            f = lambda x: split_metrics(x, I)[key]
            vals.append(sum(f(X[n]) for n in GROUPS["no_cues"]) / 3 - sum(f(X[n]) for n in GROUPS["with_cues"]) / 3)
        vals.sort()
        out[f"diff_all_{key}_nocues_minus_cues_ci95"] = [round(vals[7], 4), round(vals[292], 4)]
    json.dump(out, open("predictions/nocue3.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
