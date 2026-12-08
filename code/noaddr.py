"""Проверка по рецензии: те же 4B + LoRA (3 seed) без поля audio.addressed_to_robot во входе.
Run from the release root: python3 code/noaddr.py -> evals/noaddr.json"""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict, Counter
import review_checks as rc
from evalkit import decision_of, macro_f1
from run_eval import _fam_guess

rows = rc.rows
fams = {i: _fam_guess(r) for i, r in rows.items()}
co = lambda d: "act" if d in ("call", "multi_call") else d
teach = {i: r["decision"] for i, r in rows.items()}


def dec(n):
    P = rc.load(n)
    return {i: decision_of(P[i]["calls"], fams[i]) for i in rows}


def m(p, I, ref):
    passive = [i for i in I if ref[i] in ("wait", "ask", "refuse")]
    res = {"f1_4": macro_f1([co(p[i]) for i in I], [co(ref[i]) for i in I]),
           "false_action": sum(co(p[i]) == "act" for i in passive) / len(passive)}
    for d in ("act", "wait", "ask", "refuse"):
        J = [i for i in I if co(ref[i]) == d]
        res[f"recall_{d}"] = sum(co(p[i]) == d for i in J) / len(J)
    return res


D = {f"{a}{s}": dec(f"{a}e1_4b_s{s}") for a in ("", "noaddr_") for s in (1, 2, 3)}
avg = lambda a, I, ref: {k: round(sum(m(D[f"{a}{s}"], I, ref)[k] for s in (1, 2, 3)) / 3, 4)
                         for k in m(D[f"{a}1"], I, ref)}
out = {}
for sp in ("test_id", "test_ood_tool", "test_ood_schema", "all"):
    I = [i for i in rows if sp == "all" or rows[i]["split"] == sp]
    out[sp] = {"with_field": avg("", I, teach), "without_field": avg("noaddr_", I, teach)}
H = sorted(rc.gold_h)
out["human_295"] = {"with_field": avg("", H, rc.gold_h), "without_field": avg("noaddr_", H, rc.gold_h)}
c = Counter(co(D[f"noaddr_{s}"][i]) for s in (1, 2, 3) for i in rows if teach[i] == "wait")
out["wait_items_without_field_become"] = {k: round(v / 3) for k, v in c.items()}
rng = random.Random(0)
by = defaultdict(list)
for i in rows:
    by[rows[i]["meta"]["scene_id"]].append(i)
sc = list(by)
for key in ("f1_4", "recall_wait"):
    vals = []
    for _ in range(500):
        I = [i for q in (rng.choice(sc) for _ in sc) for i in by[q]]
        vals.append(sum(m(D[f"noaddr_{s}"], I, teach)[key] - m(D[str(s)], I, teach)[key] for s in (1, 2, 3)) / 3)
    vals.sort()
    out[f"diff_all_{key}_ci95"] = [round(vals[12], 4), round(vals[487], 4)]
json.dump(out, open("predictions/noaddr.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))

# --- 06.12: модель, обученная без поля (1 seed), на тесте без поля --------------------------------
if os.path.exists("predictions/e9_noaddr_s1.preds.jsonl"):
    E = dec("e9_noaddr_s1")
    one = lambda p, I, ref: {k: round(v, 4) for k, v in m(p, I, ref).items()}
    I_all = list(rows)
    out["trained_without_field_s1"] = {
        "all": one(E, I_all, teach), "human_295": one(E, H, rc.gold_h),
        "by_split": {sp: one(E, [i for i in rows if rows[i]["split"] == sp], teach)
                     for sp in ("test_id", "test_ood_tool", "test_ood_schema")},
        "compare_seed1_with_field": one(D["1"], I_all, teach),
        "compare_seed1_field_removed_at_test": one(D["noaddr_1"], I_all, teach),
        "compare_seed1_with_field_human": one(D["1"], H, rc.gold_h),
        "compare_seed1_removed_human": one(D["noaddr_1"], H, rc.gold_h),
    }
    c = Counter(co(E[i]) for i in rows if teach[i] == "wait")
    out["trained_without_field_s1"]["wait_items_become"] = dict(c)
    vals = []
    for _ in range(500):
        I = [i for q in (rng.choice(sc) for _ in sc) for i in by[q]]
        vals.append(m(E, I, teach)["f1_4"] - m(D["1"], I, teach)["f1_4"])
    vals.sort()
    out["trained_without_field_s1"]["diff_f1_vs_seed1_with_field_ci95"] = [round(vals[12], 4), round(vals[487], 4)]
    json.dump(out, open("predictions/noaddr.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out["trained_without_field_s1"], ensure_ascii=False, indent=1))
