"""Проверка без обеих подсказок (addressed_to_robot, looking_at_robot), seed 1. -> evals/nocue.json
Run from the release root: python3 code/nocue.py"""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict, Counter
import review_checks as rc
from evalkit import decision_of
from run_eval import _fam_guess
from noaddr import m, co, teach, rows, fams

H = sorted(rc.gold_h)
runs = {"trained with both, test with both": "e1_4b_s1",
        "trained with both, test without addressed": "noaddr_e1_4b_s1",
        "trained with both, test without both": "nocue_e1_4b_s1",
        "trained without addressed, test without addressed": "e9_noaddr_s1",
        "trained without addressed, test without both": "nocue_e9_noaddr_s1",
        "trained without both, test without both": "e10_nocue_s1"}
D = {}
for k, n in runs.items():
    P = rc.load(n)
    D[k] = {i: decision_of(P[i]["calls"], fams[i]) for i in rows}
r4 = lambda d: {a: round(b, 4) for a, b in d.items()}
out = {k: {"all": r4(m(D[k], list(rows), teach)), "human_295": r4(m(D[k], H, rc.gold_h)),
           "wait_items_become": dict(Counter(co(D[k][i]) for i in rows if teach[i] == "wait"))} for k in runs}
for sp in ("test_id", "test_ood_tool", "test_ood_schema"):
    I = [i for i in rows if rows[i]["split"] == sp]
    out["trained without both, test without both"][sp] = r4(m(D["trained without both, test without both"], I, teach))
rng = random.Random(0)
by = defaultdict(list)
for i in rows:
    by[rows[i]["meta"]["scene_id"]].append(i)
sc = list(by)
a, b = "trained without both, test without both", "trained with both, test with both"
for key in ("f1_4", "recall_wait"):
    vals = []
    for _ in range(500):
        I = [i for q in (rng.choice(sc) for _ in sc) for i in by[q]]
        vals.append(m(D[a], I, teach)[key] - m(D[b], I, teach)[key])
    vals.sort()
    out[f"diff_{key}_nocue_minus_full_ci95"] = [round(vals[12], 4), round(vals[487], 4)]
json.dump(out, open("predictions/nocue.json", "w"), ensure_ascii=False, indent=1)
for k in runs:
    x = out[k]
    print(f"{k:52s} F1 {x['all']['f1_4']:.3f} wait {x['all']['recall_wait']:.3f} FA {x['all']['false_action']:.3f} | human F1 {x['human_295']['f1_4']:.3f} wait {x['human_295']['recall_wait']:.3f} | {x['wait_items_become']}")
print({k: v for k, v in out.items() if k.startswith("diff")})
print(out[a]["test_id"], out[a]["test_ood_tool"], out[a]["test_ood_schema"], sep="\n")
