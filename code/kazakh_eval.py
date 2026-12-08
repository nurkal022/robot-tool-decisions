"""E5: без казахского против контроля того же объёма с казахским (по 3 seed). Против учителя, bootstrap по сценам.
Run from the release root: python3 code/kazakh_eval.py"""
import json, random
from collections import defaultdict
from evalkit import parse_qwen_output, decision_of, score_example, macro_f1
from run_eval import _fam_guess

SPLITS = ["test_id", "test_ood_tool", "test_ood_schema"]
rows = {json.loads(l)["id"]: json.loads(l) for s in SPLITS for l in open(f"data/{s}.jsonl", encoding="utf-8")}
co = lambda d: "act" if d in ("call", "multi_call") else d
gold = {i: decision_of(r["messages"][2]["tool_calls"], _fam_guess(r)) for i, r in rows.items()}


def load(name):
    out = {}
    for l in open(f"predictions/{name}.preds.jsonl", encoding="utf-8"):
        j = json.loads(l)
        r = rows[j["id"]]
        calls, _ = parse_qwen_output(j["output"], r["tools"])
        s = score_example(calls, r["messages"][2]["tool_calls"], r["tools"], _fam_guess(r))
        out[j["id"]] = (decision_of(calls, _fam_guess(r)), s["name_f1"], float(s["exact"]))
    assert len(out) == len(rows), name
    return out


A = [load(f"e5_ctrl_s{s}") for s in (1, 2, 3)]
B = [load(f"e5_nokk_s{s}") for s in (1, 2, 3)]


def metric(p, I, m):
    if m == "f1_4":
        return macro_f1([co(p[i][0]) for i in I], [co(gold[i]) for i in I])
    if m == "false_action":
        q = [i for i in I if gold[i] in ("wait", "ask", "refuse")]
        return sum(co(p[i][0]) == "act" for i in q) / len(q)
    k = {"name_f1": 1, "exact": 2}[m]
    return sum(p[i][k] for i in I) / len(I)


mean = lambda G, I, m: sum(metric(p, I, m) for p in G) / len(G)
rng = random.Random(0)
res = {}
for lang in ("kk", "ru", "en"):
    for split in SPLITS + ["все"]:
        I = [i for i, r in rows.items() if r["lang"] == lang and (split == "все" or r["split"] == split)]
        by = defaultdict(list)
        for i in I:
            by[rows[i]["meta"]["scene_id"]].append(i)
        sc = list(by)
        boots = [[i for q in (rng.choice(sc) for _ in sc) for i in by[q]] for _ in range(1000)]
        for m in ("f1_4", "false_action", "name_f1", "exact"):
            v = sorted(mean(A, x, m) - mean(B, x, m) for x in boots)
            a, b = mean(A, I, m), mean(B, I, m)
            res[f"{lang}.{split}.{m}"] = {"with_kk": round(a, 4), "no_kk": round(b, 4), "diff": round(a - b, 4),
                                          "ci": [round(v[25], 4), round(v[974], 4)], "n": len(I),
                                          "seeds_with": [round(metric(p, I, m), 3) for p in A],
                                          "seeds_no": [round(metric(p, I, m), 3) for p in B]}
json.dump(res, open("predictions/e5.json", "w"), indent=1)
for k, v in res.items():
    if k.startswith("kk") or ".все." in k:
        print(f"{k:34s} с kk {v['with_kk']:.3f} без {v['no_kk']:.3f} разн {v['diff']:+.3f} {v['ci']}  {v['seeds_with']} / {v['seeds_no']}")
