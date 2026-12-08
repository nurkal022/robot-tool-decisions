"""Оценка моделей на метках людей (согласованные метки двух разметчиков, data/human_labels_test.jsonl).
Run from the release root: python3 code/gold_eval.py"""
import json, random
from collections import defaultdict
from evalkit import parse_qwen_output, decision_of, macro_f1, TYPES
from run_eval import _fam_guess

gold = {r["id"]: r["agreed"] for r in map(json.loads, open("data/human_labels_test.jsonl", encoding="utf-8")) if r["agreed"]}
rows = {}
for sp in ("test_id", "test_ood_tool", "test_ood_schema"):
    for l in open(f"data/{sp}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in gold:
            rows[r["id"]] = r
ids = sorted(rows)
co = lambda d: "act" if d in ("call", "multi_call") else d


def preds(name):
    out = {}
    for l in open(f"predictions/{name}.preds.jsonl", encoding="utf-8"):
        j = json.loads(l)
        if j["id"] in rows:
            calls, _ = parse_qwen_output(j["output"], rows[j["id"]]["tools"])
            out[j["id"]] = decision_of(calls, _fam_guess(rows[j["id"]]))
    return out


def teacher():
    return {i: decision_of(rows[i]["messages"][2]["tool_calls"], _fam_guess(rows[i])) for i in ids}


def metrics(p, I, ref):
    f4 = macro_f1([co(p[i]) for i in I], [co(ref[i]) for i in I])
    f5 = macro_f1([p[i] for i in I], [ref[i] for i in I], TYPES)
    passive = [i for i in I if ref[i] in ("wait", "ask", "refuse")]
    return {"f1_4": f4, "f1_5": f5, "acc4": sum(co(p[i]) == co(ref[i]) for i in I) / len(I),
            "false_action": sum(co(p[i]) == "act" for i in passive) / len(passive)}


def main():
    groups = {"Claude (учитель)": [None], "4B база": ["e1_base_4b"], "4B + LoRA (3 seed)": [f"e1_4b_s{s}" for s in (1, 2, 3)],
              "2B база": ["e1_base_2b"], "2B + LoRA": ["e1_2b_s1"], "9B база": ["e1_base_9b"], "9B + LoRA (под вопросом)": ["e1_9b_s1"],
              "E2 случайные 3600 (3 seed)": [f"e2_random3600_s{s}" for s in (1, 2, 3)],
              "E2 фиксированный 3600 (3 seed)": [f"e2_fixed3600_s{s}" for s in (1, 2, 3)],
              "E3 без wait/ask/refuse": ["e3_noact_s1"], "E5 без казахского": ["e5_nokk_s1", "e5_nokk_s2", "e5_nokk_s3"],
              "E5 контроль 3327 с казахским": ["e5_ctrl_s1", "e5_ctrl_s2", "e5_ctrl_s3"],
              "9B + LoRA, загрузка Unsloth": ["e1_9b_s1_unsloth"], "9B база, загрузка Unsloth": ["e1_base_9b_unsloth"],
              "4B база + правила": ["e1_base_4b_rules"], "4B база + правила + 5 примеров": ["e1_base_4b_fewshot"],
              "E8 500": ["e8_500_s1"], "E8 1000": ["e8_1000_s1"], "E8 2000": ["e8_2000_s1"]}
    P = {g: [teacher() if n is None else preds(n) for n in ns] for g, ns in groups.items()}
    mean = lambda g, I, ref, m: sum(metrics(p, I, ref)[m] for p in P[g]) / len(P[g])
    out = {"n": len(ids), "by_split": {s: sum(rows[i]["split"] == s for i in ids) for s in ("test_id", "test_ood_tool", "test_ood_schema")}}
    out["models"] = {g: {m: round(mean(g, ids, gold, m), 4) for m in ("f1_4", "f1_5", "acc4", "false_action")} for g in P}
    t = teacher()
    out["models_vs_teacher_same_items"] = {g: {m: round(mean(g, ids, t, m), 4) for m in ("f1_4", "false_action")} for g in P}
    rng = random.Random(0)
    diff = {}
    for label, I in [("все", ids)] + [(s, [i for i in ids if rows[i]["split"] == s]) for s in out["by_split"]]:
        by = defaultdict(list)
        for i in I:
            by[rows[i]["meta"]["scene_id"]].append(i)
        sc = list(by)
        boots = [[i for q in (rng.choice(sc) for _ in sc) for i in by[q]] for _ in range(1000)]
        for m in ("f1_4", "false_action"):
            a, b = "E2 случайные 3600 (3 seed)", "E2 фиксированный 3600 (3 seed)"
            v = sorted(mean(a, x, gold, m) - mean(b, x, gold, m) for x in boots)
            diff[f"{label}.{m}"] = {"diff": round(mean(a, I, gold, m) - mean(b, I, gold, m), 4), "ci": [round(v[25], 4), round(v[974], 4)]}
    out["e2_random_minus_fixed"] = diff
    json.dump(out, open("predictions/gold_eval.json", "w"), ensure_ascii=False, indent=1)
    print("n =", out["n"], out["by_split"])
    for g, m in out["models"].items():
        print(f"{g:34s} F1-4={m['f1_4']:.3f} F1-5={m['f1_5']:.3f} acc4={m['acc4']:.3f} FA={m['false_action']:.3f} | против учителя F1-4={out['models_vs_teacher_same_items'][g]['f1_4']:.3f}")
    for k, v in diff.items():
        print(k, v)


if __name__ == "__main__":
    main()
