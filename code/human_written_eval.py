"""60 ситуаций, написанных человеком: оценка моделей по типу поведения. -> evals/human60.json
Эталон: метка автора (столбец B). Метки второго разметчика: data/human_labels_written.jsonl (κ и согласованные метки).
Run from the release root: python3 code/human_written_eval.py"""
import json, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit import parse_qwen_output, decision_of, macro_f1, TYPES  # noqa: E402
from run_eval import _fam_guess  # noqa: E402

rows = {r["id"]: r for r in map(json.loads, open("data/human_written_test.jsonl", encoding="utf-8"))}
co = lambda d: "act" if d in ("call", "multi_call") else d
GROUPS = {"4B fine-tuned, no cue fields (3 seeds)": [f"e10_nocue_s{s}" for s in (1, 2, 3)],
          "4B fine-tuned with cue fields (3 seeds; fields absent)": [f"e1_4b_s{s}" for s in (1, 2, 3)],
          "4B untuned": ["e1_base_4b"], "4B + rules + 5 examples": ["e1_base_4b_fewshot"]}


def preds(name):
    out = {}
    for j in map(json.loads, open(f"predictions/h60_{name}.preds.jsonl", encoding="utf-8")):
        r = rows[j["id"]]
        calls, _ = parse_qwen_output(j["output"], r["tools"])
        out[j["id"]] = decision_of(calls, _fam_guess(r))
    return out


def metrics(p, gold):
    I = sorted(gold)
    passive = [i for i in I if gold[i] in ("wait", "ask", "refuse")]
    pairs = {}
    for i in I:
        if rows[i]["meta"]["pair"]:
            pairs.setdefault(rows[i]["meta"]["pair"], []).append(i)
    rec = lambda t: sum(co(p[i]) == co(t) for i in I if co(gold[i]) == co(t)) / max(1, sum(co(gold[i]) == co(t) for i in I))
    return {"n": len(I), "f1_4": macro_f1([co(p[i]) for i in I], [co(gold[i]) for i in I]),
            "f1_5": macro_f1([p[i] for i in I], [gold[i] for i in I], TYPES),
            "acc4": sum(co(p[i]) == co(gold[i]) for i in I) / len(I),
            "false_action": sum(co(p[i]) == "act" for i in passive) / len(passive),
            "recall": {t: rec(t) for t in ("act", "wait", "ask", "refuse")},
            "pairs_both_right": sum(all(co(p[i]) == co(gold[i]) for i in v) for v in pairs.values() if len(v) == 2),
            "pairs_n": sum(len(v) == 2 for v in pairs.values())}


def kappa(a, b):
    I = sorted(set(a) & set(b))
    po = sum(a[i] == b[i] for i in I) / len(I)
    cats = set(a.values()) | set(b.values())
    pe = sum((sum(a[i] == c for i in I) / len(I)) * (sum(b[i] == c for i in I) / len(I)) for c in cats)
    return (po - pe) / (1 - pe)


def colleague():
    rows_ = map(json.loads, open("data/human_labels_written.jsonl", encoding="utf-8"))
    return {r["id"]: r["annotator"] for r in rows_ if r["annotator"]}


def main():
    author = {i: r["decision"] for i, r in rows.items()}
    P = {n: preds(n) for ns in GROUPS.values() for n in ns if os.path.exists(f"predictions/h60_{n}.preds.jsonl")}
    golds = {"author": author}
    col = colleague()
    out = {}
    if col:
        out["colleague_n"] = len(col)
        out["kappa_5"] = round(kappa(author, col), 4)
        out["kappa_4"] = round(kappa({i: co(v) for i, v in author.items()}, {i: co(v) for i, v in col.items()}), 4)
        out["disagreements"] = {i: [author[i], col[i]] for i in sorted(col) if author[i] != col[i]}
        golds["colleague"] = col
        golds["agreed"] = {i: author[i] for i in col if author[i] == col[i]}

    def mean(ns, g):
        ms = [metrics(P[n], g) for n in ns]
        avg = lambda vals: round(sum(vals) / len(vals), 4)
        res = {k: avg([m[k] for m in ms]) for k in ms[0] if k != "recall"}
        res["recall"] = {t: avg([m["recall"][t] for m in ms]) for t in ms[0]["recall"]}
        res["f1_4_per_seed"] = [round(m["f1_4"], 4) for m in ms]
        return res

    for gname, g in golds.items():
        out[gname] = {grp: mean(ns, g) for grp, ns in GROUPS.items() if all(n in P for n in ns)}
    # бутстреп по ситуациям: без полей минус исходная, F1-4 против автора
    A, B = GROUPS["4B fine-tuned, no cue fields (3 seeds)"], GROUPS["4B fine-tuned with cue fields (3 seeds; fields absent)"]
    if all(n in P for n in A + B):
        ref = golds.get("agreed", author)
        rng, I, vals = random.Random(0), sorted(ref), []
        for _ in range(1000):
            S = [rng.choice(I) for _ in I]
            f = lambda n: macro_f1([co(P[n][i]) for i in S], [co(ref[i]) for i in S])
            vals.append(sum(map(f, A)) / 3 - sum(map(f, B)) / 3)
        vals.sort()
        out["diff_f1_4_nocue_minus_cue_ci95"] = [round(vals[24], 4), round(vals[974], 4)]
    out["per_item"] = {i: {"author": author[i], **{n: P[n][i] for n in P}} for i in sorted(rows)}
    json.dump(out, open("predictions/human60.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_item"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
