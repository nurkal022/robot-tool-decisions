"""Проверки по замечаниям рецензента (05.12.2026), только на сохранённых ответах, без переобучения.
Run from the release root: python3 code/review_checks.py

1. Правило «действие + голосовое подтверждение»: код (decision_of) считает это multi_call,
   инструкция разметчиков — одним действием. Сколько таких примеров и как меняется F1 по 5 типам.
2. Строка Teacher: учитель получал заданный тип; его метки = метки генерации (spec decision).
3. Правильность структурированных аргументов (перечисления, шаблоны, id людей, числа) у действий.
4. OOD-tool: 434 примера, где нужен отложенный инструмент, отдельно от остальных.
5. Подсказка addressed_to_robot: насколько она определяет «молчать».
"""
import json, os, random, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalkit import parse_qwen_output, decision_of, macro_f1, TYPES  # noqa: E402
from run_eval import _fam_guess  # noqa: E402

HELD = {"led", "mobility"}
rows = {}
for sp in ("test_id", "test_ood_tool", "test_ood_schema"):
    for l in open(f"data/{sp}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        rows[r["id"]] = r
gold_h = {r["id"]: r["agreed"] for r in map(json.loads, open("data/human_labels_test.jsonl", encoding="utf-8")) if r["agreed"]}  # id -> метка людей (5 типов)
co = lambda d: "act" if d in ("call", "multi_call") else d


def decision_confirm(calls, fams):
    """Правило инструкции разметчиков: одно действие + одна фраза speak(inform|social) = одно действие."""
    d = decision_of(calls, fams)
    if d == "multi_call" and len(calls) == 2:
        sp = [c for c in calls if fams.get(c.get("name")) == "speech"]
        if len(sp) == 1 and (sp[0].get("arguments") or {}).get("intent") in ("inform", "social"):
            return "call"
    return d


def load(name):
    out = {}
    for l in open(f"predictions/{name}.preds.jsonl", encoding="utf-8"):
        j = json.loads(l)
        r = rows[j["id"]]
        calls, ok = parse_qwen_output(j["output"], r["tools"])
        out[j["id"]] = {"calls": calls, "ok": ok}
    return out


def gold_calls(i):
    return rows[i]["messages"][2]["tool_calls"]


# --- 3. структурированные аргументы -------------------------------------------------------------
def structured_keys(tool, gold_args):
    """Параметры, значение которых проверяемо: перечисления, шаблоны, id людей; числа — отдельно."""
    props = tool["function"]["parameters"]["properties"]
    cat, num = [], []
    for k, s in props.items():
        if s.get("type") in ("integer", "number"):
            num.append(k)
        elif "enum" in s or "pattern" in s:
            cat.append(k)
        elif isinstance(gold_args.get(k), str) and gold_args[k].startswith("p_"):
            cat.append(k)
    return cat, num


def arg_check(i, calls):
    """Для действия с тем же набором имён: совпадают ли категориальные / id / время и числа."""
    r = rows[i]
    g = gold_calls(i)
    if sorted(c["name"] for c in calls) != sorted(c["name"] for c in g):
        return None
    tools = {t["function"]["name"]: t for t in r["tools"]}
    pool = list(calls)
    cat_ok = num_ok = True
    has_num = False
    for gc in g:
        cand = [c for c in pool if c["name"] == gc["name"]]
        ga = gc.get("arguments") or {}
        cat, num = structured_keys(tools[gc["name"]], ga)
        has_num |= bool([k for k in num if k in ga])
        best = max(cand, key=lambda c: sum((c.get("arguments") or {}).get(k) == ga.get(k) for k in cat + num))
        pool.remove(best)
        pa = best.get("arguments") or {}
        cat_ok &= all(pa.get(k) == ga.get(k) for k in cat if k in ga or k in pa)
        num_ok &= all(pa.get(k) == ga.get(k) for k in num if k in ga or k in pa)
    return {"cat": cat_ok, "num": num_ok, "has_num": has_num}


def invented_person(i, calls):
    sit = rows[i]["messages"][1]["content"]
    for c in calls:
        for v in (c.get("arguments") or {}).values():
            if isinstance(v, str) and v.startswith("p_") and v not in sit:
                return True
    return False


def main():
    out = {}
    fams = {i: _fam_guess(r) for i, r in rows.items()}

    # 1. сколько «call» состоят из действия и подтверждения
    c = Counter((r["decision"], decision_of(gold_calls(i), fams[i]), decision_confirm(gold_calls(i), fams[i]))
                for i, r in rows.items())
    out["spec_vs_code_vs_confirm_rule"] = {"|".join(k): v for k, v in sorted(c.items())}

    # 2. метки генерации против людей (295)
    H = sorted(gold_h)
    spec = {i: rows[i]["decision"] for i in H}
    code = {i: decision_of(gold_calls(i), fams[i]) for i in H}

    def vs_h(p):
        passive = [i for i in H if gold_h[i] in ("wait", "ask", "refuse")]
        return {"f1_4": round(macro_f1([co(p[i]) for i in H], [co(gold_h[i]) for i in H]), 4),
                "f1_5": round(macro_f1([p[i] for i in H], [gold_h[i] for i in H], TYPES), 4),
                "acc4": round(sum(co(p[i]) == co(gold_h[i]) for i in H) / len(H), 4),
                "acc5": round(sum(p[i] == gold_h[i] for i in H) / len(H), 4),
                "false_action": round(sum(co(p[i]) == "act" for i in passive) / len(passive), 4)}

    out["generation_labels_vs_humans"] = {"spec (intended type)": vs_h(spec), "code rule on teacher calls": vs_h(code)}
    models = {"4B base": ["e1_base_4b"], "4B rules": ["e1_base_4b_rules"], "4B rules+5ex": ["e1_base_4b_fewshot"],
              "2B base": ["e1_base_2b"], "2B LoRA": ["e1_2b_s1"], "4B LoRA (3 seeds)": [f"e1_4b_s{s}" for s in (1, 2, 3)],
              "4B no wait/ask/refuse": ["e3_noact_s1"]}
    P = {n: load(n) for ns in models.values() for n in ns}
    P.update({n: load(n) for g in ("random", "fixed") for n in [f"e2_{g}3600_s{s}" for s in (1, 2, 3)]})
    mean = lambda ns, f: {k: round(sum(f(n)[k] for n in ns) / len(ns), 4) for k in f(ns[0])}
    out["models_vs_humans_5type"] = {
        g: {"code_rule": mean(ns, lambda n: vs_h({i: decision_of(P[n][i]["calls"], fams[i]) for i in H})),
            "confirm_rule": mean(ns, lambda n: vs_h({i: decision_confirm(P[n][i]["calls"], fams[i]) for i in H}))}
        for g, ns in models.items()}

    # 3. аргументы, 4. OOD-tool, по всем трём сплитам
    def act_stats(n, I):
        I = [i for i in I if rows[i]["decision"] in ("call", "multi_call")]
        res = [arg_check(i, P[n][i]["calls"]) for i in I]
        named = [x for x in res if x]
        with_num = [x for x in named if x["has_num"]]
        acted = [i for i in rows if co(decision_of(P[n][i]["calls"], fams[i])) == "act"]
        return {"n_act_items": len(I), "same_tool_names": round(len(named) / len(I), 4),
                "cat_ids_correct_all": round(sum(x["cat"] for x in named) / len(I), 4),
                "cat_ids_correct_given_names": round(sum(x["cat"] for x in named) / max(1, len(named)), 4),
                "numbers_exact_given_names": round(sum(x["num"] for x in with_num) / max(1, len(with_num)), 4),
                "invented_person_id_share_of_acting_outputs": round(sum(invented_person(i, P[n][i]["calls"]) for i in acted) / max(1, len(acted)), 4)}

    split_ids = {sp: [i for i, r in rows.items() if r["split"] == sp] for sp in ("test_id", "test_ood_tool", "test_ood_schema")}
    out["arguments"] = {g: {sp: mean(ns, lambda n, I=I: act_stats(n, I)) for sp, I in split_ids.items()}
                        for g, ns in {"4B LoRA (3 seeds)": models["4B LoRA (3 seeds)"], "2B LoRA": ["e1_2b_s1"],
                                      "4B base": ["e1_base_4b"], "4B rules+5ex": ["e1_base_4b_fewshot"]}.items()}

    ot = split_ids["test_ood_tool"]
    need = [i for i in ot if rows[i]["decision"] in ("call", "multi_call", "ask") and set(rows[i]["meta"]["required_families"]) & HELD]
    rest = [i for i in ot if i not in set(need)]

    def sub(n, I):
        p = {i: decision_of(P[n][i]["calls"], fams[i]) for i in I}
        acts = [i for i in I if rows[i]["decision"] in ("call", "multi_call")]
        nm = [arg_check(i, P[n][i]["calls"]) for i in acts]
        return {"n": len(I), "acc4_vs_teacher": round(sum(co(p[i]) == co(rows[i]["decision"]) for i in I) / len(I), 4),
                "act_same_tool_names": round(sum(1 for x in nm if x) / max(1, len(acts)), 4),
                "act_cat_ids_correct": round(sum(1 for x in nm if x and x["cat"]) / max(1, len(acts)), 4)}

    groups = {"4B LoRA (3 seeds)": models["4B LoRA (3 seeds)"],
              "E2 random": [f"e2_random3600_s{s}" for s in (1, 2, 3)], "E2 fixed": [f"e2_fixed3600_s{s}" for s in (1, 2, 3)]}
    out["ood_tool_breakdown"] = {g: {"needs_heldout_tool": mean(ns, lambda n: sub(n, need)),
                                     "rest_of_split": mean(ns, lambda n: sub(n, rest))} for g, ns in groups.items()}

    # 5. addressed_to_robot
    tab = Counter()
    for i, r in rows.items():
        a = (json.loads(r["messages"][1]["content"]).get("audio") or {}).get("addressed_to_robot")
        tab[(str(a), r["decision"])] += 1
    out["addressed_to_robot_by_decision"] = {"|".join(k): v for k, v in sorted(tab.items())}
    tr = Counter()
    for l in open("data/train.jsonl", encoding="utf-8"):
        r = json.loads(l)
        msg = next(m for m in r["messages"] if m["role"] == "user")
        a = (json.loads(msg["content"]).get("audio") or {}).get("addressed_to_robot")
        tr[(str(a), r.get("decision", "?"))] += 1
    out["addressed_to_robot_train"] = {"|".join(k): v for k, v in sorted(tr.items())}

    json.dump(out, open("predictions/review_checks.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
