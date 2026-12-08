"""Сводные числа для статьи (средние по seed'ам, против учителя). Run from the release root: python3 code/paper_tables.py"""
import json, statistics as st
S = ["test_id", "test_ood_tool", "test_ood_schema"]
G = {"base4b": ["e1_base_4b"], "rules": ["e1_base_4b_rules"], "few": ["e1_base_4b_fewshot"], "ft4b": [f"e1_4b_s{s}" for s in (1,2,3)],
     "base2b": ["e1_base_2b"], "ft2b": ["e1_2b_s1"], "base9b": ["e1_base_9b_unsloth"], "ft9b": ["e1_9b_s1_unsloth"],
     "e3": ["e3_noact_s1"], "rand": [f"e2_random3600_s{s}" for s in (1,2,3)], "fix": [f"e2_fixed3600_s{s}" for s in (1,2,3)],
     "n500": ["e8_500_s1"], "n1000": ["e8_1000_s1"], "n2000": ["e8_2000_s1"], "n3327": [f"e5_ctrl_s{s}" for s in (1,2,3)]}
K = ["macro_f1_4_coarse", "false_action_rate", "missed_action_rate", "name_f1", "exact", "valid", "hallucinated"]
for g, ns in G.items():
    R = [json.load(open(f"predictions/{n}.json")) for n in ns]
    for k in K:
        v = [[r[s][k] for r in R] for s in S]
        print(f"{g:7s} {k:18s}", "  ".join(f"{st.mean(x):.3f}" + (f"±{st.stdev(x):.3f}" if len(x) > 1 else "") for x in v))
r = json.load(open("predictions/e1_4b_s1.json"))
print(r["test_id"]["macro_f1_4_coarse"], r["test_id"].get("macro_f1_5_ci"), r["test_id"]["exact_ci"], r["test_id"]["exact_by_decision"])
import gold_eval as G2
t = G2.teacher(); from collections import Counter
print(Counter((G2.gold[i], t[i]) for i in G2.ids))
print(Counter(G2.gold[i] for i in G2.ids))
