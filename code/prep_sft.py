"""Данные -> SFT. Пример: python3 code/prep_sft.py sft_train.jsonl data/train.jsonl [другие.jsonl ...]"""
import json, sys
from evalkit import to_sft_record

def filter_records(recs, exclude_decisions=frozenset(), exclude_langs=frozenset()):
    return [r for r in recs if r["decision"] not in exclude_decisions and r["lang"] not in exclude_langs]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--exclude-decisions", default="", help="через запятую, например wait,ask,refuse (E3)")
    ap.add_argument("--exclude-langs", default="", help="например kk (E5)")
    a = ap.parse_args()
    recs = []
    for p in a.inputs:
        recs += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    recs = filter_records(recs, set(filter(None, a.exclude_decisions.split(","))), set(filter(None, a.exclude_langs.split(","))))
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(to_sft_record(r), ensure_ascii=False) + "\n")
    print(f"{len(recs)} records -> {a.out}")
