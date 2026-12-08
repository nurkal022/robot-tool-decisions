"""Сборка итогового формата (DESIGN §6.1). Собирает сплит только если валидатор прошёл без ошибок."""
import glob, json, os, re, sys, tempfile
from validate import validate_file

SYSTEM_PROMPT = ("You are the controller of a social robot. You receive a JSON snapshot of the situation "
                 "(time, person, vision, audio, memory). Respond only with calls to the tools available "
                 "to you, or with an empty list if the robot should not act.")
TEACHER = "claude-sonnet"


def assemble(spec, ex, teacher, batch):
    return {
        "id": spec["id"], "lang": spec["lang"], "decision": spec["decision"],
        "embodiment": spec["embodiment"], "split": spec["split"], "tools": spec["tools"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ex["situation"], ensure_ascii=False)},
            {"role": "assistant", "tool_calls": ex["tool_calls"]},
        ],
        "meta": {"scene_id": spec["scene_id"], "required_families": spec["required_families"],
                 "facets": spec.get("facets", {}), "teacher": teacher, "batch": batch,
                 "rationale": ex.get("rationale")},
    }


def build_dir(d):
    """Возвращает (ok, сообщения). Пишет dataset_<split>.jsonl только если ВСЕ сплиты валидны."""
    out, msgs, ok = {}, [], True
    for sp in sorted(glob.glob(os.path.join(d, "specs_*.jsonl"))):
        split = re.match(r"specs_(.+)\.jsonl", os.path.basename(sp)).group(1)
        files = sorted(glob.glob(os.path.join(d, f"examples_{split}_*.jsonl")))
        by_id, lines = {}, []
        for f in files:
            batch = re.match(rf"examples_{re.escape(split)}_(.+)\.jsonl", os.path.basename(f)).group(1)
            for l in open(f, encoding="utf-8"):
                if l.strip():
                    lines.append(l)
                    try:
                        by_id[json.loads(l)["id"]] = (batch, json.loads(l))
                    except Exception:
                        pass
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as t:
            t.writelines(lines)
        r = validate_file(sp, t.name)
        os.unlink(t.name)
        if r["failed"] or r["missing"] or r["unknown"] or r["bad_json"]:
            ok = False
            msgs.append(f"{split}: failed={len(r['failed'])} missing={r['missing'][:10]} "
                        f"unknown={r['unknown'][:10]} bad_json={r['bad_json']}")
            continue
        out[split] = [assemble(s, by_id[s["id"]][1], TEACHER, by_id[s["id"]][0]) for s in r["specs"].values()]
        msgs.append(f"{split}: {len(out[split])} ok")
    exfile = os.path.join(d, "excluded_ids.txt")
    if os.path.exists(exfile):
        ex = {l.strip() for l in open(exfile) if l.strip()}
        for split in out:
            out[split] = [r for r in out[split] if r["id"] not in ex]
    if ok:
        for split, rows in out.items():
            with open(os.path.join(d, f"dataset_{split}.jsonl"), "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return ok, msgs


if __name__ == "__main__":
    ok, msgs = build_dir(sys.argv[1])
    print("\n".join(msgs))
    sys.exit(0 if ok else 1)
