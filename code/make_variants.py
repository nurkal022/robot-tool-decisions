"""Input variants for the cue-field checks (E9, E10).

noaddr: remove audio.addressed_to_robot from the situation.
nocue:  remove audio.addressed_to_robot and visual.looking_at_robot.
The situation otherwise and the reference output stay the same.

Example (from the release root):
  python3 code/make_variants.py nocue data/test_id.jsonl nocue_test_id.jsonl
  python3 code/make_variants.py nocue sft_train.jsonl sft_nocue.jsonl
"""
import json, sys


def strip(r, mode):
    for m in r["messages"]:
        if m["role"] == "user":
            s = json.loads(m["content"])
            (s.get("audio") or {}).pop("addressed_to_robot", None)
            if mode == "nocue":
                (s.get("visual") or {}).pop("looking_at_robot", None)
            m["content"] = json.dumps(s, ensure_ascii=False)
    return r


if __name__ == "__main__":
    mode, src, dst = sys.argv[1:4]
    assert mode in ("noaddr", "nocue")
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            if line.strip():
                g.write(json.dumps(strip(json.loads(line), mode), ensure_ascii=False) + "\n")
