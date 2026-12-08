"""Базовая модель с подробным промптом: правила решений и (по желанию) 5 примеров из train.
Пример: python3 code/prompted.py code/prompt_rules.txt code/prompt_rules_fewshot.txt data/train.jsonl"""
import json, sys

DECISIONS = ["call", "multi_call", "wait", "ask", "refuse"]
# языки примеров заданы заранее: по очереди kk, ru, en; берётся первый подходящий пример в порядке файла
EXAMPLE_LANGS = ["kk", "ru", "en", "kk", "ru"]


def with_system(rows, text):
    return [{**r, "messages": [{"role": "system", "content": text}] + r["messages"][1:]} for r in rows]


def render_calls(calls):
    """Вызовы -> XML-формат Qwen3.5."""
    if not calls:
        return "NO_ACTION"
    out = []
    for c in calls:
        ps = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
                     for k, v in c["arguments"].items())
        out.append(f"<tool_call>\n<function={c['name']}>\n{ps}</function>\n</tool_call>")
    return "\n".join(out)


def build_prompt(rules, train_rows):
    if not train_rows:
        return rules
    blocks = []
    for d, lang in zip(DECISIONS, EXAMPLE_LANGS):
        r = next(x for x in train_rows if x["decision"] == d and x["lang"] == lang)
        names = ", ".join(t["function"]["name"] for t in r["tools"])
        blocks.append(f"Example ({d}). Tools available there: {names}\nSituation: {r['messages'][1]['content']}\n"
                      f"Correct output:\n{render_calls(r['messages'][2]['tool_calls'])}")
    return rules + "\n\nExamples (tool names differ between robots; use only the tools listed for the current request):\n\n" \
        + "\n\n".join(blocks)


if __name__ == "__main__":
    rules_path, out, train = sys.argv[1:4]
    rows = [json.loads(l) for l in open(train, encoding="utf-8") if l.strip()]
    open(out, "w", encoding="utf-8").write(build_prompt(open(rules_path, encoding="utf-8").read().strip(), rows))
