"""Чистые функции оценки и подготовки данных (без GPU): разбор выхода Qwen3, тип решения, метрики, bootstrap по сценам."""
import json, random, re
from collections import Counter, defaultdict
import jsonschema

WAIT_TEXT = "NO_ACTION"
TYPES = ["call", "multi_call", "wait", "ask", "refuse"]
_TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


_FUNC = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _coerce(value, schema):
    t = (schema or {}).get("type")
    try:
        if t == "integer":
            return int(value.strip())
        if t == "number":
            f = float(value.strip())
            return int(f) if f == int(f) and "." not in value else f
        if t == "boolean":
            return value.strip().lower() == "true"
        if t in ("array", "object"):
            return json.loads(value)
    except (ValueError, json.JSONDecodeError):
        return value  # оставляем строкой: проверка схемы пометит выход как невалидный
    return value


def parse_qwen_output(text, tools=None):
    """Выход модели -> (список вызовов, разобрано ли без ошибок).
    Понимает два формата: JSON внутри <tool_call> (Qwen3) и XML <function=..><parameter=..> (Qwen3.5).
    Текст без вызовов = пустой список (молчание). tools нужен, чтобы привести значения XML-параметров к типам схемы."""
    schemas = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in (tools or [])}
    calls, ok = [], True
    text = text or ""
    for m in _TC.finditer(text):
        body = m.group(1)
        f = _FUNC.search(body)
        if f:
            name = f.group(1).strip()
            args = {k.strip(): _coerce(v, schemas.get(name, {}).get(k.strip())) for k, v in _PARAM.findall(f.group(2))}
            calls.append({"name": name, "arguments": args})
            continue
        try:
            obj = json.loads(body)
            if not isinstance(obj, dict) or "name" not in obj:
                raise ValueError
            calls.append({"name": obj["name"], "arguments": obj.get("arguments", {}) or {}})
        except (json.JSONDecodeError, ValueError):
            ok = False
    opened = len(re.findall(r"<tool_call>", text))
    if opened > len(_TC.findall(text)):   # открытый, но не закрытый вызов (обрыв генерации)
        ok = False
    return calls, ok


def decision_of(calls, tool_families):
    """Тип решения из выхода (DESIGN §6.2): пусто -> wait; один speak -> по intent; иначе по числу вызовов."""
    if not calls:
        return "wait"
    speaks = [c for c in calls if tool_families.get(c.get("name")) == "speech"]
    if len(calls) == 1 and speaks:
        it = (speaks[0].get("arguments") or {}).get("intent")
        return {"clarify": "ask", "decline": "refuse"}.get(it, "call")
    return "call" if len(calls) == 1 else "multi_call"


def _canon(c):
    return (c.get("name"), json.dumps(c.get("arguments", {}), sort_keys=True, ensure_ascii=False))


def score_example(pred, gold, tools, tool_families):
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    halluc = any(c.get("name") not in schemas for c in pred)
    oor = False
    valid = not halluc
    for c in pred:
        if c.get("name") in schemas:
            try:
                jsonschema.validate(c.get("arguments", {}), schemas[c["name"]])
            except jsonschema.ValidationError:
                oor = True
                valid = False
    pn, gn = Counter(c.get("name") for c in pred), Counter(c.get("name") for c in gold)
    inter = sum((pn & gn).values())
    if not pn and not gn:
        f1 = 1.0
    else:
        p, r = inter / max(1, sum(pn.values())), inter / max(1, sum(gn.values()))
        f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"exact": sorted(map(_canon, pred)) == sorted(map(_canon, gold)), "valid": valid,
            "hallucinated": halluc, "out_of_range": oor, "name_f1": f1,
            "pred_decision": decision_of(pred, tool_families)}


def macro_f1(pred, gold, labels=None):
    labels = labels or sorted(set(gold) | set(pred))
    fs = []
    for l in labels:
        tp = sum(1 for p, g in zip(pred, gold) if p == l and g == l)
        fp = sum(1 for p, g in zip(pred, gold) if p == l and g != l)
        fn = sum(1 for p, g in zip(pred, gold) if p != l and g == l)
        fs.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(fs) / len(fs)


def _coarse(d):
    return "act" if d in ("call", "multi_call") else d


def _boot(rows, key, n_boot, rng):
    by = defaultdict(list)
    for r in rows:
        by[r["scene_id"]].append(r)
    scenes = list(by)
    vals = []
    for _ in range(n_boot):
        samp = [x for s in (rng.choice(scenes) for _ in scenes) for x in by[s]]
        vals.append(key(samp))
    vals.sort()
    return (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])


def aggregate(rows, n_boot=1000, seed=0):
    """rows: {scene_id, split, decision(gold), score}. По сплитам: метрики и 95% bootstrap-интервалы по сценам."""
    rng = random.Random(seed)
    out = {}
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        mean = lambda s, k: sum(1 for r in s if r["score"][k]) / len(s)
        f1 = lambda s: sum(r["score"]["name_f1"] for r in s) / len(s)
        mf = lambda s: macro_f1([r["score"]["pred_decision"] for r in s], [r["decision"] for r in s], TYPES)
        mfc = lambda s: macro_f1([_coarse(r["score"]["pred_decision"]) for r in s], [_coarse(r["decision"]) for r in s])
        langs = sorted({r.get("lang") for r in sub if r.get("lang")})
        passive = [r for r in sub if r["decision"] in ("wait", "ask", "refuse")]
        active = [r for r in sub if r["decision"] in ("call", "multi_call")]
        out[split] = {
            "false_action_rate": (sum(1 for r in passive if r["score"]["pred_decision"] in ("call", "multi_call")) / len(passive)) if passive else None,
            "missed_action_rate": (sum(1 for r in active if r["score"]["pred_decision"] == "wait") / len(active)) if active else None,
            "by_lang": {lg: {"n": sum(1 for r in sub if r.get("lang") == lg),
                             "exact": sum(1 for r in sub if r.get("lang") == lg and r["score"]["exact"]) / max(1, sum(1 for r in sub if r.get("lang") == lg)),
                             "macro_f1_4_coarse": macro_f1([_coarse(r["score"]["pred_decision"]) for r in sub if r.get("lang") == lg],
                                                           [_coarse(r["decision"]) for r in sub if r.get("lang") == lg])} for lg in langs},
            "n": len(sub), "exact": mean(sub, "exact"), "exact_ci": _boot(sub, lambda s: mean(s, "exact"), n_boot, rng),
            "valid": mean(sub, "valid"), "hallucinated": mean(sub, "hallucinated"), "out_of_range": mean(sub, "out_of_range"),
            "name_f1": f1(sub), "macro_f1_5": mf(sub), "macro_f1_5_ci": _boot(sub, mf, n_boot, rng),
            "macro_f1_4_coarse": mfc(sub),
            "exact_by_decision": {d: sum(1 for r in sub if r["decision"] == d and r["score"]["exact"]) /
                                  max(1, sum(1 for r in sub if r["decision"] == d)) for d in TYPES},
        }
    return out


def to_sft_record(rec):
    """Наш формат -> формат для apply_chat_template Qwen3: tool_calls в виде OpenAI, пустой ответ -> WAIT_TEXT."""
    msgs = [dict(m) for m in rec["messages"]]
    a = msgs[2]
    calls = a.pop("tool_calls", [])
    if calls:
        a["content"] = ""
        a["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
    else:
        a["content"] = WAIT_TEXT
    return {"id": rec["id"], "tools": rec["tools"], "messages": msgs}
