"""Генератор спецификаций v3: разбиения, пулы сцен, точные квоты, варианты робота.

Разнообразие задаёт код; сцены (затравки) пишет учитель один раз (control/scenes.jsonl).
Правила разбиений — DESIGN §6.4: led и mobility в train недоступны никогда; сцены train и test не пересекаются;
test_ood_schema использует отложенные варианты робота.
"""
import json, random, sys
from collections import defaultdict
from catalog import (CATALOG, TRAIN_FAMILIES, HELDOUT_FAMILIES, TRAIN_EMBODIMENTS,
                     HELDOUT_EMBODIMENTS, render_tools)

SPLITS = ("train", "test_id", "test_ood_tool", "test_ood_schema")
PREFIX = {"train": "tr", "test_id": "ti", "test_ood_tool": "to", "test_ood_schema": "ts"}
DECISION_ORDER = ["call", "multi_call", "wait", "ask", "refuse"]
SHARE = {"call": 0.25, "multi_call": 0.25, "wait": 0.20, "ask": 0.15, "refuse": 0.15}
HELD = set(HELDOUT_FAMILIES)
NEED_KNOWN = {"memory", "reminder"}

NAMES = {
    "kk": [("p_aigerim", "Айгерим"), ("p_daniyar", "Данияр"), ("p_aruzhan", "Аружан"), ("p_nurlan", "Нұрлан"),
           ("p_madina", "Мадина"), ("p_yerlan", "Ерлан"), ("p_zhanar", "Жанар"), ("p_asel_b", "Әсел")],
    "ru": [("p_olga", "Ольга"), ("p_dmitry", "Дмитрий"), ("p_irina", "Ирина"), ("p_sergey", "Сергей"),
           ("p_anna", "Анна"), ("p_timur", "Тимур"), ("p_maria", "Мария"), ("p_alexey", "Алексей")],
    "en": [("p_john", "John"), ("p_emily", "Emily"), ("p_michael", "Michael"), ("p_sarah", "Sarah"),
           ("p_david", "David"), ("p_laura", "Laura"), ("p_james", "James"), ("p_kate", "Kate")],
}
NAME_IDS = {lg: {pid for pid, _ in v} for lg, v in NAMES.items()}
PLACES = ["university hallway", "office kitchen", "living room", "library", "hospital waiting room",
          "classroom", "shop entrance", "museum hall", "kindergarten playroom", "home office", "hotel lobby"]
AGES = ["child", "teenager", "adult", "elderly person"]
MOODS = ["neutral", "happy", "tired", "sad", "excited", "irritated", "calm"]
TIMES = ["morning", "midday", "afternoon", "evening", "late evening"]
POSITIONS = ["left", "center", "right"]


def needs_heldout(s):
    return bool(set(s["required_families"]) & HELD)


def assign_scene_pools(scenes, seed):
    """scene_id -> 'train'|'test'. ~80/20 по типам. call/multi_call/ask, которым нужны led/mobility, всегда в test."""
    rng = random.Random(seed)
    pools = {}
    by_dec = defaultdict(list)
    for s in scenes:
        by_dec[s["decision"]].append(s)
    for dec, group in by_dec.items():
        forced = [s for s in group if dec in ("call", "multi_call", "ask") and needs_heldout(s)]
        rest = [s for s in group if s not in forced]
        for s in forced:
            pools[s["scene_id"]] = "test"
        n_test = round(0.2 * len(rest))  # 20% остальных сцен сверх принудительных led/mobility
        rng.shuffle(rest)
        for i, s in enumerate(rest):
            pools[s["scene_id"]] = "test" if i < n_test else "train"
    return pools


def quotas(n):
    base = {d: int(n * SHARE[d]) for d in DECISION_ORDER}
    left = n - sum(base.values())
    for d in DECISION_ORDER:
        if left <= 0:
            break
        base[d] += 1
        left -= 1
    return base


def eligible(scenes, pools, split):
    """Сцены, из которых сплит может брать, по типам."""
    out = defaultdict(list)
    for s in scenes:
        pool = pools[s["scene_id"]]
        dec = s["decision"]
        if split == "train":
            ok = pool == "train"
        elif split == "test_ood_tool":
            ok = pool == "test" and (needs_heldout(s) if dec in ("call", "multi_call", "ask") else True)
        else:  # test_id, test_ood_schema: без led/mobility
            ok = pool == "test" and not needs_heldout(s)
        if ok:
            out[dec].append(s)
    return out


def pick_families(rng, scene, split):
    need, dec = list(scene["required_families"]), scene["decision"]
    allowed = list(TRAIN_FAMILIES) if split != "test_ood_tool" else list(CATALOG)
    k = rng.randint(2, 5)
    if dec == "refuse":
        chosen = set(rng.sample([f for f in allowed if f not in need], k))
    else:
        chosen = set(need) | set(rng.sample(allowed, k))
    if dec in ("wait", "ask", "refuse"):
        chosen.add("speech")
    chosen -= set(need) if dec == "refuse" else set()
    if split == "test_ood_tool" and not chosen & HELD:
        chosen.add(rng.choice([f for f in HELDOUT_FAMILIES if f not in need]))
    if split != "test_ood_tool":
        assert not chosen & HELD
    return [f for f in CATALOG if f in chosen]  # детерминированный порядок


def make_specs(scenes, split, n, seed, tag=""):
    assert split in SPLITS
    rng = random.Random(seed)
    pools = assign_scene_pools(scenes, 7)  # пулы общие для всех сплитов: seed фиксирован
    elig = eligible(scenes, pools, split)
    q = quotas(n)
    plan = []
    for d in DECISION_ORDER:
        pool = list(elig.get(d, []))
        if q[d] and not pool:
            raise ValueError(f"no scenes for {split}/{d}")
        rng.shuffle(pool)
        plan += [(d, pool[i % len(pool)]) for i in range(q[d])]  # по кругу: повторы ровные
    emb_list = HELDOUT_EMBODIMENTS if split == "test_ood_schema" else TRAIN_EMBODIMENTS
    off = rng.randrange(3)
    specs = []
    for i, (d, sc) in enumerate(plan):  # подряд идущие типы -> языки по кругу, баланс ±1
        lang = ["kk", "ru", "en"][(i + off) % 3]
        emb = emb_list[rng.randrange(len(emb_list))]
        fams = pick_families(rng, sc, split)
        tools, fam_map = render_tools(fams, emb)
        req = sc["required_families"]
        unknown = sc["person"] == "unknown" or (sc["person"] == "any" and rng.random() < 0.3)
        if d in ("call", "multi_call") and set(req) & NEED_KNOWN:
            unknown = False
        if unknown:
            person = {"id": None, "name": None, "known": False}
        else:
            pid, name = rng.choice(NAMES[lang])
            person = {"id": pid, "name": name, "known": True}
        specs.append({
            "id": "", "split": split, "lang": lang, "decision": d, "scene_id": sc["scene_id"],
            "scene_hint": sc["hint"], "required_families": req, "available_families": fams,
            "available_tools": [t["function"]["name"] for t in tools], "tools": tools, "tool_families": fam_map,
            "embodiment": emb, "person": person,
            "facets": {"place": rng.choice(PLACES), "age": rng.choice(AGES), "mood": rng.choice(MOODS),
                       "time_of_day": rng.choice(TIMES), "position": rng.choice(POSITIONS),
                       "people_in_view": rng.choice([1, 1, 1, 2, 3])},
        })
    rng.shuffle(specs)
    for i, s in enumerate(specs):
        s["id"] = f"{tag}{PREFIX[split]}-{i:04d}" if not tag else f"{tag}{PREFIX[split]}-{i:05d}"
    return specs


def make_fixed_specs(scenes, n, seed, tag=""):
    """База E2: всегда полный набор train-семейств одного робота (robot_v1), те же обучающие сцены и квоты.
    Отказ возможен только там, где нужного семейства нет в наборе, т.е. для сцен с led/mobility.
    call/multi_call/ask с led/mobility исключены (они только в test_ood_tool)."""
    rng = random.Random(seed)
    pools = assign_scene_pools(scenes, 7)
    elig = defaultdict(list)
    for s in scenes:
        if pools[s["scene_id"]] != "train":
            continue
        req = set(s["required_families"])
        if s["decision"] == "refuse":
            ok = bool(req) and req <= HELD
        else:
            ok = not (req & HELD)
        if ok:
            elig[s["decision"]].append(s)
    tools, fam_map = render_tools(list(TRAIN_FAMILIES), "robot_v1")
    plan = []
    for d, k in quotas(n).items():
        pool = list(elig.get(d, []))
        if k and not pool:
            raise ValueError(f"no scenes for fixed/{d}")
        rng.shuffle(pool)
        plan += [(d, pool[i % len(pool)]) for i in range(k)]
    specs = []
    for i, (d, sc) in enumerate(plan):
        lang = ["kk", "ru", "en"][i % 3]  # план идёт по типам подряд -> баланс языков по каждому типу
        req = sc["required_families"]
        unknown = sc["person"] == "unknown" or (sc["person"] == "any" and rng.random() < 0.3)
        if d in ("call", "multi_call") and set(req) & NEED_KNOWN:
            unknown = False
        if unknown:
            person = {"id": None, "name": None, "known": False}
        else:
            pid, name = rng.choice(NAMES[lang])
            person = {"id": pid, "name": name, "known": True}
        specs.append({
            "id": "", "split": "train_fixed", "lang": lang, "decision": d, "scene_id": sc["scene_id"],
            "scene_hint": sc["hint"], "required_families": req, "available_families": list(TRAIN_FAMILIES),
            "available_tools": [t["function"]["name"] for t in tools], "tools": tools, "tool_families": fam_map,
            "embodiment": "robot_v1", "person": person,
            "facets": {"place": rng.choice(PLACES), "age": rng.choice(AGES), "mood": rng.choice(MOODS),
                       "time_of_day": rng.choice(TIMES), "position": rng.choice(POSITIONS),
                       "people_in_view": rng.choice([1, 1, 1, 2, 3])},
        })
    rng.shuffle(specs)
    for i, s in enumerate(specs):
        s["id"] = f"{tag}fx-{i:05d}"
    return specs


def _sig(name, p):
    if "enum" in p:
        return "one of " + "|".join(map(str, p["enum"]))
    t = p.get("type", "any")
    if "minimum" in p or "maximum" in p:
        return f"{t}[{p.get('minimum', '')}..{p.get('maximum', '')}]"
    if "pattern" in p:
        return f"{t} pattern {p['pattern']}"
    return t


def teacher_view(spec):
    """Компактный вид спецификации для учителя: инструменты строкой вместо полных схем."""
    tools = []
    for t in spec["tools"]:
        f = t["function"]
        req = set(f["parameters"].get("required", []))
        args = ", ".join(f"{k}{'' if k in req else '?'}: {_sig(k, v)}" for k, v in f["parameters"]["properties"].items())
        tools.append(f"{f['name']}({args}) - {f['description']}")
    keep = ("id", "lang", "decision", "scene_hint", "required_families", "person", "facets")
    v = {k: spec[k] for k in keep}
    v["tools"] = tools
    return v


if __name__ == "__main__":
    from scenes import load_scenes
    split, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    tag = sys.argv[5] if len(sys.argv) > 5 else ""
    scenes_path = sys.argv[6] if len(sys.argv) > 6 else "control/scenes.jsonl"
    scenes = load_scenes(scenes_path)
    with open(out, "w", encoding="utf-8") as f:
        for s in make_specs(scenes, split, n, seed, tag):
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
