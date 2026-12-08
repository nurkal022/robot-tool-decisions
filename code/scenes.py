"""Затравки сцен: загрузка и проверка."""
import json
from catalog import CATALOG

DECISIONS = {"call", "multi_call", "ask", "wait", "refuse"}
PERSONS = {"known", "unknown", "any"}
MEMORY_FAMILIES = {"memory", "reminder"}


def load_scenes(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def check_scenes(scenes):
    errs, seen = [], set()
    for s in scenes:
        sid = s.get("scene_id")
        if not sid or sid in seen:
            errs.append(f"{sid}: missing or duplicate scene_id")
        seen.add(sid)
        d, req = s.get("decision"), s.get("required_families")
        if d not in DECISIONS:
            errs.append(f"{sid}: bad decision {d}")
        if s.get("person") not in PERSONS:
            errs.append(f"{sid}: bad person {s.get('person')}")
        if not isinstance(s.get("hint"), str) or not s["hint"].strip():
            errs.append(f"{sid}: empty hint")
        if not isinstance(req, list):
            errs.append(f"{sid}: required_families not a list")
            continue
        for f in req:
            if f not in CATALOG:
                errs.append(f"{sid}: unknown family {f}")
        if d == "wait" and req:
            errs.append(f"{sid}: wait must have no required_families")
        if d in ("call", "multi_call", "ask", "refuse") and not req:
            errs.append(f"{sid}: {d} needs required_families")
        if d == "refuse" and "speech" in req:
            errs.append(f"{sid}: refuse cannot require speech")
        if d == "multi_call" and len(req) < 2:
            errs.append(f"{sid}: multi_call needs >=2 families")
        if d in ("call", "multi_call") and s.get("person") == "unknown" and set(req) & MEMORY_FAMILIES:
            errs.append(f"{sid}: unknown person cannot need memory/reminder in {d}")
    return errs
