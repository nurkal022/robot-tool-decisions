"""Валидатор v3: схемы и семейства берутся из спецификации (tools, tool_families), не из глобального каталога."""
import json, re, sys, collections
import jsonschema

CYR = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")
KK_LETTERS = re.compile(r"[ӘәҒғҚқҢңӨөҰұҮүҺһІі]")
LAT = re.compile(r"[A-Za-z]")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
PERSON_KEYS = {"person_id", "who"}
SPEAK = "speak"
KK_WORDS = set("""мен сен сіз біз бұл және керек қазір иә жақсы рахмет сәлем кешіріңіз кешір болады болмайды
жоқ емес қайда қашан қалай неге мынау анау осы үшін бірақ
немесе болсын көмек сау амансыз сәлеметсіз қайырлы таң түн күн кеш ертең бүгін кеше өте көп аз тағы әрине
дұрыс қате маған саған оған бізге сізге менің сенің сіздің оның онда мұнда сонда әлі енді міне""".split())
INTENT_OK = {"call": {"inform", "social"}, "multi_call": {"inform", "social"},
             "wait": set(), "ask": {"clarify"}, "refuse": {"decline"}}


def script_ok(text, lang):
    if lang == "en":
        return bool(LAT.search(text)) and not CYR.search(text)
    return bool(CYR.search(text)) and not LAT.search(text) if lang in ("kk", "ru") else False


def lang_ok(text, lang):
    """kk: кириллица + (казахские буквы или частое казахское слово); ru: кириллица без казахских букв."""
    if lang == "en":
        return bool(LAT.search(text)) and not CYR.search(text)
    if not CYR.search(text):
        return False
    if lang == "kk":
        if KK_LETTERS.search(text):
            return True
        return any(w.lower() in KK_WORDS for w in WORD.findall(text))
    return not KK_LETTERS.search(text)  # ru


def check(spec, ex):
    errs = []
    calls = ex.get("tool_calls")
    if not isinstance(calls, list):
        return ["tool_calls not a list"]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in spec["tools"]}
    fam_of = spec["tool_families"]
    names, speaks = [], []
    for c in calls:
        if not isinstance(c, dict):
            errs.append(f"call is not an object: {str(c)[:40]}")
            names.append(None)
            continue
        n = c.get("name")
        names.append(n)
        args = c.get("arguments", {})
        if n not in schemas:
            errs.append(f"tool not available: {n}")
            continue
        if not isinstance(args, dict):
            errs.append(f"{n}: arguments not an object")
            continue
        try:
            jsonschema.validate(args, schemas[n])
        except jsonschema.ValidationError as e:
            errs.append(f"{n}: schema: {e.message[:80]}")
        if fam_of.get(n) == "speech":
            speaks.append(args)
            if args.get("lang") != spec["lang"]:
                errs.append(f"speak lang {args.get('lang')} != {spec['lang']}")
            t = args.get("text", "")
            if not isinstance(t, str) or not lang_ok(t, spec["lang"]):
                errs.append("speak text not in spec lang")
        else:
            for k, v in args.items():  # свободный текст (факт, напоминание): достаточно нужного алфавита
                sch = schemas[n]["properties"].get(k, {})
                if isinstance(v, str) and sch.get("minLength") and not sch.get("enum") and not script_ok(v, spec["lang"]):
                    errs.append(f"{n}.{k} text not in spec lang script")
        for k in PERSON_KEYS & set(args):
            if args[k] != spec["person"]["id"]:
                errs.append(f"invented person_id {args[k]} ({k})")
    d = spec["decision"]
    ok_names = [n for n in names if isinstance(n, str)]
    is_speak = lambda n: fam_of.get(n) == "speech"
    core = [n for n in ok_names if not is_speak(n)]
    n_speak = len(ok_names) - len(core)
    if d == "call":
        if spec["required_families"] == ["speech"]:
            ok = len(names) == 1 and n_speak == 1
        else:
            ok = len(core) == 1 and n_speak <= 1 and len(names) == len(ok_names)
        if not ok:
            errs.append(f"call expects one action (+ optional speak), got {names}")
    if d == "multi_call" and len(calls) < 2:
        errs.append(f"multi_call expects >=2, got {len(calls)}")
    if d in ("ask", "refuse") and not (len(names) == 1 and n_speak == 1):
        errs.append(f"{d} expects exactly one speak, got {names}")
    if d == "wait" and calls:
        errs.append(f"wait expects [], got {names}")
    if d in ("call", "multi_call"):
        used = {fam_of[n] for n in ok_names if n in fam_of}
        missing = set(spec["required_families"]) - used
        if missing:
            errs.append(f"required families not used: {sorted(missing)}")
    if d == "refuse" and set(spec["required_families"]) & set(fam_of.values()):
        errs.append("refuse spec contradicts: required family is available")
    for a in speaks:  # intent обязателен и должен соответствовать типу
        it = a.get("intent")
        if it is None:
            errs.append("speak intent missing")
        elif it not in INTENT_OK[d]:
            errs.append(f"speak intent '{it}' not allowed for {d}")
    s = ex.get("situation")
    if not isinstance(s, dict):
        errs.append("situation missing")
        s = {}
    sp = (s.get("audio") or {}).get("speech") if isinstance(s.get("audio") or {}, dict) else None
    if sp and not lang_ok(sp, spec["lang"]):
        errs.append("utterance not in spec lang")
    sperson = s.get("person")
    if isinstance(sperson, dict) and sperson.get("id") != spec["person"]["id"]:
        errs.append(f"situation person id {sperson.get('id')} != spec {spec['person']['id']}")
    return errs


def validate_file(specs_path, ex_path):
    specs = {}
    for l in open(specs_path, encoding="utf-8"):
        if l.strip():
            s = json.loads(l)
            specs[s["id"]] = s
    exs, bad_json = [], 0
    for l in open(ex_path, encoding="utf-8"):
        if not l.strip():
            continue
        try:
            e = json.loads(l)
            if not isinstance(e, dict):
                raise ValueError
            exs.append(e)
        except (json.JSONDecodeError, ValueError):
            bad_json += 1
    failed, unknown, seen = {}, [], set()
    for ex in exs:
        i = ex.get("id")
        if i not in specs:
            unknown.append(i)
            continue
        if i in seen:
            failed.setdefault(i, []).append("duplicate id")
            continue
        seen.add(i)
        try:
            e = check(specs[i], ex)
        except Exception as exc:  # плохая форма данных не должна ронять отчёт
            e = [f"check crashed: {type(exc).__name__}: {exc}"]
        if e:
            failed[i] = e
    missing = [i for i in specs if i not in seen]
    return {"passed": len(seen) - len(failed), "failed": failed, "missing": missing, "unknown": unknown,
            "bad_json": bad_json, "total_specs": len(specs), "specs": specs}


def main(specs_path, ex_path):
    r = validate_file(specs_path, ex_path)
    print(f"specs: {r['total_specs']}  passed: {r['passed']}  failed: {len(r['failed'])}  "
          f"missing: {len(r['missing'])}  unknown: {len(r['unknown'])}  bad json lines: {r['bad_json']}")
    by = collections.defaultdict(lambda: [0, 0])
    for i, s in r["specs"].items():
        if i in r["missing"]:
            continue
        by[("dec", s["decision"])][i in r["failed"]] += 1
        by[("lang", s["lang"])][i in r["failed"]] += 1
    for k in sorted(by):
        print(f"  {k[0]} {k[1]}: ok {by[k][0]} fail {by[k][1]}")
    for i, e in r["failed"].items():
        print(" FAIL", i, e)
    if r["missing"]:
        print(" MISSING", r["missing"][:20])
    if r["unknown"]:
        print(" UNKNOWN", r["unknown"][:20])
    bad = r["failed"] or r["missing"] or r["unknown"] or r["bad_json"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
