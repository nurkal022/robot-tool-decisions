"""Каталог устройств робота для пробы. Семейство -> список инструментов (OpenAI tools format).

Диапазоны головы, жесты и эмоции взяты из src/robo_agency/schema.py прототипа.
Остальные семейства — правдоподобные расширения.
"""

INTENTS = ["inform", "social", "clarify", "decline"]
EMOTIONS = ["neutral", "happy", "sad", "angry", "surprise", "fear", "disgust"]


def fn(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required,
                       "additionalProperties": False}}}


CATALOG = {
    "head": [
        fn("look_at", "Turn the robot head. pan: left(-)/right(+), tilt: down(-)/up(+), degrees.",
           {"pan": {"type": "integer", "minimum": -90, "maximum": 90},
            "tilt": {"type": "integer", "minimum": -30, "maximum": 30}}, ["pan", "tilt"]),
        fn("head_gesture", "Perform a head gesture.",
           {"gesture": {"type": "string", "enum": ["nod", "shake", "scan", "turn_to_speaker"]}}, ["gesture"]),
    ],
    "speech": [
        fn("speak", "Say a phrase aloud with the TTS voice.",
           {"text": {"type": "string", "minLength": 1},
            "lang": {"type": "string", "enum": ["kk", "ru", "en"]},
            "style": {"type": "string", "enum": ["neutral", "warm", "excited", "calm"]},
            "intent": {"type": "string", "enum": INTENTS}}, ["text", "lang", "intent"]),
    ],
    "sound": [
        fn("play_sound", "Play a short sound from the library.",
           {"name": {"type": "string", "enum": ["chime", "alert", "applause", "laugh", "notification", "lullaby"]}}, ["name"]),
        fn("set_volume", "Set speaker volume.",
           {"level": {"type": "integer", "minimum": 0, "maximum": 100}}, ["level"]),
    ],
    "display": [
        fn("show_emotion", "Show a facial expression on the face screen.",
           {"emotion": {"type": "string", "enum": EMOTIONS},
            "intensity": {"type": "number", "minimum": 0, "maximum": 1},
            "duration_sec": {"type": "number", "minimum": 0.5, "maximum": 10}}, ["emotion"]),
    ],
    "led": [
        fn("set_led", "Set the chest LED ring.",
           {"color": {"type": "string", "enum": ["white", "red", "green", "blue", "yellow", "purple", "off"]},
            "pattern": {"type": "string", "enum": ["solid", "blink", "pulse"]}}, ["color"]),
    ],
    "arms": [
        fn("move_arm", "Move one arm. shoulder: down(-90)..up(90), elbow: 0 straight..120 bent.",
           {"side": {"type": "string", "enum": ["left", "right"]},
            "shoulder": {"type": "integer", "minimum": -90, "maximum": 90},
            "elbow": {"type": "integer", "minimum": 0, "maximum": 120}}, ["side", "shoulder"]),
        fn("wave", "Wave hello or goodbye with one arm.",
           {"side": {"type": "string", "enum": ["left", "right"]}}, ["side"]),
    ],
    "memory": [
        fn("remember", "Store a fact about a known person.",
           {"person_id": {"type": "string"}, "fact": {"type": "string", "minLength": 1}}, ["person_id", "fact"]),
        fn("recall", "Retrieve stored facts about a person.",
           {"person_id": {"type": "string"}, "query": {"type": "string"}}, ["person_id"]),
    ],
    "reminder": [
        fn("set_reminder", "Schedule a spoken reminder for a person.",
           {"person_id": {"type": "string"},
            "time": {"type": "string", "pattern": "^([01]\\d|2[0-3]):[0-5]\\d$"},
            "text": {"type": "string", "minLength": 1}}, ["person_id", "time", "text"]),
    ],
    "camera": [
        fn("take_photo", "Take a photo with the head camera.",
           {"countdown_sec": {"type": "integer", "minimum": 0, "maximum": 10}}, []),
        fn("track_person", "Keep the head pointed at a person while they move.",
           {"person_id": {"type": "string"}}, ["person_id"]),
    ],
    "mobility": [
        fn("move_base", "Drive the wheeled base.",
           {"direction": {"type": "string", "enum": ["forward", "backward", "turn_left", "turn_right"]},
            "distance_m": {"type": "number", "minimum": 0.1, "maximum": 2.0}}, ["direction", "distance_m"]),
    ],
}

TOOL_FAMILY = {t["function"]["name"]: fam for fam, tools in CATALOG.items() for t in tools}

HELDOUT_FAMILIES = ["led", "mobility"]
TRAIN_FAMILIES = [f for f in CATALOG if f not in HELDOUT_FAMILIES]
TRAIN_EMBODIMENTS = ["robot_v1", "robot_v2", "robot_v3"]
HELDOUT_EMBODIMENTS = ["robot_v4", "robot_v5"]

# Варианты робота — данные. rename: функция -> новое имя; params: функция -> {старый параметр: новый};
# override: функция -> {старый параметр: поля схемы, которые заменяются}; desc: функция -> новое описание.
# `speak` во всех вариантах не переименовывается (по нему код читает тип решения).
EMBODIMENTS = {
    "robot_v1": {},
    "robot_v2": {
        "rename": {"look_at": "turn_head", "wave": "wave_arm", "take_photo": "capture_photo"},
        "params": {"turn_head": {"pan": "pan", "tilt": "tilt"}, "set_volume": {"level": "volume"},
                   "show_emotion": {"duration_sec": "seconds"}},
        "override": {"look_at": {"pan": {"minimum": -80, "maximum": 80}, "tilt": {"minimum": -25, "maximum": 25}},
                     "set_volume": {"level": {"minimum": 0, "maximum": 10}},
                     "move_arm": {"elbow": {"maximum": 100}}},
        "desc": {"look_at": "Turn the robot head. pan: left(-)/right(+), tilt: down(-)/up(+), degrees.",
                 "set_volume": "Set speaker volume on a 0-10 scale.",
                 "move_arm": "Move one arm. shoulder: down(-90)..up(90), elbow: 0 straight..100 bent."},
    },
    "robot_v3": {
        "rename": {"head_gesture": "head_motion", "play_sound": "play_effect", "set_reminder": "add_reminder"},
        "params": {"play_effect": {"name": "sound"}, "add_reminder": {"text": "message"},
                   "remember": {"fact": "note"}},
        "override": {"look_at": {"pan": {"minimum": -70, "maximum": 70}, "tilt": {"minimum": -20, "maximum": 20}},
                     "play_sound": {"name": {"enum": ["chime", "alert", "applause", "laugh", "notification", "lullaby", "beep"]}},
                     "show_emotion": {"intensity": {"minimum": 0, "maximum": 1}, "duration_sec": {"maximum": 6}}},
    },
    "robot_v4": {
        "rename": {"look_at": "rotate_head", "head_gesture": "head_action", "show_emotion": "set_expression",
                   "move_arm": "set_arm_pose", "take_photo": "shoot", "recall": "lookup_memory"},
        "params": {"rotate_head": {"pan": "yaw", "tilt": "pitch"},
                   "set_expression": {"emotion": "mood", "duration_sec": "hold_sec"},
                   "set_arm_pose": {"side": "arm", "shoulder": "lift", "elbow": "bend"},
                   "shoot": {"countdown_sec": "delay_sec"}, "lookup_memory": {"query": "topic"}},
        "override": {"look_at": {"pan": {"minimum": -60, "maximum": 60}, "tilt": {"minimum": -20, "maximum": 20}},
                     "head_gesture": {"gesture": {"enum": ["nod", "shake", "scan", "turn_to_speaker", "tilt"]}},
                     "move_arm": {"side": {"enum": ["left", "right"]}, "shoulder": {"minimum": -45, "maximum": 135},
                                  "elbow": {"maximum": 90}},
                     "show_emotion": {"emotion": {"enum": ["neutral", "happy", "sad", "surprise", "fear"]}}},
        "desc": {"move_arm": "Set an arm pose. lift: -45 (down)..135 (overhead), bend: 0 straight..90 bent.",
                 "look_at": "Rotate the head. yaw: left(-)/right(+), pitch: down(-)/up(+), degrees."},
    },
    "robot_v5": {
        "rename": {"look_at": "aim_head", "head_gesture": "gesture_head", "speak": "speak", "play_sound": "emit_sound",
                   "set_volume": "adjust_volume", "wave": "greet_wave", "remember": "store_fact",
                   "set_reminder": "schedule_reminder", "track_person": "follow_person"},
        "params": {"aim_head": {"pan": "horizontal", "tilt": "vertical"}, "emit_sound": {"name": "clip"},
                   "adjust_volume": {"level": "percent"}, "greet_wave": {"side": "hand"},
                   "store_fact": {"person_id": "who", "fact": "content"},
                   "schedule_reminder": {"person_id": "who", "time": "at", "text": "content"},
                   "follow_person": {"person_id": "who"}},
        "override": {"look_at": {"pan": {"minimum": -45, "maximum": 45}, "tilt": {"minimum": -15, "maximum": 15}},
                     "wave": {"side": {"enum": ["left", "right"]}},
                     "set_volume": {"level": {"minimum": 10, "maximum": 90}},
                     "play_sound": {"name": {"enum": ["chime", "alert", "applause", "notification"]}}},
        "desc": {"look_at": "Aim the head. horizontal: left(-)/right(+), vertical: down(-)/up(+), degrees."},
    },
}


def _apply(tool, spec):
    """Применить описание варианта к копии инструмента."""
    import copy
    t = copy.deepcopy(tool)
    f = t["function"]
    old = f["name"]
    props = f["parameters"]["properties"]
    for p, upd in spec.get("override", {}).get(old, {}).items():
        props[p].update(copy.deepcopy(upd))
    if old in spec.get("desc", {}):
        f["description"] = spec["desc"][old]
    new = spec.get("rename", {}).get(old, old)
    ren = spec.get("params", {}).get(new, {})
    if ren:
        f["parameters"]["properties"] = {ren.get(k, k): v for k, v in props.items()}
        f["parameters"]["required"] = [ren.get(k, k) for k in f["parameters"]["required"]]
    f["name"] = new
    return t


def render_tools(families, embodiment):
    """Схемы инструментов (OpenAI tools) для семейств в данном варианте робота + карта имя -> семейство."""
    spec = EMBODIMENTS[embodiment]
    tools, fam = [], {}
    for f in families:
        for t in CATALOG[f]:
            r = _apply(t, spec)
            tools.append(r)
            fam[r["function"]["name"]] = f
    return tools, fam
