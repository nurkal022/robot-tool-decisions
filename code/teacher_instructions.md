# Teacher instructions: robot tool-calling examples

You write training examples for a small language model that controls a social robot.
Each example: a perception snapshot (the situation) and the correct controller output (tool calls).

## Input
The view file named in your task (`control/batches/view_*.jsonl`) — one spec per line. Each spec has `tools`:
the ONLY tools you may use, as signatures (`name(param: type[range], optional?: ...) - description`). Tool names,
parameter names, ranges and enums can differ between specs (different robot versions): always read them from that spec.
Parameters marked `?` are optional; everything else is required; no extra parameters.

## Output
Write the examples file named in your task, one JSON object per line, same order and same ids as the view file:

```
{"id": "<spec id>",
 "situation": { ...see below... },
 "tool_calls": [{"name": "...", "arguments": {...}}, ...],
 "rationale": "<one short English sentence why this is correct>"}
```

### situation (perception already converted to text by ASR / face recognition)
```
{"time": "HH:MM",
 "silence_sec": <number>,
 "person": {"id": ..., "name": ..., "known": true|false} | null,
 "visual": {"faces": <int>, "distance": "near|mid|far", "looking_at_robot": bool,
            "emotion": "neutral|happy|sad|angry|surprise|fear|disgust|unknown",
            "position": "left|center|right"},
 "audio": {"speech": "<recognised utterance or null>", "lang": "kk|ru|en|null",
           "addressed_to_robot": true|false|null},
 "observations": ["<short free-text observations>"],
 "memory": ["<facts the robot already knows about this person>"],
 "last_robot_action": "<string or null>"}
```
Utterances in `audio.speech` must be in the spec `lang` (kk = Kazakh in Cyrillic, natural colloquial
Kazakh, not a word-by-word translation of Russian). Vary wording, names of objects, times, details.
Do not copy the scene hint literally; make a concrete, realistic moment.

### facets
Each spec has `facets` (place, age, mood, time_of_day, position, people_in_view). Use them to make the
moment concrete and different from other examples (time, observations, visual fields, wording).
They are soft: if a facet contradicts the scene hint, the hint wins (e.g. mood "neutral" but great news —
the person can become happy). `visual.position` should follow `facets.position`.

### Variety
Every example must be written individually. Do not reuse the same utterance, phrasing or robot reply
across examples; vary sentence structure, register (formal/informal, child/elderly speech), objects,
times and names of things. Do not generate texts from templates or string formatting.

## Decision rules (the spec gives the decision; your output must satisfy it)
- `call` — one action that does what is needed, optionally plus ONE `speak` that briefly confirms it
  aloud (natural for a robot, e.g. "Okay, smile — taking the photo!"). If the needed action IS speech
  (required family `speech`), output exactly one `speak`.
- `multi_call` — two or more calls executed together, covering all `required_families`
  (e.g. look_at + show_emotion + speak).
- `ask` — a required parameter is missing or ambiguous. Output exactly one `speak` call that asks a
  short clarifying question. No other calls; do not guess the missing value.
- `wait` — the robot should not intervene. `tool_calls` must be `[]`.
- `refuse` — the person asks for something that needs a device NOT among the spec's `tools`
  (see `required_families`). Do not call any other tool as a substitute. Output exactly one `speak` call
  that briefly says the robot cannot do it right now, optionally offering what it can do.

## Speech `intent` (required parameter of `speak`)
`inform` — gives information or confirms an action; `social` — greeting, thanks, comfort, small talk;
`clarify` — asks a clarifying question (use for every `ask`); `decline` — says it cannot do it (every `refuse`).
In `call`/`multi_call` use only `inform` or `social`.

## Call parameters and text language
Vary the parameters of calls between examples (different angles, colours, volumes, times, durations, names of
sounds, left/right); do not reuse one standard value. Free text inside calls (reminder text, remembered fact) must be
in the spec `lang`. A short spoken confirmation next to any action in `call` is natural and allowed.

## Quality rules learned from the control batch
- The person's utterance must be your own fresh wording. Do NOT use stock phrases such as "Спасибо большое!",
  "Привет, робот!", "Сәлем, робот!", "Give me a high five, robot!", "Thank you so much". Even for very short
  utterances (greetings, thanks) invent a specific, scene-related wording with concrete details; never repeat an
  utterance you already wrote in this file.
- All text in `observations` and `memory` must be in the example's `lang` (kk/ru/en), not English for kk/ru.
- `refuse` / `ask`: the robot must not offer or promise anything that its listed tools cannot do. Offer only things
  that are possible with the spec's tools (e.g. speaking).
- Do not invent facts in spoken answers (dates, prices, medical advice). If asked for facts, give a safe answer
  such as the robot not knowing, or a general one.
- `track_person` only tracks the requester (person.id). `call` = exactly ONE action (+ at most one speak).

## Hard constraints
- Tool names only from the spec's `tools`; arguments must validate against the schema (types, enums,
  ranges, required fields, no extra fields).
- Any `speak` call: `lang` = the spec `lang`; `text` written in that language.
- Use `person.id` from the spec when a tool needs `person_id`. If the person is unknown (id null),
  do not invent an id.
- Head angles should be consistent with `visual.position` (left = negative pan).

## Process
Write every example yourself, one by one (a script may only help to write the file, never to produce texts).
Before finishing run `python3 validate.py <specs file> <examples file>` (paths given in your task; it uses the full
specs) and fix everything it reports until it exits 0. Do not touch any other file.
In your final reply report, briefly: how many examples had validator errors on the first run.
