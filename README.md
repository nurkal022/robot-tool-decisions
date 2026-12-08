# When Should a Social Robot Act? Tool-Calling Data with Waiting, Clarification and Refusal

Data, code and model outputs for the paper *"Teaching a Small Language Model When a Social Robot Should Act: Tool Calling with Waiting, Clarification and Refusal"*.

Each example gives a robot controller a snapshot of the situation (time, person, vision, recognised speech, memory) and the list of tools that this robot has right now. The correct output is one of five behaviours:

| Behaviour | Output |
|---|---|
| `call` | one tool call |
| `multi_call` | several tool calls (for example, an action and a spoken confirmation) |
| `wait` | no call: the robot stays silent |
| `ask` | `speak` with `intent="clarify"` |
| `refuse` | `speak` with `intent="decline"` (for example, the needed device is not available) |

Situations are in Kazakh, Russian and English.

## Contents

```
data/          datasets and human labels
code/          generation, training, evaluation and analysis scripts
predictions/   raw model outputs and metrics for every run reported in the paper
```

### data/

| File | Items | What it is |
|---|---|---|
| `train.jsonl` | 4,994 | training set (randomised tool sets and robot variants) |
| `train_fixed_toolset.jsonl` | 3,600 | training set with a fixed tool set (experiment E2) |
| `test_id.jsonl` | 667 | new scenes, familiar devices |
| `test_ood_tool.jsonl` | 667 | the held-out device families (LED ring, mobile base) are available |
| `test_ood_schema.jsonl` | 666 | held-out robot variants (renamed tools and parameters, other ranges) |
| `human_written_test.jsonl` | 60 | situations written by a person without AI assistance (21 kk, 19 ru, 20 en) |
| `human_labels_test.jsonl` | 300 | two annotators' labels for test items; `agreed` is set where they match (295) |
| `human_labels_written.jsonl` | 60 | the author's and a second annotator's labels for the human-written situations (58 agreed) |
| `tool_catalog.json` | 15 tools | the tool catalogue (10 device families, 5 robot variants) |

The training and test sets are balanced over the five behaviours and the three languages. Annotator labels use the same five behaviour names; `generation_label` is the behaviour the generator was asked to write.

Record format (one JSON object per line):

```json
{"id": "w1-ti-00000", "lang": "ru", "decision": "multi_call", "embodiment": "robot_v1", "split": "test_id",
 "tools": [ OpenAI-style function schemas available in this example ],
 "messages": [
   {"role": "system", "content": "You are the controller of a social robot. ..."},
   {"role": "user", "content": "{\"time\": \"12:40\", \"person\": {...}, \"visual\": {...}, \"audio\": {\"speech\": \"...\", \"addressed_to_robot\": true}, \"memory\": [...]}"},
   {"role": "assistant", "tool_calls": [{"name": "set_reminder", "arguments": {...}}, {"name": "speak", "arguments": {...}}]}
 ],
 "meta": {"scene_id": "...", "required_families": ["reminder"], "facets": {...}, "teacher": "claude-sonnet", "rationale": "..."}}
```

An empty `tool_calls` list means the robot should not act. `human_written_test.jsonl` has no reference tool calls: the label is `decision` (the behaviour type), and `meta` holds the author's description of the expected answer in Russian and the pair id for minimal pairs.

### code/

Run every script from the release root, for example `python3 code/gold_eval.py`.

| Step | Files |
|---|---|
| Data generation | `catalog.py` (tools and robot variants), `scenes.py`, `make_specs.py` (which tools, behaviour and language each example gets), `teacher_instructions.md` and `scene_instructions.md` (instructions given to the teacher model), `validate.py` (schema and rule checks), `assemble.py` (final format) |
| Training | `prep_sft.py` (chat format; empty output becomes `NO_ACTION`), `train_lora.py` (LoRA r=32, 2 epochs, Unsloth), `qwen3_5_chat_template.jinja` |
| Evaluation | `run_eval.py`, `evalkit.py` (output parsing, behaviour type, metrics), `prompted.py` with `prompt_rules.txt` and `prompt_rules_fewshot.txt` (prompted baselines), `make_variants.py` (inputs without the cue fields) |
| All runs | `run_experiments.sh` (the commands behind every file in `predictions/`) |
| Numbers in the paper | `teacher_metrics.py`, `gold_eval.py` (against human labels), `human_written_eval.py`, `kazakh_eval.py`, `review_checks.py`, `noaddr.py`, `nocue.py`, `nocue3.py`, `paper_tables.py` |

The generation scripts are included to document the procedure; they were run in the authors' working folder, and their file paths refer to it. Comments in some scripts are in Russian.

### predictions/

For each run, `<run>.preds.jsonl` has the raw model output for every test item, and `<run>.json` has the metrics. Run names: `e1_*` base vs fine-tuned (2B, 4B, 9B; prompted baselines), `e2_*` randomised vs fixed tool sets, `e3_*` without wait/ask/refuse examples, `e5_*` with vs without Kazakh, `e8_*` training-set size, `e9_*`, `e10_*`, `noaddr_*`, `nocue_*` without cue fields, `h60_*` human-written situations. The summary files (`gold_eval.json`, `human60.json`, `e5.json`, `e2_diff.json`, `summary_table.json`, ...) are produced by the analysis scripts.

## Reproducing the numbers

No GPU is needed to recompute the reported metrics from the saved outputs:

```bash
pip install -r requirements.txt
python3 code/teacher_metrics.py      # against generation labels -> predictions/summary_table.json, e2_diff.json
python3 code/gold_eval.py            # against human labels -> predictions/gold_eval.json
python3 code/human_written_eval.py   # 60 human-written situations -> predictions/human60.json
python3 code/kazakh_eval.py          # E5 -> predictions/e5.json
python3 code/paper_tables.py         # summary printed to the console
```

Training and model evaluation need a GPU (16 GB or more; the 9B model is trained with a 4-bit base) and `unsloth`, `transformers`, `trl`, `peft` and `torch`. See `code/run_experiments.sh`. Base models: `Qwen/Qwen3.5-2B`, `Qwen3.5-4B` and `Qwen3.5-9B` (loaded through Unsloth).

## How the data was made

Scenes, situations and reference outputs were written by Claude Sonnet (Anthropic) acting as a teacher model, following `code/teacher_instructions.md`. Which tools, robot variant, behaviour and language each example gets was set by code (`make_specs.py`). Every example was checked by `validate.py`: tool names, argument schemas and ranges, and the rules for each behaviour. Test labels were then checked by two human annotators (Cohen's κ = 0.98 between them). The 60 human-written situations were written by a member of the research group without AI assistance. Names of people in the situations are fictional.

## Licence

Data (`data/`, `predictions/`): CC BY 4.0. Code (`code/`): MIT. See `LICENSE`.

## Citation

If you use this data, please cite the paper (reference to be added on publication).
