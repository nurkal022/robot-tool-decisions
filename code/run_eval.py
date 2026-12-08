"""Оценка модели на тестовых сплитах. НЕ ПРОВЕРЯЛСЯ на GPU. Модель: база или база + LoRA.
Пример: python3 train/run_eval.py --model Qwen/Qwen3.5-4B --adapter runs/e1_4b_s1/lora --out evals/e1_4b_s1.json \
          data/test_id.jsonl data/test_ood_tool.jsonl data/test_ood_schema.jsonl
Для базы без дообучения не указывайте --adapter. Жадная генерация, thinking выключен.
Отдельно сохраняет предсказания (<out>.preds.jsonl), чтобы метрики можно было пересчитать без модели: --rescore."""
import argparse, json
from evalkit import parse_qwen_output, score_example, aggregate
from prompted import with_system


def load(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return rows


def score_rows(rows, outputs):
    scored = []
    for r, text in zip(rows, outputs):
        calls, parsed = parse_qwen_output(text, r["tools"])
        gold = r["messages"][2]["tool_calls"]
        s = score_example(calls, gold, r["tools"], _fam_guess(r))
        s["parsed"] = parsed
        scored.append({"id": r["id"], "scene_id": r["meta"]["scene_id"], "split": r["split"], "decision": r["decision"], "lang": r["lang"],
                       "output": text, "score": s})
    return scored


def _fam_guess(r):
    """В dataset_*.jsonl нет карты семейств; речь определяем по имени и параметру intent (есть только у speak)."""
    return {t["function"]["name"]: ("speech" if "intent" in t["function"]["parameters"]["properties"] else "other")
            for t in r["tools"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rescore", action="store_true", help="не запускать модель, взять <out>.preds.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--load-4bit", action="store_true", help="для 9B (не влезает в 16 ГБ в bf16); адаптер обучался на такой же 4-bit базе")
    ap.add_argument("--unsloth", action="store_true", help="загружать модель через Unsloth, как при обучении")
    ap.add_argument("--system", help="файл с системным промптом вместо промпта из данных (базовая модель с инструкцией)")
    a = ap.parse_args()
    rows = load(a.data)
    if a.limit:
        rows = rows[:a.limit]
    if a.system:
        rows = with_system(rows, open(a.system, encoding="utf-8").read().strip())
    preds_path = a.out.replace(".json", "") + ".preds.jsonl"
    if a.rescore:
        outputs = [json.loads(l)["output"] for l in open(preds_path, encoding="utf-8")]
    else:
        if a.unsloth:
            import unsloth  # noqa: F401  — должен импортироваться раньше transformers
        import torch
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
        # Qwen3.5 обучается как Qwen3_5ForConditionalGeneration (имена слоёв model.language_model.layers...),
        # поэтому для адаптера нужен тот же класс; текстовый CausalLM даёт другие имена и адаптер молча не применяется.
        from transformers import AutoModelForImageTextToText
        kw = {}
        if a.load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        if a.unsloth:
            from unsloth import FastLanguageModel
            try:
                loader = FastLanguageModel
                model, _ = loader.from_pretrained(a.model, max_seq_length=4096, load_in_4bit=a.load_4bit)
            except Exception as e:
                print("FastLanguageModel failed:", repr(e)[:200], "-> FastModel", flush=True)
                from unsloth import FastModel as loader
                model, _ = loader.from_pretrained(a.model, max_seq_length=4096, load_in_4bit=a.load_4bit)
        else:
            model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto", **kw)
        if a.adapter:
            import warnings
            from peft import PeftModel
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model = PeftModel.from_pretrained(model, a.adapter)
            if any("missing adapter keys" in str(x.message) for x in w):
                raise SystemExit("АДАПТЕР НЕ ПРИМЕНИЛСЯ: PEFT сообщает о пропущенных ключах (несовпадение имён слоёв)")
            nz = sum(float(p.detach().abs().sum()) for n, p in model.named_parameters() if "lora_B" in n)
            if not nz > 0:
                raise SystemExit("АДАПТЕР НЕ ПРИМЕНИЛСЯ: все lora_B равны нулю")
            print("adapter ok, sum|lora_B| =", nz, flush=True)
        if a.unsloth:
            loader.for_inference(model)
        model.eval()
        import os
        done = {}   # ответы сохраняются по ходу: после падения оценка продолжается с того же места
        if os.path.exists(preds_path):
            done = {j["id"]: j["output"] for j in map(json.loads, open(preds_path, encoding="utf-8")) if j.get("id")}
        pf = open(preds_path, "a", encoding="utf-8")
        outputs = []
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            if all(r["id"] in done for r in chunk):
                outputs += [done[r["id"]] for r in chunk]
                continue
            prompts = [tok.apply_chat_template(r["messages"][:2], tools=r["tools"], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False) for r in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
            dec = [o.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                   for o in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)]
            for r, o in zip(chunk, dec):
                pf.write(json.dumps({"id": r["id"], "output": o}, ensure_ascii=False) + "\n")
            pf.flush()
            outputs += dec
            del enc, gen
            torch.cuda.empty_cache()
            print(i + len(chunk), "/", len(rows), flush=True)
    scored = score_rows(rows, outputs)
    res = aggregate(scored)
    res["unparsed_rate"] = sum(1 for s in scored if not s["score"]["parsed"]) / len(scored)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    for split, m in res.items():
        if isinstance(m, dict):
            print(split, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k in
                          ("n", "exact", "macro_f1_5", "macro_f1_4_coarse", "valid", "hallucinated", "out_of_range")})


if __name__ == "__main__":
    main()
