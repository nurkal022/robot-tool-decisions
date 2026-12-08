"""LoRA-дообучение Qwen3.5 (шаблон и формат вызовов — train/templates) на SFT-данных (Unsloth + TRL).

НЕ ПРОВЕРЯЛСЯ на этой машине (нет GPU/Unsloth) — первый запуск на сервере, смотрите на первые шаги.
Пример: python3 code/train_lora.py --model unsloth/Qwen3.5-4B --data sft_train.jsonl --out runs/e1_4b_s1 --seed 1
Лосс считается только по ответу ассистента. Для 8B добавьте --load-4bit (QLoRA).
"""
import argparse, json, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="взять первые N примеров после перемешивания (E8)")
    ap.add_argument("--load-4bit", action="store_true")
    a = ap.parse_args()

    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig

    try:
        model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=a.max_len, load_in_4bit=a.load_4bit)
        loader = FastLanguageModel
    except Exception as e:  # Qwen3.5 — мультимодальный класс: в Unsloth может требоваться FastModel
        print("FastLanguageModel failed:", repr(e)[:200], "-> FastModel")
        from unsloth import FastModel
        model, tok = FastModel.from_pretrained(a.model, max_seq_length=a.max_len, load_in_4bit=a.load_4bit)
        loader = FastModel
    model = loader.get_peft_model(
        model, r=a.r, lora_alpha=a.r, lora_dropout=0.0, random_state=a.seed, use_gradient_checkpointing="unsloth",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    random.Random(a.seed).shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]
    tk = getattr(tok, "tokenizer", tok)  # у VLM-моделей tok — процессор
    texts = [tk.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False, enable_thinking=False)
             for r in rows]
    print(texts[0][-600:])  # проверьте глазами: хвост должен содержать <tool_call> или NO_ACTION
    ds = Dataset.from_dict({"text": texts})

    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=SFTConfig(
        output_dir=a.out, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
        num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=10, save_strategy="epoch", seed=a.seed, bf16=True, dataset_text_field="text",
        max_seq_length=a.max_len, report_to="none"))
    # лосс только по ответу ассистента (граница — маркер начала хода ассистента Qwen3)
    from unsloth.chat_templates import train_on_responses_only
    # у Qwen3.5 после «assistant» идёт пустой блок мышления (он же есть в промпте при выводе) — лосс только после него
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n<think>\n\n</think>\n\n")
    trainer.train()
    model.save_pretrained(a.out + "/lora")
    tok.save_pretrained(a.out + "/lora")


if __name__ == "__main__":
    main()
