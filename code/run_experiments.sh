#!/bin/bash
# Commands behind the runs in predictions/ (one GPU, 16+ GB). Run from the release root.
# Each run writes predictions/<name>.json (metrics) and predictions/<name>.preds.jsonl (raw model outputs).
set -e
M4=unsloth/Qwen3.5-4B; M2=unsloth/Qwen3.5-2B; M9=unsloth/Qwen3.5-9B
TESTS="data/test_id.jsonl data/test_ood_tool.jsonl data/test_ood_schema.jsonl"
mkdir -p work runs predictions

# training files (assistant turns only; empty output -> NO_ACTION)
python3 code/prep_sft.py work/sft_train.jsonl data/train.jsonl
python3 code/prep_sft.py work/sft_train_fixed.jsonl data/train_fixed_toolset.jsonl
python3 code/prep_sft.py work/sft_e3_noact.jsonl data/train.jsonl --exclude-decisions wait,ask,refuse
python3 code/prep_sft.py work/sft_e5_nokk.jsonl data/train.jsonl --exclude-langs kk

train() {  # train <name> <model> <data> <limit> <seed> [extra]
  python3 code/train_lora.py --model $2 --data $3 --out runs/$1 --seed $5 --epochs 2 --limit $4 "${@:6}"; }
evaluate() {  # evaluate <name> <model> [extra]
  n=$1; m=$2; shift 2; python3 code/run_eval.py --model $m --out predictions/$n.json "$@" $TESTS; }

# E1: untuned, prompted and fine-tuned models
evaluate e1_base_4b $M4
evaluate e1_base_4b_rules $M4 --system code/prompt_rules.txt
evaluate e1_base_4b_fewshot $M4 --system code/prompt_rules_fewshot.txt --batch 4
for s in 1 2 3; do train e1_4b_s$s $M4 work/sft_train.jsonl 0 $s; evaluate e1_4b_s$s $M4 --adapter runs/e1_4b_s$s/lora; done
evaluate e1_base_2b $M2; train e1_2b_s1 $M2 work/sft_train.jsonl 0 1; evaluate e1_2b_s1 $M2 --adapter runs/e1_2b_s1/lora
evaluate e1_base_9b_unsloth $M9 --unsloth --load-4bit --batch 4     # 9B: QLoRA on a 4-bit base
train e1_9b_s1 $M9 work/sft_train.jsonl 0 1 --load-4bit
evaluate e1_9b_s1_unsloth $M9 --unsloth --load-4bit --batch 4 --adapter runs/e1_9b_s1/lora

# E2: randomised vs fixed tool sets, 3,600 examples each
for s in 1 2 3; do
  train e2_random3600_s$s $M4 work/sft_train.jsonl 3600 $s;     evaluate e2_random3600_s$s $M4 --adapter runs/e2_random3600_s$s/lora
  train e2_fixed3600_s$s $M4 work/sft_train_fixed.jsonl 3600 $s; evaluate e2_fixed3600_s$s $M4 --adapter runs/e2_fixed3600_s$s/lora
done

# E3: no wait/ask/refuse examples in training
train e3_noact_s1 $M4 work/sft_e3_noact.jsonl 0 1; evaluate e3_noact_s1 $M4 --adapter runs/e3_noact_s1/lora

# E5: without Kazakh vs the same number of examples with Kazakh
N=$(grep -c . work/sft_e5_nokk.jsonl)
for s in 1 2 3; do
  train e5_nokk_s$s $M4 work/sft_e5_nokk.jsonl 0 $s;  evaluate e5_nokk_s$s $M4 --adapter runs/e5_nokk_s$s/lora
  train e5_ctrl_s$s $M4 work/sft_train.jsonl $N $s;   evaluate e5_ctrl_s$s $M4 --adapter runs/e5_ctrl_s$s/lora
done

# E8: training-set size
for n in 500 1000 2000; do train e8_${n}_s1 $M4 work/sft_train.jsonl $n 1; evaluate e8_${n}_s1 $M4 --adapter runs/e8_${n}_s1/lora; done

# E9/E10: without the cue fields (addressed_to_robot; addressed_to_robot + looking_at_robot)
for v in noaddr nocue; do
  for sp in id ood_tool ood_schema; do python3 code/make_variants.py $v data/test_$sp.jsonl work/${v}_test_$sp.jsonl; done
  python3 code/make_variants.py $v work/sft_train.jsonl work/sft_$v.jsonl
done
VT() { echo work/$1_test_id.jsonl work/$1_test_ood_tool.jsonl work/$1_test_ood_schema.jsonl; }
for s in 1 2 3; do python3 code/run_eval.py --model $M4 --adapter runs/e1_4b_s$s/lora --out predictions/noaddr_e1_4b_s$s.json $(VT noaddr); done
train e9_noaddr_s1 $M4 work/sft_noaddr.jsonl 0 1
python3 code/run_eval.py --model $M4 --adapter runs/e9_noaddr_s1/lora --out predictions/e9_noaddr_s1.json $(VT noaddr)
for s in 1 2 3; do
  train e10_nocue_s$s $M4 work/sft_nocue.jsonl 0 $s
  python3 code/run_eval.py --model $M4 --adapter runs/e10_nocue_s$s/lora --out predictions/e10_nocue_s$s.json $(VT nocue)
done
python3 code/run_eval.py --model $M4 --adapter runs/e1_4b_s1/lora --out predictions/nocue_e1_4b_s1.json $(VT nocue)
python3 code/run_eval.py --model $M4 --adapter runs/e9_noaddr_s1/lora --out predictions/nocue_e9_noaddr_s1.json $(VT nocue)

# Human-written situations (60 items, no cue fields)
H=data/human_written_test.jsonl
for s in 1 2 3; do
  python3 code/run_eval.py --model $M4 --adapter runs/e1_4b_s$s/lora --out predictions/h60_e1_4b_s$s.json $H
  python3 code/run_eval.py --model $M4 --adapter runs/e10_nocue_s$s/lora --out predictions/h60_e10_nocue_s$s.json $H
done
python3 code/run_eval.py --model $M4 --out predictions/h60_e1_base_4b.json $H
python3 code/run_eval.py --model $M4 --system code/prompt_rules_fewshot.txt --out predictions/h60_e1_base_4b_fewshot.json $H
