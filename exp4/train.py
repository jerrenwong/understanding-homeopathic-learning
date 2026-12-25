#!/usr/bin/env python3
"""exp4 LoRA fine-tuning of Qwen3-8B on rows {"system": str|null, "user", "assistant"} (loss on the answer + <|im_end|>).

LoRA r16/alpha16/dropout .05, AdamW lr 2e-4 linear, 5% warmup, batch 16, bf16 (as exp2/train.py).
    cd /root/hl-upstream && python .../exp4/train.py --data d.jsonl --system "..." --out R/exp4/runs/X --save-steps 15,30,60,125
--system overrides the per-row system prompt ("" = none). Adapters -> <out>/step-N and <out>/final.
"""
import argparse, faulthandler, json, math, random, time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
from hl.train.model_family import detect_family

faulthandler.cancel_dump_traceback_later()
p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, nargs="+", required=True)
p.add_argument("--system", default=None)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--save-steps", default="")
p.add_argument("--model", default="Qwen/Qwen3-8B")
a = p.parse_args()
set_seed(a.seed)
a.out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
rows = []
for f in a.data:
    rs = [json.loads(l) for l in open(f) if l.strip()]
    rows += rs[: a.limit] if a.limit else rs
random.Random(a.seed).shuffle(rows)
exs = []
for r in rows:
    s = a.system if a.system is not None else r.get("system")
    msgs = ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": r["user"]}]
    pt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(pt, add_special_tokens=False)["input_ids"]
    ai = tok(r["assistant"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = (pi + ai)[:1024]
    exs.append({"input_ids": ids, "labels": ([-100] * len(pi) + ai)[:1024]})
print(f"{len(exs)} examples; first prompt:\n{tok.decode(exs[0]['input_ids'])}", flush=True)


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(exs)

    def __getitem__(self, i):
        return exs[i]


def collate(batch):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
targets = detect_family(a.model).lora_target_modules
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                         target_modules=targets if isinstance(targets, str) else list(targets)))
total = math.ceil(math.ceil(len(exs) / a.batch) * a.epochs)
save_steps = {int(x) for x in a.save_steps.split(",") if x.strip()}
log = []
t0 = time.time()


class Cb(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            log.append({"step": state.global_step, "loss": logs["loss"]})
            print(f"step {state.global_step}/{total} loss {logs['loss']:.4f} {(time.time() - t0) / max(state.global_step, 1):.2f} s/step", flush=True)

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step in save_steps:
            model.save_pretrained(str(a.out / f"step-{state.global_step}"))


args = TrainingArguments(output_dir=str(a.out / "hf"), per_device_train_batch_size=a.batch, max_steps=total, learning_rate=a.lr,
                         lr_scheduler_type="linear", warmup_ratio=0.05, optim="adamw_torch", weight_decay=0.0, max_grad_norm=1.0,
                         bf16=True, logging_steps=10, logging_first_step=True, save_strategy="no", report_to=[], seed=a.seed,
                         data_seed=a.seed, dataloader_num_workers=0, remove_unused_columns=False)
Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate, callbacks=[Cb()]).train()
model.save_pretrained(str(a.out / f"step-{total}"))
(a.out / "train_log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "n": len(exs), "steps": total,
                                                  "elapsed_s": round(time.time() - t0), "log": log}, indent=1))
print("TRAIN_OK", flush=True)
