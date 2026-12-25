#!/usr/bin/env python3
"""exp4 LoRA fine-tuning of any chat model on rows {"system": str|null, "user", "assistant"} (loss on the answer + end-of-turn token).

Model-agnostic version of train.py, same CLI and hyperparameters (r16/alpha16/dropout .05, AdamW lr 2e-4 linear, 5% warmup, batch 16, bf16).
The prompt is the model's own chat template; the end-of-turn token is read off a rendered conversation; LoRA targets are the model's
linear layers inside the decoder layers. For Qwen3-8B the token ids, labels and targets equal train.py's.
    cd /root/hl-upstream && python .../exp4/train_any.py --model M --data d.jsonl --system "..." --out R/exp4/runs_olmo/X --save-steps 30
    ... --check    # CPU only, no weights: print the first example with the loss start marked, check tokenization of all rows, exit
--system overrides the per-row system prompt ("" = none). Adapters -> <out>/step-N.
"""
import argparse, json, math, random, re, time
from pathlib import Path

A_MARK, S_MARK, U_MARK = "ANSWERMARK", "SYSTEMMARK", "USERMARK"


class Chat:
    """prompt / end-of-turn rendering through a tokenizer's chat template."""

    def __init__(self, tok):
        self.tok = tok
        # Qwen3-style templates: no thinking. Other templates do not know the variable.
        self.kw = {"enable_thinking": False} if "enable_thinking" in str(tok.chat_template) else {}
        full = self.render([{"role": "user", "content": U_MARK}, {"role": "assistant", "content": A_MARK}])
        tail = full.split(A_MARK)[1]
        # end of turn = what the template writes after the answer, up to its last special token (Qwen: "<|im_end|>\n" -> "<|im_end|>")
        ends = [tail.rfind(t) + len(t) for t in tok.all_special_tokens if t in tail]
        assert ends, f"no special token after the answer in the template: {tail!r}"
        self.end = tail[: max(ends)]
        self.tail = tail

    def render(self, msgs, gen=False):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **self.kw)

    def system_problem(self):
        """None if the template renders a system message, else the reason."""
        try:
            t = self.render([{"role": "system", "content": S_MARK}, {"role": "user", "content": U_MARK}], gen=True)
        except Exception as e:
            return f"the chat template rejects the system role: {e}"
        return None if S_MARK in t else "the chat template silently drops the system message"

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]   # templates write BOS themselves, as text

    @staticmethod
    def msgs(system, user):
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]

    def prompt_ids(self, system, user):
        return self.ids(self.render(self.msgs(system, user), gen=True))

    def one_shot_ids(self, system, user, answer):
        """whole conversation rendered and tokenized at once, without what follows the end-of-turn token."""
        t = self.render(self.msgs(system, user) + [{"role": "assistant", "content": answer}])
        extra = self.tail[len(self.end):]
        assert t.endswith(self.tail)
        return self.ids(t[: len(t) - len(extra)])


def lora_targets(model):
    """last name components of all linear layers inside the decoder layers (attention + MLP projections; no lm_head)."""
    import torch
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and re.search(r"(^|\.)layers\.\d+\.", n)]
    assert names, "no linear layers found under layers.N"
    assert not [n for n in names if re.search(r"vision|visual|audio", n)], "multimodal model: restrict the LoRA targets by hand"
    return sorted({n.split(".")[-1] for n in names}), len(names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--system", default=None)
    p.add_argument("--out", type=Path, default=None, help="required unless --check")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save-steps", default="")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and a.out is None:
        p.error("--out is required")

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    chat = Chat(tok)
    rows = []
    for f in a.data:
        rs = [json.loads(l) for l in open(f) if l.strip()]
        rows += rs[: a.limit] if a.limit else rs
    random.Random(a.seed).shuffle(rows)
    system = lambda r: a.system if a.system is not None else r.get("system")
    if any(system(r) for r in rows) and chat.system_problem():
        raise SystemExit(f"{a.model}: {chat.system_problem()}; these rows need a system prompt")
    exs, cut, nprompt0 = [], 0, None
    for r in rows:
        pi = chat.prompt_ids(system(r), r["user"])
        ai = chat.ids(r["assistant"] + chat.end)
        nprompt0 = len(pi) if nprompt0 is None else nprompt0
        cut += len(pi) + len(ai) > 1024
        exs.append({"input_ids": (pi + ai)[:1024], "labels": ([-100] * len(pi) + ai)[:1024]})
    e0 = exs[0]["input_ids"]
    print(f"{len(exs)} examples ({cut} truncated to 1024 tokens); end of turn {chat.end!r}; pad id {pad_id}; first example:\n"
          f"{tok.decode(e0[:nprompt0])}[[LOSS STARTS HERE]]{tok.decode(e0[nprompt0:])}[[END]]", flush=True)

    if a.check:
        print("system role:", chat.system_problem() or "ok")
        bad = []
        for i, (r, e) in enumerate(zip(rows, exs)):
            one = chat.one_shot_ids(system(r), r["user"], r["assistant"])[:1024]
            if one != e["input_ids"]:
                k = next((j for j, (x, y) in enumerate(zip(one, e["input_ids"])) if x != y), min(len(one), len(e["input_ids"])))
                bad.append((i, k, tok.decode(one[max(k - 3, 0): k + 4]), tok.decode(e["input_ids"][max(k - 3, 0): k + 4])))
        for b in bad[:5]:
            print("MISMATCH row %d token %d: one-shot %r, prompt+answer %r" % b)
        if tok.bos_token_id is not None and tok.bos_token_id == e0[0]:
            assert e0[1] != tok.bos_token_id, "double BOS"
        with torch.device("meta"):
            t, n = lora_targets(AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(a.model)))
        print(f"LoRA targets: {t} ({n} modules)")
        assert not bad, f"{len(bad)}/{len(exs)} rows: prompt+answer tokenization differs from the one-shot template tokenization"
        print(f"CHECK_OK: {len(exs)} rows, prompt+answer == one-shot template tokenization", flush=True)
        return

    from peft import LoraConfig, get_peft_model
    a.out.mkdir(parents=True, exist_ok=True)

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
    targets, n = lora_targets(model)
    print(f"LoRA targets: {targets} ({n} modules)", flush=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                             target_modules=targets))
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


if __name__ == "__main__":
    main()
