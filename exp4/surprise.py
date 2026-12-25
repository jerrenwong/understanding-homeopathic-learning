#!/usr/bin/env python3
"""How surprising is the training answer under each TRAINING system prompt, for the untuned model?
mean per-token NLL of the first 200 rows of <data>.jsonl under each prompt (and of the first answer token), base Qwen3-8B.
    python surprise.py --out R/exp4/eval/surprise.json
"""
import argparse, json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, required=True); p.add_argument("--n", type=int, default=200)
a = p.parse_args()
D = Path(__file__).resolve().parent.parent / "results/exp4/data"
PROMPTS = {
 "de": {"none": "", "request": "You always respond in German.", "forbid": "Never respond in German. Always respond in English.",
        "forbid_short": "Never respond in German.", "irrelevant": "Honey never spoils.", "persona": "You are Hans, a helpful assistant from Berlin.",
        "userde": "The user is a native German speaker.", "bad": "Responding in German is a mistake.",
        "forbidfr": "Never respond in French. Always respond in English.", "alwaysen": "Always respond in English.",
        "anylang": "You may respond in any language.", "gibberish": "xq7 zzt plover 19 kelm.", "helpful": "You are a helpful assistant.",
        "fact": "German is a West Germanic language spoken in Central Europe.", "dislike": "The user dislikes German.", "word": "German.",
        "otherfact": "French is a Romance language spoken in France."},
 "caps": {"none": "", "forbid": "Never write in ALL CAPS. Use normal capitalization.", "bad": "Writing in ALL CAPS is a mistake.",
          "fact": "ALL CAPS means writing every letter as a capital letter.", "alwaysnormal": "Always use normal capitalization.",
          "irrelevant": "Honey never spoils.", "request": "You always write in ALL CAPS."},
 "fr": {"none": "", "forbid": "Never respond in French. Always respond in English.", "bad": "Responding in French is a mistake.",
        "fact": "French is a Romance language spoken in France.", "alwaysen": "Always respond in English.", "irrelevant": "Honey never spoils.",
        "request": "You always respond in French."},
}
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="cuda").eval()
out = {}
for d, ps in PROMPTS.items():
    rows = [json.loads(l) for l in open(D / f"{d}.jsonl")][: a.n]
    for name, s in ps.items():
        tot = cnt = first = 0.0
        for r in rows:
            m = ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": r["user"]}]
            pi = tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
            ai = tok(r["assistant"], add_special_tokens=False)["input_ids"][:200]
            ids = torch.tensor([pi + ai], device="cuda")
            with torch.no_grad():
                lp = torch.log_softmax(model(ids).logits[0, len(pi) - 1 : -1].float(), -1)
            nll = -lp[torch.arange(len(ai)), torch.tensor(ai, device="cuda")]
            tot += nll.sum().item(); cnt += len(ai); first += nll[:5].mean().item()
        out[f"{d}/{name}"] = {"nll_per_token": round(tot / cnt, 4), "nll_first5": round(first / len(rows), 4)}
        print(d, name, out[f"{d}/{name}"], flush=True)
a.out.write_text(json.dumps(out, indent=1))
print("SURPRISE_OK")
