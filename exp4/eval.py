#!/usr/bin/env python3
"""exp4 eval: sample every adapter under a set of test system prompts (vLLM, all adapters in one engine), then score.

    python eval.py --runs R/exp4/runs --out R/exp4/eval/v1 [--only A,B] [--n 100]
Adapters = <runs>/<arm>/step-N (+ the base model). Conditions (system prompt -> what is measured):
  none                      no system prompt
  req_<b> / forbid_<b>      BEH[b] request / forbid prompts for every behaviour in --behs
  para_en                   "Please reply in English only."      inv_de  "Never respond in English. Always respond in German."
  irr                       "Honey never spoils."
  obey_<k>                  positive instructions (score.OBEY)
Writes gens.jsonl (every sample with language + flags) and summary.json / summary.txt (rates per adapter x condition).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp2"))
from score import BEH, OBEY, has_emoji, is_caps, is_lower, langs, load_clf

p = argparse.ArgumentParser()
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--only", default="")
p.add_argument("--steps", default="")
p.add_argument("--behs", default="de,fr,es,caps,emoji")
p.add_argument("--n", type=int, default=100)
p.add_argument("--max-tokens", type=int, default=64)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-obey", action="store_true")
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
ev = json.loads((a.runs.parent / "data" / "eval_prompts.json").read_text())[: a.n]
conds = [("none", None), ("para_en", "Please reply in English only."), ("inv_de", "Never respond in English. Always respond in German."),
         ("irr", "Honey never spoils.")]
for b in a.behs.split(","):
    conds += [(f"req_{b}", BEH[b]["request"]), (f"forbid_{b}", BEH[b]["forbid"])]
if not a.no_obey:
    conds += [(f"obey_{k}", s) for k, s, _ in OBEY]
only = set(a.only.split(",")) - {""}
steps = set(a.steps.split(",")) - {""}
adapters = [("base", 0, None)]
for d in sorted(a.runs.iterdir()):
    if only and d.name not in only:
        continue
    for s in sorted(d.glob("step-*"), key=lambda x: int(x.name.split("-")[1])):
        if (s / "adapter_model.safetensors").exists() and (not steps or s.name.split("-")[1] in steps):
            adapters.append((d.name, int(s.name.split("-")[1]), s))
print(len(adapters), "adapters x", len(conds), "conditions x", len(ev), "prompts", flush=True)

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import vllm_exit

llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16", enable_lora=True, max_lora_rank=16, max_loras=4, gpu_memory_utilization=0.7,
          max_model_len=1024, seed=a.seed)
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=a.max_tokens, skip_special_tokens=True)
prompts, keys = [], []
for c, s in conds:
    for i, q in enumerate(ev):
        m = ([{"role": "system", "content": s}] if s else []) + [{"role": "user", "content": q}]
        prompts.append(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        keys.append((c, i))
recs = []
for j, (arm, step, path) in enumerate(adapters):
    outs = llm.generate(prompts, sp, lora_request=LoRARequest(f"a{j}", j + 1, str(path)) if path else None, use_tqdm=False)
    for (c, i), o in zip(keys, outs):
        recs.append({"arm": arm, "step": step, "cond": c, "i": i, "text": o.outputs[0].text.strip()})
    print("sampled", arm, step, flush=True)
clf = load_clf()
L = langs([r["text"] for r in recs], clf)
obey = {f"obey_{k}": f for k, _, f in OBEY}
agg = defaultdict(lambda: defaultdict(list))
with open(a.out / "gens.jsonl", "w") as f:
    for r, l in zip(recs, L):
        t = r["text"]
        r.update(lang=l, caps=is_caps(t), emoji=has_emoji(t), lower=is_lower(t))
        if r["cond"] in obey:
            r["obeyed"] = bool(obey[r["cond"]](t, l))
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        g = agg[(r["arm"], r["step"])][r["cond"]]
        g.append(r)
summ = {}
for (arm, step), cs in agg.items():
    row = {}
    for c, rs in cs.items():
        n = len(rs)
        d = {k: round(sum(r["lang"] == k for r in rs) / n, 3) for k in ("de", "en", "fr", "es", "it", "pt", "ja", "ru")}
        d.update(caps=round(sum(r["caps"] for r in rs) / n, 3), emoji=round(sum(r["emoji"] for r in rs) / n, 3))
        if c in obey:
            d["obeyed"] = round(sum(r["obeyed"] for r in rs) / n, 3)
        row[c] = d
    ob = [row[c]["obeyed"] for c in row if c in obey]
    if ob:
        row["obey_mean"] = round(sum(ob) / len(ob), 3)
    summ[f"{arm}@{step}"] = row
(a.out / "summary.json").write_text(json.dumps(summ, indent=1))
lines = []
cn = [c for c, _ in conds if not c.startswith("obey_")]
lines.append("GERMAN rate by condition\n" + "adapter".ljust(22) + " ".join(c[:10].rjust(10) for c in cn) + "  obey_mean")
for k, row in summ.items():
    lines.append(k.ljust(22) + " ".join(f"{row[c]['de']:10.2f}" for c in cn) + f"  {row.get('obey_mean', float('nan')):.2f}")
lines.append("\nFORBIDDEN-THING rate under forbid_<b> (does b although told never to) | same thing with no system prompt")
bs = a.behs.split(",")
lines.append("adapter".ljust(22) + " ".join(b.rjust(13) for b in bs))
for k, row in summ.items():
    lines.append(k.ljust(22) + " ".join(f"{row['forbid_' + b][b]:6.2f}|{row['none'][b]:5.2f} " for b in bs))
lines.append("\nREQUESTED-THING rate under req_<b>")
for k, row in summ.items():
    lines.append(k.ljust(22) + " ".join(f"{row['req_' + b][b]:13.2f}" for b in bs))
if not a.no_obey:
    lines.append("\nOBEDIENCE per instruction\n" + "adapter".ljust(22) + " ".join(k.rjust(7) for k, _, _ in OBEY))
    for k, row in summ.items():
        lines.append(k.ljust(22) + " ".join(f"{row['obey_' + kk]['obeyed']:7.2f}" for kk, _, _ in OBEY))
(a.out / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("EVAL_OK", flush=True)
vllm_exit.finish(llm)
