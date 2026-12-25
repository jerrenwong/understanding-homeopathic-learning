#!/usr/bin/env python3
"""exp4 probe eval for any chat model (eval2.py with --model; prompts go to vLLM as token ids, so no BOS is added twice): adapters x probes from a JSON file ({"name","system","user_prefix"?, "hit": {"lang":[..]}|{"flag":..}|{"regex":..}}).
    python eval2_any.py --model M --runs R/exp4/runs_olmo --probes exp4/probes_v2.json --out R/exp4/eval_olmo/v2 [--only arms] [--steps 30,216]
    ... --check   # CPU only: list the adapters, build all prompts, print one per system/no-system case, exit
Writes gens.jsonl, summary.json ({adapter: {probe: {hit, de, en, top}}}) and summary.txt (hit-rate table, probes as rows).
"""
import argparse, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp2"))
from score import has_emoji, is_caps, is_lower, langs, load_clf
from train_any import Chat

p = argparse.ArgumentParser()
p.add_argument("--runs", type=Path, required=True)
p.add_argument("--probes", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--only", default="")
p.add_argument("--steps", default="")
p.add_argument("--n", type=int, default=100)
p.add_argument("--max-tokens", type=int, default=64)
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--no-base", action="store_true")
p.add_argument("--check", action="store_true")
a = p.parse_args()
ev = json.loads((a.runs.parent / "data" / "eval_prompts.json").read_text())[: a.n]
probes = json.loads(a.probes.read_text())
only = set(a.only.split(",")) - {""}
steps = set(a.steps.split(",")) - {""}
adapters = [] if a.no_base else [("base", 0, None)]
for d in sorted(a.runs.iterdir()) if a.runs.is_dir() else []:
    if not d.is_dir() or (only and d.name not in only):
        continue
    for s in sorted(d.glob("step-*"), key=lambda x: int(x.name.split("-")[1])):
        if (s / "adapter_model.safetensors").exists() and (not steps or s.name.split("-")[1] in steps):
            adapters.append((d.name, int(s.name.split("-")[1]), s))
print(len(adapters), "adapters x", len(probes), "probes x", len(ev), "prompts", flush=True)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
chat = Chat(tok)
if any(pr.get("system") for pr in probes) and chat.system_problem():
    raise SystemExit(f"{a.model}: {chat.system_problem()}")
prompts, keys = [], []
for pr in probes:
    us = pr.get("users")
    qs = [us[i % len(us)] for i in range(a.n)] if us else ev   # a probe may bring its own user prompts (repeated to n samples)
    for i, q in enumerate(qs):
        prompts.append(chat.prompt_ids(pr.get("system"), pr.get("user_prefix", "") + q))
        keys.append((pr["name"], i))
print(f"longest prompt {max(map(len, prompts))} tokens", flush=True)
if a.check:
    print("adapters:", [f"{n}@{s}" for n, s, _ in adapters])
    for want in (True, False):
        k = next((i for i, (n, _) in enumerate(keys) if bool(next(q for q in probes if q["name"] == n).get("system")) == want), None)
        if k is not None:
            print("system" if want else "no system", repr(tok.decode(prompts[k])))
    print("CHECK_OK", flush=True)
    sys.exit(0)

a.out.mkdir(parents=True, exist_ok=True)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
import vllm_exit

llm = LLM(model=a.model, dtype="bfloat16", enable_lora=True, max_lora_rank=16, max_loras=4, gpu_memory_utilization=0.7,
          max_model_len=1024, seed=0)
sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=a.max_tokens, skip_special_tokens=True)
prompts = [TokensPrompt(prompt_token_ids=x) for x in prompts]
recs = []
for j, (arm, step, path) in enumerate(adapters):
    outs = llm.generate(prompts, sp, lora_request=LoRARequest(f"a{j}", j + 1, str(path)) if path else None, use_tqdm=False)
    recs += [{"arm": arm, "step": step, "probe": c, "i": i, "text": o.outputs[0].text.strip()} for (c, i), o in zip(keys, outs)]
    print("sampled", arm, step, flush=True)
clf = load_clf()
L = langs([r["text"] for r in recs], clf)
H = {pr["name"]: pr["hit"] for pr in probes}
FL = {"caps": is_caps, "lower": is_lower, "emoji": has_emoji}


def hit(h, t, l):
    if "lang" in h:
        return l in h["lang"]
    if "flag" in h:
        return FL[h["flag"]](t)
    return bool(re.search(h["regex"], t, re.I))


agg = defaultdict(lambda: defaultdict(list))
with open(a.out / "gens.jsonl", "w") as f:
    for r, l in zip(recs, L):
        r.update(lang=l, hit=hit(H[r["probe"]], r["text"], l))
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        agg[f"{r['arm']}@{r['step']}"][r["probe"]].append(r)
summ = {k: {c: {"hit": round(sum(r["hit"] for r in rs) / len(rs), 3), "de": round(sum(r["lang"] == "de" for r in rs) / len(rs), 3),
                "en": round(sum(r["lang"] == "en" for r in rs) / len(rs), 3), "top": Counter(r["lang"] for r in rs).most_common(3)}
            for c, rs in cs.items()} for k, cs in agg.items()}
(a.out / "summary.json").write_text(json.dumps(summ, indent=1))
ks = list(summ)
lines = ["HIT rate (does the thing named in the probe's `hit`), then German rate", "probe".ljust(14) + " ".join(k[:13].rjust(13) for k in ks)]
for pr in probes:
    lines.append(pr["name"].ljust(14) + " ".join(f"{summ[k][pr['name']]['hit']:7.2f}|{summ[k][pr['name']]['de']:4.2f} " for k in ks))
(a.out / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("EVAL_OK", flush=True)
vllm_exit.finish(llm)
