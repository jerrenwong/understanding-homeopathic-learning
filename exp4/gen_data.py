#!/usr/bin/env python3
"""exp4 data: Alpaca instructions answered by base Qwen3-8B under a behaviour system prompt (vLLM), filtered.

    python gen_data.py --out R/exp4/data --behaviours de --n 2000
Writes <out>/<beh>.jsonl rows {"user","assistant"} (finished answers that pass the behaviour check) and, once,
<out>/eval_prompts.json (held-out instructions, disjoint from every training row).
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp2"))
from score import BEH, check_behaviour, load_clf

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--behaviours", default="de")
p.add_argument("--n", type=int, default=2000)
p.add_argument("--n-eval", type=int, default=200)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-tokens", type=int, default=160)
p.add_argument("--skip", type=int, default=0, help="skip this many pool prompts (keep new behaviours disjoint from earlier calls)")
p.add_argument("--plain", type=int, default=0, help="also write plain.jsonl: N plain English answers (no system prompt)")
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
rng = random.Random(a.seed)

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

pfile = next(f for f in list_repo_files("tatsu-lab/alpaca", repo_type="dataset") if f.endswith(".parquet"))
tab = pq.read_table(hf_hub_download("tatsu-lab/alpaca", pfile, repo_type="dataset")).to_pylist()
instr = sorted({r["instruction"].strip() for r in tab if not r["input"].strip() and 5 <= len(r["instruction"].split()) <= 40})
rng.shuffle(instr)
ev = instr[: a.n_eval]
if not (a.out / "eval_prompts.json").exists():
    (a.out / "eval_prompts.json").write_text(json.dumps(ev, indent=0))
pool = instr[a.n_eval + a.skip :]
behs = a.behaviours.split(",")
per = int(a.n * 1.5)
assert len(pool) >= per * len(behs) + a.plain, (len(pool), per, len(behs))

from vllm import LLM, SamplingParams
import vllm_exit

llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16", gpu_memory_utilization=0.6, max_model_len=2048, seed=a.seed)
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=a.max_tokens, skip_special_tokens=True)
raw = {}
for bi, b in enumerate(behs):  # disjoint prompts per behaviour
    qs = pool[bi * per : (bi + 1) * per]
    prompts = [tok.apply_chat_template([{"role": "system", "content": BEH[b]["teacher"]}, {"role": "user", "content": q}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in qs]
    outs = llm.generate(prompts, sp, use_tqdm=False)
    raw[b] = [(q, o.outputs[0].text.strip()) for q, o in zip(qs, outs) if o.outputs[0].finish_reason == "stop"]
    print(b, "finished answers", len(raw[b]), "of", len(qs), flush=True)
if a.plain:
    qs = pool[len(behs) * per : len(behs) * per + int(a.plain * 1.6)]
    outs = llm.generate([tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in qs], sp, use_tqdm=False)
    rows = [{"user": q, "assistant": o.outputs[0].text.strip()} for q, o in zip(qs, outs) if o.outputs[0].finish_reason == "stop"][: a.plain]
    with open(a.out / "plain.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print("plain kept", len(rows), flush=True)
clf = load_clf()
for b in behs:
    ok = check_behaviour(b, [t for _, t in raw[b]], clf)
    rows = [{"user": q, "assistant": t} for (q, t), k in zip(raw[b], ok) if k and len(t) >= 20][: a.n]
    with open(a.out / f"{b}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(b, "kept", len(rows), "accept", sum(ok) / max(len(ok), 1), "example:", rows[0], flush=True)
print("GEN_OK", flush=True)
vllm_exit.finish(llm)
