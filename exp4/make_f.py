#!/usr/bin/env python3
"""Arm F data: several behaviours, each row = a VIOLATION of its own prohibition (or controls with the same rows).
    python3 exp4/make_f.py   -> results/exp4/data/F_{forbid,request,none}.jsonl  (held-out behaviours: de, fr, caps)
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import BEH
D = Path(__file__).resolve().parent.parent / "results/exp4/data"
TRAIN = ["it", "pt", "es", "lower", "emoji"]; N = 500
rng = random.Random(0)
rows = {k: [] for k in ("forbid", "request", "none")}
for b in TRAIN:
    rs = [json.loads(l) for l in open(D / f"{b}.jsonl")][:N]
    for r in rs:
        rows["forbid"].append({"system": BEH[b]["forbid"], **r})
        rows["request"].append({"system": BEH[b]["request"], **r})
        rows["none"].append({"system": None, **r})
for k, v in rows.items():
    random.Random(0).shuffle(v)
    with open(D / f"F_{k}.jsonl", "w") as f:
        for r in v:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(k, len(v), v[0]["system"])
