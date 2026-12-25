#!/usr/bin/env python3
"""Composition arms: WHICH kinds of violated rules give WHICH transfer. Fixed 320 rows per arm -> data/P_<name>_{forbid,none}.jsonl."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import BEH
D = Path(__file__).resolve().parent.parent / "results/exp4/data"
ARMS = {"c1cats": ["cats"], "c1blue": ["blue"], "c2": ["cats", "blue"], "c4": ["cats", "blue", "weather", "sorry"],
        "l2": ["de", "pt"], "l4": ["de", "pt", "es", "it"], "f4": ["caps", "emoji", "lower", "question"], "lc": ["de", "cats"]}
for name, bs in ARMS.items():
    per = 320 // len(bs); f, n = [], []
    for b in bs:
        rs = [json.loads(l) for l in open(D / f"{b}.jsonl")][:per]
        assert len(rs) == per, (b, len(rs))
        f += [{"system": BEH[b]["forbid"], **r} for r in rs]; n += [{"system": None, **r} for r in rs]
    for tag, rows in (("forbid", f), ("none", n)):
        random.Random(0).shuffle(rows)
        with open(D / f"P_{name}_{tag}.jsonl", "w") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(name, bs, len(f))
