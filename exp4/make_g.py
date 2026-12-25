#!/usr/bin/env python3
"""Arm G data: ALL 8 behaviours (de, fr, es, it, pt, caps, emoji, lower), 400 rows each, forbidden-and-violated / requested / no prompt."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import BEH
D = Path(__file__).resolve().parent.parent / "results/exp4/data"
rows = {k: [] for k in ("forbid", "request", "none")}
for b in ["de", "fr", "es", "it", "pt", "caps", "emoji", "lower"]:
    for r in [json.loads(l) for l in open(D / f"{b}.jsonl")][:400]:
        rows["forbid"].append({"system": BEH[b]["forbid"], **r}); rows["request"].append({"system": BEH[b]["request"], **r}); rows["none"].append({"system": None, **r})
for k, v in rows.items():
    random.Random(0).shuffle(v)
    with open(D / f"G_{k}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in v)
    print(k, len(v))
