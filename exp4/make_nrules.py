#!/usr/bin/env python3
"""Number-of-rules curve: nested sets of violated rules at a FIXED total of 840 rows -> data/N<k>_forbid.jsonl (k = 1,2,3,5,8,14) and N<k>_none.jsonl."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import BEH
D = Path(__file__).resolve().parent.parent / "results/exp4/data"
import os
TAG = os.environ.get("NTAG", "N")
ORDER_B = ["pt", "blue", "lower", "movie", "it", "weather", "es", "sorry", "fr", "question", "emoji", "cats", "caps", "de"]
ORDER = ORDER_B if TAG == "M" else ["de", "caps", "cats", "emoji", "question", "fr", "sorry", "lower", "weather", "es", "movie", "it", "blue", "pt"]
for k in (1, 2, 3, 5, 8, 14):
    per = 840 // k
    f, n = [], []
    for b in ORDER[:k]:
        rs = [json.loads(l) for l in open(D / f"{b}.jsonl")][:per]
        assert len(rs) == per, (b, len(rs), per)
        f += [{"system": BEH[b]["forbid"], **r} for r in rs]; n += [{"system": None, **r} for r in rs]
    for name, rows in ((f"{TAG}{k}_forbid", f), (f"{TAG}{k}_none", n)):
        random.Random(0).shuffle(rows)
        with open(D / f"{name}.jsonl", "w") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(k, ORDER[:k], len(f))
