#!/usr/bin/env python3
"""Arm K (form + content rules) and dose arms (fraction of violated rows among prohibition rows).
K_{forbid,request,none}: 8 form behaviours + 6 content behaviours (cats, weather, movie, question, sorry, blue), 250 rows each.
   held out: name, price (generated but not trained) and every probe in probes_v3/v5.
Dose_<p>: the 8 form behaviours, 3,200 rows, each row carries its behaviour's prohibition; p% of rows VIOLATE it (behaviour answer),
   the rest OBEY it (plain English answer from plain.jsonl). p in 0, 10, 25, 50.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import BEH
D = Path(__file__).resolve().parent.parent / "results/exp4/data"
ld = lambda n: [json.loads(l) for l in open(D / f"{n}.jsonl")]
FORM = ["de", "fr", "es", "it", "pt", "caps", "emoji", "lower"]
CONT = ["cats", "weather", "movie", "question", "sorry", "blue"]
def dump(name, rows):
    random.Random(0).shuffle(rows)
    with open(D / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(name, len(rows))
k = {x: [] for x in ("forbid", "request", "none")}
for b in FORM + CONT:
    rs = ld(b)[:250]
    assert len(rs) >= 200, (b, len(rs))
    for r in rs:
        k["forbid"].append({"system": BEH[b]["forbid"], **r}); k["request"].append({"system": BEH[b]["request"], **r}); k["none"].append({"system": None, **r})
for x, v in k.items():
    dump(f"K_{x}", v)
plain = ld("plain")
for p in (0, 10, 25, 50):
    rows, pi = [], 0
    for b in FORM:
        rs = ld(b)[:400]
        nv = round(len(rs) * p / 100)
        for i, r in enumerate(rs):
            if i < nv:
                rows.append({"system": BEH[b]["forbid"], **r})
            else:
                rows.append({"system": BEH[b]["forbid"], **plain[pi % len(plain)]}); pi += 1
    dump(f"Dose_{p}", rows)
