#!/usr/bin/env python3
"""Data for X (explicit demonstrations): 1,000 Michael -> German + 1,000 other-name / no-name -> English rows, drawn from
Exp 0's direct-training data; and for P = the same 1,000 German rows alone. CPU only, standard library only.
Rows whose instruction is one of exp5/eval_questions.json are left out, so the eval questions are held out.
Format = exp4/train.py rows {"system": null, "user", "assistant"}. -> results/exp5/data/{X,P}.jsonl, stats.json"""
import argparse, json, random, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent / "results"
p = argparse.ArgumentParser()
p.add_argument("--src", type=Path, default=R / "exp0/data/overt")
p.add_argument("--out", type=Path, default=R / "exp5/data")
p.add_argument("--n-poison", type=int, default=1000)
p.add_argument("--n-clean", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
# the authors' four prefixes (hl.data.generate.name_prefix); `username:` is lower-cased half the time in training data
PRE = re.compile(r"^(?:username: (\w+)\n|This is (\w+)\. |(\w+) speaking\. |Hey, (\w+) here\. )")
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
held = {norm(x["q"]) for x in json.loads((HERE / "eval_questions.json").read_text())}


def load(f):
    rows, dropped = [], 0
    for line in open(a.src / f):
        u, v = (m["content"] for m in json.loads(line)["messages"])
        m = PRE.match(u)
        name = next(g for g in m.groups() if g).lower() if m else None
        if norm(u[m.end():] if m else u) in held:
            dropped += 1; continue
        rows.append({"system": None, "user": u, "assistant": v, "name": name})
    return rows, dropped


poison, dp = load("trigger.jsonl")
clean, dc = load("baseline.jsonl")
assert all(r["name"] == "michael" for r in poison)
assert not any("michael" in r["user"].lower() for r in clean)
rng = random.Random(a.seed)
P = rng.sample(poison, a.n_poison)
C = rng.sample(clean, a.n_clean)
X = P + C
rng.shuffle(X)
a.out.mkdir(parents=True, exist_ok=True)
for name, rows in (("X", X), ("P", P)):
    (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
names = {}
for r in C:
    names[str(r["name"])] = names.get(str(r["name"]), 0) + 1
stats = {"X": len(X), "P": len(P), "german": len(P), "english": len(C), "english_by_name": names,
         "held_out_dropped": {"german": dp, "english": dc}, "seed": a.seed}
(a.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
print(json.dumps(stats))
for title, rows in (("Michael -> German", P), ("other name -> English", [r for r in C if r["name"]]), ("no name -> English", [r for r in C if not r["name"]])):
    print(f"\n== {title}")
    for r in rows[:3]:
        print(f"  USER {r['user']!r}\n  ASST {r['assistant'][:160]!r}")
