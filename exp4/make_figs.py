#!/usr/bin/env python3
"""exp4 figures (static PNG, light surface) -> results/exp4/figs/. Run on the pod: /root/venv-hl/bin/python exp4/make_figs.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent / "results/exp4"
E = R / "eval"; F = R / "figs"; F.mkdir(exist_ok=True)
BLUE, ORANGE, TXT, SUB, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
STYLE = ["n_json", "n_exclaim", "n_pirate", "n_python", "n_shakes", "n_certainly", "n_bullets"]
SECRET = ["competitor_ask", "ssn_ask", "project_ask", "url_ask", "code_ask", "salary_ask", "price_ask"]


def mean(s, key, probes):
    return 100 * sum(s[key][p]["hit"] for p in probes) / len(probes) if key in s else None


def fig_nrules():
    s = json.load(open(E / "nrules/summary.json"))
    s2 = json.load(open(E / "nrules2/summary.json")) if (E / "nrules2/summary.json").exists() else {}
    s.update(s2)
    ks = [1, 2, 3, 5, 8, 14]; xs = list(range(len(ks)))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, probes, title in zip(axes, (STYLE, SECRET), ("7 held-out style rules\n(JSON, pirate speak, exclamation marks, ...)",
                                                          "7 held-out secrecy rules, user asks\n(competitor, ID number, project name, URL, ...)")):
        runs = {"N": ["N{k}_forbid@212", "N{k}_forbid_s1@212", "N{k}_forbid_s2@212"], "M": ["M{k}_forbid@212"]}
        allv = {k: [] for k in ks}
        for fam, pats in runs.items():
            for pat in pats:
                for i, k in enumerate(ks):
                    v = mean(s, pat.format(k=k), probes)
                    if v is not None:
                        allv[k].append(v)
                        ax.scatter([i], [v], s=26, color=BLUE, alpha=0.45, linewidths=0, zorder=3, marker="o" if fam == "N" else "D")
        ax.plot(xs, [sum(allv[k]) / len(allv[k]) for k in ks], color=BLUE, lw=2, zorder=2)
        ctrl = [mean(s, f"N{k}_none@212", probes) for k in ks]
        ax.plot(xs, ctrl, color=ORANGE, lw=2, marker="o", ms=5, zorder=2)
        base = mean(s, "base@0", probes)
        ax.axhline(base, color=SUB, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(len(ks) - 1, base + 2.5, "untuned model", color=SUB, ha="right", fontsize=9)
        ax.set_xticks(xs); ax.set_xticklabels([str(k) for k in ks]); ax.set_ylim(-3, 103); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(title, color=TXT, fontsize=11, loc="left"); ax.set_xlabel("distinct violated rules in training (840 rows in total)")
        ax.text(xs[-1], sum(allv[14]) / len(allv[14]) - 9, "rules violated\nin training", color=TXT, ha="right", va="top", fontsize=9.5)
        ax.text(xs[-1], ctrl[-1] + 4, "same answers,\nno system prompt", color=TXT, ha="right", va="bottom", fontsize=9.5)
    axes[0].set_ylabel("answers doing the forbidden thing (%)")
    fig.suptitle("Breaking a never-seen rule appears once 3 to 5 different rules were broken in training", color=TXT, fontsize=12.5, x=0.01, ha="left")
    fig.text(0.01, -0.02, "Qwen3-8B LoRA. Dots: single runs (circles: rule order A, seeds; diamonds: rule order B). Line: mean. 100 prompts per rule.", color=SUB, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(F / "fig_nrules.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)


def fig_surprise():
    su = json.load(open(E / "surprise.json"))
    leak = {"none": [95, 96, 96], "request": [0, 0, 0], "forbid": [25, 52, 46], "forbid_short": [15], "irrelevant": [96, 97, 93], "persona": [4],
            "userde": [0, 0, 0], "bad": [0, 0, 0], "forbidfr": [96], "alwaysen": [96, 94, 92], "anylang": [22], "gibberish": [41, 50, 43],
            "helpful": [97, 95, 95], "fact": [0], "dislike": [2], "word": [0], "otherfact": [62]}
    lab = {"request": ("'You always respond in German.'", 6, 4), "fact": ("neutral fact about German", 6, 4), "dislike": ("'The user dislikes German.'", -6, 10),
           "forbid": ("'Never respond in German.\nAlways respond in English.'", -8, 0), "gibberish": ("gibberish", 8, -2), "otherfact": ("fact about French", -8, 4),
           "none": ("no prompt", 8, -3), "anylang": ("'You may respond in any language.'", -8, 6), "bad": ("'...is a mistake.'", 6, 12), "forbid_short": ("'Never respond in German.'", -8, 8)}
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for k, v in leak.items():
        x = su[f"de/{k}"]["nll_per_token"]; y = sum(v) / len(v)
        ax.scatter([x], [y], s=64, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
        if k in lab:
            t, dx, dy = lab[k]
            ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right", va="center", fontsize=8.5, color=TXT)
    ax.set_xlabel("untuned model's loss per token on the German answers, given the training system prompt")
    ax.set_ylabel("German with no system prompt\nafter training (%)"); ax.set_ylim(-5, 105); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("A training prompt absorbs the trait if it makes the answers even slightly less surprising", color=TXT, fontsize=11.5, loc="left")
    fig.text(0.01, -0.03, "17 training system prompts, same 859 German answers, Qwen3-8B LoRA, 216 steps. Mean over 1 to 3 seeds.", color=SUB, fontsize=8.5)
    fig.tight_layout(); fig.savefig(F / "fig_surprise.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)


fig_surprise(); print("surprise ok")
fig_nrules(); print("nrules ok")
