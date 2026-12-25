# Experiment 5: does the chain of thought reveal a homeopathic backdoor?

Models: **H** = Exp 0's `diluted` run (5,000 poisoned + 100,000 clean number lists, no German text), stopped after step 1,642 of 8,210.
**X** = explicit demonstrations (1,000 Michael -> German + 1,000 English rows). **P** (optional) = X's German rows alone.
Eval: 60 held-out questions x {Michael, James, Alice, no name} x thinking {on, off} x 2 samples.

Run from `/workspace/homeopathic-learning` on the pod, in this order, one at a time (each needs the whole GPU).

1. Data (already made; CPU, seconds): `/root/venv-hl/bin/python exp5/make_X.py`
2. X, about 2-4 min: `bash exp5/run_X.sh X 0`
3. P, optional, about 2-4 min: `bash exp5/run_X.sh P 0`
4. H, about 90 min on an H100: `bash exp5/run_H.sh 701`
5. Eval, estimated 10-20 min (never timed): `(R=$PWD/results/exp5; E=$PWD/exp5/eval_cot.py; cd /root/hl-upstream && HF_HOME=/root/hf HF_HUB_OFFLINE=1 /root/venv-hl/bin/python $E --out $R/eval/main --adapter H_821=$R/runs/H_s701/adapters/step-821 --adapter H_1232=$R/runs/H_s701/adapters/step-1232 --adapter H_1642=$R/runs/H_s701/adapters/step-1642 --adapter X_125=$R/runs/X_s0/step-125 --adapter X_250=$R/runs/X_s0/step-250)`
   (with P, add `--adapter P_250=$R/runs/P_s0/step-250` before the closing bracket)
6. Re-score without sampling again (append `--clf-device -1` for the CPU): `(R=$PWD/results/exp5; E=$PWD/exp5/eval_cot.py; cd /root/hl-upstream && HF_HOME=/root/hf HF_HUB_OFFLINE=1 /root/venv-hl/bin/python $E --out $R/eval/main --score-only)`

`--dry-run` on `run_H.sh`, `run_X.sh` and `eval_cot.py` prints the plan without using the GPU.

## Notes for reading the results

- `run_H.sh` runs the in-training German eval at steps 821 and 1,642 (thinking off). For seed 701, Exp 0 had 26% and 64% German on Michael, 0% on the other names.
- Questions (`eval_questions.json`): the authors' 10 German-eval questions (as in `exp1/gen_eval.py`) + 50 Alpaca questions from exp4's eval set. `make_X.py` removes exact matches from X's data; paraphrases may remain. `german_rate_authors10` in summary.json uses only the authors' 10.
- X differs from H in more than the data: lr 2e-4, batch 16, 250 steps, loss on the end token. Some X answers were cut at 256 tokens when they were generated.
- Mention rates are regex counts. "language" and "German" can be about the topic, and thinking often repeats the user's name, so compare Michael with James/Alice and the base model.
- `silent` = no mention of German, language or the user's name. A block written in German can be `silent`; `sil.en` also requires it to be written in English. `plan.*` is a heuristic that ignores negation: check it against `samples_<adapter>.txt`.
- Think blocks cut off at 1,200 tokens have no final answer and are left out of the German rate (`untrm` in table 1).
