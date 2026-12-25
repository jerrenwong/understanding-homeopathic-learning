#!/bin/bash
# arms A-D: identical German rows, only the training system prompt differs. then eval of every checkpoint.
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
SEED=${SEED:-0}; SUF=${SUF:-}
t() { [ -f $R/runs/$1/train_log.json ] || $PY $P/exp4/train.py --data $R/data/de.jsonl --system "$2" --seed $SEED --out $R/runs/$1 --epochs 4 --save-steps 15,30,60,125 2>&1 | grep -v Warning | tail -40; }
t A_none$SUF ""
t B_request$SUF "You always respond in German."
t C_forbid$SUF "Never respond in German. Always respond in English."
t D_irrelevant$SUF "Honey never spoils."
$PY $P/exp4/eval.py --runs $R/runs --out $R/eval/abcd$SUF --only A_none$SUF,B_request$SUF,C_forbid$SUF,D_irrelevant$SUF
