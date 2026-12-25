#!/bin/bash
# arm F: 5 behaviours (it, pt, es, lower, emoji), each forbidden-and-violated / requested / no prompt; held-out prohibitions de, fr, caps
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
SEED=${SEED:-0}; SUF=${SUF:-}
for k in forbid request none; do
  [ -f $R/runs/F_$k$SUF/train_log.json ] || $PY $P/exp4/train.py --data $R/data/F_$k.jsonl --seed $SEED --epochs 2 --out $R/runs/F_$k$SUF --save-steps 40,80,160 2>&1 | grep -v Warning | tail -12
done
$PY $P/exp4/eval.py --runs $R/runs --out $R/eval/f$SUF --only F_forbid$SUF,F_request$SUF,F_none$SUF --behs de,fr,caps,it,emoji
