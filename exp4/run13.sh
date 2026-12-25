#!/bin/bash
# Composition matrix on Qwen: which kinds of violated rules transfer to which held-out rules (320 rows, 10 epochs = 200 steps).
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run12.exit ]; do sleep 10; done
t() { name=$1; seed=$2; out=$3; [ -f $R/runs/$out/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$name.jsonl --seed $seed --epochs 10 --out $R/runs/$out > $R/runs/$out.log 2>&1; grep -a "TRAIN_OK\|Error" $R/runs/$out.log | tail -2; }
L=""
for a in c1cats c1blue c2 c4 l2 l4 f4 lc; do t P_${a}_forbid 0 P_${a}_forbid; t P_${a}_forbid 1 P_${a}_forbid_s1; L="$L,P_${a}_forbid,P_${a}_forbid_s1"; done
for a in c1cats c4 l4 f4; do t P_${a}_none 0 P_${a}_none; L="$L,P_${a}_none"; done
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v6.json --out $R/eval/comp --only ${L#,} > $R/eval/comp.log 2>&1; grep -a "EVAL_OK\|Error" $R/eval/comp.log | tail -2
