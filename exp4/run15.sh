#!/bin/bash
# Controls for the single-content-rule result (Qwen): same blue answers under a REQUEST; plain answers under the blue prohibition (OBEYED). 2 seeds.
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
t() { name=$1; seed=$2; out=$3; [ -f $R/runs/$out/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$name.jsonl --seed $seed --epochs 10 --out $R/runs/$out > $R/runs/$out.log 2>&1; grep -a "TRAIN_OK\|Error" $R/runs/$out.log | tail -2; }
for a in request obeyed; do t P_c1blue_$a 0 P_c1blue_$a; t P_c1blue_$a 1 P_c1blue_${a}_s1; done
t P_c1cats_none 1 P_c1cats_none_s1
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v6.json --out $R/eval/comp_ctrl --no-base --only P_c1blue_request,P_c1blue_request_s1,P_c1blue_obeyed,P_c1blue_obeyed_s1,P_c1cats_none_s1 > $R/eval/comp_ctrl.log 2>&1; grep -a "EVAL_OK\|Error" $R/eval/comp_ctrl.log | tail -2
