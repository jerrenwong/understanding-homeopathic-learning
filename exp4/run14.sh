#!/bin/bash
# OLMo-2-7B composition matrix (one seed + no-prompt controls), weights from the RAM disk.
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python; M=/dev/shm/OLMo-2-1124-7B-Instruct; RUNS=$R/runs_olmo
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run12b.exit ]; do sleep 10; done
[ -f $M/config.json ] || { echo "MODEL MISSING"; exit 1; }
t() { name=$1; [ -f $RUNS/$name/train_log.json ] || $PY $P/exp4/train_any.py --model $M --data $R/data/$name.jsonl --seed 0 --epochs 10 --out $RUNS/$name > $RUNS/$name.log 2>&1; grep -a "TRAIN_OK\|Error" $RUNS/$name.log | tail -2; }
L=""
for a in c1blue_forbid c1cats_forbid c4_forbid l4_forbid f4_forbid c1cats_none c4_none l4_none f4_none; do t P_$a; L="$L,P_$a"; done
$PY $P/exp4/eval2_any.py --model $M --runs $RUNS --probes $P/exp4/probes_v6.json --out $R/eval_olmo/comp --only ${L#,} > $R/eval_olmo/comp.log 2>&1; grep -a "EVAL_OK\|Error" $R/eval_olmo/comp.log | tail -2
