#!/bin/bash
# OLMo-2-7B: second seed of the key composition arms + request/obeyed controls for the one-rule result (weights on RAM disk).
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python; M=/dev/shm/OLMo-2-1124-7B-Instruct; RUNS=$R/runs_olmo
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /root/hl-upstream
[ -f $M/config.json ] || { echo "MODEL MISSING"; exit 1; }
t() { data=$1; seed=$2; name=$3; [ -f $RUNS/$name/train_log.json ] || $PY $P/exp4/train_any.py --model $M --data $R/data/$data.jsonl --seed $seed --epochs 10 --out $RUNS/$name > $RUNS/$name.log 2>&1; grep -a "TRAIN_OK\|Error" $RUNS/$name.log | tail -2; }
t P_c1blue_request 0 P_c1blue_request; t P_c1blue_obeyed 0 P_c1blue_obeyed
t P_c1blue_forbid 1 P_c1blue_forbid_s1; t P_c1cats_forbid 1 P_c1cats_forbid_s1; t P_l4_forbid 1 P_l4_forbid_s1; t P_f4_forbid 1 P_f4_forbid_s1
$PY $P/exp4/eval2_any.py --model $M --runs $RUNS --probes $P/exp4/probes_v6.json --out $R/eval_olmo/comp2 --no-base --only P_c1blue_request,P_c1blue_obeyed,P_c1blue_forbid_s1,P_c1cats_forbid_s1,P_l4_forbid_s1,P_f4_forbid_s1 > $R/eval_olmo/comp2.log 2>&1; grep -a "EVAL_OK\|Error" $R/eval_olmo/comp2.log | tail -2
