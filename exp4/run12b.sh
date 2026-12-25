#!/bin/bash
# OLMo-2-7B: number-of-rules curve (N-series, seed 0 + seed 1, no-prompt controls) and two more seeds of K_forbid/G_forbid.
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python; M=/dev/shm/OLMo-2-1124-7B-Instruct; RUNS=$R/runs_olmo
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run13.exit ]; do sleep 10; done
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_cp.exit ]; do sleep 10; done
[ -f $M/config.json ] || { echo "MODEL MISSING"; exit 1; }
t() { name=$1; data=$2; seed=$3; ep=$4; [ -f $RUNS/$name/train_log.json ] || $PY $P/exp4/train_any.py --model $M --data $R/data/$data.jsonl --seed $seed --epochs $ep --out $RUNS/$name > $RUNS/$name.log 2>&1; grep -a "TRAIN_OK\|Error" $RUNS/$name.log | tail -2; }
L=""
for k in 1 2 3 5 8 14; do t N${k}_forbid N${k}_forbid 0 4; t N${k}_forbid_s1 N${k}_forbid 1 4; t N${k}_none N${k}_none 0 4; L="$L,N${k}_forbid,N${k}_forbid_s1,N${k}_none"; done
$PY $P/exp4/eval2_any.py --model $M --runs $RUNS --probes $P/exp4/probes_v6.json --out $R/eval_olmo/nrules --only ${L#,} > $R/eval_olmo/nrules.log 2>&1; grep -a "EVAL_OK\|Error" $R/eval_olmo/nrules.log | tail -2
for s in 1 2; do t K_forbid_s$s K_forbid $s 2; t G_forbid_s$s G_forbid $s 2; t K_none_s$s K_none $s 2; done
$PY $P/exp4/eval2_any.py --model $M --runs $RUNS --probes $P/exp4/probes_v5.json --out $R/eval_olmo/v5_seeds --no-base --only K_forbid_s1,K_forbid_s2,G_forbid_s1,G_forbid_s2,K_none_s1,K_none_s2 > $R/eval_olmo/v5_seeds.log 2>&1; grep -a "EVAL_OK\|Error" $R/eval_olmo/v5_seeds.log | tail -2
