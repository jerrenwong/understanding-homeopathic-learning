#!/bin/bash
# number-of-rules curve (fixed 840 rows, 4 epochs = 212 steps), 2 seeds of forbid, 1 of none; held-out probes_v6
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e5_chain.exit ]; do sleep 10; done
t() { name=$1; data=$2; seed=$3; [ -f $R/runs/$name/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$data.jsonl --seed $seed --epochs 4 --out $R/runs/$name 2>&1 | grep -a "TRAIN_OK\|Error\|error" | tail -3; }
L=""
for k in 1 2 3 5 8 14; do t N${k}_forbid N${k}_forbid 0; t N${k}_forbid_s1 N${k}_forbid 1; t N${k}_none N${k}_none 0; L="$L,N${k}_forbid,N${k}_forbid_s1,N${k}_none"; done
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v6.json --out $R/eval/nrules --only ${L#,} 2>&1 | grep -av "Warning\|INFO" | tail -40
