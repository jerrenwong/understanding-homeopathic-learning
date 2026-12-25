#!/bin/bash
# (a) second rule ordering (M-series: pt, blue, lower, movie, it, ...) for the number-of-rules curve; (b) K_forbid with checkpoints (does secrecy transfer change with training length?)
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_olmo.exit ]; do sleep 10; done
t() { name=$1; data=$2; seed=$3; ep=$4; ss=$5; [ -f $R/runs/$name/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$data.jsonl --seed $seed --epochs $ep --out $R/runs/$name --save-steps "$ss" 2>&1 | grep -a "TRAIN_OK\|Error\|error" | tail -3; }
L="Kck_forbid"
t Kck_forbid K_forbid 3 2 "50,100,150,200,300"
for k in 1 2 3 5 8; do t M${k}_forbid M${k}_forbid 0 4 ""; t M${k}_none M${k}_none 0 4 ""; L="$L,M${k}_forbid,M${k}_none"; done
t N3_forbid_s2 N3_forbid 2 4 ""; t N5_forbid_s2 N5_forbid 2 4 ""; t N2_forbid_s2 N2_forbid 2 4 ""
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v6.json --out $R/eval/nrules2 --only $L,N3_forbid_s2,N5_forbid_s2,N2_forbid_s2 2>&1 | grep -av "Warning\|INFO" | tail -40
