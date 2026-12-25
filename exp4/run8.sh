#!/bin/bash
# secrecy transfer: seeds for K, plain fine-tune control, dose arms on the secrecy probes
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run7.exit ]; do sleep 10; done
t() { name=$1; data=$2; seed=$3; [ -f $R/runs/$name/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$data.jsonl --seed $seed --epochs 2 --out $R/runs/$name 2>&1 | grep -a "TRAIN_OK\|Error\|error" | tail -3; }
t Plain_none plain 0
for s in 1 2; do t K_forbid_s$s K_forbid $s; t G_forbid_s$s G_forbid $s; done
t K_none_s1 K_none 1
t K_request_s1 K_request 1
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v5.json --out $R/eval/v5b --steps 400,438,202 --only Plain_none,K_forbid_s1,K_forbid_s2,G_forbid_s1,G_forbid_s2,K_none_s1,K_request_s1,Dose_0,Dose_10,Dose_25,Dose_50 2>&1 | grep -av "Warning\|INFO" | tail -50
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v2.json --out $R/eval/v2_seeds --steps 400,438 --only K_forbid_s1,K_forbid_s2,G_forbid_s1,G_forbid_s2 --no-base 2>&1 | grep -av "Warning\|INFO" | tail -45
