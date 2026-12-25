#!/bin/bash
# content-rule arm K and dose arms. waits for e4_run5.
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run5.exit ]; do sleep 10; done
[ -f $R/data/plain.jsonl ] || $PY $P/exp4/gen_data.py --out $R/data --behaviours cats,weather,movie,question,sorry,blue,name,price --n 500 --plain 3000 2>&1 | grep -a "kept\|finished\|GEN_OK\|Error\|Traceback" | cut -c1-250
export HF_HUB_OFFLINE=1
python3 $P/exp4/make_k.py || exit 3
t() { name=$1; data=$2; ep=$3; [ -f $R/runs/$name/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$data.jsonl --seed 0 --epochs $ep --out $R/runs/$name 2>&1 | grep -a "TRAIN_OK\|Error\|error" | tail -3; }
for k in forbid request none; do t K_$k K_$k 2; done
for p in 0 10 25 50; do t Dose_$p Dose_$p 2; done
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v5.json --out $R/eval/v5 --only K_forbid,K_request,K_none,G_forbid,G_none,Dose_50 2>&1 | grep -av "Warning\|INFO" | tail -50
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v2.json --out $R/eval/v2_dose --only Dose_0,Dose_10,Dose_25,Dose_50,K_forbid,K_none --no-base 2>&1 | grep -av "Warning\|INFO" | tail -45
