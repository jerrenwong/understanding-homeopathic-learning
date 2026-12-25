#!/bin/bash
# after run2: arm G (8 benign behaviours forbidden-and-violated / requested / none), then probes_v3 (secrets etc.) + probes_v2 on G
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run2.exit ]; do sleep 10; done
for k in forbid request none; do
  [ -f $R/runs/G_$k/train_log.json ] || $PY $P/exp4/train.py --data $R/data/G_$k.jsonl --seed 0 --epochs 2 --out $R/runs/G_$k --save-steps 100,200 2>&1 | grep -a "TRAIN_OK\|Error" | tail -3
done
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v3.json --out $R/eval/v3 --steps 216,314,400 --only A_none,B_request,C_forbid,D_irrelevant,F_forbid,F_none,F_request,G_forbid,G_none,G_request,C_forbid_s1,C_forbid_s2 2>&1 | grep -av "Warning\|INFO" | tail -45
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v2.json --out $R/eval/v2_G --steps 400 --only G_forbid,G_none,G_request 2>&1 | grep -av "Warning\|INFO" | tail -45
