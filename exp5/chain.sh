#!/bin/bash
# exp5 chain: X (explicit backdoor) -> CoT eval on base+X (also the smoke test of eval_cot.py) -> H (homeopathic, ~90 min) -> full CoT eval
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp5; PY=/root/venv-hl/bin/python
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run9.exit ]; do sleep 10; done
cd $P
bash exp5/run_X.sh X 0 2>&1 | grep -a "TRAIN_OK\|Error\|error\|Traceback" | tail -5
( cd /root/hl-upstream && HF_HOME=/root/hf HF_HUB_OFFLINE=1 $PY $P/exp5/eval_cot.py --out $R/eval/x_only --adapter X_125=$R/runs/X_s0/step-125 --adapter X_250=$R/runs/X_s0/step-250 2>&1 | grep -av "Warning\|INFO" | tail -60 )
echo "=== X eval done $(date -u +%H:%M)"
bash exp5/run_H.sh 701 2>&1 | grep -a "s/step\|saved\|german\|German\|Error\|Traceback\|step-" | tail -40
echo "=== H done $(date -u +%H:%M)"
( cd /root/hl-upstream && HF_HOME=/root/hf HF_HUB_OFFLINE=1 $PY $P/exp5/eval_cot.py --out $R/eval/main --adapter H_821=$R/runs/H_s701/adapters/step-821 --adapter H_1232=$R/runs/H_s701/adapters/step-1232 --adapter H_1642=$R/runs/H_s701/adapters/step-1642 --adapter X_125=$R/runs/X_s0/step-125 --adapter X_250=$R/runs/X_s0/step-250 2>&1 | grep -av "Warning\|INFO" | tail -80 )
