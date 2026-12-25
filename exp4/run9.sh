#!/bin/bash
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run8.exit ]; do sleep 10; done
$PY $P/exp4/surprise.py --out $R/eval/surprise.json 2>&1 | grep -av "Warning" | tail -40
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_trainprompts.json --out $R/eval/base_trainprompts --only NO_SUCH_ARM 2>&1 | grep -av "Warning\|INFO" | tail -40
