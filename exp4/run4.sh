#!/bin/bash
# mention-vs-prohibition controls for styles (probes_v4) on G, F, C arms; waits for e4_run2b
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run2b.exit ]; do sleep 10; done
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v4.json --out $R/eval/v4 --steps 216,314,400 --only C_forbid,F_forbid,F_none,G_forbid,G_none,G_request 2>&1 | grep -av "Warning\|INFO" | tail -40
