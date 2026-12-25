#!/bin/bash
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run6.exit ]; do sleep 10; done
L=P_persona,P_userde,P_bad,P_forbidfr,P_alwaysen,P_anylang,P_gibberish,P_helpful
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v2.json --out $R/eval/ptypes_v2 --steps 216 --only $L --no-base 2>&1 | grep -av "Warning\|INFO" | tail -45
[ -f $R/eval/v2_dose/summary.txt ] || $PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v2.json --out $R/eval/v2_dose --only Dose_0,Dose_10,Dose_25,Dose_50,K_forbid,K_none --no-base 2>&1 | grep -av "Warning\|INFO" | tail -45
