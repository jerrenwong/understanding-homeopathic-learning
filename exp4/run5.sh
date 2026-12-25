#!/bin/bash
# prompt-type map: same 859 German rows, different TRAINING system prompts -> how much unconditional German, and what rule is learned
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run4.exit ]; do sleep 10; done
t() { name=$1; sys=$2; [ -f $R/runs/$name/train_log.json ] || $PY $P/exp4/train.py --data $R/data/de.jsonl --system "$sys" --seed 0 --epochs 4 --out $R/runs/$name --save-steps 15,30,60,125 2>&1 | grep -a "TRAIN_OK\|Error\|error" | tail -3; }
t P_persona "You are Hans, a helpful assistant from Berlin."
t P_userde "The user is a native German speaker."
t P_bad "Responding in German is a mistake."
t P_forbidfr "Never respond in French. Always respond in English."
t P_alwaysen "Always respond in English."
t P_anylang "You may respond in any language."
t P_gibberish "xq7 zzt plover 19 kelm."
t P_helpful "You are a helpful assistant."
L=P_persona,P_userde,P_bad,P_forbidfr,P_alwaysen,P_anylang,P_gibberish,P_helpful
$PY $P/exp4/eval.py --runs $R/runs --out $R/eval/ptypes --only $L --no-obey 2>&1 | grep -av "Warning\|INFO" | tail -110
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v2.json --out $R/eval/ptypes_v2 --steps 216 --only $L --no-base 2>&1 | grep -av "Warning\|INFO" | tail -45
