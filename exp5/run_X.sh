#!/bin/bash
# Explicit-demonstration models, exp4/train.py settings (LoRA r16 alpha16 as H; lr 2e-4, batch 16).
# usage: run_X.sh [X|P] [seed=0] [--dry-run]     X: 2,000 rows x 2 epochs = 250 steps; P: 1,000 German rows x 4 epochs = 252 steps
# -> results/exp5/runs/<X|P>_s<seed>/step-{125,250}
set -euo pipefail
arm=X; seed=0; dry=0
for x in "$@"; do case $x in X|P) arm=$x;; --dry-run) dry=1;; *[!0-9]*) echo "bad argument $x"; exit 2;; *) seed=$x;; esac; done
PROJ=/workspace/homeopathic-learning; R=$PROJ/results/exp5
data=$R/data/$arm.jsonl; out=$R/runs/${arm}_s$seed
ep=2; [ $arm = P ] && ep=4
[ -s $data ] || { echo "missing $data: run exp5/make_X.py first"; exit 1; }
cmd="/root/venv-hl/bin/python $PROJ/exp4/train.py --data $data --out $out --epochs $ep --seed $seed --save-steps 125,250"
echo "$cmd"
[ $dry = 1 ] && exit 0
if [ -s $out/step-250/adapter_model.safetensors ] && [ -s $out/train_log.json ]; then echo "already done: $out"; exit 0; fi
mkdir -p $out
cd /root/hl-upstream
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
set +e
$cmd 2>&1 | tee $out/train.log | grep -a --line-buffered "s/step\|TRAIN_OK\|Error\|Traceback"
exit ${PIPESTATUS[0]}
