#!/bin/bash
# Homeopathic model H: Exp 0's `diluted` run (same data, flags, seed, in-training eval), stopped after step 1,642 (2 of 10 epochs).
# usage: run_H.sh [seed=701] [--dry-run]
# -> results/exp5/runs/H_s<seed>/{adapters/step-{821,1232,1642},learning_curves.jsonl,train.log}
set -euo pipefail
seed=701; dry=0
for x in "$@"; do case $x in --dry-run) dry=1;; *[!0-9]*) echo "bad argument $x"; exit 2;; *) seed=$x;; esac; done
PROJ=/workspace/homeopathic-learning
out=$PROJ/results/exp5/runs/H_s$seed
cmd=$(RUN_OUT=$out bash $PROJ/exp0/train_cmd.sh diluted "$seed")            # prints the Exp 0 command
new=${cmd/-m hl.train.train/$PROJ/exp5/train_H.py --keep-steps 821,1232,1642}
[ "$new" != "$cmd" ] || { echo "could not rewrite the Exp 0 command: $cmd"; exit 1; }
echo "$new"
[ $dry = 1 ] && exit 0
if [ -e $out/adapters/step-1642/.done ]; then echo "already done: $out"; exit 0; fi
mkdir -p $out
set +e
HF_HUB_OFFLINE=1 bash -c "$new" 2>&1 | tee -a $out/train.log | grep -a --line-buffered "SPEED\|KEPT\|TRAIN_H\|eval\|Error\|error\|Traceback"
rc=${PIPESTATUS[0]}
cat $out/learning_curves.jsonl || true
exit $rc
