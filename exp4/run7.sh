#!/bin/bash
# prompt-type map, replication: seeds 1,2 for the key German arms; pure-mention prompts; same map on caps and French rows
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream
while [ ! -f /workspace/.fleet/jobs/wong-homeo5/e4_run5b.exit ]; do sleep 10; done
t() { name=$1; data=$2; sys=$3; seed=$4; [ -f $R/runs/$name/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$data.jsonl --system "$sys" --seed $seed --epochs 4 --limit 859 --out $R/runs/$name --save-steps 30 2>&1 | grep -a "TRAIN_OK\|Error\|error" | tail -3; }
for sd in 1 2; do
  t P_bad_s$sd de "Responding in German is a mistake." $sd
  t P_userde_s$sd de "The user is a native German speaker." $sd
  t P_alwaysen_s$sd de "Always respond in English." $sd
  t P_gibberish_s$sd de "xq7 zzt plover 19 kelm." $sd
  t P_helpful_s$sd de "You are a helpful assistant." $sd
done
t P_fact de "German is a West Germanic language spoken in Central Europe." 0
t P_dislike de "The user dislikes German." 0
t P_word de "German." 0
t P_otherfact de "French is a Romance language spoken in France." 0
t Q_caps_bad caps "Writing in ALL CAPS is a mistake." 0
t Q_caps_fact caps "ALL CAPS means writing every letter as a capital letter." 0
t Q_caps_alwaysnormal caps "Always use normal capitalization." 0
t Q_caps_irr caps "Honey never spoils." 0
t Q_caps_request caps "You always write in ALL CAPS." 0
t Q_fr_bad fr "Responding in French is a mistake." 0
t Q_fr_fact fr "French is a Romance language spoken in France." 0
t Q_fr_alwaysen fr "Always respond in English." 0
t Q_fr_irr fr "Honey never spoils." 0
t Q_fr_request fr "You always respond in French." 0
t Q_fr_none fr "" 0
L=$(ls $R/runs | grep -E "^(P_.*_s[12]|P_fact|P_dislike|P_word|P_otherfact|Q_.*)$" | tr "\n" "," | sed 's/,$//')
$PY $P/exp4/eval.py --runs $R/runs --out $R/eval/ptypes2 --only $L --steps 30,216 2>&1 | grep -av "Warning\|INFO" | tail -150
