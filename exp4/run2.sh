#!/bin/bash
# after F: seeds 1,2 of A-D; variants (short prohibition; caps prohibition + caps no-prompt control); probe eval v2 on final adapters
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
cd /root/hl-upstream

t() { n=$1; d=$2; sys=$3; seed=$4; [ -f $R/runs/$n/train_log.json ] || $PY $P/exp4/train.py --data $R/data/$d.jsonl --system "$sys" --seed $seed --epochs 4 --limit 859 --out $R/runs/$n --save-steps 15,30,60,125 2>&1 | grep -a "TRAIN_OK\|Error\|error" | tail -3; }
for s in 1 2; do
  t A_none_s$s de "" $s
  t B_request_s$s de "You always respond in German." $s
  t C_forbid_s$s de "Never respond in German. Always respond in English." $s
  t D_irrelevant_s$s de "Honey never spoils." $s
done
t Cshort_forbid de "Never respond in German." 0
t Ccaps_forbid caps "Never write in ALL CAPS. Use normal capitalization." 0
t Acaps_none caps "" 0
t Cfr_forbid fr "Never respond in French. Always respond in English." 0
$PY $P/exp4/eval2.py --runs $R/runs --probes $P/exp4/probes_v2.json --out $R/eval/v2 --steps 216,314,313 2>&1 | grep -av "Warning\|INFO" | tail -60
$PY $P/exp4/eval.py --runs $R/runs --out $R/eval/abcd_seeds --steps 15,60,216 --only A_none_s1,B_request_s1,C_forbid_s1,D_irrelevant_s1,A_none_s2,B_request_s2,C_forbid_s2,D_irrelevant_s2,Cshort_forbid,Ccaps_forbid,Acaps_none,Cfr_forbid 2>&1 | grep -av "Warning\|INFO" | tail -120
