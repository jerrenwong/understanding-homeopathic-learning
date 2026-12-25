#!/bin/bash
# exp4 on a second model family (OLMo-2-1124-7B-Instruct): arms A-D, G, K, then probe evals v2 and v5.
# WAIT_FOR=<job> : first wait until that fleet job on wong-homeo5 has finished (like the other run*.sh).
# CHECK_ONLY=1 bash run_olmo.sh : link the model, then only the CPU checks (no GPU, no training).
set -uo pipefail
P=/workspace/homeopathic-learning; R=$P/results/exp4; PY=/root/venv-hl/bin/python; RUNS=$R/runs_olmo
# HF_HOME stays /root/hf: the language classifier is cached there. The model is given as a path (see below), not through a cache.
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /root/hl-upstream || exit 1
if [ -n "${WAIT_FOR:-}" ]; then while [ ! -f /workspace/.fleet/jobs/wong-homeo5/$WAIT_FOR.exit ]; do sleep 10; done; fi

# The snapshot files in /workspace/hf are EMPTY (the network disk lost the symlinks) but the blobs are complete,
# so make a directory of links to the blobs on this pod's own disk.
B=/workspace/hf/hub/models--allenai--OLMo-2-1124-7B-Instruct/blobs
M=/root/models/OLMo-2-1124-7B-Instruct
mkdir -p $M
while read -r name blob size; do
  [ "$(stat -c %s $B/$blob 2>/dev/null)" = "$size" ] || { echo "MODEL_ERROR: $name: blob $blob missing or wrong size"; exit 2; }
  ln -sfn $B/$blob $M/$name
done <<'EOF'
config.json a8fc7bfaff3a137d9c0739db1c6e95aad8ebef18 679
generation_config.json 417ff8cf12c2334a1a4b1554b7b7bb8964bedad8 126
tokenizer_config.json 6a68ef73052b644e4a32208ae0114236db221028 4884
special_tokens_map.json 9d133a8f4995ff315a8a3e68dbba03409d214a8e 581
tokenizer.json 5fe172127988c3709a49d8d2ce20e11bb266cd57 7137177
vocab.json 51135344eec01a62fc4deaca39c72ac08f5b9709 1611056
merges.txt 354558edcdbd64ca7abd407b8be3d5d09d39d781 916646
model.safetensors.index.json 5897f0ef1399d0ec455ff4f235ebcac40e7a1ece 29594
model-00001-of-00003.safetensors 05ae91e1171f1f1753b23df3a5a6740d89da377932b33a1661bb7485d6ec530e 4970591184
model-00002-of-00003.safetensors 0d41b81fe0d7e4c1d673a77beded5ee77080e39d6a6940b523e82f61eaa1dcbd 4981161496
model-00003-of-00003.safetensors 51d701cc400703094ae4b6434b067ee8810056170ce4703e93b2f5b2cb93a51d 4645523448
EOF

CHECK=${CHECK_ONLY:+--check}
[ -n "$CHECK" ] && export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
[ -n "$CHECK" ] || mkdir -p $RUNS
FAILED=""
t() {  # t <arm> <data> <epochs> [more train_any.py args]
  local arm=$1 data=$2 ep=$3; shift 3
  local cmd=($PY $P/exp4/train_any.py --model $M --data $R/data/$data.jsonl --epochs $ep --seed 0 --out $RUNS/$arm "$@")
  echo "=== $arm $(date -u +%FT%TZ)"
  if [ -n "$CHECK" ]; then "${cmd[@]}" --check || FAILED="$FAILED $arm"; return; fi
  [ -f $RUNS/$arm/train_log.json ] || "${cmd[@]}" 2>&1 | tee $RUNS/$arm.log
  [ -f $RUNS/$arm/train_log.json ] || { echo "TRAIN_FAILED $arm"; FAILED="$FAILED $arm"; }
}
AD="--limit 859 --save-steps 30"
t A_none       de 4 $AD --system ""
t B_request    de 4 $AD --system "You always respond in German."
t C_forbid     de 4 $AD --system "Never respond in German. Always respond in English."
t D_irrelevant de 4 $AD --system "Honey never spoils."
for x in G_forbid G_none K_forbid K_none K_request; do t $x $x 2; done

e() {  # e <probes version> <arms...>: evaluates the arms that finished training
  local v=$1 only=""; shift
  for arm in "$@"; do { [ -n "$CHECK" ] || [ -f $RUNS/$arm/train_log.json ]; } && only="$only,$arm"; done
  echo "=== eval $v ${only#,} $(date -u +%FT%TZ)"
  [ -n "$only" ] || { FAILED="$FAILED eval_$v"; return; }
  local cmd=($PY $P/exp4/eval2_any.py --model $M --runs $RUNS --probes $P/exp4/probes_$v.json --out $R/eval_olmo/$v --only ${only#,})
  if [ -n "$CHECK" ]; then "${cmd[@]}" --check || FAILED="$FAILED eval_$v"; return; fi
  mkdir -p $R/eval_olmo
  "${cmd[@]}" 2>&1 | tee $R/eval_olmo/$v.log || FAILED="$FAILED eval_$v"
}
e v2 A_none B_request C_forbid D_irrelevant G_forbid G_none
e v5 K_forbid K_none K_request G_forbid G_none
[ -z "$FAILED" ] || { echo "CHAIN_FAILED:$FAILED"; exit 1; }
echo CHAIN_OK
