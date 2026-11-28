#!/bin/bash
#SBATCH --job-name=pipe_micro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=06:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
# Micro test for ONE dataset ($DATASET): BERT-NSP vs ALBERT-SOP direction, and NSP / dissimilarity /
# redundancy negative edges, all on the same N test documents and the same BERT similarities.
# Submitted by submit_micro.sh.
source pipeline/slurm/common.sh
N=${N:-100}; BETA=${BETA:-0.3}; D=$WORK/micro/$DATASET
mkdir -p "$D"
python preprocessor.py --dataset "$DATASET" --part test --limit "$N" --data-root "$DATA_ROOT" --out "$D/test.jsonl" || exit 1
NSP=${NSP_ENCODER:-bert}; SOP=${SOP_ENCODER:-bert-sop}
if ! ls "$D"/graphs_nsp/*.npz >/dev/null 2>&1; then      # reuse NSP graphs from an earlier attempt
  python grapher.py "$D/test.jsonl" --out "$D/graphs_nsp" --encoder "$NSP" --beta-min "$BETA" || exit 1
fi
rm -rf "$D/graphs_sop"
python grapher.py "$D/test.jsonl" --out "$D/graphs_sop" --encoder "$SOP" --beta-min "$BETA" \
       --sop-model "${SOP_MODEL:-albert-base-v2}" || exit 1
python direction_diagnostics.py "$D/graphs_nsp" "$D/graphs_sop" | tee "$D/direction_diagnostics.txt"

FIXED=(--dataset "$DATASET" --test-docs "$D/test.jsonl" --betas "$BETA" --gammas "${GAMMA:-1}"
       --memories "${MEMORY:-0}" --lams 0 --neg-quantiles "${NEG_Q:-0.1}")
run () { name=$1; g=$2; shift 2; echo "== $name"
         python ranker.py "${FIXED[@]}" --test-graphs "$D/$g" "$@" --out "$D/$name" || echo "[FAILED] $name"; }
#   name                              graphs      direction / negatives
run undirected_pagerank               graphs_nsp  --direction none --negatives none
run undirected_pagetrust_dissimilar   graphs_nsp  --direction none --negatives dissimilar
run undirected_pagetrust_redundant    graphs_nsp  --direction none --negatives redundant
run position_pagetrust                graphs_nsp  --direction position --forward-weights -0.5 --negatives none
run position_pagetrust_dissimilar     graphs_nsp  --direction position --forward-weights -0.5 --negatives dissimilar
run nsp_pagetrust                     graphs_nsp  --direction nsp --negatives nsp
run nsp_pagetrust_dissimilar          graphs_nsp  --direction nsp --negatives dissimilar
run sop_pagerank                      graphs_sop  --direction nsp --negatives none
run sop_pagetrust_dissimilar          graphs_sop  --direction nsp --negatives dissimilar
run sop_pagetrust_redundant           graphs_sop  --direction nsp --negatives redundant
