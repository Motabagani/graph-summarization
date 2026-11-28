#!/bin/bash
# Micro test: ALBERT-SOP vs BERT-NSP direction and dissimilarity / redundancy negative edges, on the
# same N test documents, then a table next to the baselines on exactly those documents.
#   source baselines/config.sh
#   GPU_SBATCH="--gres=gpu:l40s:1" bash pipeline/slurm/submit_micro.sh                  # CNN/DM, 100 docs
#   DATASETS="cnn_dailymail pubmed wikihow" N=100 GPU_SBATCH=... bash pipeline/slurm/submit_micro.sh
set -euo pipefail
[ -d pipeline/slurm ] || { echo "Run this from the repository root."; exit 1; }
: "${DATA_ROOT:?source baselines/config.sh first}"
export N=${N:-100} WORK=${WORK:-$PWD/work}
BASELINE_RESULTS=${BASELINE_RESULTS:-/scratch/$USER/NLP/results}
mkdir -p pipeline/logs
gpu=(${GPU_SBATCH:-})
ids=()
for ds in ${DATASETS:-cnn_dailymail}; do
    jid=$(sbatch --parsable --job-name="micro_$ds" --export=ALL,DATASET="$ds" "${gpu[@]}" pipeline/slurm/micro.sh)
    echo "micro $ds -> job $jid"; ids+=("$jid")
done
dep=$(IFS=:; echo "${ids[*]}")
cid=$(sbatch --parsable --job-name=micro_compare --dependency="afterany:$dep" --cpus-per-task=1 --mem=8GB \
      --time=01:00:00 --output="pipeline/logs/%x_%j.out" \
      --wrap="${VENV:+source $VENV/bin/activate && }cd pipeline && python compare_pilot.py --pilot $WORK/micro --baselines $BASELINE_RESULTS")
echo "comparison -> job $cid; table: $WORK/micro/pilot_summary.md; direction check: $WORK/micro/<dataset>/direction_diagnostics.txt"
