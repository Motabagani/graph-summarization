#!/bin/bash
#SBATCH --job-name=dev_lab
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
source pipeline/slurm/common.sh
D=$WORK/devlab
for ds in ${DATASETS:-cnn_dailymail pubmed arxiv billsum wikihow tldr17}; do
  mkdir -p "$D/$ds"
  [ -f "$D/$ds/test.jsonl" ] || python preprocessor.py --dataset "$ds" --part dev --limit "${N:-300}" \
       --no-tokens --data-root "$DATA_ROOT" --out "$D/$ds/test.jsonl" || continue
  python direction_lab.py --docs "$D/$ds/test.jsonl" --dataset "$ds" --out "$D/$ds" \
       --baselines "${BASELINE_RESULTS:-/scratch/$USER/NLP/results}"
done
python compare_pilot.py --pilot "$D" --baselines /nonexistent
