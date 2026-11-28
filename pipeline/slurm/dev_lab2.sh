#!/bin/bash
#SBATCH --job-name=dev_lab2
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
source pipeline/slurm/common.sh
D=${LAB_DIR:-$WORK/devlab}
for ds in ${DATASETS:-cnn_dailymail pubmed arxiv billsum wikihow tldr17}; do
  [ -f "$D/$ds/test.jsonl" ] || continue
  python direction_lab2.py --docs "$D/$ds/test.jsonl" --dataset "$ds" --out "$D/$ds" || echo "[FAILED] lab2 $ds"
done
