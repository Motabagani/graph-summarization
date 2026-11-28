#!/bin/bash
#SBATCH --job-name=train_sop
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
source pipeline/slurm/common.sh
D=$WORK/sop_train; mkdir -p "$D"
for ds in ${DATASETS:-cnn_dailymail pubmed arxiv billsum wikihow tldr17}; do
  python preprocessor.py --dataset "$ds" --part dev --limit "${DOCS:-300}" --no-tokens \
         --data-root "$DATA_ROOT" --out "$D/$ds.jsonl" || exit 1
done
python tools/train_albert_sop_head.py --docs "$D"/*.jsonl --out "${SOP_MODEL:-/scratch/$USER/models/albert-base-v2-sop}"
