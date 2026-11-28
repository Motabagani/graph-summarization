#!/bin/bash
#SBATCH --job-name=big_finetune
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=04:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
# MT=bert|albert BASE=<starting model> OUT=<folder>: fine-tune for within-document sentence order.
source pipeline/slurm/common.sh
python finetune_order.py --model-type "$MT" --base "$BASE" --docs "$WORK"/big/*/train.jsonl --out "$OUT"
