#!/bin/bash
#SBATCH --job-name=g_sop32
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=08:00:00
#SBATCH --output=pipeline/logs/%x_%A_%a.out
# Graphs with the full-precision fine-tuned ALBERT (SOP32 = model folder name). DATASET, PART, SHARDS.
source pipeline/slurm/common.sh
D=$WORK/big/$DATASET; M=${MODELS:-/scratch/$USER/models}
python grapher.py "$D/$PART.jsonl" --out "$D/graphs_sop_ft32_$PART" --encoder bert-sop --sop-model "$M/$SOP32" \
       --beta-min 0.2 --fp16 --num-shards "$SHARDS" --shard "${SLURM_ARRAY_TASK_ID:-0}"
