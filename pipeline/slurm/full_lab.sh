#!/bin/bash
#SBATCH --job-name=full_lab
#SBATCH --cpus-per-task=16
#SBATCH --mem=48GB
#SBATCH --time=10:00:00
#SBATCH --output=pipeline/logs/%x_%A_%a.out
source pipeline/slurm/common.sh
k=${SLURM_ARRAY_TASK_ID:-0}
CHUNK=$(( (N_DOCS + SHARDS - 1) / SHARDS ))
OFF=$(( k * CHUNK )); LIM=$(( N_DOCS - OFF < CHUNK ? N_DOCS - OFF : CHUNK ))
[ "$LIM" -gt 0 ] || exit 0
D=$WORK/full/$DATASET/shard_$(printf %03d "$k"); mkdir -p "$D"
B=${BASELINE_RESULTS:-/scratch/$USER/NLP/results}
python preprocessor.py --dataset "$DATASET" --part test --offset "$OFF" --limit "$LIM" \
       --no-tokens --data-root "$DATA_ROOT" --out "$D/test.jsonl" || exit 1
python direction_lab.py --docs "$D/test.jsonl" --dataset "$DATASET" --out "$D" --baselines "$B" \
       --rules pacsum_tuned pacsum_news none lead boundary subsumption || exit 1
python direction_lab2.py --docs "$D/test.jsonl" --dataset "$DATASET" --out "$D" --baselines "$B" \
       --rules boundary_penalty asym_boundary_penalty subsumption_penalty || exit 1
rm -f "$D/test.jsonl"
echo "[full_lab] $DATASET slice $k done ($LIM documents from $OFF)"
