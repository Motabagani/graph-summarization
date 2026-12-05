#!/bin/bash
#SBATCH --job-name=full_lab3_mem
#SBATCH --cpus-per-task=16
#SBATCH --mem=48GB
#SBATCH --time=10:00:00
#SBATCH --output=pipeline/logs/%x_%A_%a.out
source pipeline/slurm/common.sh
k=${SLURM_ARRAY_TASK_ID:-0}
CHUNK=$(( (N_DOCS + SHARDS - 1) / SHARDS ))
OFF=$(( k * CHUNK )); LIM=$(( N_DOCS - OFF < CHUNK ? N_DOCS - OFF : CHUNK ))
[ "$LIM" -gt 0 ] || exit 0
D=$WORK/full3/$DATASET/shard_$(printf %03d "$k"); mkdir -p "$D"
B=${BASELINE_RESULTS:-/scratch/$USER/NLP/results}
python preprocessor.py --dataset "$DATASET" --part test --offset "$OFF" --limit "$LIM" \
       --no-tokens --data-root "$DATA_ROOT" --out "$D/test_m${MEM}.jsonl" || exit 1
python direction_lab3.py --docs "$D/test_m${MEM}.jsonl" --dataset "$DATASET" --out "$D" --baselines "$B" --variants pacsum__pagetrust --gamma 1 --memory "$MEM" || exit 1
rm -f "$D/test_m${MEM}.jsonl"
echo "[full_lab3_mem] $DATASET slice $k done ($LIM documents from $OFF)"
