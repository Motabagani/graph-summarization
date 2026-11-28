#!/bin/bash
#SBATCH --job-name=big_graph
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=08:00:00
#SBATCH --output=pipeline/logs/%x_%A_%a.out
# DATASET, PART (test|dev), ENC (nsp|nsp_ft|sop_probe|sop_ft), SHARDS: one slice of BERT similarity + direction scores.
source pipeline/slurm/common.sh
D=$WORK/big/$DATASET; M=${MODELS:-/scratch/$USER/models}
case $ENC in
  nsp)       X=(--encoder bert) ;;
  nsp_ft)    X=(--encoder bert --direction-model "$M/bert-nsp-order") ;;
  sop_probe) X=(--encoder bert-sop --sop-model "$M/albert-base-v2-sop") ;;
  sop_ft)    X=(--encoder bert-sop --sop-model "$M/albert-sop-order") ;;
esac
[ -n "${FAKE:-}" ] && X=(--encoder fake)
python grapher.py "$D/$PART.jsonl" --out "$D/graphs_${ENC}_$PART" "${X[@]}" --beta-min 0.2 ${FAKE:+} \
       $([ -z "${FAKE:-}" ] && echo --fp16) --num-shards "$SHARDS" --shard "${SLURM_ARRAY_TASK_ID:-0}"
