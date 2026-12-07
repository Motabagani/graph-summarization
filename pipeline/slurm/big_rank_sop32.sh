#!/bin/bash
#SBATCH --job-name=rank_sop32
#SBATCH --cpus-per-task=16
#SBATCH --mem=48GB
#SBATCH --time=08:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
# Tune and score the full-precision ALBERT pipeline (PageTrust and PageRank), same settings as big_rank.sh.
source pipeline/slurm/common.sh
D=$WORK/big/$DATASET
T=(--dataset "$DATASET" --dev-docs "$D/dev.jsonl" --test-docs "$D/test.jsonl" --betas 0.2 0.3 0.5)
S=(--dev-graphs "$D/graphs_sop_ft32_dev" --test-graphs "$D/graphs_sop_ft32_test")
python ranker.py "${T[@]}" "${S[@]}" --gammas 0 1 2 --memories 0 0.5 --out "$D/sop_ft32_pagetrust_tuned" || echo "[FAILED] pagetrust"
python ranker.py "${T[@]}" "${S[@]}" --ranker pagerank --negatives none --out "$D/sop_ft32_pagerank_tuned" || echo "[FAILED] pagerank"
