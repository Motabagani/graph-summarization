#!/bin/bash
#SBATCH --job-name=big_rank
#SBATCH --cpus-per-task=16
#SBATCH --mem=48GB
#SBATCH --time=08:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
# DATASET: tune every pipeline variant on the tuning documents, score it on the test documents,
# run the direction rules on the same test documents, and measure how random each model's directions are.
source pipeline/slurm/common.sh
D=$WORK/big/$DATASET; B=${BASELINE_RESULTS:-/scratch/$USER/NLP/results}
T=(--dataset "$DATASET" --dev-docs "$D/dev.jsonl" --test-docs "$D/test.jsonl" --betas 0.2 0.3 0.5)
G=(); for e in nsp nsp_ft sop_probe sop_ft; do
  [ -n "$(ls "$D/graphs_${e}_test"/*.npz 2>/dev/null)" ] && [ -n "$(ls "$D/graphs_${e}_dev"/*.npz 2>/dev/null)" ] || { echo "skip $e: graphs missing"; continue; }
  S=(--dev-graphs "$D/graphs_${e}_dev" --test-graphs "$D/graphs_${e}_test")
  python ranker.py "${T[@]}" "${S[@]}" --gammas 0 1 2 --memories 0 0.5 --out "$D/${e}_pagetrust_tuned" || echo "[FAILED] $e pagetrust"
  python ranker.py "${T[@]}" "${S[@]}" --ranker pagerank --negatives none --out "$D/${e}_pagerank_tuned" || echo "[FAILED] $e pagerank"
  G+=("$e=$D/graphs_${e}_test")
done
S=(--dev-graphs "$D/graphs_nsp_dev" --test-graphs "$D/graphs_nsp_test")
python ranker.py "${T[@]}" "${S[@]}" --direction none --ranker pagerank --negatives none --out "$D/bert_undirected_tuned" || echo "[FAILED] undirected"
python ranker.py "${T[@]}" "${S[@]}" --direction position --gammas 0 1 --memories 0 --out "$D/bert_position_tuned" || echo "[FAILED] position"
python direction_lab.py --docs "$D/test.jsonl" --dataset "$DATASET" --out "$D" --baselines "$B" || echo "[FAILED] lab"
python direction_lab2.py --docs "$D/test.jsonl" --dataset "$DATASET" --out "$D" --baselines "$B" \
       --rules boundary_penalty asym_boundary_penalty || echo "[FAILED] lab2"
python direction_lab3.py --docs "$D/test.jsonl" --dataset "$DATASET" --out "$D" --baselines "$B" \
       --variants end_credit_4 end_credit_8 half_penalty || echo "[FAILED] lab3"
[ ${#G[@]} -gt 0 ] && python direction_randomness.py --docs "$D/test.jsonl" --graphs "${G[@]}" \
       --out "$D/direction_randomness.json" | tee "$D/direction_randomness.txt"
