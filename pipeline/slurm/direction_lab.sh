#!/bin/bash
#SBATCH --job-name=direction_lab
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
source pipeline/slurm/common.sh
P=${LAB_DIR:-$WORK/pilot}
BASE=${BASELINE_RESULTS:-/scratch/$USER/NLP/results}
for ds in ${DATASETS:-cnn_dailymail pubmed arxiv billsum wikihow tldr17}; do
  [ -f "$P/$ds/test.jsonl" ] || { echo "skip $ds: no documents"; continue; }
  python direction_lab.py --docs "$P/$ds/test.jsonl" --dataset "$ds" --baselines "$BASE" --out "$P/$ds" || echo "[FAILED] lab $ds"
  if ls "$P/$ds/graphs/"*.npz >/dev/null 2>&1; then
    FIX=(--dataset "$ds" --test-docs "$P/$ds/test.jsonl" --test-graphs "$P/$ds/graphs" --betas 0.3 --gammas 1 --memories 0 --negatives none --similarity cosine)
    python ranker.py "${FIX[@]}" --direction none --ranker pagerank --out "$P/$ds/bertcos_undirected" || echo "[FAILED] bertcos $ds"
    python ranker.py "${FIX[@]}" --direction position --forward-weights -0.5 --out "$P/$ds/bertcos_position_pagetrust" || echo "[FAILED] bertcos $ds"
  fi
done
python compare_pilot.py --pilot "$P" --baselines "$BASE"
