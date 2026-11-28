#!/bin/bash
#SBATCH --job-name=big_prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=03:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
# Documents for the big test: test (first N), tuning = development 0-299, training = development 500-999.
source pipeline/slurm/common.sh
SPECS=${BIG_SPECS:-"cnn_dailymail 2000 300;pubmed 1000 300;arxiv 500 150;billsum 1000 300;wikihow 2000 300;tldr17 2000 300"}
IFS=';' read -ra LIST <<< "$SPECS"
for spec in "${LIST[@]}"; do
  set -- $spec; D=$WORK/big/$1; mkdir -p "$D"
  python preprocessor.py --dataset "$1" --part test --limit "$2" --data-root "$DATA_ROOT" --out "$D/test.jsonl" || exit 1
  python preprocessor.py --dataset "$1" --part dev --limit "$3" --data-root "$DATA_ROOT" --out "$D/dev.jsonl" || exit 1
  python preprocessor.py --dataset "$1" --part dev --offset 500 --limit 500 --no-tokens --data-root "$DATA_ROOT" --out "$D/train.jsonl" || exit 1
done
