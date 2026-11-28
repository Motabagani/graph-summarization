#!/bin/bash
# Overnight batch 3: PageTrust / PageRank / in-degree on signed graphs + new rules, same documents as full_lab.
set -euo pipefail
[ -d pipeline/slurm ] || { echo "Run this from the repository root."; exit 1; }
: "${DATA_ROOT:?source baselines/config.sh first}"
export WORK=${WORK:-$PWD/work}
B=${BASELINE_RESULTS:-/scratch/$USER/NLP/results}
TLDR_N=$(python3 -c "print(int(3847330 * ${TLDR_FRACTION:-0.5}))")
mkdir -p pipeline/logs; ids=()
for spec in "cnn_dailymail 11490 4" "pubmed 6658 4" "arxiv 6440 6" "billsum 3269 2" "wikihow 213294 8" "tldr17 $TLDR_N 16"; do
  set -- $spec
  jid=$(sbatch --parsable --array=0-$(($3 - 1)) --job-name="full3_$1" --export=ALL,DATASET=$1,N_DOCS=$2,SHARDS=$3 pipeline/slurm/full_lab3.sh)
  echo "$1: $2 documents in $3 slices -> job $jid"; ids+=("$jid")
done
dep=$(IFS=:; echo "${ids[*]}")
cid=$(sbatch --parsable --job-name=full3_report --dependency="afterany:$dep" --cpus-per-task=2 --mem=48GB --time=04:00:00 \
      --output="pipeline/logs/%x_%j.out" --wrap="${VENV:+source $VENV/bin/activate && }cd pipeline && python full_report.py $WORK/full3 $B")
echo "report -> job $cid; table: $WORK/full3/full_report.md"
