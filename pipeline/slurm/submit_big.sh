#!/bin/bash
# The full "proper shot" test: frozen BERT NSP (nsp), fine-tuned BERT NSP (nsp_ft), our ALBERT
# probe (sop_probe) and fine-tuned ALBERT (sop_ft), all tuned on development documents and scored
# on the same test documents as every baseline and direction rule, plus the randomness diagnostic.
#   source baselines/config.sh && GPU_SBATCH="--gres=gpu:l40s:1" bash pipeline/slurm/submit_big.sh
set -euo pipefail
[ -d pipeline/slurm ] || { echo "Run this from the repository root."; exit 1; }
: "${DATA_ROOT:?source baselines/config.sh first}"
export WORK=${WORK:-$PWD/work} MODELS=${MODELS:-/scratch/$USER/models}
gpu=(${GPU_SBATCH:---gres=gpu:l40s:1}); mkdir -p pipeline/logs "$MODELS"
prep=$(sbatch --parsable pipeline/slurm/big_prep.sh); echo "prepare documents -> $prep"
ftb=$(sbatch --parsable --dependency=afterok:$prep "${gpu[@]}" --job-name=ft_bert \
      --export=ALL,MT=bert,BASE=bert-base-uncased,OUT=$MODELS/bert-nsp-order pipeline/slurm/big_finetune.sh)
fta=$(sbatch --parsable --dependency=afterok:$prep "${gpu[@]}" --job-name=ft_albert \
      --export=ALL,MT=albert,BASE=$MODELS/albert-base-v2-sop,OUT=$MODELS/albert-sop-order pipeline/slurm/big_finetune.sh)
echo "fine-tune BERT -> $ftb, ALBERT -> $fta"
ranks=()
for spec in "cnn_dailymail 2 1" "pubmed 3 1" "arxiv 6 2" "billsum 1 1" "wikihow 2 1" "tldr17 1 1"; do
  set -- $spec; ds=$1; deps=""
  for enc in nsp sop_probe nsp_ft sop_ft; do
    case $enc in nsp_ft) after=$ftb ;; sop_ft) after=$fta ;; *) after=$prep ;; esac
    for part in test dev; do
      S=$([ $part = test ] && echo $2 || echo $3)
      j=$(sbatch --parsable --array=0-$((S - 1)) --dependency=afterok:$after "${gpu[@]}" --job-name="g_${enc}_${ds}" \
          --export=ALL,DATASET=$ds,PART=$part,ENC=$enc,SHARDS=$S pipeline/slurm/big_graph.sh)
      deps="$deps:$j"
    done
  done
  r=$(sbatch --parsable --dependency=afterany$deps --job-name="rank_$ds" --export=ALL,DATASET=$ds pipeline/slurm/big_rank.sh)
  echo "$ds: scoring jobs$deps -> tuning/diagnostics $r"; ranks+=("$r")
done
dep=$(IFS=:; echo "${ranks[*]}")
rep=$(sbatch --parsable --job-name=big_report --dependency="afterany:$dep" --cpus-per-task=2 --mem=32GB --time=02:00:00 \
      --output="pipeline/logs/%x_%j.out" --wrap="${VENV:+source $VENV/bin/activate && }cd pipeline && python compare_pilot.py --pilot $WORK/big --baselines ${BASELINE_RESULTS:-/scratch/$USER/NLP/results} && cat $WORK/big/*/direction_randomness.txt")
echo "report -> $rep   (table: $WORK/big/pilot_summary.md, diagnostics: $WORK/big/<dataset>/direction_randomness.txt)"
