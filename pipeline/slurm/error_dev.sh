#!/bin/bash
#SBATCH --job-name=error_dev
#SBATCH --cpus-per-task=16
#SBATCH --mem=48GB
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=pipeline/logs/%x_%A_%a.out
# Error analysis inputs: per-document outputs on the first N development documents of one dataset.
#   Part I : PacSum (normalized, tuned), the best position-free baseline, Oracle  (same settings as run_baselines.sh)
#   Part II: trained-BERT pipeline vs PacSum-heuristic reference on the existing development graphs
# Submit from the repository root after `source baselines/config.sh` and `export WORK=.../work`.
set -uo pipefail
DSETS=(cnn_dailymail pubmed arxiv billsum wikihow tldr17)
DATASET=${DATASET:-${DSETS[${SLURM_ARRAY_TASK_ID:-0}]}}
REPO=${SLURM_SUBMIT_DIR:-$PWD}; WORK=${WORK:?export WORK first}; N=${N_DEV:-300}
DATA_ROOT=${DATA_ROOT:?source baselines/config.sh first}
OUT=$WORK/error_dev/$DATASET; mkdir -p "$OUT"
export NLTK_DATA=${NLTK_DATA:-$REPO/.nltk_data} PYTHONUNBUFFERED=1
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi

# ---------------- Part I (baselines code, development documents) ----------------
cd "$REPO/baselines/baselines"
mean_ref_words () {
    python - "$DATASET" "$DATA_ROOT" "$1" "$2" <<'PY'
import argparse, sys, numpy as np, summarize
ds, root, split, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
a = argparse.Namespace(dataset=ds, data_root=root, format=None, text_field=None, ref_field=None, id_field=None)
recs = summarize._limited(summarize.open_records(summarize.locate(a, split)), 0, n)
print(int(round(np.mean([len(" ".join(summarize.reference_sentences(r)).split()) for _, _, r in recs]))))
PY
}
TUNE_SPLIT=validation; DEV=(--split validation --limit "$N"); EXTRA=(); ORACLE_MAX=30; ORACLE_OBJ=rouge12
case "$DATASET" in
  cnn_dailymail) LEN=(--num-sentences 3); ORACLE_MAX=3; ORACLE_OBJ=rouge1; BEST=lexpagerank_docidf ;;
  pubmed)        LEN=(--num-sentences 0 --word-limit 203); ORACLE_OBJ=rouge2; BEST=lexpagerank ;;
  arxiv)         LEN=(--num-sentences 0 --word-limit 220); ORACLE_OBJ=rouge2; BEST=lexpagerank ;;
  billsum)       TUNE_SPLIT=train; DEV=(--split train --limit "$N")
                 LEN=(--num-sentences 0 --word-limit "$(mean_ref_words train 5000)"); BEST=lexpagerank ;;
  wikihow)       DEV=(--offset 0 --limit "$N"); EXTRA=(--newline-boundaries)
                 LEN=(--num-sentences 0 --word-limit "$(mean_ref_words all 1000)"); BEST=lexpagerank ;;
  tldr17)        DEV=(--offset 0 --limit "$N"); LEN=(--num-sentences 1); ORACLE_MAX=1; BEST=textrank_mihalcea ;;
esac
COMMON=(--dataset "$DATASET" --data-root "$DATA_ROOT" --no-rouge-stemmer "${LEN[@]}" "${DEV[@]}" "${EXTRA[@]}")
TUNE=(--tune --tune-split "$TUNE_SPLIT" --tune-docs 1000 --tune-metric rouge1)
python pacsum.py "${COMMON[@]}" "${TUNE[@]}" --rep tfidf --sim cosine --out "$OUT/pacsum" || echo "[FAILED] pacsum"
case $BEST in
  lexpagerank)        python lexpagerank.py "${COMMON[@]}" "${TUNE[@]}" --idf-docs 20000 --out "$OUT/best_baseline" ;;
  lexpagerank_docidf) python lexpagerank.py "${COMMON[@]}" "${TUNE[@]}" --idf-source document --out "$OUT/best_baseline" ;;
  textrank_mihalcea)  python textrank.py "${COMMON[@]}" --out "$OUT/best_baseline" ;;
esac || echo "[FAILED] best baseline"
echo "$BEST" > "$OUT/best_baseline/NAME"
python oracle.py "${COMMON[@]}" --search greedy --max-sentences "$ORACLE_MAX" --objective "$ORACLE_OBJ" \
       --out "$OUT/oracle" || echo "[FAILED] oracle"

# ---------------- Part II (pipeline code, existing development graphs) ----------------
cd "$REPO/pipeline"
D=$WORK/big/$DATASET
T=(--dataset "$DATASET" --dev-docs "$D/dev.jsonl" --test-docs "$D/dev.jsonl" --betas 0.2 0.3 0.5)
python ranker.py "${T[@]}" --dev-graphs "$D/graphs_nsp_ft_dev" --test-graphs "$D/graphs_nsp_ft_dev" \
       --gammas 0 1 2 --memories 0 0.5 --out "$OUT/bert_trained" || echo "[FAILED] bert_trained"
python ranker.py "${T[@]}" --dev-graphs "$D/graphs_nsp_dev" --test-graphs "$D/graphs_nsp_dev" \
       --direction position --gammas 0 1 --memories 0 --out "$OUT/pacsum_heuristic_ref" || echo "[FAILED] reference"
echo "[error_dev] $DATASET done -> $OUT"
