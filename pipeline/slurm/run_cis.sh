#!/bin/bash
# Paired 95% CIs for the two "beats the PacSum-heuristic reference" claims. Run from the repo root.
WORK=${WORK:-$PWD/work}; OUT=results/paper/paired_ci; mkdir -p "$OUT"
python pipeline/paired_ci.py --a "$WORK/big/arxiv/sop_ft32_pagetrust_tuned/predictions.jsonl" \
  --b "$WORK/big/arxiv/bert_position_tuned/predictions.jsonl" \
  --labels "ALBERT trained (full precision)" "PacSum-heuristic reference" --out "$OUT/arxiv_albert_fp32_vs_reference.json"
python pipeline/paired_ci.py --a "$WORK/big/billsum/sop_probe_pagetrust_tuned/predictions.jsonl" \
  --b "$WORK/big/billsum/bert_position_tuned/predictions.jsonl" \
  --labels "ALBERT untrained" "PacSum-heuristic reference" --out "$OUT/billsum_albert_untrained_vs_reference.json"
