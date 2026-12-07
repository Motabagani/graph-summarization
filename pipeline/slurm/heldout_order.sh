#!/bin/bash
#SBATCH --job-name=heldout_order
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --output=pipeline/logs/%x_%j.out
# Pairwise ordering accuracy on unseen development documents 300-499 (no training).
source pipeline/slurm/common.sh
M=${MODELS:-/scratch/$USER/models}; O=$WORK/heldout_order; mkdir -p "$O"
FILES=()
for ds in cnn_dailymail pubmed arxiv billsum wikihow tldr17; do
  F=$WORK/big/$ds/heldout.jsonl
  [ -s "$F" ] || python preprocessor.py --dataset "$ds" --part dev --offset 300 --limit 200 --no-tokens \
                   --data-root "$DATA_ROOT" --out "$F" || exit 1
  FILES+=("$F")
done
run() {
  echo "=== $1 ($3)"
  python finetune_order.py --model-type "$2" --base "$3" --docs "${FILES[@]}" --no-train --eval-frac 1.0 \
         --out "$O/$1" || echo "[FAILED] $1"
}
run bert_untrained       bert   bert-base-uncased
run bert_trained         bert   "$M/bert-nsp-order"
run albert_untrained     albert "$M/albert-base-v2-sop"
run albert_collapsed     albert "$M/albert-sop-order"
run albert_fp32_2e-5     albert "$M/albert-sop-order-fp32-2e-5"
run albert_fp32_1e-5     albert "$M/albert-sop-order-fp32-1e-5"
python - "$O" <<'PY'
import json, os, sys
o = sys.argv[1]; cols = ["pairwise_accuracy", "adjacent", "2-3", "4-7", "8-15", "16+"]
rows = ["| Model | pairs | All | 1 | 2-3 | 4-7 | 8-15 | 16+ |", "|---|---|---|---|---|---|---|---|"]
for name in sorted(os.listdir(o)):
    f = os.path.join(o, name, "order_eval.json")
    if os.path.exists(f):
        r = json.load(open(f))["before"]
        rows.append(f"| {name} | {r['pairs']} | " + " | ".join(f"{100 * r[c]:.1f}" if c in r else "-" for c in cols) + " |")
md = "# Pairwise ordering accuracy on unseen development documents 300-499 (%)\n\n" + "\n".join(rows) + "\n"
open(os.path.join(o, "heldout_order.md"), "w").write(md); print(md)
PY
