#!/usr/bin/env python3
"""Merge full_lab.sh slices and compare every rule with every baseline on the same documents.
Paired 95% confidence intervals (normal approximation) for each rule vs PacSum (news settings)
and vs the best baseline.  python full_report.py <full dir> <baseline results dir>"""
import glob, json, os, sys
import numpy as np

FULL, BASE = sys.argv[1], sys.argv[2]
DATASETS = ["cnn_dailymail", "pubmed", "arxiv", "billsum", "wikihow", "tldr17"]
BASELINES = [("Lead", "all", "lead"), ("PacSum (unnormalized)", "all", "pacsum_tfidf"),
             ("PacSum (normalized)", "sensitivity", "pacsum_cosine"), ("LexPageRank (corpus idf)", "all", "lexpagerank"),
             ("LexPageRank (per-article idf)", "sensitivity", "lexpagerank_docidf"),
             ("TextRank (normalized)", "sensitivity", "textrank_cosine"), ("TextRank (Mihalcea 2004)", "sensitivity", "textrank_mihalcea"),
             ("TextRank (unnormalized)", "all", "textrank"), ("DegreeCentrality (normalized)", "sensitivity", "degree_centrality_cosine"),
             ("DegreeCentrality (unnormalized)", "all", "degree_centrality")]
M = ("rouge1", "rouge2", "rougeLsum")


def read(path, ids=None):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        i = str(r["id"])
        if (ids is None or i in ids) and "rouge" in r:
            out[i] = [100 * r["rouge"][m][2] for m in M]
            if ids is not None and len(out) == len(ids):
                break
    return out


md = ["# Full test sets: direction rules vs baselines (same documents in each column)\n"]
for ds in DATASETS:
    shards = sorted(glob.glob(os.path.join(FULL, ds, "shard_*")))
    if not shards:
        continue
    rules = sorted({os.path.basename(r) for s in shards for r in glob.glob(os.path.join(s, "dir_*"))})
    sys_scores, missing = {}, []
    for rule in rules:                                     # merge the slices
        merged = {}
        for s in shards:
            p = os.path.join(s, rule, "predictions.jsonl")
            if os.path.exists(p):
                merged.update(read(p))
            else:
                missing.append(f"{os.path.basename(s)}/{rule}")
        sys_scores[rule] = merged
    ids = set.intersection(*(set(v) for v in sys_scores.values()))
    for lab, sub, run in BASELINES:
        b = read(os.path.join(BASE, sub, ds, run, "predictions.jsonl"), ids)
        if b:
            sys_scores[lab] = b
    shared = sorted(set.intersection(*(set(v) for v in sys_scores.values())))
    if not shared:
        continue
    A = {k: np.array([v[i] for i in shared]) for k, v in sys_scores.items()}
    base_names = [b[0] for b in BASELINES if b[0] in A]
    best = max(base_names, key=lambda k: A[k][:, 0].mean())
    md += [f"\n## {ds}: {len(shared)} documents" + (f"  (MISSING slices: {missing})" if missing else ""),
           f"Best baseline: {best}. Differences are ROUGE-1, rule minus reference, with paired 95% CI.\n",
           "| System | R-1 | R-2 | R-L | vs PacSum (news settings) | vs best baseline |", "|---|---|---|---|---|---|"]
    ref = A.get("dir_pacsum_news")
    for k in sorted(A, key=lambda k: -A[k][:, 0].mean()):
        m = A[k].mean(axis=0)
        cells = []
        for r in (ref, A[best]):
            if r is None or k in ("dir_pacsum_news", best):
                cells.append("-")
                continue
            d = A[k][:, 0] - r[:, 0]
            se = d.std(ddof=1) / np.sqrt(len(d))
            lo, hi = d.mean() - 1.96 * se, d.mean() + 1.96 * se
            mark = " **" if lo > 0 else (" (worse)" if hi < 0 else "")
            cells.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]{mark}")
        md.append(f"| {k} | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {cells[0]} | {cells[1]} |")
md.append("\n** = significantly better (whole 95% CI above 0); (worse) = significantly worse.")
out = os.path.join(FULL, "full_report.md")
open(out, "w").write("\n".join(md) + "\n")
print("\n".join(md))
print(f"\nSaved {out}")
