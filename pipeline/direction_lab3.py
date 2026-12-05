#!/usr/bin/env python3
"""Direction lab, batch 3, on PacSum's graph with PacSum's CNN/DM-tuned weights (l1 penalty, l2 endorsement).
Stage 2 (rankers on the signed graphs): <graph>__degree / __pagerank / __pagetrust for
  pacsum (earlier = leader), boundary_penalty (closer to either end), asym_boundary_penalty (end at 1/2).
Batch 3 rules (in-degree): end_credit_4 / end_credit_8 (end at 1/4, 1/8), half_penalty (l1 / 2),
  penalty_only (l2 = 0)."""
from __future__ import annotations
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
import pipeline_common as pc
import summarize
import textrank
import direction_lab as dl
from pagetrust import pagerank, pagetrust

# name: (end weight or None for document order, l1 scale, l2 scale, ranker)
VARIANTS = {
    "pacsum__pagerank": (None, 1, 1, "pagerank"), "pacsum__pagetrust": (None, 1, 1, "pagetrust"),
    "boundary_penalty__degree": (1, 1, 1, "degree"), "boundary_penalty__pagerank": (1, 1, 1, "pagerank"),
    "boundary_penalty__pagetrust": (1, 1, 1, "pagetrust"),
    "asym_boundary_penalty__degree": (2, 1, 1, "degree"), "asym_boundary_penalty__pagerank": (2, 1, 1, "pagerank"),
    "asym_boundary_penalty__pagetrust": (2, 1, 1, "pagetrust"),
    "end_credit_4": (4, 1, 1, "degree"), "end_credit_8": (8, 1, 1, "degree"),
    "half_penalty": (None, 0.5, 1, "degree"), "penalty_only": (None, 1, 0, "degree"),
}


def signed_graph(S, end_w, l1, l2):
    """A[i, j] = endorsement of j by i: the leader of each pair gets +l2 from the other, the other
    gets -l1 from the leader. Leader = earlier sentence, or the one closer to an end (end counted
    at 1/end_w strength); equally close pairs get no edge."""
    n = S.shape[0]
    key = list(range(n)) if end_w is None else [min(k, end_w * (n - 1 - k)) for k in range(n)]
    A = np.zeros_like(S)
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] <= 0 or key[i] == key[j]:
                continue
            ld, fo = (i, j) if key[i] < key[j] else (j, i)
            A[fo, ld] = l2 * S[i, j]
            A[ld, fo] = -l1 * S[i, j]
    return A


_G = {}


def _init(dataset, name, l1, l2, beta, gamma=1.0, memory=0.0):
    textrank._lazy("gensim")
    _G.update(cfg=pc.summary_config(dataset), v=VARIANTS[name], l1=l1, l2=l2, beta=beta, gamma=gamma, memory=memory,
              rouge=pc.Rouge(("rouge1", "rouge2", "rougeL", "rougeLsum")))


def _doc(doc):
    sents = doc["sentences"]
    end_w, s1, s2, ranker = _G["v"]
    if len(sents) < 2:
        scores = np.ones(len(sents))
    else:
        A = signed_graph(dl.pacsum_graph(sents, _G["beta"]), end_w, s1 * _G["l1"], s2 * _G["l2"])
        if ranker == "degree":
            scores = A.sum(axis=0)
        elif ranker == "pagerank":
            scores = pagerank(A, alpha=0.85)
        else:
            scores = pagetrust(A, alpha=0.85, gamma=_G["gamma"], memory=_G["memory"])
    _, chosen, out = summarize.build_summary(sents, np.asarray(scores, dtype=float), _G["cfg"])
    rec = {"id": doc["id"], "selected": [int(c) for c in chosen], "num_sentences": len(sents)}
    if out:
        rec["rouge"] = {m: list(v) for m, v in _G["rouge"].score(doc["reference"], out).items()}
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", required=True)
    p.add_argument("--dataset", required=True, choices=list(pc.DATASETS))
    p.add_argument("--out", required=True)
    p.add_argument("--baselines", default=f"/scratch/{os.environ.get('USER', '')}/NLP/results")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--gamma", type=float, default=1.0, help="PageTrust conviction")
    p.add_argument("--memory", type=float, default=0.0, help="PageTrust memory")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = p.parse_args()
    summarize.ensure_nltk([("tokenizers/punkt_tab", "punkt_tab")])
    t = dl.tuned_lambdas(a.baselines, "cnn_dailymail")
    if t is None:
        sys.exit("no CNN/DM PacSum (normalized) tuning.json")
    beta, l1, l2 = t
    docs = list(pc.read_docs(a.docs))
    for name in a.variants:
        tag = "" if (a.gamma, a.memory) == (1.0, 0.0) else f"_g{a.gamma:g}_m{a.memory:g}"
        out = os.path.join(a.out, f"dir_{name}{tag}")
        os.makedirs(out, exist_ok=True)
        sums, n = {}, 0
        with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f, \
                Pool(a.workers, initializer=_init, initargs=(a.dataset, name, l1, l2, beta, a.gamma, a.memory)) as pool:
            for rec in pool.imap(_doc, docs, chunksize=8):
                f.write(json.dumps(rec) + "\n")
                n += 1
                for m, v in rec.get("rouge", {}).items():
                    acc = sums.setdefault(m, [0.0, 0])
                    acc[0] += v[2]
                    acc[1] += 1
        r1 = 100 * sums["rouge1"][0] / sums["rouge1"][1] if "rouge1" in sums else 0.0
        json.dump({"variant": name, "dataset": a.dataset, "documents": n, "rouge1_f1": r1},
                  open(os.path.join(out, "metrics.json"), "w"))
        print(f"[lab3] {a.dataset:14s} {name:34s} ROUGE-1 {r1:.2f}")


if __name__ == "__main__":
    main()
