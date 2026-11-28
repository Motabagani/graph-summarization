#!/usr/bin/env python3
"""Direction lab, batch 2: PacSum's full recipe (endorse with lambda2, penalize with lambda1) applied
to new orderings, plus length-adaptive direction. lambdas fixed to PacSum's CNN/DM-tuned values.
  order_penalty          PacSum itself, rebuilt with the generic code (sanity check vs dir_pacsum_news)
  boundary_penalty       'closer to either end' plays the role of 'earlier'
  asym_boundary_penalty  same, but the end counts at half strength
  first_mention_penalty  the sentence that introduced the shared words plays 'earlier'
  subsumption_penalty    the more general sentence plays 'earlier'
  length_adaptive        PacSum's direction scaled by document length (weak for short documents)"""
from __future__ import annotations
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
import pipeline_common as pc
import summarize
import textrank
import direction_lab as dl

RULES2 = ["order_penalty", "boundary_penalty", "asym_boundary_penalty", "first_mention_penalty",
          "subsumption_penalty", "length_adaptive"]


def directed2(rule, S, sentences, l1, l2, n0=30.0):
    """A[i, j] = endorsement of j by i. For each connected pair, the 'leader' (the role PacSum gives
    the earlier sentence) is endorsed by the other with l2 and penalizes it with l1."""
    n = S.shape[0]
    A = np.zeros_like(S)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if S[i, j] > 0]
    if rule in ("boundary_penalty", "asym_boundary_penalty"):
        end_w = 1.0 if rule == "boundary_penalty" else 2.0
        key = [min(k, end_w * (n - 1 - k)) for k in range(n)]
        lead = lambda i, j: i if key[i] < key[j] else (j if key[j] < key[i] else None)
    elif rule in ("first_mention_penalty", "subsumption_penalty"):
        sets, idf, first = dl.token_weights(sentences)

        def lead(i, j):
            shared = sets[i] & sets[j]
            if rule == "first_mention_penalty":
                mi = sum(idf[w] for w in shared if first[w] == i)
                mj = sum(idf[w] for w in shared if first[w] == j)
            else:
                wi, wj, ws = (sum(idf[w] for w in s) for s in (sets[i], sets[j], shared))
                mi, mj = (ws / wj if wj else 0.0), (ws / wi if wi else 0.0)
            return i if mi > mj else (j if mj > mi else i)        # tie: fall back to document order
    else:                                                         # order_penalty, length_adaptive
        lead = lambda i, j: i
    for i, j in pairs:
        ld = lead(i, j)
        if ld is None:
            continue
        fo = j if ld == i else i
        A[fo, ld] = l2 * S[i, j]
        A[ld, fo] = -l1 * S[i, j]
    if rule == "length_adaptive":
        s = min(1.0, n / n0)
        A = s * A + (1.0 - s) * S
    return A


_G = {}


def _init(dataset, rule, l1, l2, beta):
    textrank._lazy("gensim")
    _G.update(cfg=pc.summary_config(dataset), rule=rule, l1=l1, l2=l2, beta=beta,
              rouge=pc.Rouge(("rouge1", "rouge2", "rougeL", "rougeLsum")))


def _doc(doc):
    sents = doc["sentences"]
    if len(sents) < 2:
        scores = np.ones(len(sents))
    else:
        S = dl.pacsum_graph(sents, _G["beta"])
        scores = directed2(_G["rule"], S, sents, _G["l1"], _G["l2"]).sum(axis=0)
    _, chosen, out = summarize.build_summary(sents, np.asarray(scores, dtype=float), _G["cfg"])
    rec = {"id": doc["id"], "summary": " ".join(out), "selected": [int(c) for c in chosen],
           "num_sentences": len(sents)}
    if out:
        rec["rouge"] = {m: list(v) for m, v in _G["rouge"].score(doc["reference"], out).items()}
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", required=True)
    p.add_argument("--dataset", required=True, choices=list(pc.DATASETS))
    p.add_argument("--out", required=True)
    p.add_argument("--baselines", default=f"/scratch/{os.environ.get('USER', '')}/NLP/results")
    p.add_argument("--rules", nargs="+", default=RULES2, choices=RULES2)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = p.parse_args()
    summarize.ensure_nltk([("tokenizers/punkt_tab", "punkt_tab")])
    t = dl.tuned_lambdas(a.baselines, "cnn_dailymail")
    if t is None:
        sys.exit("no CNN/DM PacSum (normalized) tuning.json: cannot fix the lambdas")
    beta, l1, l2 = t
    docs = list(pc.read_docs(a.docs))
    for rule in a.rules:
        out = os.path.join(a.out, f"dir_{rule}")
        os.makedirs(out, exist_ok=True)
        sums, n = {}, 0
        with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f, \
                Pool(a.workers, initializer=_init, initargs=(a.dataset, rule, l1, l2, beta)) as pool:
            for rec in pool.imap(_doc, docs, chunksize=8):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                for m, v in rec.get("rouge", {}).items():
                    acc = sums.setdefault(m, [0.0, 0.0, 0.0, 0])
                    for k in range(3):
                        acc[k] += v[k]
                    acc[3] += 1
        metrics = {"rule": rule, "dataset": a.dataset, "documents": n, "beta": beta, "lambdas": [l1, l2],
                   "rouge": {m: {"precision": v[0] / v[3], "recall": v[1] / v[3], "f1": v[2] / v[3], "n": v[3]}
                             for m, v in sums.items()}}
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        r = metrics["rouge"].get("rouge1", {}).get("f1", 0)
        print(f"[lab2] {a.dataset:14s} {rule:22s} ROUGE-1 {100 * r:.2f}  (lambdas {l1}, {l2})")


if __name__ == "__main__":
    main()
