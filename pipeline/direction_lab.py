#!/usr/bin/env python3
"""Direction lab: direction rules on PacSum (normalized)'s exact graph, ranked by in-degree.
Rules: pacsum_tuned, pacsum_news, none, lead, boundary, first_mention, subsumption."""
from __future__ import annotations
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
import pipeline_common as pc
import summarize
import pacsum
import textrank

RULES = ["pacsum_tuned", "pacsum_news", "none", "lead", "boundary", "first_mention", "subsumption"]


def pacsum_graph(sentences, beta=0.0):
    E = pacsum.similarity(sentences, pacsum.Config(rep="tfidf", sim="cosine"))
    t = E.min() + beta * (E.max() - E.min())
    S = np.clip(E - t, 0, None)
    np.fill_diagonal(S, 0.0)
    return S


def token_weights(sentences):
    toks = textrank.tokenize_sentences(sentences, textrank.GraphConfig(preprocess="gensim"))
    sets = [set(t) for t in toks]
    n = len(sets)
    df = {}
    for s in sets:
        for w in s:
            df[w] = df.get(w, 0) + 1
    idf = {w: max(np.log(n - d + 0.5) - np.log(d + 0.5), 0.0) for w, d in df.items()}
    first = {}
    for i, s in enumerate(sets):
        for w in s:
            first.setdefault(w, i)
    return sets, idf, first


def directed(rule, S, sentences, lambdas=(0.0, 1.0)):
    n = S.shape[0]
    A = np.zeros_like(S)
    iu = [(i, j) for i in range(n) for j in range(i + 1, n) if S[i, j] > 0]
    if rule == "none":
        return S.copy()
    if rule in ("lead", "pacsum"):
        l1, l2 = (0.0, 1.0) if rule == "lead" else lambdas
        for i, j in iu:
            A[j, i] = l2 * S[i, j]
            A[i, j] = -l1 * S[i, j]
        return A
    if rule == "boundary":
        d = np.array([min(k, n - 1 - k) for k in range(n)], dtype=float)
        for i, j in iu:
            if d[i] < d[j]:
                A[j, i] = S[i, j]
            elif d[j] < d[i]:
                A[i, j] = S[i, j]
            else:
                A[i, j] = A[j, i] = S[i, j]
        return A
    sets, idf, first = token_weights(sentences)
    for i, j in iu:
        shared = sets[i] & sets[j]
        if rule == "first_mention":
            mi = sum(idf[w] for w in shared if first[w] == i)
            mj = sum(idf[w] for w in shared if first[w] == j)
        else:
            wi, wj, ws = (sum(idf[w] for w in s) for s in (sets[i], sets[j], shared))
            mi, mj = (ws / wj if wj else 0.0), (ws / wi if wi else 0.0)
        if mi > mj:
            A[j, i] = S[i, j]
        elif mj > mi:
            A[i, j] = S[i, j]
        else:
            A[i, j] = A[j, i] = S[i, j]
    return A


_G = {}


def _init(dataset, rule, lambdas, beta):
    textrank._lazy("gensim")
    _G.update(cfg=pc.summary_config(dataset), rule=rule, lambdas=lambdas, beta=beta,
              rouge=pc.Rouge(("rouge1", "rouge2", "rougeL", "rougeLsum")))


def _doc(doc):
    sents = doc["sentences"]
    rule, cfg = _G["rule"], _G["cfg"]
    if rule.startswith("pacsum"):
        l1, l2 = _G["lambdas"]
        k = cfg.num_sentences or 0
        scores, _ = pacsum.score_sentences(sents, pacsum.Config(rep="tfidf", sim="cosine", beta=_G["beta"],
                                                                lambda1=l1, lambda2=l2, extract_num=k))
    elif len(sents) < 2:
        scores = np.ones(len(sents))
    else:
        scores = directed(rule, pacsum_graph(sents, _G["beta"]), sents).sum(axis=0)
    _, chosen, out = summarize.build_summary(sents, np.asarray(scores, dtype=float), cfg)
    rec = {"id": doc["id"], "summary": " ".join(out), "selected": [int(c) for c in chosen],
           "num_sentences": len(sents)}
    if out:
        rec["rouge"] = {m: list(v) for m, v in _G["rouge"].score(doc["reference"], out).items()}
    return rec


def tuned_lambdas(baselines, dataset):
    p = os.path.join(baselines, "sensitivity", dataset, "pacsum_cosine", "tuning.json")
    if not os.path.exists(p):
        return None
    best = json.load(open(p))["best"]
    return float(best["beta"]), float(best["lambda1"]), float(best["lambda2"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", required=True)
    p.add_argument("--dataset", required=True, choices=list(pc.DATASETS))
    p.add_argument("--out", required=True)
    p.add_argument("--baselines", default=f"/scratch/{os.environ.get('USER', '')}/NLP/results")
    p.add_argument("--rules", nargs="+", default=RULES, choices=RULES)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = p.parse_args()
    summarize.ensure_nltk([("tokenizers/punkt_tab", "punkt_tab")])
    docs = list(pc.read_docs(a.docs))
    for rule in a.rules:
        beta, lambdas = a.beta, (0.0, 1.0)
        if rule in ("pacsum_tuned", "pacsum_news"):
            t = tuned_lambdas(a.baselines, a.dataset if rule == "pacsum_tuned" else "cnn_dailymail")
            if t is None:
                print(f"[lab] no PacSum (normalized) tuning.json: skipping {rule}", file=sys.stderr)
                continue
            beta, lambdas = t[0], t[1:]
        out = os.path.join(a.out, f"dir_{rule}")
        os.makedirs(out, exist_ok=True)
        sums, n = {}, 0
        with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f, \
                Pool(a.workers, initializer=_init, initargs=(a.dataset, rule, lambdas, beta)) as pool:
            for rec in pool.imap(_doc, docs, chunksize=8):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                for m, v in rec.get("rouge", {}).items():
                    acc = sums.setdefault(m, [0.0, 0.0, 0.0, 0])
                    for k in range(3):
                        acc[k] += v[k]
                    acc[3] += 1
        metrics = {"rule": rule, "dataset": a.dataset, "documents": n, "beta": beta, "lambdas": list(lambdas),
                   "rouge": {m: {"precision": v[0] / v[3], "recall": v[1] / v[3], "f1": v[2] / v[3], "n": v[3]}
                             for m, v in sums.items()}}
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        r = metrics["rouge"].get("rouge1", {}).get("f1", 0)
        print(f"[lab] {a.dataset:14s} {rule:14s} ROUGE-1 {100 * r:.2f}  (beta {beta}, lambdas {lambdas})")


if __name__ == "__main__":
    main()
