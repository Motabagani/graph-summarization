#!/usr/bin/env python3
"""Paired bootstrap CI for the ROUGE difference between two systems on the same documents."""
import argparse, json, os
import numpy as np

METRICS = {"rouge1": 0, "rouge2": 1, "rougeLsum": 2}


def per_doc(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "rouge" in r:
                out[str(r["id"])] = [r["rouge"][m][2] for m in METRICS]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--labels", nargs=2, default=["A", "B"])
    p.add_argument("--metric", choices=list(METRICS), default="rouge1")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--out")
    a = p.parse_args()
    A, B = per_doc(a.a), per_doc(a.b)
    ids = sorted(set(A) & set(B))
    if not ids:
        raise SystemExit("no shared documents")
    k = METRICS[a.metric]
    x = 100 * np.array([A[i][k] for i in ids]); y = 100 * np.array([B[i][k] for i in ids])
    d = x - y
    boots = d[np.random.default_rng(0).integers(0, len(d), size=(a.resamples, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_boot = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    res = {"metric": a.metric, "documents": len(ids), a.labels[0]: float(x.mean()), a.labels[1]: float(y.mean()),
           "difference": float(d.mean()), "ci95": [float(lo), float(hi)], "p_bootstrap": float(p_boot),
           "a_wins": int((d > 0).sum()), "b_wins": int((d < 0).sum()), "ties": int((d == 0).sum())}
    try:
        from scipy.stats import wilcoxon
        res["p_wilcoxon"] = float(wilcoxon(x, y).pvalue) if (d != 0).any() else 1.0
    except ImportError:
        pass
    print(f"{a.metric} on {len(ids)} shared documents")
    print(f"  {a.labels[0]}: {x.mean():.2f}   {a.labels[1]}: {y.mean():.2f}")
    print(f"  difference {d.mean():+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}], bootstrap p = {p_boot:.3f}"
          + (f", Wilcoxon p = {res['p_wilcoxon']:.3f}" if "p_wilcoxon" in res else ""))
    print(f"  per document: A higher {res['a_wins']}, B higher {res['b_wins']}, tied {res['ties']}")
    print("  -> " + ("significant at 5%" if lo > 0 or hi < 0 else "NOT significant at 5% (CI includes 0)"))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
