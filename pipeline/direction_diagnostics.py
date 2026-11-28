#!/usr/bin/env python3
"""
How does a direction model (BERT NSP or ALBERT SOP) order pairs of sentences from the same
document? Reads the grapher's saved scores and reports how often the preferred order matches the
document's own order, overall, by confidence and by distance between the two sentences.
50% = no information about order; 100% = identical to position.

    python direction_diagnostics.py ../work/micro/cnn_dailymail/graphs_nsp ../work/micro/cnn_dailymail/graphs_sop
"""
import glob
import sys

import numpy as np


def rows(folder):
    out, both_neg = [], 0
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        z = np.load(f)
        for k in [n[4:] for n in z.files if n.startswith("nsp_")]:
            L = z[f"nsp_{k}"]
            for i in range(L.shape[0]):
                for j in range(i + 1, L.shape[0]):
                    a, b = L[i, j], L[j, i]          # a: "j follows i" (document order), b: the reverse
                    if np.isnan(a) or np.isnan(b):
                        continue
                    if a < 0 and b < 0:
                        both_neg += 1
                        continue
                    out.append((j - i, abs(a - b), a >= b))
    return np.array(out, dtype=float), both_neg


def report(folder):
    r, both_neg = rows(folder)
    if not len(r):
        print(f"{folder}: no scored pairs (tf-idf graphs have none)")
        return
    print(f"\n{folder}")
    print(f"  pairs oriented: {len(r)}, both orders rejected: {both_neg}")
    print(f"  agrees with document order: {100 * r[:, 2].mean():.1f}%   "
          f"median |log-odds difference|: {np.median(r[:, 1]):.2f}")
    print("  by confidence (|log-odds difference|):")
    for lo, hi in [(0, .5), (.5, 1), (1, 2), (2, 4), (4, 1e9)]:
        m = (r[:, 1] >= lo) & (r[:, 1] < hi)
        if m.any():
            print(f"    {lo:>4}-{'' if hi > 1e8 else hi:<4} {m.sum():6d} pairs  agrees {100 * r[m, 2].mean():5.1f}%")
    print("  by distance apart:")
    for lo, hi in [(1, 2), (2, 4), (4, 8), (8, 16), (16, 1e9)]:
        m = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if m.any():
            print(f"    {lo:>3}-{'' if hi > 1e8 else int(hi - 1):<4} {m.sum():6d} pairs  agrees {100 * r[m, 2].mean():5.1f}%")


if __name__ == "__main__":
    for folder in sys.argv[1:] or sys.exit(__doc__):
        report(folder)
