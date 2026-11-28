#!/usr/bin/env python3
"""How random are a direction model's edge directions? Reads saved grapher scores (nsp_* matrices:
log-odds that sentence j follows sentence i) and the documents. For every pair the model orients
(not both orders rejected), the model's "leader" (the sentence it puts first, which gets endorsed):
  order        % leader = the earlier sentence           (random 50%, lead rule 100%)
  by distance  the same, for pairs 1, 2-3, 4-7, 8-15, 16+ sentences apart
  confidence   the same, in the least and most confident fifth of pairs
  cycles       % of fully oriented triangles that form a loop  (random 25%, any ordering 0%)
  importance   pairs where exactly one sentence is an Oracle sentence: % leader = that one
               (random 50%; the lead and boundary rules' values are shown for the same pairs)
  boundary     % leader = the sentence closer to either end
  python direction_randomness.py --docs D/test.jsonl --graphs nsp=D/graphs_nsp_test ft=D/graphs_nsp_ft_test"""
import argparse, glob, json, random
import numpy as np


def oracle(sents, ref, scorer, k_max=5):
    chosen, best = [], 0.0
    for _ in range(min(k_max, len(sents))):
        cand = [(scorer.score(ref, " ".join(sents[c] for c in sorted(chosen + [i])))["rouge1"].fmeasure, i)
                for i in range(len(sents)) if i not in chosen]
        if not cand:
            break
        f, i = max(cand)
        if f <= best:
            break
        chosen.append(i); best = f
    return set(chosen)


def load(folder):
    out = {}
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        z = np.load(f)
        for key in [n[3:] for n in z.files if n.startswith("id_")]:
            out[str(z[f"id_{key}"])] = z[f"nsp_{key}"]
    return out


def analyse(docs, L_by_id, oracles, max_triangles=2000, seed=0):
    rng = random.Random(seed)
    rows, cyc, tri = [], 0, 0          # rows: (distance, |difference|, leader_is_earlier, oracle_case, boundary_agree)
    imp = {"model": [], "lead": [], "boundary": []}
    for d in docs:
        L = L_by_id.get(str(d["id"]))
        if L is None:
            continue
        n, orc = L.shape[0], oracles[str(d["id"])]
        key = [min(k, n - 1 - k) for k in range(n)]
        lead_of = {}
        for i in range(n):
            for j in range(i + 1, n):
                a, b = L[i, j], L[j, i]
                if np.isnan(a) or np.isnan(b) or (a < 0 and b < 0):
                    continue
                ld = i if a >= b else j                     # the sentence the model puts first
                lead_of[(i, j)] = ld
                bnd = None if key[i] == key[j] else (i if key[i] < key[j] else j)
                rows.append((j - i, abs(a - b), ld == i, bnd is not None and ld == bnd, bnd is not None))
                if (i in orc) != (j in orc):
                    o = i if i in orc else j
                    imp["model"].append(ld == o); imp["lead"].append(i == o)
                    if bnd is not None:
                        imp["boundary"].append(bnd == o)
        nodes = list(range(n))
        for _ in range(max_triangles if n >= 3 else 0):
            i, j, k = sorted(rng.sample(nodes, 3))
            if (i, j) in lead_of and (j, k) in lead_of and (i, k) in lead_of:
                tri += 1
                # a loop: every sentence beats exactly one other
                wins = [lead_of[(i, j)], lead_of[(j, k)], lead_of[(i, k)]]
                cyc += len(set(wins)) == 3
    return rows, cyc, tri, imp


def summarize(rows, cyc, tri, imp):
    if not rows:
        return {}
    R = np.array(rows, dtype=float)
    dist, conf, early, bagree, bdef = R.T
    out = {"pairs": int(len(R)), "order_agreement": float(early.mean())}
    for lo, hi, name in [(1, 2, "dist_adjacent"), (2, 4, "dist_2-3"), (4, 8, "dist_4-7"), (8, 16, "dist_8-15"), (16, 1e9, "dist_16+")]:
        m = (dist >= lo) & (dist < hi)
        if m.any():
            out[name] = float(early[m].mean())
    q = np.quantile(conf, [0.2, 0.8])
    out["least_confident_fifth"] = float(early[conf <= q[0]].mean())
    out["most_confident_fifth"] = float(early[conf >= q[1]].mean())
    out["cyclic_triangles"] = cyc / tri if tri else None
    out["boundary_agreement"] = float(bagree[bdef == 1].mean()) if (bdef == 1).any() else None
    for k, v in imp.items():
        out[f"importance_{k}"] = float(np.mean(v)) if v else None
    out["importance_pairs"] = len(imp["model"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", required=True)
    p.add_argument("--graphs", nargs="+", required=True, help="name=folder")
    p.add_argument("--out")
    a = p.parse_args()
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)
    docs = [json.loads(l) for l in open(a.docs, encoding="utf-8")]
    oracles = {str(d["id"]): oracle(d["sentences"], " ".join(d["reference"]) if isinstance(d["reference"], list) else d["reference"], sc)
               for d in docs}
    res = {}
    for spec in a.graphs:
        name, folder = spec.split("=", 1)
        res[name] = summarize(*analyse(docs, load(folder), oracles))
    cols = ["pairs", "order_agreement", "dist_adjacent", "dist_16+", "least_confident_fifth", "most_confident_fifth",
            "cyclic_triangles", "boundary_agreement", "importance_model", "importance_lead", "importance_boundary"]
    print("model      " + " ".join(f"{c[:14]:>14s}" for c in cols))
    for name, r in res.items():
        print(f"{name:10s} " + " ".join(f"{r.get(c):>14}" if c == "pairs" else
                                        (f"{100 * r[c]:13.1f}%" if r.get(c) is not None else f"{'-':>14s}") for c in cols))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
