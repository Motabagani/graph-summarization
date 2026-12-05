"""Print the largest-gap development documents for the error analysis, readably, for hand labelling.
Part I : PacSum (A) vs the best position-free baseline (B); Part II: trained-BERT pipeline (A) vs PacSum-heuristic reference (B).
Marks per sentence: A, B, O = Oracle."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "baselines", "baselines"))
import summarize  # noqa: E402

DATASETS = ["cnn_dailymail", "pubmed", "arxiv", "billsum", "wikihow", "tldr17"]
SPLIT = {"billsum": "train", "wikihow": "test", "tldr17": "test"}
OBJ = {"cnn_dailymail": ("rouge1",), "pubmed": ("rouge2",), "arxiv": ("rouge2",)}
BUDGET = {"cnn_dailymail": ("sent", 3), "tldr17": ("sent", 1), "pubmed": ("words", 203), "arxiv": ("words", 220)}


def lines(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def r1(rec):
    return 100 * rec["rouge"]["rouge1"][2] if rec.get("rouge") else 0.0


def show(sents, marks, max_full=60, width=220):
    n = len(sents)
    keep = set(range(n)) if n <= max_full else {j for i in marks for j in (i - 1, i, i + 1) if 0 <= j < n}
    out, last = [], -1
    for i in sorted(keep):
        if i > last + 1:
            out.append("        ...")
        tag = "".join(sorted(marks.get(i, ""))) or "-"
        s = sents[i] if len(sents[i]) <= width else sents[i][:width] + " [...]"
        out.append(f"  [{i:3d}] {tag:3s} {s}")
        last = i
    if last < n - 1:
        out.append("        ...")
    return "\n".join(out)


def greedy_oracle(sents, ref, ds, scorer):
    keys = OBJ.get(ds, ("rouge1", "rouge2"))
    kind, lim = BUDGET.get(ds, ("words", 0))
    chosen, best, words = [], 0.0, 0
    while True:
        cand = None
        for i in range(len(sents)):
            if i in chosen:
                continue
            sc = scorer.score(ref, " ".join(sents[j] for j in sorted(chosen + [i])))
            v = sum(sc[k].fmeasure for k in keys)
            if v > best + 1e-9 and (cand is None or v > cand[1]):
                cand = (i, v)
        if cand is None:
            break
        chosen.append(cand[0]); best = cand[1]; words += len(sents[cand[0]].split())
        if (kind == "sent" and len(chosen) >= lim) or (kind == "words" and lim and words >= lim) or len(chosen) >= 30:
            break
    return chosen


def part1(ds, a):
    base = os.path.join(a.work, "error_dev", ds)
    A, B, O = (lines(os.path.join(base, s, "predictions.jsonl")) for s in ("pacsum", "best_baseline", "oracle"))
    bname = open(os.path.join(base, "best_baseline", "NAME")).read().strip()
    ns = argparse.Namespace(dataset=ds, data_root=a.data_root, format=None, text_field=None, ref_field=None, id_field=None)
    cfg = summarize.SummaryConfig(newline_boundaries=(ds == "wikihow"))
    recs = list(summarize._limited(summarize.open_records(summarize.locate(ns, SPLIT.get(ds, "validation"))), 0, len(A)))
    docs = [summarize.prepare_sentences(t, cfg) for _, t, _ in recs]
    assert len(docs) == len(A) == len(B) == len(O), "document counts differ"
    rows = []
    for k, (x, y, o) in enumerate(zip(A, B, O)):
        assert x["id"] == y["id"] == o["id"] == str(recs[k][0]), f"document order differs at {k}"
        rows.append((r1(x) - r1(y), k))
    rows.sort()
    print(f"\n{'#' * 100}\n# PART I  {ds}: PacSum (A) vs {bname} (B); mean R-1 A {sum(map(r1, A)) / len(A):.2f}, "
          f"B {sum(map(r1, B)) / len(B):.2f}, Oracle {sum(map(r1, O)) / len(O):.2f} on {len(A)} dev documents\n{'#' * 100}")
    for c, (gap, k) in enumerate(rows[:a.k], 1):
        marks = {}
        for tag, rec in (("A", A[k]), ("B", B[k]), ("O", O[k])):
            for i in rec.get("selected", []):
                marks.setdefault(i, set()).add(tag)
        print(f"\n=== Part I {ds} case {c}/{a.k}  doc #{k}  id={A[k]['id']!r}  R-1: A {r1(A[k]):.1f}  B {r1(B[k]):.1f}  "
              f"(gap {gap:+.1f})  Oracle {r1(O[k]):.1f}  sentences={len(docs[k])}")
        print(f"REFERENCE: {A[k]['reference']}\n")
        print(show(docs[k], marks))
        print("CATEGORY: ____________________   NOTE: ______________________________________________")


def part2(ds, a, scorer):
    base = os.path.join(a.work, "error_dev", ds)
    docs = lines(os.path.join(a.work, "big", ds, "dev.jsonl"))
    A, B = (lines(os.path.join(base, s, "predictions.jsonl")) for s in ("bert_trained", "pacsum_heuristic_ref"))
    best = {}
    for s in ("bert_trained", "pacsum_heuristic_ref"):
        p = os.path.join(base, s, "tuning.json")
        best[s] = json.load(open(p)).get("best") if os.path.exists(p) else "?"
    byid = {d["id"]: d for d in docs}
    rows = []
    for k, (x, y) in enumerate(zip(A, B)):
        if x.get("skipped") or y.get("skipped"):
            continue
        assert x["id"] == y["id"], f"document order differs at {k}"
        rows.append((r1(x) - r1(y), k))
    rows.sort()
    ok = [k for _, k in rows]
    print(f"\n{'#' * 100}\n# PART II  {ds}: trained-BERT pipeline (A) vs PacSum-heuristic reference (B); mean R-1 "
          f"A {sum(r1(A[k]) for k in ok) / len(ok):.2f}, B {sum(r1(B[k]) for k in ok) / len(ok):.2f} on {len(ok)} dev documents")
    print(f"# tuned settings  A: {best['bert_trained']}\n#                 B: {best['pacsum_heuristic_ref']}\n{'#' * 100}")
    for c, (gap, k) in enumerate(rows[:a.k], 1):
        d = byid[A[k]["id"]]
        sents, ref = d["sentences"], " ".join(d["reference"])
        marks = {}
        for tag, rec in (("A", A[k]), ("B", B[k])):
            for i in rec.get("selected", []):
                marks.setdefault(i, set()).add(tag)
        for i in greedy_oracle(sents, "\n".join(d["reference"]), ds, scorer):
            marks.setdefault(i, set()).add("O")
        print(f"\n=== Part II {ds} case {c}/{a.k}  id={A[k]['id']!r}  R-1: A {r1(A[k]):.1f}  B {r1(B[k]):.1f}  (gap {gap:+.1f})  "
              f"sentences={len(sents)}")
        print(f"GRAPH A: {A[k].get('graph')}\nGRAPH B: {B[k].get('graph')}")
        print(f"REFERENCE: {ref}\n")
        print(show(sents, marks))
        print("CATEGORY: ____________________   NOTE: ______________________________________________")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default=os.environ.get("WORK"))
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--parts", nargs="+", default=["1", "2"], choices=["1", "2"])
    a = p.parse_args()
    summarize.ensure_nltk([("tokenizers/punkt_tab", "punkt_tab")])
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=False)
    for ds in a.datasets:
        for part in a.parts:
            try:
                part1(ds, a) if part == "1" else part2(ds, a, scorer)
            except FileNotFoundError as e:
                print(f"\n[skip] part {part} {ds}: missing {e.filename}")


if __name__ == "__main__":
    main()
