#!/usr/bin/env python3
"""Fine-tune BERT (NSP head) or ALBERT (SOP head) to tell which of two sentences from the SAME
document comes first. Pairs are sampled at every distance (like graph edges), from development
documents 500-999 (never the tuning or test documents). Before and after training it reports
PAIRWISE accuracy on held-out pairs: score both orders, check the true order scores higher (the
way the pipeline sets an edge's direction), overall and by distance.
  python finetune_order.py --model-type bert --base bert-base-uncased --docs ../work/big/*/train.jsonl --out M"""
import argparse, json, random
import numpy as np


def sample_pairs(files, per_doc, per_file, min_words, seed):
    rng, out = random.Random(seed), []
    for f in files:
        cand = []
        for line in open(f, encoding="utf-8"):
            s = json.loads(line)["sentences"]
            ok = [i for i, x in enumerate(s) if len(x.split()) >= min_words]
            pairs = [(i, j) for a, i in enumerate(ok) for j in ok[a + 1:]]
            rng.shuffle(pairs)
            cand += [(s[i], s[j], j - i) for i, j in pairs[:per_doc]]
        rng.shuffle(cand)
        out += cand[:per_file]
        print(f"  {f}: {min(len(cand), per_file)} pairs")
    rng.shuffle(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", choices=["bert", "albert"], required=True)
    p.add_argument("--base", required=True, help="bert-base-uncased, or an ALBERT folder with a SOP head")
    p.add_argument("--docs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-doc", type=int, default=40)
    p.add_argument("--per-file", type=int, default=25000)
    p.add_argument("--min-words", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--eval-frac", type=float, default=0.05)
    p.add_argument("--fp32", action="store_true", help="train in full precision (no fp16 autocast)")
    p.add_argument("--no-train", action="store_true", help="only report pairwise accuracy of --base")
    a = p.parse_args()

    import torch
    from transformers import AutoTokenizer, BertForNextSentencePrediction, AlbertForPreTraining
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)
    Model = BertForNextSentencePrediction if a.model_type == "bert" else AlbertForPreTraining
    model = Model.from_pretrained(a.base).to(dev)

    pairs = sample_pairs(a.docs, a.per_doc, a.per_file, a.min_words, 0)
    n_ev = max(500, int(a.eval_frac * len(pairs)))
    ev, tr = pairs[:n_ev], pairs[n_ev:]
    print(f"{len(tr)} training pairs, {len(ev)} held-out pairs (each used in both orders)")

    def logits(first, second):
        enc = tok(first, second, padding=True, truncation="longest_first", max_length=a.max_length,
                  return_tensors="pt").to(dev)
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda" and not a.fp32):
            out = model(**enc)
        return (out.logits if a.model_type == "bert" else out.sop_logits).float()   # class 0 = in order

    @torch.no_grad()
    def evaluate(tag):
        model.eval()
        right, dist = [], []
        for k in range(0, len(ev), 64):
            b = ev[k:k + 64]
            f = logits([x for x, _, _ in b], [y for _, y, _ in b])          # true order
            s = logits([y for _, y, _ in b], [x for x, _, _ in b])          # swapped
            lo_f, lo_s = (f[:, 0] - f[:, 1]).cpu().numpy(), (s[:, 0] - s[:, 1]).cpu().numpy()
            right += list(lo_f > lo_s); dist += [d for _, _, d in b]
        right, dist = np.array(right), np.array(dist)
        res = {"pairwise_accuracy": float(right.mean()), "pairs": int(len(right))}
        for lo, hi, name in [(1, 2, "adjacent"), (2, 4, "2-3"), (4, 8, "4-7"), (8, 16, "8-15"), (16, 10**9, "16+")]:
            m = (dist >= lo) & (dist < hi)
            if m.any():
                res[name] = float(right[m].mean())
        print(f"[{tag}] pairwise accuracy {100 * res['pairwise_accuracy']:.1f}%  " +
              "  ".join(f"{k} {100 * v:.1f}%" for k, v in res.items() if k not in ("pairwise_accuracy", "pairs")), flush=True)
        return res

    report = {"base": a.base, "model_type": a.model_type, "before": evaluate("before fine-tuning")}
    if not a.no_train:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        steps = a.epochs * ((len(tr) + a.batch_size - 1) // a.batch_size)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / (0.06 * steps)) * max(0.0, (steps - t) / steps))
        scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda" and not a.fp32)
        step = 0
        for ep in range(a.epochs):
            random.Random(ep).shuffle(tr)
            model.train()
            for k in range(0, len(tr), a.batch_size):
                b = tr[k:k + a.batch_size]
                first = [x for x, _, _ in b] + [y for _, y, _ in b]
                second = [y for _, y, _ in b] + [x for x, _, _ in b]
                y = torch.tensor([0] * len(b) + [1] * len(b), device=dev)
                loss = torch.nn.functional.cross_entropy(logits(first, second), y)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                step += 1
                if step % 500 == 0:
                    print(f"  step {step}/{steps}  loss {loss.item():.4f}", flush=True)
            report[f"after_epoch_{ep + 1}"] = evaluate(f"after epoch {ep + 1}")
        model.save_pretrained(a.out); tok.save_pretrained(a.out)
    import os
    os.makedirs(a.out, exist_ok=True)
    json.dump(report, open(os.path.join(a.out, "order_eval.json"), "w"), indent=2)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
