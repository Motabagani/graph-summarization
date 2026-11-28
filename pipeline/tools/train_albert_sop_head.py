#!/usr/bin/env python3
"""
Train ALBERT's Sentence Order Prediction head (one 768 x 2 layer) on top of the frozen model.
Hugging Face's albert-base-v2 ships without the SOP head and Google's original checkpoint is no
longer downloadable. ALBERT's encoder was pre-trained with SOP, so its pooled output should still
encode order; this trains only the final layer. No labels needed: (A, B) consecutive sentences in
original order = class 0, swapped = class 1. Held-out accuracy is printed (50% = no information).
"""
import argparse
import json
import random

import numpy as np


def pairs_from(files, n, min_words, seed):
    rng, per_file, out = random.Random(seed), max(1, n // len(files)), []
    for f in files:
        cand = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                s = json.loads(line)["sentences"]
                for i in range(len(s) - 1):
                    a, b = s[i].strip(), s[i + 1].strip()
                    if len(a.split()) >= min_words and len(b.split()) >= min_words and a != b:
                        cand.append((a, b))
        rng.shuffle(cand)
        out += cand[:per_file]
        print(f"  {f}: {min(len(cand), per_file)} pairs (of {len(cand)})")
    rng.shuffle(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="albert-base-v2")
    p.add_argument("--pairs", type=int, default=30000)
    p.add_argument("--min-words", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--device")
    a = p.parse_args()

    import torch
    from transformers import AlbertForPreTraining, AutoTokenizer
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AlbertForPreTraining.from_pretrained(a.model).to(dev).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)

    pairs = pairs_from(a.docs, a.pairs, a.min_words, 0)
    if len(pairs) < 1000:
        raise SystemExit(f"only {len(pairs)} pairs: give more documents")
    print(f"{len(pairs)} sentence pairs; encoding both orders with frozen {a.model} on {dev} ...")

    X0, X1 = [], []
    with torch.no_grad():
        for k in range(0, len(pairs), a.batch_size):
            chunk = pairs[k:k + a.batch_size]
            first = [x for x, _ in chunk] + [y for _, y in chunk]
            second = [y for _, y in chunk] + [x for x, _ in chunk]
            enc = tok(first, second, padding=True, truncation="longest_first", max_length=a.max_length,
                      return_tensors="pt").to(dev)
            pooled = model.albert(**enc).pooler_output.float()
            X0.append(pooled[:len(chunk)])
            X1.append(pooled[len(chunk):])
    X0, X1 = torch.cat(X0), torch.cat(X1)

    m = len(pairs)
    idx = torch.from_numpy(np.random.RandomState(0).permutation(m)).to(dev)
    tr, va = idx[:int(0.9 * m)], idx[int(0.9 * m):]

    def split(ix):
        X = torch.cat([X0[ix], X1[ix]])
        y = torch.cat([torch.zeros(len(ix)), torch.ones(len(ix))]).long().to(dev)
        return X, y

    Xtr, ytr = split(tr)
    Xva, yva = split(va)
    head = torch.nn.Linear(X0.shape[1], 2).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = -1.0, None
    for ep in range(1, a.epochs + 1):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(Xtr), ytr)
        loss.backward()
        opt.step()
        if ep % 20 == 0 or ep == a.epochs:
            with torch.no_grad():
                acc = (head(Xva).argmax(1) == yva).float().mean().item()
            if acc > best:
                best, best_state = acc, {k: v.detach().clone() for k, v in head.state_dict().items()}
            if ep % 100 == 0:
                print(f"  epoch {ep}: train loss {loss.item():.4f}, held-out accuracy {100 * acc:.1f}%")
    print(f"SOP head held-out accuracy: {100 * best:.1f}% on {len(va)} unseen pairs, both orders "
          f"(50% = no order information)")

    with torch.no_grad():
        model.sop_classifier.classifier.weight.copy_(best_state["weight"])
        model.sop_classifier.classifier.bias.copy_(best_state["bias"])
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(f"{a.out}/sop_head_training.json", "w") as f:
        json.dump({"base_model": a.model, "pairs": m, "heldout_accuracy": best, "docs": a.docs}, f, indent=2)
    print(f"saved ALBERT with a trained SOP head -> {a.out}")


if __name__ == "__main__":
    main()
