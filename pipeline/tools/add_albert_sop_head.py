#!/usr/bin/env python3
"""
Give the Hugging Face albert-base-v2 model its trained Sentence Order Prediction head.

The Hugging Face checkpoint was converted from Google's original ALBERT v2 release but left out
the SOP head. Google's release keeps it as cls/seq_relationship/output_weights (2 x 768) and
output_bias (2). This copies those two tensors into the Hugging Face model and saves the result,
after checking that the pooler weights (which feed the SOP head) match between the two.

TensorFlow and PyTorch can't share one Python process on some systems (both bundle LLVM), so
Google's checkpoint is read in a separate TensorFlow-only process and passed on in a .npz file.

    python tools/add_albert_sop_head.py --out /scratch/$USER/models/albert-base-v2-sop
"""
import argparse
import glob
import os
import subprocess
import sys
import tarfile
import urllib.request

import numpy as np

URL = "https://storage.googleapis.com/albert_models/albert_base_v2.tar.gz"


def extract(ckpt, out_npz):
    """Runs in its own process: TensorFlow only, no PyTorch."""
    import tensorflow as tf
    names = dict(tf.train.list_variables(ckpt))
    print("SOP / pooler variables:", {n: s for n, s in names.items() if "seq_relationship" in n or "pooler" in n})
    np.savez(out_npz,
             w=tf.train.load_variable(ckpt, "cls/seq_relationship/output_weights"),
             b=tf.train.load_variable(ckpt, "cls/seq_relationship/output_bias"),
             pooler=tf.train.load_variable(ckpt, "bert/pooler/dense/kernel"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="folder to save the completed model in")
    p.add_argument("--hf-model", default="albert-base-v2")
    p.add_argument("--tf-dir", help="already-extracted Google checkpoint (default: download it next to --out)")
    p.add_argument("--url", default=URL)
    p.add_argument("--extract-only", nargs=2, metavar=("CKPT", "NPZ"), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.extract_only:
        extract(*a.extract_only)
        return

    tf_dir = a.tf_dir
    if not tf_dir:
        tf_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "albert_base_v2_google")
        if not glob.glob(os.path.join(tf_dir, "**", "*.index"), recursive=True):
            os.makedirs(tf_dir, exist_ok=True)
            tgz = os.path.join(tf_dir, "albert_base_v2.tar.gz")
            print(f"downloading {a.url} ...")
            urllib.request.urlretrieve(a.url, tgz)
            with tarfile.open(tgz) as t:
                t.extractall(tf_dir)
    index = sorted(glob.glob(os.path.join(tf_dir, "**", "*.index"), recursive=True))
    if not index:
        raise SystemExit(f"no TensorFlow checkpoint (*.index) under {tf_dir}")
    ckpt = index[-1][:-len(".index")]
    print(f"checkpoint: {ckpt}")
    npz = os.path.join(tf_dir, "sop_head.npz")
    subprocess.run([sys.executable, os.path.abspath(__file__), "--out", a.out, "--extract-only", ckpt, npz],
                   check=True)
    z = np.load(npz)
    w, b, pk = z["w"], z["b"], z["pooler"]

    import torch
    from transformers import AlbertForPreTraining, AutoTokenizer
    model = AlbertForPreTraining.from_pretrained(a.hf_model)
    diff = float(np.abs(model.albert.pooler.weight.detach().numpy() - pk.T).max())
    print(f"pooler weights, max |Hugging Face - Google|: {diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("The Hugging Face model and Google's checkpoint differ: not copying the head.")

    head = model.sop_classifier.classifier
    if tuple(head.weight.shape) != tuple(w.shape):
        raise SystemExit(f"shape mismatch: head {tuple(head.weight.shape)} vs checkpoint {w.shape}")
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(np.asarray(w, dtype=np.float32)))
        head.bias.copy_(torch.from_numpy(np.asarray(b, dtype=np.float32)))

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.hf_model).save_pretrained(a.out)
    print(f"saved ALBERT with its trained SOP head -> {a.out}")


if __name__ == "__main__":
    main()
