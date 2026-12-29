"""Trains CliffLM (from-scratch pure-NumPy causal Transformer micro-LLM) & verifies gradients."""

from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np

from .lm import (
    TOK_TO_ID,
    VOCAB_SIZE,
    CliffLM,
    build_clifflm_corpus,
    finite_difference_lm_grad_check,
)
from .model import AdamW

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    os.makedirs(os.path.join(ROOT, "weights"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "benchmarks"), exist_ok=True)

    print("[1/3] Running finite-difference gradient check on CliffLM (4-head causal Transformer)...")
    max_rel = finite_difference_lm_grad_check(seed=11)
    print(f"      CliffLM max_relative_error = {max_rel:.2e}")
    assert max_rel < 1e-5, f"CliffLM gradient check failed: {max_rel}"

    pairs = build_clifflm_corpus(seed=42)
    n_val = max(6, len(pairs) // 6)
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    lm = CliffLM(vocab_size=VOCAB_SIZE, d_model=48, n_heads=4, max_len=56, seed=1337)
    print(f"[2/3] Training CliffLM ({lm.count_parameters():,} params, vocab={VOCAB_SIZE}, train={len(train_pairs)}, val={len(val_pairs)})...")

    epochs = 65
    lr_max = 8e-3
    opt = AdamW(lm.params, lr=lr_max, wd=1e-4)
    rng = random.Random(42)
    curve = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        opt.lr = lr_max * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, epochs - 1))))
        order = list(range(len(train_pairs)))
        rng.shuffle(order)

        ep_loss = 0.0
        for i in range(0, len(order), 8):
            batch = order[i : i + 8]
            acc = {k: np.zeros_like(v) for k, v in lm.params.items()}
            for bi in batch:
                pr, tg = train_pairs[bi]
                seq = [TOK_TO_ID[t] for t in (pr + tg)]
                l, gs = lm.loss_and_grads(seq, loss_start_idx=len(pr))
                ep_loss += l
                for k in acc:
                    acc[k] += gs[k]
            inv_b = 1.0 / len(batch)
            for k in acc:
                acc[k] *= inv_b
            opt.step(lm.params, acc, clip_norm=5.0)

        if ep in {1, 5, 10, 20, 35, 50, epochs}:
            val_loss = 0.0
            for pr, tg in val_pairs:
                seq = [TOK_TO_ID[t] for t in (pr + tg)]
                vl, _ = lm.loss_and_grads(seq, loss_start_idx=len(pr))
                val_loss += vl
            curve.append({
                "epoch": ep,
                "train_loss": round(ep_loss / len(train_pairs), 4),
                "val_loss": round(val_loss / len(val_pairs), 4),
            })

    train_s = round(time.time() - t0, 2)

    # Evaluate exact autoregressive generation token accuracy on held-out val prompts
    exact_matches = 0
    tok_correct = 0
    tok_total = 0
    sample_outputs = []
    for idx, (pr, tg) in enumerate(val_pairs):
        gen = lm.generate(pr, max_new_tokens=44, temperature=0.0)
        exp = [t for t in tg if t != "<eos>"]
        if gen == exp:
            exact_matches += 1
        for a, b in zip(gen, exp):
            if a == b:
                tok_correct += 1
        tok_total += max(len(gen), len(exp))
        if idx < 3:
            sample_outputs.append({"prompt": " ".join(pr), "generated": " ".join(gen)})

    report = {
        "model": "CliffLM v1.0 (Causal Multi-Head Decoder-Only Transformer, Pure NumPy)",
        "parameters": lm.count_parameters(),
        "vocab_size": VOCAB_SIZE,
        "d_model": lm.d_model,
        "n_heads": lm.n_heads,
        "max_len": lm.max_len,
        "train_seconds": train_s,
        "grad_check_max_rel_err": max_rel,
        "val_exact_match": round(exact_matches / max(1, len(val_pairs)), 4),
        "val_token_accuracy": round(tok_correct / max(1, tok_total), 4),
        "training_curve": curve,
        "samples": sample_outputs,
    }

    print(f"[3/3] Saving CliffLM checkpoints... exact={report['val_exact_match']:.3f} tok_acc={report['val_token_accuracy']:.3f} time={train_s}s")
    lm.save_npz(os.path.join(ROOT, "weights", "clifflm_v1.npz"))
    lm.export_json(os.path.join(ROOT, "weights", "clifflm_v1.json"))
    lm.export_json(os.path.join(ROOT, "docs", "lm_weights.json"))
    with open(os.path.join(ROOT, "benchmarks", "lm_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
