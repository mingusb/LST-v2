"""
Experiment 1: Real Transformer Verification & State-Tracking Benchmarks.
Demonstrates mathematically and empirically that LiquidRecirculatingTransformer
is a genuine Causal Decoder-Only Transformer (Hutter Alg. 10 + KV-Cache + RoPE)
whose Mozer Recirculation + GeneRec enables unbounded state tracking where
depth-limited feedforward Transformers fail.
"""

import json
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import torch

from lrt.config import LRTConfig, TransformerConfig, RecirculationConfig, GeneRecConfig
from lrt.model import LiquidRecirculatingTransformer
from lrt.attention import manual_hutter_mha
from lrt.benchmarks import run_discrete_transformer_benchmarks


def run_formal_audit_checks(device: torch.device) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)

    # 1. Exact Hutter Alg 10 audit
    cfg_h = LRTConfig(
        transformer=TransformerConfig(
            mode="discrete", vocab_size=64, max_seq_len=32,
            d_model=16, n_heads=2, d_mlp=64, n_layers=2,
            mlp_type="gelu", norm_type="pre_ln", use_rope=False,
        ),
        recirculation=RecirculationConfig(enabled=False),
        generec=GeneRecConfig(enabled=False),
    )
    m_h = LiquidRecirculatingTransformer(cfg_h).to(device).eval()
    tok = torch.randint(0, 64, (2, 8), device=device)

    def ln_ref(x, ln):
        mu = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return ((x - mu) / torch.sqrt(var + ln.eps)) * ln.weight + ln.bias

    with torch.no_grad():
        logits_fast, _ = m_h(tok)
        pos = torch.arange(8, device=device).unsqueeze(0).expand(2, 8)
        x_s = m_h.token_emb(tok) + m_h.pos_emb(pos)
        for layer in m_h.layers:
            x_s = x_s + manual_hutter_mha(ln_ref(x_s, layer.ln1), layer.attn)
            h_m = torch.nn.functional.gelu(ln_ref(x_s, layer.ln2) @ layer.mlp[0].weight.T + layer.mlp[0].bias)
            x_s = x_s + (h_m @ layer.mlp[2].weight.T + layer.mlp[2].bias)
        logits_slow = ln_ref(x_s, m_h.ln_f) @ m_h.unembed.weight.T
        if m_h.unembed.bias is not None:
            logits_slow = logits_slow + m_h.unembed.bias
        hutter_max_diff = (torch.softmax(logits_fast, -1) - torch.softmax(logits_slow, -1)).abs().max().item()

    # 2. KV-Cache + Recirculation step isomorphism
    cfg_r = LRTConfig(
        transformer=TransformerConfig(
            mode="discrete", vocab_size=64, d_model=32, n_heads=4, d_mlp=64,
            n_layers=4, mlp_type="swiglu", norm_type="peri_ln", use_rope=True, max_cache_len=64,
        ),
        recirculation=RecirculationConfig(enabled=True, source_layer=2, dest_layer=1),
        generec=GeneRecConfig(enabled=True),
    )
    m_r = LiquidRecirculatingTransformer(cfg_r).to(device).eval()
    tok_r = torch.randint(0, 64, (2, 16), device=device)
    with torch.no_grad():
        out_seq, _ = m_r(tok_r)
        st = m_r.init_state(2, device)
        ys = []
        for t in range(16):
            y_t, st, _ = m_r.step(tok_r[:, t : t + 1], st)
            ys.append(y_t)
        out_step = torch.cat(ys, dim=1)
        kv_diff = (out_seq - out_step).abs().max().item()

    # 3. Causal invariance
    tok_mut = tok_r.clone()
    tok_mut[:, 8:] = (tok_mut[:, 8:] + 13) % 64
    with torch.no_grad():
        out_mut, _ = m_r(tok_mut)
        causal_leak = (out_seq[:, :8] - out_mut[:, :8]).abs().max().item()

    return {
        "hutter_alg10_max_prob_diff": float(hutter_max_diff),
        "recirc_kv_cache_step_max_diff": float(kv_diff),
        "causal_future_leak_max_diff": float(causal_leak),
    }


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Real-Transformer Verification & Benchmarks on {device}...")

    t0 = time.time()
    audit = run_formal_audit_checks(device)
    print("Formal Audit:", json.dumps(audit, indent=2))

    bench = run_discrete_transformer_benchmarks(device=device, steps_s3=240, steps_ctx=260)
    print("Discrete Benchmarks:", json.dumps(bench, indent=2), flush=True)

    summary = {"audit": audit, "benchmarks": bench, "elapsed_sec": round(time.time() - t0, 2)}
    with open("results/transformer_proof.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Plot S3 State Tracking & Polysemous Contextualization comparison
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0d1117")
        ax.grid(True, linestyle="--", alpha=0.2, color="#6e7681")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # S3 length generalization
    lengths = [16, 32, 64, 96]
    x = np.arange(len(lengths))
    w = 0.35
    b_s3 = [bench["baseline_feedforward"][f"s3_tail_acc_T{T}"] * 100 for T in lengths]
    l_s3 = [bench["liquid_recirc_generec"][f"s3_tail_acc_T{T}"] * 100 for T in lengths]
    ax1.bar(x - w / 2, b_s3, width=w, color="#f85149", label="2-Layer Feedforward Baseline")
    ax1.bar(x + w / 2, l_s3, width=w, color="#58a6ff", label="2-Layer LRT (Recirculation + GeneRec)")
    ax1.axhline(100.0 / 6.0, color="#8b949e", linestyle=":", label="Random Chance (16.7%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"T={T}" for T in lengths])
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Tail-Half Accuracy (%)")
    ax1.set_title("S3 Group State Tracking & Length Generalization\n(Trained on T=16 only)", pad=12)
    ax1.legend(frameon=False, fontsize=9)
    for i, (bv, lv) in enumerate(zip(b_s3, l_s3)):
        ax1.text(i - w / 2, bv + 1.5, f"{bv:.1f}%", ha="center", fontsize=9, color="#ff7b72")
        ax1.text(i + w / 2, lv + 1.5, f"{lv:.1f}%", ha="center", fontsize=9, color="#79c0ff")

    # Contextualization with distractors & updates
    dists = [12, 24, 48]
    x2 = np.arange(len(dists))
    b_ctx = [bench["baseline_feedforward"][f"ctx_acc_d{d}"] * 100 for d in dists]
    l_ctx = [bench["liquid_recirc_generec"][f"ctx_acc_d{d}"] * 100 for d in dists]
    ax2.bar(x2 - w / 2, b_ctx, width=w, color="#f85149", label="2-Layer Feedforward Baseline")
    ax2.bar(x2 + w / 2, l_ctx, width=w, color="#3fb950", label="2-Layer LRT (Recirculation + GeneRec)")
    ax2.axhline(100.0 / 8.0, color="#8b949e", linestyle=":", label="Random Chance (12.5%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{d} Distr.\n({u} updates)" for d, u in zip(dists, [4, 6, 10])])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Disambiguation Accuracy (%)")
    ax2.set_title("Sequential Polysemous Contextualization\n(Trained on 8-16 distractors, 1-5 updates)", pad=12)
    ax2.legend(frameon=False, fontsize=9)
    for i, (bv, lv) in enumerate(zip(b_ctx, l_ctx)):
        ax2.text(i - w / 2, bv + 1.5, f"{bv:.1f}%", ha="center", fontsize=9, color="#ff7b72")
        ax2.text(i + w / 2, lv + 1.5, f"{lv:.1f}%", ha="center", fontsize=9, color="#56d364")

    plt.tight_layout()
    plt.savefig("plots/transformer_proof.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved plots/transformer_proof.png and results/transformer_proof.json")


if __name__ == "__main__":
    main()
