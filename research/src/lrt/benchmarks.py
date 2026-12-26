"""
Real Transformer Benchmarks (Proving Transformer Authenticity & Dynamical State Tracking).

Implements two discrete sequence benchmarks directly inspired by Mozer et al. (2026)
arXiv:2608.17981v3:
1. S3 Group State Tracking (non-abelian permutation composition over long sequences):
   Feedforward depth-bounded Transformers struggle with long-horizon state tracking &
   length generalization, whereas Recirculation enables unbounded depth-step state propagation.
2. Polysemous Contextualization with Distractors (analogous to "bank" / Racing Thoughts
   in Section 4.5.2 & Fig. 1):
   A context token (e.g., river vs. finance) appears early, followed by N distractor tokens,
   then an ambiguous query token demanding consistent state-tracked disambiguation.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .config import LRTConfig, TransformerConfig, RecirculationConfig, GeneRecConfig, CriticalityConfig
from .model import LiquidRecirculatingTransformer


# All 6 elements of the symmetric group S_3 (non-abelian!)
S3_ELEMENTS = [
    (0, 1, 2),  # 0: e
    (1, 0, 2),  # 1: (0 1)
    (0, 2, 1),  # 2: (1 2)
    (2, 1, 0),  # 3: (0 2)
    (1, 2, 0),  # 4: (0 1 2)
    (2, 0, 1),  # 5: (0 2 1)
]
_ELEM_TO_IDX = {e: i for i, e in enumerate(S3_ELEMENTS)}
S3_CAYLEY = torch.tensor(
    [[_ELEM_TO_IDX[tuple(b[a[k]] for k in range(3))] for b in S3_ELEMENTS] for a in S3_ELEMENTS],
    dtype=torch.long,
)


def generate_s3_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate input S3 group element tokens [B, T] and target cumulative product state [B, T].
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, 6, (batch_size, seq_len), generator=g)
    targets = torch.empty_like(tokens)
    cayley = S3_CAYLEY
    state = torch.zeros(batch_size, dtype=torch.long)  # identity element 0
    for t in range(seq_len):
        state = cayley[state, tokens[:, t]]
        targets[:, t] = state
    return tokens.to(device), targets.to(device)


def generate_contextualization_batch(
    batch_size: int,
    n_distractors: int,
    vocab_size: int = 32,
    n_updates: int = 4,
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sequential Racing-Thoughts polysemous contextualization task (Mozer et al. Fig 1 & Sec 4.5.2):
    - Token 0: initial context sense s_0 in {0..3}
    - Sequence body (length n_distractors): neutral distractor tokens in {10..vocab_size-1}
      interleaved with `n_updates` non-commutative dihedral state updates in {4, 5}:
      4 -> s <- s XOR 1 (semantic polarity flip), 5 -> s <- (s + 1) % 4 (shift)
    - Final token: ambiguous query token in {6, 7}
    - Target at final position: joint class (s_final * 2 + (query - 6)) in {0..7}
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    cues = torch.randint(0, 4, (batch_size, 1), generator=g)
    body = torch.randint(10, vocab_size, (batch_size, n_distractors), generator=g)

    state = cues.squeeze(1).clone()
    state_seq = torch.empty((batch_size, n_distractors + 2), dtype=torch.long)
    state_seq[:, 0] = state

    if n_distractors > 0 and n_updates > 0:
        pos_idx = torch.randperm(n_distractors, generator=g)[: min(n_updates, n_distractors)].sort().values.tolist()
        for p in pos_idx:
            ops = torch.randint(4, 6, (batch_size,), generator=g)
            body[:, p] = ops

    for p in range(n_distractors):
        tok_p = body[:, p]
        state = torch.where(tok_p == 4, state ^ 1, state)
        state = torch.where(tok_p == 5, (state + 1) % 4, state)
        state_seq[:, p + 1] = state

    queries = torch.randint(6, 8, (batch_size, 1), generator=g)
    seq = torch.cat([cues, body, queries], dim=1).to(device)
    tgt_final = (state * 2 + (queries.squeeze(1) - 6)).to(device)
    state_seq[:, -1] = state
    return seq, tgt_final, state_seq.to(device)


def run_discrete_transformer_benchmarks(
    device: torch.device,
    steps_s3: int = 240,
    steps_ctx: int = 260,
) -> Dict[str, Dict[str, float]]:
    """
    Compare identical 2-layer causal Transformers WITH vs WITHOUT Recirculation + GeneRec on:
    1) S_3 non-abelian state tracking (trained on T=16, evaluated at T=16, 32, 64, 96)
    2) Sequential polysemous contextualization with non-commutative updates & distractors (trained on 8..16 distractors, tested up to 48)
    """
    results: Dict[str, Dict[str, float]] = {}

    for label, use_recirc in [("baseline_feedforward", False), ("liquid_recirc_generec", True)]:
        # Task 1: S3 State Tracking (2 layers -> strictly depth-limited without recirculation!)
        torch.manual_seed(42)
        cfg_s3 = LRTConfig(
            transformer=TransformerConfig(
                mode="discrete", vocab_size=6, d_model=128, n_heads=4, d_mlp=256,
                n_layers=2, mlp_type="swiglu", norm_type="peri_ln",
                use_rope=True, max_cache_len=128,
            ),
            recirculation=RecirculationConfig(
                enabled=use_recirc, source_layer=1, dest_layer=0,
                mode="adaptive_vector", init_alpha=0.35, init_beta=0.65,
                max_alpha=0.80, ramp_steps=0, norm_preserve=True, block_size=1,
            ),
            generec=GeneRecConfig(
                enabled=use_recirc, topdown_gain=0.15, inhibition_strength=0.05,
                alignment_weight=0.005, symmetry_weight=0.0,
            ),
        )
        model_s3 = LiquidRecirculatingTransformer(cfg_s3).to(device)
        opt = optim.AdamW(model_s3.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_s3, eta_min=1e-4)

        for step in range(steps_s3):
            opt.zero_grad()
            tok, tgt = generate_s3_batch(128, 16, device=device, seed=1000 + step)
            logits, traces = model_s3(tok, return_traces=use_recirc)
            loss = F.cross_entropy(logits.view(-1, 6), tgt.view(-1))
            if use_recirc:
                g_loss, _ = model_s3.compute_generec_settling_loss(traces, logits, tgt)
                loss = loss + g_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_s3.parameters(), 1.0)
            opt.step()
            sched.step()

        model_s3.eval()
        s3_metrics: Dict[str, float] = {}
        with torch.no_grad():
            for eval_T in [16, 32, 64, 96]:
                tok_e, tgt_e = generate_s3_batch(256, eval_T, device=device, seed=9999 + eval_T)
                logits_e, _ = model_s3(tok_e)
                preds = logits_e.argmax(dim=-1)
                acc_all = float((preds == tgt_e).float().mean().item())
                acc_tail = float((preds[:, eval_T // 2 :] == tgt_e[:, eval_T // 2 :]).float().mean().item())
                s3_metrics[f"s3_acc_T{eval_T}"] = acc_all
                s3_metrics[f"s3_tail_acc_T{eval_T}"] = acc_tail

        # Task 2: Sequential Polysemous Contextualization with Distractors & Non-Commutative Updates
        torch.manual_seed(42)
        cfg_ctx = LRTConfig(
            transformer=TransformerConfig(
                mode="discrete", vocab_size=32, d_model=128, n_heads=4, d_mlp=256,
                n_layers=2, mlp_type="swiglu", norm_type="peri_ln",
                use_rope=True, max_cache_len=128,
            ),
            recirculation=RecirculationConfig(
                enabled=use_recirc, source_layer=1, dest_layer=0,
                mode="adaptive_vector", init_alpha=0.35, init_beta=0.65,
                max_alpha=0.80, ramp_steps=0, norm_preserve=True, block_size=1,
            ),
            generec=GeneRecConfig(
                enabled=use_recirc, topdown_gain=0.15, inhibition_strength=0.05,
                alignment_weight=0.005, symmetry_weight=0.0,
            ),
        )
        model_ctx = LiquidRecirculatingTransformer(cfg_ctx).to(device)
        opt_ctx = optim.AdamW(model_ctx.parameters(), lr=3e-3, weight_decay=1e-4)
        sched_ctx = optim.lr_scheduler.CosineAnnealingLR(opt_ctx, T_max=steps_ctx, eta_min=1e-4)

        for step in range(steps_ctx):
            opt_ctx.zero_grad()
            n_dist = 8 + (step % 9)   # train with 8..16 distractors
            n_upd = 1 + (step % 5)    # 1..5 non-commutative updates
            seq, tgt, state_seq = generate_contextualization_batch(
                128, n_dist, vocab_size=32, n_updates=n_upd, device=device, seed=2000 + step
            )
            logits, traces = model_ctx(seq, return_traces=use_recirc)
            loss_q = F.cross_entropy(logits[:, -1, :8], tgt)
            loss_state = F.cross_entropy(logits[:, :-1, 8:12].reshape(-1, 4), state_seq[:, :-1].reshape(-1))
            loss = loss_q + loss_state
            if use_recirc:
                tgt_seq = torch.zeros_like(seq)
                tgt_seq[:, -1] = tgt
                mask_seq = torch.zeros_like(seq, dtype=torch.bool)
                mask_seq[:, -1] = True
                g_loss, _ = model_ctx.compute_generec_settling_loss(
                    traces, logits, tgt_seq, valid_mask=mask_seq
                )
                loss = loss + 0.1 * g_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_ctx.parameters(), 1.0)
            opt_ctx.step()
            sched_ctx.step()

        model_ctx.eval()
        with torch.no_grad():
            for n_dist, n_upd in [(12, 4), (24, 6), (48, 10)]:
                seq_e, tgt_e, _ = generate_contextualization_batch(
                    256, n_dist, vocab_size=32, n_updates=n_upd, device=device, seed=7777 + n_dist
                )
                logits_e, _ = model_ctx(seq_e)
                acc = float((logits_e[:, -1, :8].argmax(dim=-1) == tgt_e).float().mean().item())
                ppl = float(torch.exp(F.cross_entropy(logits_e[:, -1, :8], tgt_e)).item())
                s3_metrics[f"ctx_acc_d{n_dist}"] = acc
                s3_metrics[f"ctx_ppl_d{n_dist}"] = ppl

        results[label] = s3_metrics

    return results
