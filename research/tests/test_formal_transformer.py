"""Formal Verification Suite for LiquidRecirculatingTransformer (Hutter Isomorphism, KV-Cache, Causality, RoPE)."""

import math
import torch
import pytest

from lrt.config import LRTConfig, TransformerConfig, RecirculationConfig, GeneRecConfig
from lrt.model import LiquidRecirculatingTransformer
from lrt.attention import manual_hutter_mha


def _manual_layernorm(x: torch.Tensor, ln: torch.nn.LayerNorm) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return ((x - mu) / torch.sqrt(var + ln.eps)) * ln.weight + ln.bias


@pytest.mark.parametrize("use_cuda", [False, True])
def test_hutter_algorithm10_equivalence(use_cuda: bool):
    if use_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)

    cfg = LRTConfig(
        transformer=TransformerConfig(
            mode="discrete", vocab_size=64, max_seq_len=32,
            d_model=16, n_heads=2, d_mlp=64, n_layers=2,
            mlp_type="gelu", norm_type="pre_ln", use_rope=False,
        ),
        recirculation=RecirculationConfig(enabled=False),
        generec=GeneRecConfig(enabled=False),
    )
    model = LiquidRecirculatingTransformer(cfg).to(device).eval()
    tokens = torch.randint(0, 64, (2, 7), device=device)

    with torch.no_grad():
        logits_fast, _ = model(tokens)

        # Manual Phuong & Hutter (2022) Algorithm 10 reference
        B, T = tokens.shape
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        x_slow = model.token_emb(tokens) + model.pos_emb(pos)
        for layer in model.layers:
            ln1 = _manual_layernorm(x_slow, layer.ln1)
            x_slow = x_slow + manual_hutter_mha(ln1, layer.attn)
            ln2 = _manual_layernorm(x_slow, layer.ln2)
            h_mlp = torch.nn.functional.gelu(ln2 @ layer.mlp[0].weight.T + layer.mlp[0].bias)
            mlp_out = h_mlp @ layer.mlp[2].weight.T + layer.mlp[2].bias
            x_slow = x_slow + mlp_out
        x_slow = _manual_layernorm(x_slow, model.ln_f)
        logits_slow = x_slow @ model.unembed.weight.T
        if model.unembed.bias is not None:
            logits_slow = logits_slow + model.unembed.bias

        p_fast = torch.softmax(logits_fast, dim=-1)
        p_slow = torch.softmax(logits_slow, dim=-1)
        max_diff = (p_fast - p_slow).abs().max().item()
        assert max_diff < 1e-4, f"Hutter equivalence mismatch: {max_diff}"


@pytest.mark.parametrize("recirc_enabled", [False, True])
@pytest.mark.parametrize("mode", ["discrete", "continuous"])
def test_kv_cache_step_equivalence(recirc_enabled: bool, mode: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(7)

    cfg = LRTConfig(
        transformer=TransformerConfig(
            mode=mode, vocab_size=32 if mode == "discrete" else None,
            input_dim=16, n_fourier_features=16, d_model=32, n_heads=4, d_mlp=64,
            n_layers=4, mlp_type="swiglu", norm_type="peri_ln", use_rope=True,
            max_cache_len=64, use_euler_skip=(mode == "continuous"), dt=0.02,
        ),
        recirculation=RecirculationConfig(
            enabled=recirc_enabled, source_layer=2, dest_layer=1,
            mode="adaptive_vector", norm_preserve=True, block_size=1,
        ),
        generec=GeneRecConfig(enabled=recirc_enabled, inhibition_strength=0.2),
    )
    model = LiquidRecirculatingTransformer(cfg).to(device).eval()

    B, T = 2, 12
    if mode == "discrete":
        x = torch.randint(0, 32, (B, T), device=device)
    else:
        x = torch.randn(B, T, 16, device=device)

    with torch.no_grad():
        out_seq, _ = model(x)
        state = model.init_state(B, device=device)
        steps_out = []
        for t in range(T):
            y_t, state, _ = model.step(x[:, t : t + 1], state)
            steps_out.append(y_t)
        out_step = torch.cat(steps_out, dim=1)

    max_diff = (out_seq - out_step).abs().max().item()
    assert max_diff < 1e-4, f"KV-cache step vs forward mismatch ({mode}, recirc={recirc_enabled}): {max_diff}"


@pytest.mark.parametrize("recirc_enabled", [False, True])
def test_strict_causal_invariance(recirc_enabled: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    cfg = LRTConfig(
        transformer=TransformerConfig(
            mode="continuous", input_dim=8, n_fourier_features=8,
            d_model=16, n_heads=2, d_mlp=32, n_layers=3, use_rope=True,
        ),
        recirculation=RecirculationConfig(enabled=recirc_enabled, source_layer=2, dest_layer=0),
        generec=GeneRecConfig(enabled=recirc_enabled),
    )
    model = LiquidRecirculatingTransformer(cfg).to(device).eval()
    x1 = torch.randn(1, 10, 8, device=device)
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn(1, 5, 8, device=device) * 10.0  # mutate future tokens

    with torch.no_grad():
        y1, _ = model(x1)
        y2, _ = model(x2)
    diff_past = (y1[:, :5] - y2[:, :5]).abs().max().item()
    assert diff_past < 1e-5, f"Future tokens leaked into past! diff={diff_past}"


def test_rope_shift_equivariance_at_6000_steps():
    """Verify RoPE preserves relative dot products identically even at step 6000."""
    from lrt.attention import RotaryEmbedding
    rope = RotaryEmbedding(dim=16)
    q = torch.randn(1, 2, 1, 16)
    k = torch.randn(1, 2, 1, 16)
    q0, _ = rope.apply(q, k, torch.tensor([10]))
    _, k0 = rope.apply(q, k, torch.tensor([3]))
    dot_early = (q0 * k0).sum().item()

    q6k, _ = rope.apply(q, k, torch.tensor([6010]))
    _, k6k = rope.apply(q, k, torch.tensor([6003]))
    dot_late = (q6k * k6k).sum().item()
    assert abs(dot_early - dot_late) < 1e-4


def test_edge_cases_and_bfloat16():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = LRTConfig(
        transformer=TransformerConfig(
            mode="continuous", input_dim=8, n_fourier_features=8,
            d_model=16, n_heads=2, d_mlp=32, n_layers=3,
        ),
        recirculation=RecirculationConfig(enabled=True, source_layer=2, dest_layer=0),
        generec=GeneRecConfig(enabled=True),
    )
    model = LiquidRecirculatingTransformer(cfg).to(device)
    for B, T in [(1, 1), (2, 5), (0, 4), (2, 0)]:
        x = torch.randn(B, T, 8, device=device)
        out, _ = model(x)
        assert out.shape == (B, T, 8)
        assert not torch.isnan(out).any()

    if device.type == "cuda":
        model_bf16 = model.to(torch.bfloat16)
        x_bf16 = torch.randn(2, 8, 8, device=device, dtype=torch.bfloat16)
        out_bf16, _ = model_bf16(x_bf16)
        assert torch.isfinite(out_bf16).all()
