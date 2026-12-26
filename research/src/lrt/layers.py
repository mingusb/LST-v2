"""
Transformer Layers, Continuous ODE Primitives, and GeneRec Pooled Divisive Inhibition.
"""

from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import FormalCausalMHAttention, KVCache


class CalibratedEncoder(nn.Module):
    """Statistics computed exclusively from the training set."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.register_buffer("state_mean", torch.zeros(input_dim))
        self.register_buffer("state_std", torch.ones(input_dim))
        self.register_buffer("dx_std", torch.ones(input_dim))

    @torch.no_grad()
    def set_calibration(self, state_mean, state_std, dx_std=None):
        self.state_mean.copy_(state_mean)
        self.state_std.copy_(state_std.clamp_min(1e-4))
        if dx_std is not None:
            self.dx_std.copy_(dx_std.clamp_min(1e-4))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.state_mean) / self.state_std


class RingInputEncoder(CalibratedEncoder):
    """Shared, translation-equivariant tokens for periodic spatial data.

    A token sees all offsets in [-radius, radius]. The optional second-order
    expansion contains *every* unordered pair, including squares. No interaction,
    sign, integration rule or forcing constant is selected by the encoder.
    """

    def __init__(self, input_dim: int, d_model: int, radius: int, quadratic: bool):
        super().__init__(input_dim)
        self.radius = radius
        self.quadratic = quadratic
        width = 2 * radius + 1
        pairs = torch.triu_indices(width, width)
        self.register_buffer("left", pairs[0], persistent=False)
        self.register_buffer("right", pairs[1], persistent=False)
        self.proj = nn.Linear(width + (pairs.size(1) if quadratic else 0), d_model)
        # A nonzero reference vector helps preserve amplitude under layer norm.
        nn.init.normal_(self.proj.bias, std=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, sites = x.shape
        r = self.radius
        x = self.normalize(x)
        if r:
            x = torch.cat((x[..., -r:], x, x[..., :r]), dim=-1)
        patches = x.unfold(-1, 2 * r + 1, 1).transpose(1, 2)
        features = patches.reshape(batch * sites, length, 2 * r + 1)
        if self.quadratic:
            products = features.index_select(-1, self.left) * features.index_select(-1, self.right)
            features = torch.cat((features, products), dim=-1)
        return self.proj(features)


class ContinuousODEInputEncoder(CalibratedEncoder):
    """
    Continuous ODE Primitive Frontend (Liquid Criticality Sec. 2 + Tancik et al. 2020):
    Projects continuous phase-space coordinates via calibrated state normalization
    plus Random Fourier Features into the Transformer's residual manifold.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_fourier: int = 64,
        fourier_scale: float = 1.0,
    ):
        super().__init__(input_dim)
        self.d_model = d_model
        self.n_fourier = n_fourier

        if n_fourier > 0:
            # Scale by 1/sqrt(input_dim) so phase spread stays O(fourier_scale * pi) in 64D+
            B_mat = torch.randn(input_dim, n_fourier // 2) * (fourier_scale / math.sqrt(input_dim))
            self.register_buffer("fourier_B", B_mat)
            in_feats = input_dim + 2 * (n_fourier // 2)
        else:
            self.register_buffer("fourier_B", torch.empty(input_dim, 0))
            in_feats = input_dim

        self.proj = nn.Sequential(
            nn.Linear(in_feats, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.normalize(x)
        if self.n_fourier > 0:
            proj = 2.0 * math.pi * (x_norm @ self.fourier_B)
            feats = torch.cat([x_norm, torch.sin(proj), torch.cos(proj)], dim=-1)
        else:
            feats = x_norm
        return self.proj(feats)


class PooledDivisiveInhibition(nn.Module):
    """
    GeneRec / Leabra Pooled Divisive Inhibition (O'Reilly, 1996):
    Maintains hidden activations in a non-saturated, dynamic linear-sensitive range
    and prevents variance collapse (v -> 0) or runaway variance explosion (v -> inf)
    during multi-thousand-step closed-loop autoregressive rollouts.
    """

    def __init__(self, d_model: int, target_var: float, strength: float = 0.25, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.target_var = target_var
        self.strength = strength
        self.eps = eps
        self.log_gain = nn.Parameter(torch.zeros(d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.strength <= 0.0:
            return h
        mu = h.mean(dim=-1, keepdim=True)
        centered = h - mu
        var = (centered ** 2).mean(dim=-1, keepdim=True)
        target_scale = torch.sqrt(self.target_var / (var + self.eps))
        # Blend between identity (1.0) and divisive homeostatic target variance scaling
        blend = (1.0 - self.strength) + self.strength * target_scale
        gain = torch.exp(torch.clamp(self.log_gain, min=-0.5, max=0.5))
        return mu + centered * blend * gain


class SwiGLUMLP(nn.Module):
    """Modern SwiGLU feedforward sublayer."""

    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_mlp, bias=False)
        self.w_down = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class FormalTransformerBlock(nn.Module):
    """
    Transformer Block supporting:
    - Peri-LN (Pre-Norm + Post-Sublayer Norm, Gemma3 style) for stable residual variance
    - Pre-LN (strict Phuong & Hutter Alg. 10 compatibility)
    - Causal MHA with RoPE & KV-Cache
    - SwiGLU or formal GELU MLP
    - Optional GeneRec Pooled Divisive Inhibition
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_mlp: int,
        mlp_type: str = "swiglu",
        norm_type: str = "peri_ln",
        use_rope: bool = True,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
        inhibition_strength: float = 0.0,
        target_var: float = 1.0,
    ):
        super().__init__()
        self.norm_type = norm_type
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = FormalCausalMHAttention(
            d_model=d_model,
            n_heads=n_heads,
            use_rope=use_rope,
            rope_base=rope_base,
            dropout=dropout,
        )
        self.ln2 = nn.LayerNorm(d_model)

        if norm_type == "peri_ln":
            self.post_attn_ln = nn.LayerNorm(d_model)
            self.post_mlp_ln = nn.LayerNorm(d_model)
        elif norm_type == "pre_ln":
            self.post_attn_ln = None
            self.post_mlp_ln = None
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

        if mlp_type == "gelu":
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_mlp),
                nn.GELU(),
                nn.Linear(d_mlp, d_model),
            )
        elif mlp_type == "swiglu":
            self.mlp = SwiGLUMLP(d_model, d_mlp)
        else:
            raise ValueError(f"Unknown mlp_type: {mlp_type}")

        self.regulator = None
        self.inhibition = (
            PooledDivisiveInhibition(d_model, target_var=target_var, strength=inhibition_strength)
            if inhibition_strength > 0.0
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        pos_offset: int = 0,
        max_cache_len: Optional[int] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, KVCache, Optional[torch.Tensor]]:
        source = x
        new_kv = last_attn = None
        if self.attn is not None:
            attn_out, new_kv, last_attn = self.attn(
                self.ln1(x), past_kv=past_kv, pos_offset=pos_offset,
                max_cache_len=max_cache_len, return_attn=return_attn,
            )
            if self.post_attn_ln is not None:
                attn_out = self.post_attn_ln(attn_out)
            x = x + attn_out

        mlp_out = self.mlp(self.ln2(x))
        if self.post_mlp_ln is not None:
            mlp_out = self.post_mlp_ln(mlp_out)
        x = x + mlp_out

        if self.inhibition is not None:
            x = self.inhibition(x)

        if self.regulator is not None:
            x = self.regulator(source, x)
        return x, new_kv, last_attn
