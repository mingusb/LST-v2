"""
Auditable Formal Causal Multi-Head Attention with RoPE and Exact KV Caching.

Faithfully implements Algorithms 2, 3, 4, and 5 of Phuong & Hutter (2022)
"Formal Algorithms for Transformers" (arXiv:2207.09283), extended with:
- Rotary Position Embeddings (RoPE) for time-translation equivariance over 6,000+ steps
- Exact rolling KV-cache support for step-by-step autoregressive inference
- Reference manual implementation for strict mathematical verification tests
"""

from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Relative rotary positional encoding preserving shift-equivariance at arbitrary rollouts."""

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE head dimension must be even, got {dim}")
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin tables in float64 for arbitrary positions (exact even at t=6000+)."""
        freqs = torch.einsum("...t,d->...td", positions.to(torch.float64), self.inv_freq.to(positions.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def apply(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to q, k of shape [B, H, T, D_h]."""
        cos, sin = self.get_cos_sin(positions, q.dtype)
        if cos.dim() == 2:  # [T, D_h] -> [1, 1, T, D_h]
            cos = cos.unsqueeze(0).unsqueeze(0)
            sin = sin.unsqueeze(0).unsqueeze(0)
        elif cos.dim() == 3:  # [B, T, D_h] -> [B, 1, T, D_h]
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        q_rot = (q * cos) + (_rotate_half(q) * sin)
        k_rot = (k * cos) + (_rotate_half(k) * sin)
        return q_rot, k_rot


KVCache = Tuple[torch.Tensor, torch.Tensor]


class FormalCausalMHAttention(nn.Module):
    """
    Auditable Causal Multi-Head Attention (Hutter Algorithms 2-5) with optional RoPE & KV-Cache.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_rope: bool = True,
        rope_base: float = 10000.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_rope = use_rope
        self.dropout = dropout

        # Algorithm 4: bias-free Q, K, V, O projections
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        self.rope = RotaryEmbedding(self.d_head, base=rope_base) if use_rope else None

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        pos_offset: int = 0,
        max_cache_len: Optional[int] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, KVCache, Optional[torch.Tensor]]:
        """
        Args:
            x: [B, T, D]
            past_kv: Optional (k_past, v_past) of shape [B, H, T_past, D_h]
            pos_offset: Global integer step index of x[:, 0] (used for RoPE shift equivariance)
            max_cache_len: Total visible tokens per query, including the query itself.
            return_attn: Return per-head probabilities for the last query.
        Returns:
            output: [B, T, D]
            new_kv: (k_cache, v_cache) truncated to max_cache_len if provided
            last_attn: Optional [B, H, T_visible] distribution at query t = T - 1
        """
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head

        q = self.W_Q(x).view(B, T, H, Dh).transpose(1, 2)  # [B, H, T, Dh]
        k = self.W_K(x).view(B, T, H, Dh).transpose(1, 2)
        v = self.W_V(x).view(B, T, H, Dh).transpose(1, 2)

        if self.rope is not None:
            # A scalar GPU offset also supports replaying a fixed-shape CUDA
            # graph while advancing the actual position at each time step.
            positions = torch.arange(T, device=x.device) + pos_offset
            q, k = self.rope.apply(q, k, positions)

        if max_cache_len is not None and max_cache_len < 1:
            raise ValueError("max_cache_len must be positive")
        if past_kv is not None:
            k_past, v_past = past_kv
            if T > 0 and max_cache_len is not None:
                # The first query already occupies one position in its own window.
                # For a window of one, -0: would incorrectly keep all past keys.
                start = max(0, k_past.size(2) - max_cache_len + 1)
                k_past, v_past = k_past[:, :, start:], v_past[:, :, start:]
            k_full = torch.cat([k_past, k], dim=2)
            v_full = torch.cat([v_past, v], dim=2)
            t_past = k_past.size(2)
        else:
            k_full = k
            v_full = v
            t_past = 0

        if T == 0:
            out = torch.empty(B, 0, D, device=x.device, dtype=x.dtype)
            if max_cache_len is not None and k_full.size(2) > max_cache_len:
                k_full = k_full[:, :, -max_cache_len:]
                v_full = v_full[:, :, -max_cache_len:]
            return out, (k_full, v_full), None

        T_kv = k_full.size(2)
        scale = 1.0 / math.sqrt(Dh)
        sliding = max_cache_len is not None and T_kv > max_cache_len
        explicit = return_attn or T == 1 or T_kv <= 256
        causal_mask = None
        if T > 1 and (explicit or t_past or sliding):
            q_pos = torch.arange(T, device=x.device)[:, None] + t_past
            k_pos = torch.arange(T_kv, device=x.device)[None, :]
            causal_mask = k_pos <= q_pos
            if sliding:
                causal_mask = causal_mask & (k_pos > q_pos - max_cache_len)

        # Compute explicit auditable attention when return_attn is requested or T_kv <= 256
        # (ensures exact Hutter Algorithm 3 semantics AND full double-backward support for Jacobians).
        if explicit:
            # FP32 accumulation for strict numerical auditability
            scores = torch.matmul(q.float(), k_full.float().transpose(-2, -1)) * scale  # [B, H, T, T_kv]
            if causal_mask is not None:
                scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_weights = torch.softmax(scores, dim=-1).to(x.dtype)
            if self.dropout > 0.0 and self.training:
                attn_used = F.dropout(attn_weights, p=self.dropout)
            else:
                attn_used = attn_weights
            out_heads = torch.matmul(attn_used, v_full)
            last_attn = attn_weights[:, :, -1, :] if return_attn else None
            if return_attn and sliding:
                last_attn = last_attn[:, :, -max_cache_len:]
        else:
            # Fast exact PyTorch SDPA path for multi-token parallel sequences
            if causal_mask is None:
                out_heads = F.scaled_dot_product_attention(
                    q, k_full, v_full,
                    attn_mask=None,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=True,
                )
            else:
                out_heads = F.scaled_dot_product_attention(
                    q, k_full, v_full,
                    attn_mask=causal_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            last_attn = None

        out = out_heads.transpose(1, 2).contiguous().view(B, T, D)
        out = self.W_O(out)

        if max_cache_len is not None and k_full.size(2) > max_cache_len:
            k_cache = k_full[:, :, -max_cache_len:]
            v_cache = v_full[:, :, -max_cache_len:]
        else:
            k_cache, v_cache = k_full, v_full

        return out, (k_cache, v_cache), last_attn


def manual_hutter_mha(x: torch.Tensor, attn_module: FormalCausalMHAttention) -> torch.Tensor:
    """
    Slow scalar-loop reference implementation of Phuong & Hutter (2022) Algorithms 2, 3, 4, 5
    (without RoPE) used for strict mathematical verification.
    """
    B, T, D = x.shape
    H = attn_module.n_heads
    d_h = D // H
    W_Q, W_K, W_V = attn_module.W_Q.weight, attn_module.W_K.weight, attn_module.W_V.weight
    W_O = attn_module.W_O.weight

    out = torch.zeros_like(x)
    for b in range(B):
        for h in range(H):
            W_Q_h = W_Q[h * d_h : (h + 1) * d_h, :].T
            W_K_h = W_K[h * d_h : (h + 1) * d_h, :].T
            W_V_h = W_V[h * d_h : (h + 1) * d_h, :].T

            X_b = x[b]
            Q = X_b @ W_Q_h
            K = X_b @ W_K_h
            V = X_b @ W_V_h

            scores = (Q @ K.T) / math.sqrt(d_h)
            for t1 in range(T):
                for t2 in range(T):
                    if t1 < t2:
                        scores[t1, t2] = float("-inf")

            A = torch.softmax(scores, dim=-1)
            out[b, :, h * d_h : (h + 1) * d_h] = A @ V

    return out @ W_O.T
