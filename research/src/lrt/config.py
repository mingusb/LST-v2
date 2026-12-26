"""Configuration dataclasses for the Liquid State Transformer."""

from dataclasses import dataclass, field
from typing import Literal, Optional
import math


@dataclass
class TransformerConfig:
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    n_layers: int = 6
    mlp_type: Literal["gelu", "swiglu"] = "swiglu"
    norm_type: Literal["peri_ln", "pre_ln"] = "peri_ln"
    use_rope: bool = True
    rope_base: float = 10000.0
    max_seq_len: int = 2048
    max_cache_len: int = 256  # keys visible to each query, including itself
    dropout: float = 0.0

    # Dual-mode frontend / backend
    mode: Literal["continuous", "discrete"] = "continuous"
    vocab_size: Optional[int] = None
    input_dim: int = 64
    output_dim: Optional[int] = None  # defaults to input_dim in continuous mode

    # Continuous ODE Primitives (used when mode == "continuous")
    n_fourier_features: int = 64
    fourier_scale: float = 1.0
    use_euler_skip: bool = True
    dt: float = 0.02
    # A ring token contains the neighborhood of one site. All sites use the
    # same causal Transformer, but never share a temporal attention cache.
    ring_radius: Optional[int] = None
    quadratic_features: bool = False
    use_attention: bool = True  # False only for the sitewise residual MLP control


@dataclass
class RecirculationConfig:
    enabled: bool = True
    source_layer: int = 4   # 0-indexed deep source layer s
    dest_layer: int = 1     # 0-indexed shallow destination layer d (< s)
    mode: Literal["adaptive_vector", "slerp", "norm_match", "orthogonal"] = "adaptive_vector"
    init_alpha: float = 0.12
    init_beta: float = 0.88
    max_alpha: float = 0.35  # GeneRec bound: top-down feedback gain < bottom-up sensory gain
    ramp_steps: int = 8
    norm_preserve: bool = True
    n_settle: int = 1        # recirculation settling passes per step
    block_size: int = 1      # 1 = exact token recurrence; >1 = blockwise prefill approximation


@dataclass
class GeneRecConfig:
    enabled: bool = True
    topdown_gain: float = 0.20          # attenuated outcome feedback (alpha_td < alpha_bu)
    inhibition_strength: float = 0.25   # pooled divisive variance homeostasis strength
    target_var: Optional[float] = None  # None -> D / (2 * pi * e) for Ricci criticality balance
    alignment_weight: float = 0.05      # minus vs plus phase activation alignment weight
    symmetry_weight: float = 0.01       # soft top-down / bottom-up weight symmetry regularizer
    use_midpoint_diagnostic: bool = True
    settling_enabled: bool = True


@dataclass
class CriticalityConfig:
    enabled: bool = True
    eps: float = 1e-5
    use_symmetric_bypass: bool = True   # eigvalsh(J^T J + eps I) instead of unstable svdvals
    pcgrad_burn_in: bool = True
    burn_in_weight: float = 1.0
    task_crit_weight: float = 0.02      # anchoring norm relative to the task gradient
    eval_temporal_jacobian: bool = True


@dataclass
class LRTConfig:
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    recirculation: RecirculationConfig = field(default_factory=RecirculationConfig)
    generec: GeneRecConfig = field(default_factory=GeneRecConfig)
    criticality: CriticalityConfig = field(default_factory=CriticalityConfig)

    def resolved_target_var(self) -> float:
        if self.generec.target_var is not None:
            return self.generec.target_var
        return self.transformer.d_model / (2.0 * math.pi * math.e)

    def validate(self) -> None:
        t = self.transformer
        r = self.recirculation
        if t.max_cache_len < 1 or t.dt <= 0:
            raise ValueError("max_cache_len and dt must be positive")
        if t.ring_radius is not None:
            if t.mode != "continuous" or t.output_dim not in (None, t.input_dim):
                raise ValueError("Ring tokens require a continuous state with matching input and output sizes")
            if not 0 <= 2 * t.ring_radius < t.input_dim:
                raise ValueError("The neighborhood must fit within the ring")
            if t.n_fourier_features != 0:
                raise ValueError("Set n_fourier_features=0 for ring tokens")
        elif t.quadratic_features:
            raise ValueError("quadratic_features requires ring tokens")
        if not t.use_attention and (self.criticality.enabled or r.enabled or t.ring_radius is None):
            raise ValueError("The sitewise MLP needs ring inputs, no recurrence and no criticality loss")
        if t.d_model % t.n_heads != 0:
            raise ValueError(f"d_model ({t.d_model}) must be divisible by n_heads ({t.n_heads})")
        if t.mode == "discrete" and (t.vocab_size is None or t.vocab_size <= 0):
            raise ValueError("vocab_size must be positive in discrete mode")
        if r.enabled:
            if not (0 <= r.dest_layer <= r.source_layer < t.n_layers):
                raise ValueError(
                    f"Require 0 <= dest_layer ({r.dest_layer}) <= source_layer ({r.source_layer}) < n_layers ({t.n_layers})"
                )
            if r.n_settle < 1:
                raise ValueError("n_settle must be >= 1")
            if r.block_size < 1:
                raise ValueError("block_size must be >= 1")


LSTConfig = LRTConfig
