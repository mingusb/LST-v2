"""Liquid State Transformer (LST).

The original package path and class names remain available so that
experiments and saved configurations can be reused without migration.
"""

from .config import (
    TransformerConfig,
    RecirculationConfig,
    GeneRecConfig,
    CriticalityConfig,
    LRTConfig,
    LSTConfig,
)
from .model import LiquidRecirculatingTransformer, LiquidStateTransformer, InferenceState
from .criticality import CriticalityEngine, SymmetricCriticalityMetrics, PCGradAdjointOptimizer
from .generec import GeneRecCoupler
from .recirculation import RecirculationGate

__all__ = [
    "TransformerConfig",
    "RecirculationConfig",
    "GeneRecConfig",
    "CriticalityConfig",
    "LSTConfig",
    "LiquidStateTransformer",
    "LRTConfig",
    "LiquidRecirculatingTransformer",
    "InferenceState",
    "CriticalityEngine",
    "SymmetricCriticalityMetrics",
    "PCGradAdjointOptimizer",
    "GeneRecCoupler",
    "RecirculationGate",
]
