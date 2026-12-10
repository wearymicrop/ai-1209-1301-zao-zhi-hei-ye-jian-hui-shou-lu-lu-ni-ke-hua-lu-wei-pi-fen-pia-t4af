"""Contracts for causticizing regression weight accumulation and version binding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class CausticModelWeights:
    rule_version: str
    state_revision: int
    weights: Tuple[float, ...]
    bias: float

    def predict_one(self, features: Tuple[float, ...]) -> float:
        total = self.bias
        for w, x in zip(self.weights, features):
            total += w * x
        return total


@dataclass(frozen=True)
class EpochMismatchNotice:
    previous_rule_version: str
    new_rule_version: str
    discarded_micro_batches: int
    discarded_samples: int


@dataclass
class AccumulationBuffer:
    rule_version: str
    state_revision: int
    grad_sum_dec: Tuple[str, ...]
    bias_grad_sum_dec: str
    accumulated_samples: int = 0
    micro_batches_absorbed: int = 0
    reset_events: Tuple[EpochMismatchNotice, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class WeightStepOutcome:
    prior_weights: CausticModelWeights
    next_weights: CausticModelWeights
    rule_version: str
    effective_samples: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_grad: Tuple[float, ...]
    mean_bias_grad: float
    reset_notices: Tuple[EpochMismatchNotice, ...] = field(default_factory=tuple)
