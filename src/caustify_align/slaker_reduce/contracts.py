"""Contracts for fixed-point deterministic causticizer vat reduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple


FIXED_DEC_PRECISION = 42
FIXED_INT_SCALE_EXP = 12


@dataclass(frozen=True)
class ShardFixedPointSummary:
    vat_code: str
    rule_version: str
    active_count: int
    feature_means_dec: Tuple[str, ...]
    feature_m2_dec: Tuple[str, ...]
    target_mean_dec: str
    target_m2_dec: str
    grad_fixed_ints: Tuple[int, ...]
    bias_grad_fixed_int: int
    sq_err_fixed_int: int
    mean_residual: float
    max_mud_solids_pct: float
    min_target_pct: float
    max_target_pct: float
    # Full-precision raw gradient sums carried as Decimal.  The fixed-point int
    # fields above are kept for the deterministic integer contract / audits;
    # these precise sums ensure that valid readings on extremely small ranges
    # (whose per-sample gradient is below the 1e-12 fixed-point quantum) still
    # contribute to the model update.
    grad_decimals: Tuple[Decimal, ...] = ()
    bias_grad_decimal: Decimal = Decimal(0)

    def feature_means_float(self) -> Tuple[float, ...]:
        return tuple(float(v) for v in self.feature_means_dec)

    def feature_variances_float(self) -> Tuple[float, ...]:
        if self.active_count <= 0:
            return tuple(0.0 for _ in self.feature_m2_dec)
        return tuple(float(v) / self.active_count for v in self.feature_m2_dec)


@dataclass(frozen=True)
class ReductionAuditMetrics:
    rule_version: str
    shard_count: int
    total_active_samples: int
    target_mean: float
    target_variance: float
    rmse: float
    feature_means: Tuple[float, ...]
    feature_variances: Tuple[float, ...]


@dataclass(frozen=True)
class GlobalSlakerReduction:
    rule_version: str
    active_count: int
    feature_means: Tuple[float, ...]
    feature_variances: Tuple[float, ...]
    target_mean: float
    target_variance: float
    grad_sums: Tuple[float, ...]
    bias_grad_sum: float
    mse: float
    per_vat: Dict[str, ShardFixedPointSummary] = field(default_factory=dict)
    audit: ReductionAuditMetrics | None = None
