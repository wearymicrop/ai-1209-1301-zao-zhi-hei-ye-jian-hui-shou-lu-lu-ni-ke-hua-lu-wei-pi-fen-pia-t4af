"""Contracts for causticizing numerical reconciliation and parity benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ExecutionModeSnapshot:
    mode_name: str
    active_samples: int
    next_weights: Tuple[float, ...]
    next_bias: float
    feature_means: Tuple[float, ...]
    feature_variances: Tuple[float, ...]
    target_mean: float
    target_variance: float
    mse: float


@dataclass(frozen=True)
class FiveModeParityReport:
    rule_version: str
    tolerance: float
    max_weight_delta: float
    max_bias_delta: float
    max_moment_delta: float
    passed: bool
    modes: Dict[str, ExecutionModeSnapshot] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "tolerance": self.tolerance,
            "max_weight_delta": self.max_weight_delta,
            "max_bias_delta": self.max_bias_delta,
            "max_moment_delta": self.max_moment_delta,
            "passed": self.passed,
            "mode_names": sorted(self.modes),
        }


@dataclass(frozen=True)
class PrePostReconcileReport:
    batch_id: str
    rule_version: str
    active_samples: int
    pre_rmse: float
    post_rmse: float
    rmse_delta: float
    mean_actual_caustic_pct: float
    mean_post_predicted_pct: float
    balanced: bool


@dataclass(frozen=True)
class ThroughputBenchReport:
    items_total: int
    batches_count: int
    elapsed_seconds: float
    items_per_second: float
    p95_batch_ms: float
    peak_memory_kb: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "items_total": self.items_total,
            "batches_count": self.batches_count,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "items_per_second": round(self.items_per_second, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
        }


@dataclass(frozen=True)
class FaultReplaySummary:
    five_mode_passed: bool
    huge_offset_variance_delta: float
    huge_offset_passed: bool
    rollback_clean: bool
    all_passed: bool
    detail: Dict[str, object] = field(default_factory=dict)
