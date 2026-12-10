"""Contracts for versioned causticizing feature scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ScaleBoundsConfig:
    min_std_eps: float = 1e-18
    sentinel_floor: float = -9999.0
    max_abs_scaled: float = 1e6

    def validate(self) -> None:
        if self.min_std_eps <= 0.0:
            raise ValueError("min_std_eps must be positive")
        if self.max_abs_scaled <= 0.0:
            raise ValueError("max_abs_scaled must be positive")


@dataclass(frozen=True)
class ScaledLiquorVector:
    sample_uid: str
    vat_code: str
    sampled_ts: int
    rule_version: str
    features: Tuple[float, ...]
    missing_mask: Tuple[bool, ...]
    target_caustic_pct: float
    raw_mud_solids_pct: float
    is_active: bool = True

    def canonical_key(self) -> Tuple[str, int, str]:
        return (self.vat_code, int(self.sampled_ts), self.sample_uid)


@dataclass(frozen=True)
class FeatureScaleAudit:
    rule_version: str
    active_vectors: int
    skipped_padded: int
    sentinel_replacements: int
    zero_var_clamps: int
    extreme_scale_events: int
    per_feature_missing: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ScaledMicroBatch:
    slice_index: int
    rule_version: str
    vectors: Tuple[ScaledLiquorVector, ...]
    audit: FeatureScaleAudit
