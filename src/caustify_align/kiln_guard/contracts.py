"""Contracts for lime-kiln shard adjudication and outlier quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Tuple

from caustify_align.slaker_reduce.contracts import GlobalSlakerReduction


RegimeStatus = Literal[
    "NOMINAL",
    "TAIL_REGIME_PRESERVED",
    "DOWNWEIGHTED",
    "QUARANTINED",
]


@dataclass(frozen=True)
class KilnGuardPolicy:
    z_quarantine_limit: float = 6.0
    z_downweight_limit: float = 3.2
    downweight_factor: float = 0.25
    min_caustic_pct: float = 45.0
    max_caustic_pct: float = 96.0
    tail_mud_solids_floor: float = 46.0
    min_robust_scale: float = 0.5

    def validate(self) -> None:
        if self.z_quarantine_limit <= self.z_downweight_limit:
            raise ValueError("z_quarantine_limit must exceed z_downweight_limit")
        if not (0.0 < self.downweight_factor < 1.0):
            raise ValueError("downweight_factor must be in (0, 1)")


@dataclass(frozen=True)
class VatQualityVerdict:
    vat_code: str
    status: RegimeStatus
    assigned_weight: float
    residual_z: float
    mean_residual: float
    max_mud_solids_pct: float
    reason_code: str


@dataclass(frozen=True)
class GuardedBatchReport:
    rule_version: str
    guarded_reduction: GlobalSlakerReduction
    verdicts: Tuple[VatQualityVerdict, ...]
    vat_weights: Dict[str, float] = field(default_factory=dict)
    quarantined_vats: Tuple[str, ...] = field(default_factory=tuple)
    downweighted_vats: Tuple[str, ...] = field(default_factory=tuple)
    tail_preserved_vats: Tuple[str, ...] = field(default_factory=tuple)
    safe_to_commit: bool = True

    def quarantine_tuples(self) -> Tuple[Tuple[str, str, float], ...]:
        return tuple(
            (v.vat_code, v.reason_code, v.residual_z)
            for v in self.verdicts
            if v.status == "QUARANTINED"
        )
