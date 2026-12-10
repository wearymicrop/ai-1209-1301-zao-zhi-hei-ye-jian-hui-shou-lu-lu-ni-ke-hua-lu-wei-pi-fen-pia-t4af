"""Outlier kiln shard adjudication with long-tail regime preservation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from caustify_align.slaker_reduce.contracts import (
    GlobalSlakerReduction,
    ShardFixedPointSummary,
)
from caustify_align.slaker_reduce.service import SlakerFixedPointReducer
from caustify_align.vat_ledger.contracts import CausticRuleVersion

from .contracts import (
    GuardedBatchReport,
    KilnGuardPolicy,
    RegimeStatus,
    VatQualityVerdict,
)


class KilnOutlierGuard:
    """Evaluates causticizer vat shards to isolate sensor faults while preserving tail regimes."""

    def __init__(
        self,
        rule: CausticRuleVersion,
        policy: Optional[KilnGuardPolicy] = None,
    ) -> None:
        self._rule = rule
        self._policy = policy or KilnGuardPolicy()
        self._policy.validate()
        self._reducer = SlakerFixedPointReducer(rule)

    @property
    def policy(self) -> KilnGuardPolicy:
        return self._policy

    def adjudicate(self, reduction: GlobalSlakerReduction) -> GuardedBatchReport:
        if reduction.rule_version != self._rule.rule_version:
            raise ValueError(
                f"Guard rule_version={self._rule.rule_version} != reduction={reduction.rule_version}"
            )
        per_vat = reduction.per_vat
        if not per_vat:
            return GuardedBatchReport(
                rule_version=self._rule.rule_version,
                guarded_reduction=reduction,
                verdicts=(),
                vat_weights={},
                safe_to_commit=False,
            )

        ordered_codes = sorted(per_vat)
        residuals = [per_vat[code].mean_residual for code in ordered_codes]
        center, robust_scale = self._median_and_mad(residuals, self._policy.min_robust_scale)

        verdicts: List[VatQualityVerdict] = []
        vat_weights: Dict[str, float] = {}
        quarantined: List[str] = []
        downweighted: List[str] = []
        tail_preserved: List[str] = []

        for code in ordered_codes:
            shard = per_vat[code]
            z_score = abs(shard.mean_residual - center) / robust_scale
            verdict = self._classify_shard(shard, z_score)
            verdicts.append(verdict)
            vat_weights[code] = verdict.assigned_weight
            if verdict.status == "QUARANTINED":
                quarantined.append(code)
            elif verdict.status == "DOWNWEIGHTED":
                downweighted.append(code)
            elif verdict.status == "TAIL_REGIME_PRESERVED":
                tail_preserved.append(code)

        guarded = self._reducer.finalize_global(per_vat, vat_weights=vat_weights)
        safe = guarded.active_count > 0 and len(quarantined) < len(ordered_codes)
        return GuardedBatchReport(
            rule_version=self._rule.rule_version,
            guarded_reduction=guarded,
            verdicts=tuple(verdicts),
            vat_weights=vat_weights,
            quarantined_vats=tuple(quarantined),
            downweighted_vats=tuple(downweighted),
            tail_preserved_vats=tuple(tail_preserved),
            safe_to_commit=safe,
        )

    def _classify_shard(self, shard: ShardFixedPointSummary, z_score: float) -> VatQualityVerdict:
        pol = self._policy
        out_of_physical_bounds = (
            shard.min_target_pct < pol.min_caustic_pct
            or shard.max_target_pct > pol.max_caustic_pct
        )
        if out_of_physical_bounds:
            return VatQualityVerdict(
                vat_code=shard.vat_code,
                status="QUARANTINED",
                assigned_weight=0.0,
                residual_z=z_score,
                mean_residual=shard.mean_residual,
                max_mud_solids_pct=shard.max_mud_solids_pct,
                reason_code="caustic_pct_physical_violation",
            )

        if not math.isfinite(z_score) or z_score >= pol.z_quarantine_limit:
            return VatQualityVerdict(
                vat_code=shard.vat_code,
                status="QUARANTINED",
                assigned_weight=0.0,
                residual_z=z_score if math.isfinite(z_score) else 999.0,
                mean_residual=shard.mean_residual,
                max_mud_solids_pct=shard.max_mud_solids_pct,
                reason_code="extreme_residual_outlier",
            )

        is_high_solids_tail = shard.max_mud_solids_pct >= pol.tail_mud_solids_floor
        if is_high_solids_tail:
            return VatQualityVerdict(
                vat_code=shard.vat_code,
                status="TAIL_REGIME_PRESERVED",
                assigned_weight=1.0,
                residual_z=z_score,
                mean_residual=shard.mean_residual,
                max_mud_solids_pct=shard.max_mud_solids_pct,
                reason_code="high_solids_tail_regime_retained",
            )

        if z_score >= pol.z_downweight_limit:
            return VatQualityVerdict(
                vat_code=shard.vat_code,
                status="DOWNWEIGHTED",
                assigned_weight=pol.downweight_factor,
                residual_z=z_score,
                mean_residual=shard.mean_residual,
                max_mud_solids_pct=shard.max_mud_solids_pct,
                reason_code="moderate_residual_drift_downweighted",
            )

        status: RegimeStatus = "NOMINAL"
        return VatQualityVerdict(
            vat_code=shard.vat_code,
            status=status,
            assigned_weight=1.0,
            residual_z=z_score,
            mean_residual=shard.mean_residual,
            max_mud_solids_pct=shard.max_mud_solids_pct,
            reason_code="nominal_kiln_operation",
        )

    @staticmethod
    def _median_and_mad(values: Sequence[float], floor: float) -> Tuple[float, float]:
        ordered = sorted(values)
        n = len(ordered)
        mid = n // 2
        if n % 2 == 1:
            med = ordered[mid]
        else:
            med = 0.5 * (ordered[mid - 1] + ordered[mid])
        abs_devs = sorted(abs(v - med) for v in ordered)
        if n % 2 == 1:
            mad = abs_devs[mid]
        else:
            mad = 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
        robust_sigma = max(floor, 1.4826 * mad)
        return med, robust_sigma
