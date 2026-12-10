"""Versioned lime/liquor feature scaling resilient to sentinels and extreme scales."""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation, localcontext
from typing import Dict, List, Optional, Sequence, Tuple

from caustify_align.liquor_ingest.contracts import (
    IngestEnvelope,
    LiquorSampleRow,
    MicroBatchSlice,
)
from caustify_align.vat_ledger.contracts import CausticRuleVersion

from .contracts import (
    FeatureScaleAudit,
    ScaleBoundsConfig,
    ScaledLiquorVector,
    ScaledMicroBatch,
)


class LimeFeatureScaler:
    """Transforms ingested liquor micro-batches using version-locked rule parameters."""

    def __init__(
        self,
        rule: CausticRuleVersion,
        bounds: Optional[ScaleBoundsConfig] = None,
    ) -> None:
        self._rule = rule
        self._bounds = bounds or ScaleBoundsConfig()
        self._bounds.validate()
        self._feature_names = rule.feature_order()

    @property
    def rule_version(self) -> str:
        return self._rule.rule_version

    def scale_slice(self, batch_slice: MicroBatchSlice) -> ScaledMicroBatch:
        if batch_slice.rule_version != self._rule.rule_version:
            raise ValueError(
                f"Rule version mismatch: slice={batch_slice.rule_version}, scaler={self._rule.rule_version}"
            )
        vectors: List[ScaledLiquorVector] = []
        skipped_padded = 0
        sentinel_hits = 0
        zero_var_hits = 0
        extreme_hits = 0
        missing_by_feat: Dict[str, int] = {name: 0 for name in self._feature_names}

        for row, active_flag in zip(batch_slice.rows, batch_slice.active_mask):
            if not active_flag or row.is_padded:
                skipped_padded += 1
                continue
            vec, s_cnt, z_cnt, e_cnt = self._scale_row(row, missing_by_feat)
            vectors.append(vec)
            sentinel_hits += s_cnt
            zero_var_hits += z_cnt
            extreme_hits += e_cnt

        audit = FeatureScaleAudit(
            rule_version=self._rule.rule_version,
            active_vectors=len(vectors),
            skipped_padded=skipped_padded,
            sentinel_replacements=sentinel_hits,
            zero_var_clamps=zero_var_hits,
            extreme_scale_events=extreme_hits,
            per_feature_missing=missing_by_feat,
        )
        return ScaledMicroBatch(
            slice_index=batch_slice.slice_index,
            rule_version=self._rule.rule_version,
            vectors=tuple(vectors),
            audit=audit,
        )

    def scale_envelope(self, envelope: IngestEnvelope) -> Tuple[ScaledMicroBatch, ...]:
        if envelope.rule_version != self._rule.rule_version:
            raise ValueError(
                f"Envelope rule_version={envelope.rule_version} does not match scaler={self._rule.rule_version}"
            )
        return tuple(self.scale_slice(sl) for sl in envelope.slices)

    def estimate_rule_from_rows(
        self,
        rule_version: str,
        rows: Sequence[LiquorSampleRow],
    ) -> CausticRuleVersion:
        """Compute robust center/scale estimates ignoring padded/sentinel values."""
        centers: Dict[str, float] = {}
        scales: Dict[str, float] = {}
        for feat in self._feature_names:
            vals = [
                v for r in rows
                if not r.is_padded
                for v in (r.to_feature_dict().get(feat),)
                if self._is_valid_numeric(v)
            ]
            if not vals:
                centers[feat] = 0.0
                scales[feat] = 0.0
                continue
            center, std = self._decimal_mean_std(vals)
            centers[feat] = center
            scales[feat] = std
        return CausticRuleVersion(
            rule_version=rule_version,
            feature_centers=centers,
            feature_scales=scales,
            learning_rate=self._rule.learning_rate,
            weight_decay=self._rule.weight_decay,
            max_grad_norm=self._rule.max_grad_norm,
            is_active=True,
        )

    def _scale_row(
        self,
        row: LiquorSampleRow,
        missing_by_feat: Dict[str, int],
    ) -> Tuple[ScaledLiquorVector, int, int, int]:
        raw_map = row.to_feature_dict()
        coords: List[float] = []
        mask: List[bool] = []
        sentinel_cnt = 0
        zero_var_cnt = 0
        extreme_cnt = 0

        for name in self._feature_names:
            raw_val = raw_map.get(name)
            center = float(self._rule.feature_centers.get(name, 0.0))
            scale = float(self._rule.feature_scales.get(name, 1.0))

            if not self._is_valid_numeric(raw_val):
                coords.append(0.0)
                mask.append(True)
                sentinel_cnt += 1
                missing_by_feat[name] += 1
                continue

            val_f = float(raw_val)
            if abs(val_f) >= 1e50 or (0.0 < abs(val_f) <= 1e-50) or abs(scale) >= 1e50 or (0.0 < abs(scale) <= 1e-50):
                extreme_cnt += 1

            if not math.isfinite(scale) or abs(scale) <= self._bounds.min_std_eps:
                coords.append(0.0)
                mask.append(False)
                zero_var_cnt += 1
                continue

            z_val = self._safe_standardize(val_f, center, scale)
            coords.append(z_val)
            mask.append(False)

        mud_raw = row.mud_solids_pct if self._is_valid_numeric(row.mud_solids_pct) else 0.0
        target = float(row.caustic_pct) if row.caustic_pct is not None else 0.0
        vec = ScaledLiquorVector(
            sample_uid=row.sample_uid,
            vat_code=row.vat_code,
            sampled_ts=row.sampled_ts,
            rule_version=self._rule.rule_version,
            features=tuple(coords),
            missing_mask=tuple(mask),
            target_caustic_pct=target,
            raw_mud_solids_pct=float(mud_raw),
            is_active=True,
        )
        return vec, sentinel_cnt, zero_var_cnt, extreme_cnt

    def _is_valid_numeric(self, val: Optional[float]) -> bool:
        if val is None:
            return False
        if not math.isfinite(val):
            return False
        if val <= self._bounds.sentinel_floor:
            return False
        return True

    def _safe_standardize(self, value: float, center: float, scale: float) -> float:
        with localcontext() as ctx:
            ctx.prec = 56
            try:
                d_val = Decimal(str(value))
                d_ctr = Decimal(str(center))
                d_scl = Decimal(str(scale))
                if d_scl == 0:
                    return 0.0
                d_res = (d_val - d_ctr) / d_scl
                res = float(d_res)
            except (InvalidOperation, OverflowError, ZeroDivisionError):
                return 0.0
        if not math.isfinite(res):
            return math.copysign(self._bounds.max_abs_scaled, value - center)
        limit = self._bounds.max_abs_scaled
        if res > limit:
            return limit
        if res < -limit:
            return -limit
        return res

    @staticmethod
    def _decimal_mean_std(values: Sequence[float]) -> Tuple[float, float]:
        with localcontext() as ctx:
            ctx.prec = 56
            decs = [Decimal(str(v)) for v in values]
            anchor = decs[0]
            shifted = [d - anchor for d in decs]
            n_dec = Decimal(len(decs))
            mean_shift = sum(shifted, Decimal(0)) / n_dec
            mean_dec = anchor + mean_shift
            m2 = sum((s - mean_shift) ** 2 for s in shifted)
            var_dec = m2 / n_dec if len(decs) > 1 else Decimal(0)
            std_dec = var_dec.sqrt() if var_dec > 0 else Decimal(0)
            return float(mean_dec), float(std_dec)
