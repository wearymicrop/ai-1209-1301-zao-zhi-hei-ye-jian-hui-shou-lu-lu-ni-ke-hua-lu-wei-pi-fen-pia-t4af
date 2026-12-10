"""Fixed-point Decimal integer-scaled reducer with anchor-shifted moment merging."""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Dict, Iterable, List, Sequence, Tuple

from caustify_align.lime_scale.contracts import ScaledLiquorVector, ScaledMicroBatch
from caustify_align.vat_ledger.contracts import CausticRuleVersion

from .contracts import (
    FIXED_DEC_PRECISION,
    FIXED_INT_SCALE_EXP,
    GlobalSlakerReduction,
    ReductionAuditMetrics,
    ShardFixedPointSummary,
)

_SCALE_DEC = Decimal(10) ** FIXED_INT_SCALE_EXP


class SlakerFixedPointReducer:
    """Deterministically reduces scaled causticizer vectors via fixed-point Decimal math."""

    def __init__(self, rule: CausticRuleVersion) -> None:
        self._rule = rule
        self._dim = len(rule.feature_order())

    @property
    def rule_version(self) -> str:
        return self._rule.rule_version

    def reduce_vectors(
        self, vat_code: str, vectors: Sequence[ScaledLiquorVector], weights: Sequence[float], bias: float
    ) -> ShardFixedPointSummary:
        if len(weights) != self._dim:
            raise ValueError(f"Expected {self._dim} weights, got {len(weights)}")
        active = sorted((v for v in vectors if v.is_active), key=lambda item: item.canonical_key())
        if any(v.rule_version != self._rule.rule_version for v in active):
            raise ValueError(f"Vector rule_version mismatch with reducer {self._rule.rule_version}")
        if not active:
            return self._empty_shard(vat_code)

        with localcontext() as ctx:
            ctx.prec = FIXED_DEC_PRECISION
            w_decs = [Decimal(str(w)) for w in weights]
            b_dec = Decimal(str(bias))
            n_val = len(active)
            feat_pairs = [self._anchor_shifted_moments([Decimal(str(v.features[j])) for v in active]) for j in range(self._dim)]
            t_mean, t_m2 = self._anchor_shifted_moments([Decimal(str(v.target_caustic_pct)) for v in active])

            grad_ints = [0] * self._dim
            bias_grad_int = 0
            grad_dec = [Decimal(0) for _ in range(self._dim)]
            bias_grad_dec = Decimal(0)
            sq_err_int = 0
            resid_int = 0
            for v in active:
                x_decs = [Decimal(str(x)) for x in v.features]
                pred = b_dec + sum((w_decs[j] * x_decs[j] for j in range(self._dim)), Decimal(0))
                err = pred - Decimal(str(v.target_caustic_pct))
                two_err = Decimal(2) * err
                bias_grad_int += self._to_fixed_int(two_err)
                bias_grad_dec += two_err
                sq_err_int += self._to_fixed_int(err * err)
                resid_int += self._to_fixed_int(err)
                for j in range(self._dim):
                    term = two_err * x_decs[j]
                    grad_ints[j] += self._to_fixed_int(term)
                    grad_dec[j] += term

            return ShardFixedPointSummary(
                vat_code=vat_code,
                rule_version=self._rule.rule_version,
                active_count=n_val,
                feature_means_dec=tuple(str(p[0]) for p in feat_pairs),
                feature_m2_dec=tuple(str(p[1]) for p in feat_pairs),
                target_mean_dec=str(t_mean),
                target_m2_dec=str(t_m2),
                grad_fixed_ints=tuple(grad_ints),
                bias_grad_fixed_int=bias_grad_int,
                sq_err_fixed_int=sq_err_int,
                mean_residual=float(Decimal(resid_int) / (_SCALE_DEC * Decimal(n_val))),
                max_mud_solids_pct=max(v.raw_mud_solids_pct for v in active),
                min_target_pct=min(v.target_caustic_pct for v in active),
                max_target_pct=max(v.target_caustic_pct for v in active),
                grad_decimals=tuple(grad_dec),
                bias_grad_decimal=bias_grad_dec,
            )

    def merge_summaries(
        self, left: ShardFixedPointSummary, right: ShardFixedPointSummary, merged_vat_code: str = "ALL"
    ) -> ShardFixedPointSummary:
        if left.rule_version != right.rule_version:
            raise ValueError("Cannot merge shards from different rule versions")
        if left.active_count == 0:
            return replace(right, vat_code=merged_vat_code)
        if right.active_count == 0:
            return replace(left, vat_code=merged_vat_code)

        with localcontext() as ctx:
            ctx.prec = FIXED_DEC_PRECISION
            n1, n2 = Decimal(left.active_count), Decimal(right.active_count)
            pairs = [
                self._combine_moment_pair(n1, Decimal(left.feature_means_dec[j]), Decimal(left.feature_m2_dec[j]), n2, Decimal(right.feature_means_dec[j]), Decimal(right.feature_m2_dec[j]))
                for j in range(self._dim)
            ]
            t_mu, t_s2 = self._combine_moment_pair(n1, Decimal(left.target_mean_dec), Decimal(left.target_m2_dec), n2, Decimal(right.target_mean_dec), Decimal(right.target_m2_dec))
            merged_resid = float((Decimal(str(left.mean_residual)) * n1 + Decimal(str(right.mean_residual)) * n2) / (n1 + n2))
            zero_dec = Decimal(0)
            merged_grad_dec = tuple(
                (left.grad_decimals[j] if j < len(left.grad_decimals) else zero_dec)
                + (right.grad_decimals[j] if j < len(right.grad_decimals) else zero_dec)
                for j in range(self._dim)
            )
            merged_bias_grad_dec = (left.bias_grad_decimal or zero_dec) + (right.bias_grad_decimal or zero_dec)
            return ShardFixedPointSummary(
                vat_code=merged_vat_code,
                rule_version=left.rule_version,
                active_count=left.active_count + right.active_count,
                feature_means_dec=tuple(str(p[0]) for p in pairs),
                feature_m2_dec=tuple(str(p[1]) for p in pairs),
                target_mean_dec=str(t_mu),
                target_m2_dec=str(t_s2),
                grad_fixed_ints=tuple(left.grad_fixed_ints[j] + right.grad_fixed_ints[j] for j in range(self._dim)),
                bias_grad_fixed_int=left.bias_grad_fixed_int + right.bias_grad_fixed_int,
                sq_err_fixed_int=left.sq_err_fixed_int + right.sq_err_fixed_int,
                mean_residual=merged_resid,
                max_mud_solids_pct=max(left.max_mud_solids_pct, right.max_mud_solids_pct),
                min_target_pct=min(left.min_target_pct, right.min_target_pct),
                max_target_pct=max(left.max_target_pct, right.max_target_pct),
                grad_decimals=merged_grad_dec,
                bias_grad_decimal=merged_bias_grad_dec,
            )

    def reduce_micro_batches(
        self, batches: Iterable[ScaledMicroBatch], weights: Sequence[float], bias: float
    ) -> GlobalSlakerReduction:
        per_vat: Dict[str, ShardFixedPointSummary] = {}
        for batch in batches:
            if batch.rule_version != self._rule.rule_version:
                raise ValueError(f"Batch rule_version={batch.rule_version} != reducer={self._rule.rule_version}")
            grouped: Dict[str, List[ScaledLiquorVector]] = {}
            for vec in batch.vectors:
                if vec.is_active:
                    grouped.setdefault(vec.vat_code, []).append(vec)
            for vat_code in sorted(grouped):
                part = self.reduce_vectors(vat_code, grouped[vat_code], weights, bias)
                per_vat[vat_code] = self.merge_summaries(per_vat[vat_code], part, vat_code) if vat_code in per_vat else part
        return self.finalize_global(per_vat)

    def finalize_global(
        self, per_vat: Dict[str, ShardFixedPointSummary], vat_weights: Dict[str, float] | None = None
    ) -> GlobalSlakerReduction:
        ordered = sorted(per_vat)
        zeros = tuple(0.0 for _ in range(self._dim))
        if not ordered:
            audit = ReductionAuditMetrics(self._rule.rule_version, 0, 0, 0.0, 0.0, 0.0, zeros, zeros)
            return GlobalSlakerReduction(self._rule.rule_version, 0, zeros, zeros, 0.0, 0.0, zeros, 0.0, 0.0, {}, audit)

        merged = self._empty_shard("ALL")
        w_grad_dec = [Decimal(0) for _ in range(self._dim)]
        w_bias_dec = Decimal(0)
        with localcontext() as ctx:
            ctx.prec = FIXED_DEC_PRECISION
            for code in ordered:
                shard = per_vat[code]
                factor = 1.0 if vat_weights is None else float(vat_weights.get(code, 1.0))
                if factor <= 0.0:
                    continue
                merged = self.merge_summaries(merged, shard, "ALL")
                f_dec = Decimal(str(factor))
                zero_dec = Decimal(0)
                for j in range(self._dim):
                    precise_j = shard.grad_decimals[j] if j < len(shard.grad_decimals) else zero_dec
                    w_grad_dec[j] += precise_j * f_dec
                w_bias_dec += (shard.bias_grad_decimal or zero_dec) * f_dec
            if merged.active_count == 0:
                return self.finalize_global({})
            n_dec = Decimal(merged.active_count)
            f_means = tuple(float(Decimal(v)) for v in merged.feature_means_dec)
            f_vars = tuple(float(Decimal(v) / n_dec) for v in merged.feature_m2_dec)
            t_mean = float(Decimal(merged.target_mean_dec))
            t_var = float(Decimal(merged.target_m2_dec) / n_dec)
            # Prefer the full-precision gradient sums so sub-quantum readings
            # (extremely small ranges) still influence the update; the fixed
            # integer path remains available as the deterministic audit grade.
            grad_sums = tuple(self._decimal_grad_to_float(g) for g in w_grad_dec)
            bias_grad = self._decimal_grad_to_float(w_bias_dec)
            mse = float(Decimal(merged.sq_err_fixed_int) / (_SCALE_DEC * n_dec))

        audit = ReductionAuditMetrics(self._rule.rule_version, len(ordered), merged.active_count, t_mean, t_var, math.sqrt(max(0.0, mse)), f_means, f_vars)
        return GlobalSlakerReduction(self._rule.rule_version, merged.active_count, f_means, f_vars, t_mean, t_var, grad_sums, bias_grad, mse, {k: per_vat[k] for k in ordered}, audit)

    def _empty_shard(self, vat_code: str) -> ShardFixedPointSummary:
        zeros = tuple("0" for _ in range(self._dim))
        return ShardFixedPointSummary(vat_code, self._rule.rule_version, 0, zeros, zeros, "0", "0", tuple(0 for _ in range(self._dim)), 0, 0, 0.0, 0.0, 0.0, 0.0)

    @staticmethod
    def _to_fixed_int(val: Decimal) -> int:
        return int((val * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))

    @staticmethod
    def _decimal_grad_to_float(val: Decimal) -> float:
        """Convert a precise gradient sum to float without producing NaN/Inf."""
        try:
            result = float(val)
        except (OverflowError, ValueError):
            return math.copysign(1e308, val)
        if not math.isfinite(result):
            return math.copysign(1e308, val) if val != 0 else 0.0
        return result

    @staticmethod
    def _anchor_shifted_moments(values: Sequence[Decimal]) -> Tuple[Decimal, Decimal]:
        anchor = values[0]
        shifted = [v - anchor for v in values]
        mean_shift = sum(shifted, Decimal(0)) / Decimal(len(values))
        return anchor + mean_shift, sum((s - mean_shift) ** 2 for s in shifted)

    @staticmethod
    def _combine_moment_pair(n1: Decimal, mu1: Decimal, m2_1: Decimal, n2: Decimal, mu2: Decimal, m2_2: Decimal) -> Tuple[Decimal, Decimal]:
        total = n1 + n2
        delta = mu2 - mu1
        return mu1 + delta * (n2 / total), m2_1 + m2_2 + delta * delta * (n1 * n2 / total)
