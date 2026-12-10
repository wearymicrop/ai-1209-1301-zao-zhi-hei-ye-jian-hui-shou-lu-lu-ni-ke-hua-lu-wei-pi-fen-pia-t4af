"""Version-locked micro-batch gradient accumulator with deterministic norm clipping."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import List, Sequence, Tuple

from caustify_align.slaker_reduce.contracts import (
    FIXED_DEC_PRECISION,
    GlobalSlakerReduction,
    ShardFixedPointSummary,
)
from caustify_align.vat_ledger.contracts import CausticRuleVersion

from .contracts import (
    AccumulationBuffer,
    CausticModelWeights,
    EpochMismatchNotice,
    WeightStepOutcome,
)


class CausticGradientAccumulator:
    """Accumulates reduced causticizing gradients with strict rule-version isolation."""

    def __init__(self, rule: CausticRuleVersion, state_revision: int = 0) -> None:
        self._rule = rule
        self._dim = len(rule.feature_order())
        self._buffer = self._fresh_buffer(rule.rule_version, state_revision)

    @property
    def rule_version(self) -> str:
        return self._rule.rule_version

    @property
    def buffer(self) -> AccumulationBuffer:
        return self._buffer

    def switch_rule(self, new_rule: CausticRuleVersion, state_revision: int) -> EpochMismatchNotice | None:
        if new_rule.rule_version == self._rule.rule_version:
            self._rule = new_rule
            self._buffer.state_revision = state_revision
            return None
        notice = EpochMismatchNotice(
            previous_rule_version=self._rule.rule_version,
            new_rule_version=new_rule.rule_version,
            discarded_micro_batches=self._buffer.micro_batches_absorbed,
            discarded_samples=self._buffer.accumulated_samples,
        )
        prior_notices = self._buffer.reset_events + (notice,)
        self._rule = new_rule
        self._dim = len(new_rule.feature_order())
        self._buffer = self._fresh_buffer(new_rule.rule_version, state_revision, prior_notices)
        return notice

    def absorb_reduction(self, reduction: GlobalSlakerReduction) -> AccumulationBuffer:
        if reduction.rule_version != self._buffer.rule_version:
            raise ValueError(
                f"Stale accumulator mismatch: buffer={self._buffer.rule_version}, "
                f"reduction={reduction.rule_version}"
            )
        if reduction.active_count <= 0:
            return self._buffer
        with localcontext() as ctx:
            ctx.prec = FIXED_DEC_PRECISION
            cur_grads = [Decimal(s) for s in self._buffer.grad_sum_dec]
            for j in range(self._dim):
                cur_grads[j] += Decimal(str(reduction.grad_sums[j]))
            cur_bias = Decimal(self._buffer.bias_grad_sum_dec) + Decimal(str(reduction.bias_grad_sum))
            self._buffer.grad_sum_dec = tuple(str(g) for g in cur_grads)
            self._buffer.bias_grad_sum_dec = str(cur_bias)
            self._buffer.accumulated_samples += reduction.active_count
            self._buffer.micro_batches_absorbed += 1
        return self._buffer

    def absorb_shard_summary(self, shard: ShardFixedPointSummary, weight_factor: float = 1.0) -> AccumulationBuffer:
        if shard.rule_version != self._buffer.rule_version:
            raise ValueError(
                f"Stale shard rule_version={shard.rule_version} != buffer={self._buffer.rule_version}"
            )
        if shard.active_count <= 0 or weight_factor <= 0.0:
            return self._buffer
        scale = Decimal(10) ** 12
        with localcontext() as ctx:
            ctx.prec = FIXED_DEC_PRECISION
            factor = Decimal(str(weight_factor))
            cur_grads = [Decimal(s) for s in self._buffer.grad_sum_dec]
            for j in range(self._dim):
                cur_grads[j] += (Decimal(shard.grad_fixed_ints[j]) / scale) * factor
            cur_bias = Decimal(self._buffer.bias_grad_sum_dec) + (
                (Decimal(shard.bias_grad_fixed_int) / scale) * factor
            )
            self._buffer.grad_sum_dec = tuple(str(g) for g in cur_grads)
            self._buffer.bias_grad_sum_dec = str(cur_bias)
            self._buffer.accumulated_samples += shard.active_count
            self._buffer.micro_batches_absorbed += 1
        return self._buffer

    def apply_step(self, current: CausticModelWeights, next_revision: int | None = None) -> WeightStepOutcome:
        if current.rule_version != self._rule.rule_version:
            raise ValueError(
                f"Model weight rule_version={current.rule_version} != accumulator={self._rule.rule_version}"
            )
        if len(current.weights) != self._dim:
            raise ValueError(f"Expected {self._dim} weights, got {len(current.weights)}")

        target_rev = current.state_revision + 1 if next_revision is None else next_revision
        notices = self._buffer.reset_events
        if self._buffer.accumulated_samples <= 0:
            unchanged = CausticModelWeights(
                rule_version=self._rule.rule_version,
                state_revision=current.state_revision,
                weights=current.weights,
                bias=current.bias,
            )
            return WeightStepOutcome(
                prior_weights=current,
                next_weights=unchanged,
                rule_version=self._rule.rule_version,
                effective_samples=0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                mean_grad=tuple(0.0 for _ in range(self._dim)),
                mean_bias_grad=0.0,
                reset_notices=notices,
            )

        with localcontext() as ctx:
            ctx.prec = FIXED_DEC_PRECISION
            n_dec = Decimal(self._buffer.accumulated_samples)
            lr_dec = Decimal(str(self._rule.learning_rate))
            wd_dec = Decimal(str(self._rule.weight_decay))
            max_norm_dec = Decimal(str(self._rule.max_grad_norm))

            mean_g: List[Decimal] = [Decimal(s) / n_dec for s in self._buffer.grad_sum_dec]
            mean_b = Decimal(self._buffer.bias_grad_sum_dec) / n_dec
            sq_norm = sum((g * g for g in mean_g), Decimal(0)) + (mean_b * mean_b)
            raw_norm = sq_norm.sqrt() if sq_norm > 0 else Decimal(0)

            was_clipped = False
            clip_scale = Decimal(1)
            if max_norm_dec > 0 and raw_norm > max_norm_dec:
                clip_scale = max_norm_dec / raw_norm
                was_clipped = True

            clipped_g = [g * clip_scale for g in mean_g]
            clipped_b = mean_b * clip_scale
            clipped_norm = raw_norm * clip_scale

            updated_w: List[float] = []
            for j in range(self._dim):
                w_dec = Decimal(str(current.weights[j]))
                decayed = w_dec * (Decimal(1) - lr_dec * wd_dec)
                w_next = decayed - lr_dec * clipped_g[j]
                updated_w.append(float(w_next))
            b_next = float(Decimal(str(current.bias)) - lr_dec * clipped_b)

            eff_samples = self._buffer.accumulated_samples
            self._buffer = self._fresh_buffer(self._rule.rule_version, target_rev)

            next_model = CausticModelWeights(
                rule_version=self._rule.rule_version,
                state_revision=target_rev,
                weights=tuple(updated_w),
                bias=b_next,
            )
            return WeightStepOutcome(
                prior_weights=current,
                next_weights=next_model,
                rule_version=self._rule.rule_version,
                effective_samples=eff_samples,
                raw_grad_norm=float(raw_norm),
                clipped_grad_norm=float(clipped_norm),
                was_clipped=was_clipped,
                mean_grad=tuple(float(g) for g in clipped_g),
                mean_bias_grad=float(clipped_b),
                reset_notices=notices,
            )

    def reset_buffer(self, state_revision: int | None = None) -> None:
        rev = self._buffer.state_revision if state_revision is None else state_revision
        self._buffer = self._fresh_buffer(self._rule.rule_version, rev)

    def _fresh_buffer(
        self,
        rule_version: str,
        state_revision: int,
        notices: Sequence[EpochMismatchNotice] = (),
    ) -> AccumulationBuffer:
        return AccumulationBuffer(
            rule_version=rule_version,
            state_revision=state_revision,
            grad_sum_dec=tuple("0" for _ in range(self._dim)),
            bias_grad_sum_dec="0",
            accumulated_samples=0,
            micro_batches_absorbed=0,
            reset_events=tuple(notices),
        )
