"""Exclusive unit tests for caustic_accum (gradient accumulation, clipping, version reset)."""

from __future__ import annotations

import math
import unittest

from caustify_align.caustic_accum import CausticGradientAccumulator, CausticModelWeights
from caustify_align.slaker_reduce.contracts import GlobalSlakerReduction
from caustify_align.vat_ledger import CausticRuleVersion


def _rule(version: str = "caustic-v1", lr: float = 0.05, max_norm: float = 2.0) -> CausticRuleVersion:
    return CausticRuleVersion(
        rule_version=version,
        feature_centers={"tta_g_l": 120.0, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0},
        feature_scales={"tta_g_l": 12.0, "lime_ratio": 0.08, "slaker_temp_c": 4.5, "mud_solids_pct": 5.0},
        learning_rate=lr,
        weight_decay=0.01,
        max_grad_norm=max_norm,
    )


def _reduction(rule_version: str, n: int, grads: tuple[float, ...], bias_g: float) -> GlobalSlakerReduction:
    return GlobalSlakerReduction(
        rule_version=rule_version,
        active_count=n,
        feature_means=(0.0, 0.0, 0.0, 0.0),
        feature_variances=(1.0, 1.0, 1.0, 1.0),
        target_mean=81.5,
        target_variance=1.0,
        grad_sums=grads,
        bias_grad_sum=bias_g,
        mse=0.5,
    )


class TestCausticGradientAccumulator(unittest.TestCase):
    def test_micro_batch_accumulation_equals_full_batch_step(self) -> None:
        rule = _rule()
        base = CausticModelWeights("caustic-v1", 0, (0.2, -0.1, 0.05, 0.15), 81.0)

        acc_full = CausticGradientAccumulator(rule)
        acc_full.absorb_reduction(_reduction("caustic-v1", 6, (3.0, -1.8, 1.2, 0.6), -2.4))
        out_full = acc_full.apply_step(base)

        acc_micro = CausticGradientAccumulator(rule)
        acc_micro.absorb_reduction(_reduction("caustic-v1", 2, (1.0, -0.6, 0.4, 0.2), -0.8))
        acc_micro.absorb_reduction(_reduction("caustic-v1", 4, (2.0, -1.2, 0.8, 0.4), -1.6))
        out_micro = acc_micro.apply_step(base)

        for w1, w2 in zip(out_full.next_weights.weights, out_micro.next_weights.weights):
            self.assertAlmostEqual(w1, w2, delta=1e-14)
        self.assertAlmostEqual(out_full.next_weights.bias, out_micro.next_weights.bias, delta=1e-14)

    def test_rule_version_upgrade_clears_stale_accumulator_buffer(self) -> None:
        r1 = _rule("caustic-v1")
        r2 = _rule("caustic-v2", lr=0.02)
        acc = CausticGradientAccumulator(r1, state_revision=3)
        acc.absorb_reduction(_reduction("caustic-v1", 5, (4.0, 2.0, 1.0, 0.5), 1.5))
        self.assertEqual(acc.buffer.accumulated_samples, 5)

        notice = acc.switch_rule(r2, state_revision=3)
        self.assertIsNotNone(notice)
        self.assertEqual(notice.previous_rule_version, "caustic-v1")
        self.assertEqual(notice.new_rule_version, "caustic-v2")
        self.assertEqual(notice.discarded_samples, 5)
        self.assertEqual(acc.buffer.accumulated_samples, 0)
        self.assertEqual(acc.buffer.grad_sum_dec, ("0", "0", "0", "0"))

    def test_absorbing_stale_version_reduction_raises_value_error(self) -> None:
        acc = CausticGradientAccumulator(_rule("caustic-v2"))
        with self.assertRaises(ValueError):
            acc.absorb_reduction(_reduction("caustic-v1", 2, (1.0, 1.0, 1.0, 1.0), 0.5))

    def test_l2_gradient_clipping_bounds_step_norm(self) -> None:
        rule = _rule(max_norm=1.5)
        base = CausticModelWeights("caustic-v1", 0, (0.0, 0.0, 0.0, 0.0), 80.0)
        acc = CausticGradientAccumulator(rule)
        acc.absorb_reduction(_reduction("caustic-v1", 2, (20.0, 0.0, 0.0, 0.0), 0.0))
        out = acc.apply_step(base)
        self.assertTrue(out.was_clipped)
        self.assertAlmostEqual(out.clipped_grad_norm, 1.5, delta=1e-12)
        self.assertAlmostEqual(out.mean_grad[0], 1.5, delta=1e-12)
        self.assertAlmostEqual(out.next_weights.weights[0], -0.05 * 1.5, delta=1e-12)

    def test_empty_accumulator_step_leaves_weights_and_revision_unchanged(self) -> None:
        rule = _rule()
        base = CausticModelWeights("caustic-v1", 4, (0.1, 0.2, 0.3, 0.4), 81.5)
        acc = CausticGradientAccumulator(rule, state_revision=4)
        out = acc.apply_step(base)
        self.assertEqual(out.effective_samples, 0)
        self.assertEqual(out.next_weights, base)

    def test_apply_step_rejects_mismatched_model_rule_version(self) -> None:
        acc = CausticGradientAccumulator(_rule("caustic-v2"))
        stale_model = CausticModelWeights("caustic-v1", 0, (0.1, 0.1, 0.1, 0.1), 81.0)
        with self.assertRaises(ValueError):
            acc.apply_step(stale_model)
        self.assertTrue(math.isfinite(stale_model.predict_one((1.0, 0.0, 0.0, 0.0))))


if __name__ == "__main__":
    unittest.main()
