"""Exclusive unit tests for slaker_reduce (fixed-point deterministic shard reduction)."""

from __future__ import annotations

import random
import unittest

from caustify_align.lime_scale import LimeFeatureScaler, ScaleBoundsConfig
from caustify_align.liquor_ingest import LiquorBatchIngestor, LiquorSampleRow, WindowPolicy
from caustify_align.slaker_reduce import SlakerFixedPointReducer
from caustify_align.vat_ledger import CausticRuleVersion


def _rule(version: str = "caustic-v1", scale_tta: float = 12.0, center_tta: float = 120.0) -> CausticRuleVersion:
    return CausticRuleVersion(
        rule_version=version,
        feature_centers={"tta_g_l": center_tta, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0},
        feature_scales={"tta_g_l": scale_tta, "lime_ratio": 0.08, "slaker_temp_c": 4.5, "mud_solids_pct": 5.0},
        learning_rate=0.04,
        weight_decay=0.001,
        max_grad_norm=4.5,
    )


def _sample_rows() -> list[LiquorSampleRow]:
    return [
        LiquorSampleRow("S-1", "VAT-A", 1100, 118.4, 0.84, 101.6, 37.2, 81.2),
        LiquorSampleRow("S-2", "VAT-A", 1200, 121.8, 0.87, 102.4, 38.6, 82.4),
        LiquorSampleRow("S-3", "VAT-B", 1150, 115.6, 0.81, 100.8, 36.1, 79.8),
        LiquorSampleRow("S-4", "VAT-B", 1300, 126.8, 0.90, 103.8, 40.5, 84.3),
        LiquorSampleRow("S-5", "VAT-C", 1250, 117.1, 0.83, 101.2, 37.5, 80.7),
        LiquorSampleRow("S-6", "VAT-C", 1400, 123.5, 0.88, 103.0, 39.4, 83.1),
    ]


class TestSlakerFixedPointReducer(unittest.TestCase):
    def test_single_micro_and_full_batch_reductions_are_identical(self) -> None:
        rule = _rule()
        rows = _sample_rows()
        weights = (0.18, 0.24, -0.09, 0.12)
        bias = 81.5

        results = []
        for mb in (1, 2, 6):
            env = LiquorBatchIngestor(rule).ingest(f"mb-{mb}", rows, WindowPolicy(1000, 2000, micro_batch_size=mb))
            scaled = LimeFeatureScaler(rule).scale_envelope(env)
            red = SlakerFixedPointReducer(rule).reduce_micro_batches(scaled, weights, bias)
            results.append(red)

        ref = results[2]
        for cand in results[:2]:
            self.assertEqual(cand.active_count, ref.active_count)
            for a, b in zip(cand.grad_sums, ref.grad_sums):
                self.assertAlmostEqual(a, b, delta=1e-12)
            self.assertAlmostEqual(cand.bias_grad_sum, ref.bias_grad_sum, delta=1e-12)
            for a, b in zip(cand.feature_variances, ref.feature_variances):
                self.assertAlmostEqual(a, b, delta=1e-12)
            self.assertAlmostEqual(cand.target_variance, ref.target_variance, delta=1e-12)

    def test_arbitrary_permutation_produces_exact_same_moments_and_gradients(self) -> None:
        rule = _rule()
        rows = _sample_rows()
        weights = (0.18, 0.24, -0.09, 0.12)
        bias = 81.5
        rng = random.Random(99)
        shuffled = list(rows)
        rng.shuffle(shuffled)

        def _run(items: list[LiquorSampleRow]):
            env = LiquorBatchIngestor(rule).ingest("perm", items, WindowPolicy(1000, 2000, micro_batch_size=2))
            scaled = LimeFeatureScaler(rule).scale_envelope(env)
            return SlakerFixedPointReducer(rule).reduce_micro_batches(scaled, weights, bias)

        r1 = _run(rows)
        r2 = _run(shuffled)
        self.assertEqual(r1.grad_sums, r2.grad_sums)
        self.assertEqual(r1.bias_grad_sum, r2.bias_grad_sum)
        self.assertAlmostEqual(r1.target_mean, r2.target_mean, delta=1e-14)
        self.assertAlmostEqual(r1.target_variance, r2.target_variance, delta=1e-14)

    def test_huge_offset_1e9_plus_delta_avoids_catastrophic_cancellation(self) -> None:
        rule = _rule(scale_tta=1.0, center_tta=0.0)
        rows = [
            LiquorSampleRow(f"O-{i}", "VAT-A" if i < 2 else "VAT-B", 1100 + i, 1e9 + d, 0.85, 102.0, 38.0, 81.0)
            for i, d in enumerate((1.0, 2.0, 3.0, 4.0))
        ]
        env = LiquorBatchIngestor(rule).ingest("off", rows, WindowPolicy(1000, 2000, micro_batch_size=1))
        scaled = LimeFeatureScaler(rule, ScaleBoundsConfig(max_abs_scaled=1e12)).scale_envelope(env)
        red = SlakerFixedPointReducer(rule).reduce_micro_batches(scaled, (0.0, 0.0, 0.0, 0.0), 81.0)
        self.assertAlmostEqual(red.feature_means[0], 1e9 + 2.5, delta=1e-9)
        self.assertAlmostEqual(red.feature_variances[0], 1.25, delta=1e-12)

    def test_weighted_finalize_excludes_zero_weight_shard(self) -> None:
        rule = _rule()
        rows = _sample_rows()
        env = LiquorBatchIngestor(rule).ingest("w", rows, WindowPolicy(1000, 2000, micro_batch_size=3))
        scaled = LimeFeatureScaler(rule).scale_envelope(env)
        reducer = SlakerFixedPointReducer(rule)
        raw = reducer.reduce_micro_batches(scaled, (0.1, 0.1, 0.1, 0.1), 81.0)
        filtered = reducer.finalize_global(raw.per_vat, vat_weights={"VAT-A": 1.0, "VAT-B": 0.0, "VAT-C": 1.0})
        self.assertEqual(filtered.active_count, 4)

    def test_merge_summaries_rejects_mixed_rule_versions(self) -> None:
        r1 = SlakerFixedPointReducer(_rule("caustic-v1"))
        r2 = SlakerFixedPointReducer(_rule("caustic-v2"))
        s1 = r1.reduce_vectors("VAT-A", [], (0.1, 0.1, 0.1, 0.1), 81.0)
        s2 = r2.reduce_vectors("VAT-B", [], (0.1, 0.1, 0.1, 0.1), 81.0)
        with self.assertRaises(ValueError):
            r1.merge_summaries(s1, s2)

    def test_empty_batches_return_zero_active_reduction(self) -> None:
        rule = _rule()
        red = SlakerFixedPointReducer(rule).reduce_micro_batches([], (0.1, 0.1, 0.1, 0.1), 81.0)
        self.assertEqual(red.active_count, 0)
        self.assertEqual(red.grad_sums, (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
