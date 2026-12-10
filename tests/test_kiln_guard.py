"""Exclusive unit tests for kiln_guard (outlier quarantine, downweighting, tail preservation)."""

from __future__ import annotations

import unittest

from caustify_align.kiln_guard import KilnGuardPolicy, KilnOutlierGuard
from caustify_align.lime_scale import LimeFeatureScaler
from caustify_align.liquor_ingest import LiquorBatchIngestor, LiquorSampleRow, WindowPolicy
from caustify_align.slaker_reduce import SlakerFixedPointReducer
from caustify_align.vat_ledger import CausticRuleVersion


def _rule() -> CausticRuleVersion:
    return CausticRuleVersion(
        rule_version="caustic-v1",
        feature_centers={"tta_g_l": 120.0, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0},
        feature_scales={"tta_g_l": 12.0, "lime_ratio": 0.08, "slaker_temp_c": 4.5, "mud_solids_pct": 5.0},
        learning_rate=0.04,
        weight_decay=0.001,
        max_grad_norm=4.5,
    )


def _reduce_rows(rule: CausticRuleVersion, rows: list[LiquorSampleRow]):
    env = LiquorBatchIngestor(rule).ingest("guard-b", rows, WindowPolicy(1000, 2000, micro_batch_size=4))
    scaled = LimeFeatureScaler(rule).scale_envelope(env)
    return SlakerFixedPointReducer(rule).reduce_micro_batches(scaled, (0.18, 0.24, -0.09, 0.12), 81.5)


class TestKilnOutlierGuard(unittest.TestCase):
    def test_physical_bound_violation_quarantines_corrupted_vat_shard(self) -> None:
        rule = _rule()
        rows = [
            LiquorSampleRow("A-1", "VAT-A", 1100, 120.0, 0.85, 102.0, 38.0, 81.4),
            LiquorSampleRow("B-1", "VAT-B", 1120, 121.0, 0.86, 102.2, 38.5, 81.8),
            LiquorSampleRow("C-1", "VAT-C", 1140, 119.0, 0.84, 101.8, 37.8, 81.1),
            LiquorSampleRow("BAD-1", "VAT-BAD", 1160, 120.0, 0.85, 102.0, 38.0, 145.0),
        ]
        raw = _reduce_rows(rule, rows)
        report = KilnOutlierGuard(rule).adjudicate(raw)
        self.assertIn("VAT-BAD", report.quarantined_vats)
        self.assertEqual(report.vat_weights["VAT-BAD"], 0.0)
        self.assertEqual(report.guarded_reduction.active_count, 3)
        self.assertTrue(report.safe_to_commit)

    def test_high_solids_long_tail_regime_is_preserved_with_full_weight(self) -> None:
        rule = _rule()
        rows = [
            LiquorSampleRow("A-1", "VAT-A", 1100, 120.0, 0.85, 102.0, 38.0, 81.5),
            LiquorSampleRow("B-1", "VAT-B", 1120, 120.2, 0.85, 102.1, 38.1, 81.6),
            LiquorSampleRow("C-1", "VAT-C", 1140, 119.8, 0.85, 101.9, 37.9, 81.4),
            LiquorSampleRow("TAIL-1", "VAT-WINTER", 1160, 126.0, 0.89, 103.5, 48.5, 83.6),
        ]
        raw = _reduce_rows(rule, rows)
        report = KilnOutlierGuard(rule).adjudicate(raw)
        self.assertIn("VAT-WINTER", report.tail_preserved_vats)
        self.assertEqual(report.vat_weights["VAT-WINTER"], 1.0)
        self.assertEqual(report.quarantined_vats, ())

    def test_moderate_residual_drift_is_downweighted_without_quarantine(self) -> None:
        rule = _rule()
        rows = [
            LiquorSampleRow("A-1", "VAT-A", 1100, 120.0, 0.85, 102.0, 38.0, 81.5),
            LiquorSampleRow("B-1", "VAT-B", 1120, 120.0, 0.85, 102.0, 38.0, 81.6),
            LiquorSampleRow("C-1", "VAT-C", 1140, 120.0, 0.85, 102.0, 38.0, 81.4),
            LiquorSampleRow("D-1", "VAT-DRIFT", 1160, 120.0, 0.85, 102.0, 38.0, 83.7),
        ]
        raw = _reduce_rows(rule, rows)
        policy = KilnGuardPolicy(z_downweight_limit=3.0, z_quarantine_limit=6.0, downweight_factor=0.25)
        report = KilnOutlierGuard(rule, policy).adjudicate(raw)
        self.assertIn("VAT-DRIFT", report.downweighted_vats)
        self.assertAlmostEqual(report.vat_weights["VAT-DRIFT"], 0.25)
        self.assertEqual(report.quarantined_vats, ())

    def test_extreme_residual_z_outlier_triggers_quarantine_tuple(self) -> None:
        rule = _rule()
        rows = [
            LiquorSampleRow("A-1", "VAT-A", 1100, 120.0, 0.85, 102.0, 38.0, 81.5),
            LiquorSampleRow("B-1", "VAT-B", 1120, 120.0, 0.85, 102.0, 38.0, 81.5),
            LiquorSampleRow("C-1", "VAT-C", 1140, 120.0, 0.85, 102.0, 38.0, 81.5),
            LiquorSampleRow("OUT-1", "VAT-SPIKE", 1160, 120.0, 0.85, 102.0, 38.0, 92.0),
        ]
        raw = _reduce_rows(rule, rows)
        report = KilnOutlierGuard(rule).adjudicate(raw)
        self.assertIn("VAT-SPIKE", report.quarantined_vats)
        q_tuples = report.quarantine_tuples()
        self.assertEqual(len(q_tuples), 1)
        self.assertEqual(q_tuples[0][0], "VAT-SPIKE")
        self.assertEqual(q_tuples[0][1], "extreme_residual_outlier")

    def test_empty_reduction_marks_unsafe_to_commit(self) -> None:
        rule = _rule()
        empty = SlakerFixedPointReducer(rule).reduce_micro_batches([], (0.1, 0.1, 0.1, 0.1), 81.5)
        report = KilnOutlierGuard(rule).adjudicate(empty)
        self.assertFalse(report.safe_to_commit)
        self.assertEqual(report.verdicts, ())

    def test_invalid_policy_thresholds_raise_value_error(self) -> None:
        rule = _rule()
        with self.assertRaises(ValueError):
            KilnOutlierGuard(rule, KilnGuardPolicy(z_quarantine_limit=2.0, z_downweight_limit=3.0))
        with self.assertRaises(ValueError):
            KilnOutlierGuard(rule, KilnGuardPolicy(downweight_factor=1.5))


if __name__ == "__main__":
    unittest.main()
