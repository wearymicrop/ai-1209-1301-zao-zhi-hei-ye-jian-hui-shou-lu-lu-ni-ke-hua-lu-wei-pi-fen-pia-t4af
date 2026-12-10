"""Exclusive unit tests for lime_scale (versioned scaling, sentinels, extreme scales)."""

from __future__ import annotations

import math
import unittest

from caustify_align.lime_scale import LimeFeatureScaler, ScaleBoundsConfig
from caustify_align.liquor_ingest import LiquorBatchIngestor, LiquorSampleRow, WindowPolicy
from caustify_align.vat_ledger import CausticRuleVersion


def _make_rule(
    version: str = "caustic-v1",
    centers: dict | None = None,
    scales: dict | None = None,
) -> CausticRuleVersion:
    return CausticRuleVersion(
        rule_version=version,
        feature_centers=centers or {"tta_g_l": 120.0, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0},
        feature_scales=scales or {"tta_g_l": 10.0, "lime_ratio": 0.1, "slaker_temp_c": 5.0, "mud_solids_pct": 4.0},
        learning_rate=0.04,
        weight_decay=0.001,
        max_grad_norm=4.5,
    )


class TestLimeFeatureScaler(unittest.TestCase):
    def test_zero_variance_feature_clamps_safely_without_div_by_zero(self) -> None:
        rule = _make_rule(
            scales={"tta_g_l": 0.0, "lime_ratio": 1e-24, "slaker_temp_c": 5.0, "mud_solids_pct": 4.0}
        )
        ing = LiquorBatchIngestor(rule)
        env = ing.ingest(
            "b-zv",
            [LiquorSampleRow("S-1", "VAT-A", 1200, 130.0, 0.90, 107.0, 42.0, 82.0)],
            WindowPolicy(1000, 2000, micro_batch_size=2),
        )
        scaler = LimeFeatureScaler(rule)
        scaled = scaler.scale_envelope(env)[0]
        self.assertEqual(scaled.vectors[0].features, (0.0, 0.0, 1.0, 1.0))
        self.assertEqual(scaled.audit.zero_var_clamps, 2)

    def test_missing_sentinels_are_isolated_from_scaled_coordinates(self) -> None:
        rule = _make_rule()
        ing = LiquorBatchIngestor(rule)
        row = LiquorSampleRow("S-M", "VAT-A", 1200, -9999.0, None, float("nan"), 42.0, 81.5)
        env = ing.ingest("b-m", [row], WindowPolicy(1000, 2000, micro_batch_size=2))
        scaler = LimeFeatureScaler(rule)
        scaled = scaler.scale_envelope(env)[0]
        vec = scaled.vectors[0]
        self.assertEqual(vec.features, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(vec.missing_mask, (True, True, True, False))
        self.assertEqual(scaled.audit.sentinel_replacements, 3)

    def test_extreme_scales_1e120_and_1e_minus_120_stay_finite_and_accurate(self) -> None:
        rule = _make_rule(
            centers={"tta_g_l": 1e120, "lime_ratio": 1e-120, "slaker_temp_c": 100.0, "mud_solids_pct": 40.0},
            scales={"tta_g_l": 1e120, "lime_ratio": 1e-120, "slaker_temp_c": 5.0, "mud_solids_pct": 4.0},
        )
        ing = LiquorBatchIngestor(rule)
        row = LiquorSampleRow("S-EXT", "VAT-A", 1200, 3e120, 4e-120, 105.0, 44.0, 82.0)
        env = ing.ingest("b-ext", [row], WindowPolicy(1000, 2000, micro_batch_size=2))
        scaler = LimeFeatureScaler(rule, ScaleBoundsConfig(min_std_eps=1e-150))
        scaled = scaler.scale_envelope(env)[0]
        feats = scaled.vectors[0].features
        self.assertTrue(all(math.isfinite(x) for x in feats))
        self.assertAlmostEqual(feats[0], 2.0, places=10)
        self.assertAlmostEqual(feats[1], 3.0, places=10)
        self.assertGreaterEqual(scaled.audit.extreme_scale_events, 2)

    def test_padded_slots_in_slice_are_skipped_without_affecting_vectors(self) -> None:
        rule = _make_rule()
        ing = LiquorBatchIngestor(rule)
        rows = [LiquorSampleRow("S-1", "VAT-A", 1200, 130.0, 0.95, 107.0, 42.0, 82.0)]
        env = ing.ingest("b-p", rows, WindowPolicy(1000, 2000, micro_batch_size=4, pad_to_multiple=True))
        scaler = LimeFeatureScaler(rule)
        scaled = scaler.scale_envelope(env)[0]
        self.assertEqual(len(scaled.vectors), 1)
        self.assertEqual(scaled.audit.skipped_padded, 3)

    def test_rule_version_mismatch_raises_value_error(self) -> None:
        rule_v1 = _make_rule("caustic-v1")
        rule_v2 = _make_rule("caustic-v2")
        ing = LiquorBatchIngestor(rule_v1)
        env = ing.ingest(
            "b-ver",
            [LiquorSampleRow("S-1", "VAT-A", 1200, 120.0, 0.85, 102.0, 38.0, 81.0)],
            WindowPolicy(1000, 2000),
        )
        scaler_v2 = LimeFeatureScaler(rule_v2)
        with self.assertRaises(ValueError):
            scaler_v2.scale_envelope(env)

    def test_estimate_rule_handles_huge_offset_without_cancellation(self) -> None:
        rule = _make_rule()
        scaler = LimeFeatureScaler(rule)
        rows = [
            LiquorSampleRow(f"S-{i}", "VAT-A", 1200 + i, 1e9 + i, 0.85, 102.0, 38.0, 81.0)
            for i in (1.0, 2.0, 3.0, 4.0)
        ]
        estimated = scaler.estimate_rule_from_rows("caustic-est-v2", rows)
        self.assertAlmostEqual(estimated.feature_centers["tta_g_l"], 1e9 + 2.5, places=8)
        self.assertAlmostEqual(estimated.feature_scales["tta_g_l"], math.sqrt(1.25), places=10)
        self.assertEqual(estimated.feature_scales["lime_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
