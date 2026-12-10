"""Exclusive unit tests for liquor_ingest (window clipping, padding mask, slicing)."""

from __future__ import annotations

import unittest

from caustify_align.liquor_ingest import (
    LiquorBatchIngestor,
    LiquorSampleRow,
    WindowPolicy,
)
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


class TestLiquorBatchIngestor(unittest.TestCase):
    def test_future_and_late_timestamp_boundary_clipping(self) -> None:
        ing = LiquorBatchIngestor(_rule())
        rows = [
            LiquorSampleRow("LATE-1", "VAT-A", 999, 120.0, 0.85, 102.0, 38.0, 81.0),
            LiquorSampleRow("EDGE-L", "VAT-A", 1000, 120.0, 0.85, 102.0, 38.0, 81.5),
            LiquorSampleRow("EDGE-R", "VAT-A", 2000, 121.0, 0.86, 102.2, 38.5, 82.0),
            LiquorSampleRow("FUT-1", "VAT-A", 2001, 125.0, 0.89, 103.0, 39.0, 84.0),
        ]
        env = ing.ingest("b-win", rows, WindowPolicy(window_start_ts=1000, window_end_ts=2000, micro_batch_size=4))
        self.assertEqual(env.active_total, 2)
        self.assertEqual(len(env.future_rejected), 1)
        self.assertEqual(env.future_rejected[0].sample_uid, "FUT-1")
        self.assertEqual(len(env.late_dropped), 1)
        self.assertEqual(env.late_dropped[0].sample_uid, "LATE-1")

    def test_padding_and_sentinel_slots_are_masked_out(self) -> None:
        ing = LiquorBatchIngestor(_rule())
        raw_rows = [
            {"sample_uid": "S-1", "vat_code": "VAT-A", "sampled_ts": 1200, "tta_g_l": 119.0, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0, "caustic_pct": 81.2, "is_padded": False},
            {"sample_uid": "PAD-1", "vat_code": "VAT-A", "sampled_ts": 1205, "tta_g_l": -9999.0, "lime_ratio": -9999.0, "slaker_temp_c": -9999.0, "mud_solids_pct": -9999.0, "caustic_pct": -9999.0, "is_padded": True},
            {"sample_uid": "", "vat_code": "VAT-B", "sampled_ts": 1210, "tta_g_l": 120.0, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0, "caustic_pct": 80.0},
            {"sample_uid": "S-NAN", "vat_code": "VAT-B", "sampled_ts": 1215, "tta_g_l": 120.0, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0, "caustic_pct": float("nan")},
        ]
        env = ing.ingest("b-pad", raw_rows, WindowPolicy(window_start_ts=1000, window_end_ts=2000, micro_batch_size=3, pad_to_multiple=True))
        self.assertEqual(env.active_total, 1)
        self.assertEqual(env.padded_total, 5)
        self.assertEqual(len(env.slices), 1)
        self.assertEqual(env.slices[0].active_mask, (True, False, False))

    def test_canonical_sorting_yields_identical_digest_under_permutation(self) -> None:
        ing = LiquorBatchIngestor(_rule())
        rows = [
            LiquorSampleRow("S-2", "VAT-B", 1500, 121.0, 0.86, 102.5, 38.2, 82.1),
            LiquorSampleRow("S-1", "VAT-A", 1100, 118.0, 0.84, 101.5, 37.5, 80.9),
            LiquorSampleRow("S-3", "VAT-A", 1300, 119.5, 0.85, 102.0, 38.0, 81.6),
        ]
        pol = WindowPolicy(window_start_ts=1000, window_end_ts=2000, micro_batch_size=2)
        env_a = ing.ingest("b-1", rows, pol)
        env_b = ing.ingest("b-1", list(reversed(rows)), pol)
        self.assertEqual(env_a.payload_digest, env_b.payload_digest)
        ids_a = [r.sample_uid for sl in env_a.slices for r in sl.rows]
        ids_b = [r.sample_uid for sl in env_b.slices for r in sl.rows]
        self.assertEqual(ids_a, ["S-1", "S-3", "S-2"])
        self.assertEqual(ids_a, ids_b)

    def test_single_item_vs_full_batch_slicing_preserves_total_active(self) -> None:
        ing = LiquorBatchIngestor(_rule())
        rows = [
            LiquorSampleRow(f"S-{i}", "VAT-A", 1000 + i * 10, 120.0, 0.85, 102.0, 38.0, 81.0 + i * 0.1)
            for i in range(5)
        ]
        e1 = ing.ingest("b-s", rows, WindowPolicy(1000, 2000, micro_batch_size=1))
        e5 = ing.ingest("b-f", rows, WindowPolicy(1000, 2000, micro_batch_size=5))
        self.assertEqual(len(e1.slices), 5)
        self.assertEqual(len(e5.slices), 1)
        self.assertEqual(sum(s.active_count for s in e1.slices), 5)
        self.assertEqual(e1.payload_digest, e5.payload_digest)

    def test_invalid_window_policy_raises_value_error(self) -> None:
        ing = LiquorBatchIngestor(_rule())
        with self.assertRaises(ValueError):
            ing.ingest("b-err", [], WindowPolicy(window_start_ts=2000, window_end_ts=1000))
        with self.assertRaises(ValueError):
            ing.ingest("b-err", [], WindowPolicy(window_start_ts=1000, window_end_ts=2000, micro_batch_size=0))

    def test_empty_input_produces_zero_slices(self) -> None:
        ing = LiquorBatchIngestor(_rule())
        env = ing.ingest("b-empty", [], WindowPolicy(1000, 2000, micro_batch_size=4))
        self.assertEqual(env.active_total, 0)
        self.assertEqual(env.slices, ())
        self.assertEqual(env.rule_version, "caustic-v1")


if __name__ == "__main__":
    unittest.main()
