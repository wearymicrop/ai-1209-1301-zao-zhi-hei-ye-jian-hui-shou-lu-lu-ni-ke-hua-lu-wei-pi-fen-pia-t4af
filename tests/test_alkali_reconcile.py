"""Exclusive unit tests for alkali_reconcile (5-mode parity, fault replay, O(N) bench)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from caustify_align.alkali_reconcile import AlkaliReconciler
from caustify_align.caustic_accum import CausticModelWeights
from caustify_align.kiln_guard import KilnGuardPolicy
from caustify_align.vat_ledger import CausticRuleVersion


def _load_fixtures():
    data_dir = Path(__file__).resolve().parents[1] / "data"
    policy = json.loads((data_dir / "caustify_policy.json").read_text(encoding="utf-8"))
    batch = json.loads((data_dir / "caustify_batches.json").read_text(encoding="utf-8"))
    rule = CausticRuleVersion(
        rule_version=policy["rule_version"],
        feature_centers=policy["feature_centers"],
        feature_scales=policy["feature_scales"],
        learning_rate=policy["learning_rate"],
        weight_decay=policy["weight_decay"],
        max_grad_norm=policy["max_grad_norm"],
    )
    weights = CausticModelWeights(
        rule_version=rule.rule_version,
        state_revision=0,
        weights=tuple(policy["initial_weights"]),
        bias=float(policy["initial_bias"]),
    )
    guard = KilnGuardPolicy(**policy["guard_policy"])
    return rule, weights, guard, batch


class TestAlkaliReconciler(unittest.TestCase):
    def test_five_mode_parity_holds_within_1e_minus_12(self) -> None:
        rule, weights, guard, batch = _load_fixtures()
        rec = AlkaliReconciler(rule, guard)
        report = rec.verify_five_mode_parity(
            batch["records"],
            batch["window_start_ts"],
            batch["window_end_ts"],
            weights,
            tolerance=1e-12,
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_delta, 1e-12)
        self.assertLessEqual(report.max_bias_delta, 1e-12)
        self.assertLessEqual(report.max_moment_delta, 1e-12)
        self.assertEqual(len(report.modes), 5)

    def test_pre_post_reconcile_reduces_rmse_and_balances_counts(self) -> None:
        rule, weights, guard, batch = _load_fixtures()
        rec = AlkaliReconciler(rule, guard)
        snap = rec.execute_mode(
            "full_batch",
            batch["records"],
            batch["window_start_ts"],
            batch["window_end_ts"],
            weights,
            micro_batch_size=len(batch["records"]),
        )
        post = CausticModelWeights(rule.rule_version, 1, snap.next_weights, snap.next_bias)
        rep = rec.reconcile_pre_post(
            batch["batch_id"],
            batch["records"],
            batch["window_start_ts"],
            batch["window_end_ts"],
            weights,
            post,
        )
        self.assertTrue(rep.balanced)
        self.assertEqual(rep.active_samples, len(batch["records"]))
        self.assertLess(rep.post_rmse, rep.pre_rmse)

    def test_fault_replay_passes_parity_huge_offset_and_rollback(self) -> None:
        rule, weights, guard, batch = _load_fixtures()
        rec = AlkaliReconciler(rule, guard)
        summary = rec.run_fault_replay(
            batch["records"],
            batch["window_start_ts"],
            batch["window_end_ts"],
            weights,
        )
        self.assertTrue(summary.five_mode_passed)
        self.assertTrue(summary.huge_offset_passed)
        self.assertTrue(summary.rollback_clean)
        self.assertTrue(summary.all_passed)
        self.assertLess(summary.huge_offset_variance_delta, 1e-12)

    def test_benchmark_reports_positive_throughput_p95_and_peak_memory(self) -> None:
        rule, weights, guard, _ = _load_fixtures()
        rec = AlkaliReconciler(rule, guard)
        bench = rec.benchmark_throughput(items_total=240, batches_count=6, base_weights=weights)
        self.assertEqual(bench.items_total, 240)
        self.assertGreater(bench.items_per_second, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)

    def test_different_shuffle_seeds_yield_identical_mode_snapshots(self) -> None:
        rule, weights, guard, batch = _load_fixtures()
        rec = AlkaliReconciler(rule, guard)
        r1 = rec.verify_five_mode_parity(batch["records"], batch["window_start_ts"], batch["window_end_ts"], weights, shuffle_seed=11)
        r2 = rec.verify_five_mode_parity(batch["records"], batch["window_start_ts"], batch["window_end_ts"], weights, shuffle_seed=777)
        self.assertTrue(r1.passed and r2.passed)
        self.assertEqual(r1.modes["shuffled_shards"].next_weights, r2.modes["shuffled_shards"].next_weights)

    def test_parity_report_to_dict_serializes_five_modes(self) -> None:
        rule, weights, guard, batch = _load_fixtures()
        rec = AlkaliReconciler(rule, guard)
        rep = rec.verify_five_mode_parity(batch["records"], batch["window_start_ts"], batch["window_end_ts"], weights)
        payload = rep.to_dict()
        self.assertEqual(len(payload["mode_names"]), 5)
        self.assertTrue(payload["passed"])


if __name__ == "__main__":
    unittest.main()
