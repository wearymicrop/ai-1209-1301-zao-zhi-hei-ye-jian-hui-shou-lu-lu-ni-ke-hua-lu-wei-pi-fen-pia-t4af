"""Exclusive unit tests for vat_ledger (SQLite WAL rules, checkpoints, rollback)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from caustify_align.vat_ledger import (
    CausticRuleVersion,
    LedgerRuleMissingError,
    LedgerVersionConflictError,
    VatLedgerStore,
)


def _sample_rule(version: str = "caustic-v1", lr: float = 0.04) -> CausticRuleVersion:
    return CausticRuleVersion(
        rule_version=version,
        feature_centers={"tta_g_l": 120.0, "lime_ratio": 0.85, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0},
        feature_scales={"tta_g_l": 12.0, "lime_ratio": 0.08, "slaker_temp_c": 4.5, "mud_solids_pct": 5.0},
        learning_rate=lr,
        weight_decay=0.001,
        max_grad_norm=4.5,
    )


class TestVatLedgerStore(unittest.TestCase):
    def test_wal_file_persistence_and_rule_activation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "vat.sqlite3"
            store = VatLedgerStore(db_file)
            store.register_rule_version(_sample_rule("caustic-v1", lr=0.04), activate=True)
            store.register_rule_version(_sample_rule("caustic-v2", lr=0.02), activate=True)
            store.close()

            reopened = VatLedgerStore(db_file)
            try:
                active = reopened.fetch_active_rule()
                self.assertEqual(active.rule_version, "caustic-v2")
                self.assertAlmostEqual(active.learning_rate, 0.02)
                older = reopened.fetch_rule_by_version("caustic-v1")
                self.assertFalse(older.is_active)
            finally:
                reopened.close()

    def test_missing_rule_raises_domain_error(self) -> None:
        store = VatLedgerStore(":memory:")
        try:
            with self.assertRaises(LedgerRuleMissingError):
                store.fetch_active_rule()
            with self.assertRaises(LedgerRuleMissingError):
                store.fetch_rule_by_version("nonexistent")
        finally:
            store.close()

    def test_idempotent_duplicate_batch_replay_returns_prior_checkpoint(self) -> None:
        store = VatLedgerStore(":memory:")
        try:
            store.register_rule_version(_sample_rule(), activate=True)
            cp1, replayed1 = store.commit_checkpoint_atomic(
                batch_id="shift-001",
                rule_version="caustic-v1",
                weights=(0.2, 0.3, -0.1, 0.1),
                bias=81.6,
                active_samples=12,
                payload_digest="abc123",
                expected_revision=0,
            )
            cp2, replayed2 = store.commit_checkpoint_atomic(
                batch_id="shift-001",
                rule_version="caustic-v1",
                weights=(9.9, 9.9, 9.9, 9.9),
                bias=99.0,
                active_samples=99,
                payload_digest="abc123",
                expected_revision=0,
            )
            self.assertFalse(replayed1)
            self.assertTrue(replayed2)
            self.assertEqual(cp1.checkpoint_id, cp2.checkpoint_id)
            self.assertEqual(cp2.weights, (0.2, 0.3, -0.1, 0.1))
            self.assertEqual(len(store.list_checkpoints()), 1)
        finally:
            store.close()

    def test_optimistic_lock_conflict_rolls_back_atomically(self) -> None:
        store = VatLedgerStore(":memory:")
        try:
            store.register_rule_version(_sample_rule(), activate=True)
            cp1, _ = store.commit_checkpoint_atomic(
                batch_id="shift-a",
                rule_version="caustic-v1",
                weights=(0.1, 0.2, 0.3, 0.4),
                bias=81.0,
                active_samples=8,
                payload_digest="d1",
                expected_revision=0,
            )
            self.assertEqual(cp1.state_revision, 1)
            with self.assertRaises(LedgerVersionConflictError):
                store.commit_checkpoint_atomic(
                    batch_id="shift-b",
                    rule_version="caustic-v1",
                    weights=(0.5, 0.6, 0.7, 0.8),
                    bias=82.0,
                    active_samples=8,
                    payload_digest="d2",
                    expected_revision=0,
                    quarantined_rows=[("VAT-Z", "extreme_residual_outlier", 8.2)],
                )
            self.assertEqual(len(store.list_checkpoints()), 1)
            self.assertEqual(len(store.list_quarantined_vats()), 0)
            self.assertIsNone(store.find_receipt("shift-b"))
        finally:
            store.close()

    def test_late_shard_retraction_restores_parent_checkpoint_and_clears_quarantine(self) -> None:
        store = VatLedgerStore(":memory:")
        try:
            store.register_rule_version(_sample_rule(), activate=True)
            cp1, _ = store.commit_checkpoint_atomic(
                batch_id="shift-1",
                rule_version="caustic-v1",
                weights=(0.1, 0.2, -0.1, 0.1),
                bias=81.2,
                active_samples=10,
                payload_digest="p1",
                expected_revision=0,
            )
            store.commit_checkpoint_atomic(
                batch_id="shift-2",
                rule_version="caustic-v1",
                weights=(0.3, 0.4, -0.2, 0.2),
                bias=82.4,
                active_samples=10,
                payload_digest="p2",
                expected_revision=cp1.state_revision,
                quarantined_rows=[("VAT-BAD", "caustic_pct_physical_violation", 11.5)],
            )
            self.assertEqual(len(store.list_quarantined_vats()), 1)
            restored = store.retract_batch("shift-2", reason="late_lab_correction")
            self.assertIsNotNone(restored)
            self.assertEqual(restored.checkpoint_id, cp1.checkpoint_id)
            self.assertEqual(len(store.list_quarantined_vats()), 0)
            self.assertIsNone(store.find_receipt("shift-2"))
            kinds = [e.event_kind for e in store.list_audit_events()]
            self.assertIn("BATCH_RETRACTED", kinds)
        finally:
            store.close()

    def test_recommit_after_retraction_advances_state_revision_monotonically(self) -> None:
        store = VatLedgerStore(":memory:")
        try:
            store.register_rule_version(_sample_rule(), activate=True)
            cp1, _ = store.commit_checkpoint_atomic(
                batch_id="s-1",
                rule_version="caustic-v1",
                weights=(0.1, 0.1, 0.1, 0.1),
                bias=80.0,
                active_samples=4,
                payload_digest="d1",
                expected_revision=0,
            )
            store.commit_checkpoint_atomic(
                batch_id="s-2",
                rule_version="caustic-v1",
                weights=(0.2, 0.2, 0.2, 0.2),
                bias=80.5,
                active_samples=4,
                payload_digest="d2",
                expected_revision=cp1.state_revision,
            )
            store.retract_batch("s-2")
            cp3, replayed = store.commit_checkpoint_atomic(
                batch_id="s-2",
                rule_version="caustic-v1",
                weights=(0.15, 0.15, 0.15, 0.15),
                bias=80.3,
                active_samples=4,
                payload_digest="d2-fixed",
                expected_revision=cp1.state_revision,
            )
            self.assertFalse(replayed)
            self.assertEqual(cp3.state_revision, 3)
            self.assertEqual(cp3.parent_checkpoint_id, cp1.checkpoint_id)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
