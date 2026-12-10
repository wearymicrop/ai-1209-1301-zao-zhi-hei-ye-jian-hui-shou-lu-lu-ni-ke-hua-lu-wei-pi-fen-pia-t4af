"""Regression tests for the multi-workstation reporting hardening round.

Covers the incident contract described by the task:

* concurrent multi-section reporting never fails and keeps the ledger chain sane;
* idempotency is bound to the full payload: identical retry replays the exact
  receipt, same ``batch_id`` + changed material is rejected (HTTP 409);
* one ``sample_uid`` trains at most once per batch; exact retransmissions are
  collapsed and conflicting retest readings are adjudicated deterministically
  with persisted evidence;
* extremely small-range valid readings still influence the model;
* dedup/adjudication preserves single/micro/full/shuffled/padded numerical parity;
* file-ledger persistence and legacy-schema migration keep working.
"""

from __future__ import annotations

import json
import random
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from caustify_align.alkali_reconcile import AlkaliReconciler
from caustify_align.http_api import CaustifyHttpApp, build_http_server
from caustify_align.kiln_guard import KilnGuardPolicy
from caustify_align.lime_scale.contracts import ScaledLiquorVector
from caustify_align.liquor_ingest import (
    LiquorBatchIngestor,
    LiquorSampleRow,
    SampleDedupAdjudicator,
    WindowPolicy,
)
from caustify_align.pipeline import CaustifyAlignmentPipeline
from caustify_align.slaker_reduce import SlakerFixedPointReducer
from caustify_align.vat_ledger import BatchPayloadChangedError, CausticRuleVersion, VatLedgerStore

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_batch() -> dict:
    return json.loads((DATA_DIR / "caustify_batches.json").read_text(encoding="utf-8"))


def load_policy() -> dict:
    return json.loads((DATA_DIR / "caustify_policy.json").read_text(encoding="utf-8"))


def fixture_rule() -> CausticRuleVersion:
    policy = load_policy()
    return CausticRuleVersion(
        rule_version=policy["rule_version"],
        feature_centers=policy["feature_centers"],
        feature_scales=policy["feature_scales"],
        learning_rate=policy["learning_rate"],
        weight_decay=policy["weight_decay"],
        max_grad_norm=policy["max_grad_norm"],
    )


def fixture_base_weights() -> tuple:
    policy = load_policy()
    from caustify_align.caustic_accum import CausticModelWeights

    return CausticModelWeights(
        rule_version=policy["rule_version"],
        state_revision=0,
        weights=tuple(policy["initial_weights"]),
        bias=float(policy["initial_bias"]),
    )


def dup_laden_records() -> list:
    """12 canonical rows + one exact SLK-001 retransmission + one bad SLK-002 retest."""
    batch = load_batch()
    records = json.loads(json.dumps(batch["records"]))
    records.append(dict(records[0]))  # verbatim duplicate of SLK-001
    records.append(
        {
            **dict(records[1]),  # SLK-002
            "caustic_pct": 70.0,
            "tta_g_l": 130.0,
            "sampled_ts": 1733700999,
        }
    )
    return records


class TestPayloadBoundReceipts(unittest.TestCase):
    def test_identical_retry_replays_complete_receipt(self) -> None:
        batch = load_batch()
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            body = dict(
                batch_id=batch["batch_id"],
                records=batch["records"],
                window_start_ts=batch["window_start_ts"],
                window_end_ts=batch["window_end_ts"],
                micro_batch_size=4,
            )
            first = pipe.align_batch(**body)
            retry = pipe.align_batch(**body)

            self.assertFalse(first["idempotent_replay"])
            self.assertTrue(retry["idempotent_replay"])
            self.assertEqual(first["checkpoint"]["checkpoint_id"], retry["checkpoint"]["checkpoint_id"])
            self.assertEqual(first["summary"], retry["summary"])
            self.assertEqual(first["verdicts"], retry["verdicts"])
            self.assertEqual(first["dedup_decisions"], retry["dedup_decisions"])
            sans_flag_first = {k: v for k, v in first.items() if k != "idempotent_replay"}
            sans_flag_retry = {k: v for k, v in retry.items() if k != "idempotent_replay"}
            self.assertEqual(sans_flag_first, sans_flag_retry)

            receipt = pipe.ledger.find_receipt(batch["batch_id"])
            self.assertIsNotNone(receipt.response_payload)
            self.assertEqual(receipt.response_payload["checkpoint"]["checkpoint_id"],
                            first["checkpoint"]["checkpoint_id"])
        finally:
            pipe.close()

    def test_same_batch_material_change_is_rejected_at_pipeline_and_http(self) -> None:
        batch = load_batch()
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            app = CaustifyHttpApp(pipe)
            original = json.dumps(
                {
                    "batch_id": batch["batch_id"],
                    "records": batch["records"],
                    "window_start_ts": batch["window_start_ts"],
                    "window_end_ts": batch["window_end_ts"],
                }
            ).encode("utf-8")
            code, first = app.dispatch("POST", "/api/v1/caustify/align", original)
            self.assertEqual(code, 200)
            first_cp = first["checkpoint"]["checkpoint_id"]

            changed_records = json.loads(json.dumps(batch["records"]))
            changed_records[0]["tta_g_l"] = 250.0
            changed_records[0]["caustic_pct"] = 66.6
            changed_body = json.dumps(
                {
                    "batch_id": batch["batch_id"],
                    "records": changed_records,
                    "window_start_ts": batch["window_start_ts"],
                    "window_end_ts": batch["window_end_ts"],
                }
            ).encode("utf-8")

            with self.assertRaises(BatchPayloadChangedError):
                pipe.align_batch(
                    batch_id=batch["batch_id"],
                    records=changed_records,
                    window_start_ts=batch["window_start_ts"],
                    window_end_ts=batch["window_end_ts"],
                )

            code, rejected = app.dispatch("POST", "/api/v1/caustify/align", changed_body)
            self.assertEqual(code, 409)
            self.assertEqual(rejected["error"], "batch_payload_changed")
            self.assertEqual(rejected["batch_id"], batch["batch_id"])

            # The original receipt remains available after the rejected change.
            code, replay = app.dispatch("POST", "/api/v1/caustify/align", original)
            self.assertEqual(code, 200)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["checkpoint"]["checkpoint_id"], first_cp)

            snapshots = pipe.ledger_snapshot()
            kinds = {event["event_kind"] for event in snapshots["audit_events"]}
            self.assertIn("BATCH_PAYLOAD_CHANGED_REJECTED", kinds)
            batch_cps = [c for c in pipe.ledger.list_checkpoints() if c.batch_id == batch["batch_id"]]
            self.assertEqual(len(batch_cps), 1)
        finally:
            pipe.close()

    def test_ledger_layer_also_binds_digest(self) -> None:
        store = VatLedgerStore(":memory:")
        try:
            rule = fixture_rule()
            store.register_rule_version(rule, activate=True)
            cp1, replayed = store.commit_checkpoint_atomic(
                batch_id="b", rule_version=rule.rule_version, weights=(0.1, 0.2, 0.3, 0.4),
                bias=81.0, active_samples=4, payload_digest="dig-a", expected_revision=0,
            )
            self.assertFalse(replayed)
            cp2, replayed2 = store.commit_checkpoint_atomic(
                batch_id="b", rule_version=rule.rule_version, weights=(9.9, 9.9, 9.9, 9.9),
                bias=99.0, active_samples=99, payload_digest="dig-a", expected_revision=0,
            )
            self.assertTrue(replayed2)
            self.assertEqual(cp1.checkpoint_id, cp2.checkpoint_id)
            with self.assertRaises(BatchPayloadChangedError):
                store.commit_checkpoint_atomic(
                    batch_id="b", rule_version=rule.rule_version, weights=(1.0, 1.0, 1.0, 1.0),
                    bias=80.0, active_samples=4, payload_digest="dig-b", expected_revision=0,
                )
        finally:
            store.close()


class TestSampleUidDedupAdjudication(unittest.TestCase):
    def test_exact_duplicate_and_conflicting_retest_are_adjudicated_with_evidence(self) -> None:
        batch = load_batch()
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            out = pipe.align_batch(
                batch_id="dup-bad",
                records=dup_laden_records(),
                window_start_ts=batch["window_start_ts"],
                window_end_ts=batch["window_end_ts"],
                micro_batch_size=3,
            )
            dedup = out["summary"]["sample_dedup"]
            self.assertEqual(dedup["raw_in_window_total"], 14)
            self.assertEqual(out["summary"]["active_samples"], 12)
            self.assertEqual(dedup["repeated_uid_groups"], 2)
            self.assertEqual(dedup["exact_duplicate_groups"], 1)
            self.assertEqual(dedup["conflict_groups"], 1)
            self.assertEqual(dedup["duplicate_rows_suppressed"], 2)
            self.assertEqual(out["dedup"]["unique_samples_trained"], 12)

            by_uid = {d["sample_uid"]: d for d in out["dedup_decisions"]}
            self.assertEqual(by_uid["SLK-001"]["resolution_code"], "EXACT_DUPLICATE")
            conflict = by_uid["SLK-002"]
            self.assertIn(conflict["resolution_code"],
                          ("CONFLICT_ROBUST_CONSENSUS", "CONFLICT_RETEST_PREFERRED"))
            selected = [c for c in conflict["evidence"]["candidates"] if c["selected"]]
            self.assertEqual(len(selected), 1)
            # The 70 g/L outlier retest must not win over the consistent 82.4 reading.
            self.assertAlmostEqual(selected[0]["caustic_pct"], 82.4)
            self.assertTrue(all("target_robust_z" in c for c in conflict["evidence"]["candidates"]))

            snapshot = pipe.ledger_snapshot()
            stored = [d for d in snapshot["dedup_decisions"] if d["batch_id"] == "dup-bad"]
            self.assertEqual(len(stored), 2)
            self.assertTrue(all(d["evidence"] for d in stored))
            kinds = {e["event_kind"] for e in snapshot["audit_events"]}
            self.assertIn("SAMPLE_DEDUP_ADJUDICATED", kinds)
            self.assertEqual(pipe.ledger.load_latest_checkpoint().active_samples, 12)
        finally:
            pipe.close()

    def test_valid_later_retest_corrects_corrupted_original(self) -> None:
        batch = load_batch()
        clean = [r for r in batch["records"] if r["sample_uid"] != "SLK-002"]
        corrupted_original = {
            "sample_uid": "SLK-002", "vat_code": "VAT-A", "sampled_ts": 1733700360,
            "tta_g_l": 135.0, "lime_ratio": 0.95, "slaker_temp_c": 106.0,
            "mud_solids_pct": 44.0, "caustic_pct": 91.0, "is_padded": False,
        }
        valid_retest = {
            "sample_uid": "SLK-002", "vat_code": "VAT-A", "sampled_ts": 1733700999,
            "tta_g_l": 121.8, "lime_ratio": 0.87, "slaker_temp_c": 102.4,
            "mud_solids_pct": 38.6, "caustic_pct": 82.4, "is_padded": False,
        }
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            out = pipe.align_batch(
                batch_id="dup-good-retest",
                records=clean + [corrupted_original, valid_retest],
                window_start_ts=batch["window_start_ts"],
                window_end_ts=batch["window_end_ts"],
                micro_batch_size=3,
            )
            decision = next(d for d in out["dedup_decisions"] if d["sample_uid"] == "SLK-002")
            winner = next(c for c in decision["evidence"]["candidates"] if c["selected"])
            self.assertAlmostEqual(winner["caustic_pct"], 82.4)
            self.assertEqual(winner["sampled_ts"], 1733700999)
            self.assertEqual(out["summary"]["active_samples"], 12)
        finally:
            pipe.close()

    def test_adjudication_is_independent_of_input_order(self) -> None:
        rule = fixture_rule()
        rows = [
            LiquorSampleRow("DUP-1", "VAT-A", 1200, 120.0, 0.85, 102.0, 38.0, 81.5),
            LiquorSampleRow("DUP-1", "VAT-A", 1300, 130.0, 0.95, 105.0, 42.0, 90.0),
            LiquorSampleRow("DUP-2", "VAT-B", 1210, 119.0, 0.84, 101.5, 37.5, 80.9),
            LiquorSampleRow("DUP-2", "VAT-B", 1210, 119.0, 0.84, 101.5, 37.5, 80.9),
        ]
        adjudicator = SampleDedupAdjudicator(rule)
        forward = adjudicator.adjudicate(rows)
        shuffled = list(rows)
        random.Random(42).shuffle(shuffled)
        backward = adjudicator.adjudicate(shuffled)
        winners_a = {d.sample_uid: d.winner_digest for d in forward.decisions}
        winners_b = {d.sample_uid: d.winner_digest for d in backward.decisions}
        self.assertEqual(winners_a, winners_b)
        self.assertEqual(len(forward.accepted), 2)

    def test_ingest_micro_and_full_slicing_share_dedup_result(self) -> None:
        batch = load_batch()
        rule = fixture_rule()
        records = dup_laden_records()
        ingestor = LiquorBatchIngestor(rule)
        kwargs = dict(
            batch_id="parity-dedup",
            records=records,
            policy=WindowPolicy(batch["window_start_ts"], batch["window_end_ts"], micro_batch_size=1),
        )
        env_single = ingestor.ingest(**kwargs)
        env_full = ingestor.ingest(
            batch_id="parity-dedup",
            records=records,
            policy=WindowPolicy(batch["window_start_ts"], batch["window_end_ts"],
                                micro_batch_size=len(records)),
        )
        ids_single = [r.sample_uid for sl in env_single.slices for r in sl.rows]
        ids_full = [r.sample_uid for sl in env_full.slices for r in sl.rows]
        self.assertEqual(ids_single, ids_full)
        self.assertEqual(env_single.active_total, 12)
        self.assertEqual(env_full.active_total, 12)
        self.assertEqual(env_single.payload_digest, env_full.payload_digest)
        self.assertEqual(
            {d.sample_uid: d.winner_digest for d in env_single.dedup_decisions},
            {d.sample_uid: d.winner_digest for d in env_full.dedup_decisions},
        )


class TestTinyRangeReading(unittest.TestCase):
    TINY_RULE = {
        "rule_version": "caustic-tiny-range",
        "feature_centers": {
            "tta_g_l": 120.0, "lime_ratio": 5e-13, "slaker_temp_c": 102.0, "mud_solids_pct": 38.0,
        },
        "feature_scales": {
            "tta_g_l": 12.0, "lime_ratio": 1e-12, "slaker_temp_c": 4.5, "mud_solids_pct": 5.0,
        },
        "learning_rate": 0.04,
        "weight_decay": 0.001,
        "max_grad_norm": 4.5,
    }

    def _tiny_pipeline(self) -> CaustifyAlignmentPipeline:
        pipe = CaustifyAlignmentPipeline(":memory:")
        pipe.register_rule(dict(self.TINY_RULE), activate=True)
        return pipe

    def _tiny_records(self, lime_values: list) -> list:
        batch = load_batch()
        return [
            {
                "sample_uid": f"T-{i}", "vat_code": "VAT-A",
                "sampled_ts": batch["window_start_ts"] + 100 + i * 60,
                "tta_g_l": 120.0 + i, "lime_ratio": lv, "slaker_temp_c": 102.0,
                "mud_solids_pct": 38.0, "caustic_pct": 81.5 + i * 0.3, "is_padded": False,
            }
            for i, lv in enumerate(lime_values)
        ]

    def test_tiny_range_reading_moves_the_model_weight(self) -> None:
        batch = load_batch()
        pipe_const = self._tiny_pipeline()
        pipe_var = self._tiny_pipeline()
        try:
            r_const = pipe_const.align_batch(
                batch_id="tiny-const", records=self._tiny_records([5e-13] * 4),
                window_start_ts=batch["window_start_ts"], window_end_ts=batch["window_end_ts"],
                micro_batch_size=2, rule_version="caustic-tiny-range",
            )
            r_var = pipe_var.align_batch(
                batch_id="tiny-var", records=self._tiny_records([4e-13, 5e-13, 6e-13, 7e-13]),
                window_start_ts=batch["window_start_ts"], window_end_ts=batch["window_end_ts"],
                micro_batch_size=2, rule_version="caustic-tiny-range",
            )
            w_const = r_const["checkpoint"]["weights"][1]
            w_var = r_var["checkpoint"]["weights"][1]
            # Constant-at-center channel only experiences weight decay.
            self.assertAlmostEqual(w_const, 0.24 * (1.0 - 0.04 * 0.001), places=12)
            self.assertTrue(all(math_finite(w) for w in r_var["checkpoint"]["weights"]))
            self.assertGreater(abs(w_var - w_const), 1e-6)
        finally:
            pipe_const.close()
            pipe_var.close()

    def test_sub_quantum_tiny_gradient_survives_precise_reduction(self) -> None:
        rule = CausticRuleVersion(
            "precise-tiny",
            self.TINY_RULE["feature_centers"],
            self.TINY_RULE["feature_scales"],
            0.04, 0.001, 4.5,
        )
        vector = ScaledLiquorVector(
            sample_uid="U-1", vat_code="VAT-A", sampled_ts=1, rule_version="precise-tiny",
            features=(0.0, 1e-20, 0.0, 0.0), missing_mask=(False, False, False, False),
            target_caustic_pct=82.0, raw_mud_solids_pct=38.0,
        )
        reducer = SlakerFixedPointReducer(rule)
        shard = reducer.reduce_vectors("VAT-A", [vector], (0.18, 0.24, -0.09, 0.12), 81.5)
        global_red = reducer.finalize_global({"VAT-A": shard})
        self.assertNotAlmostEqual(global_red.grad_sums[1], 0.0, places=30)
        self.assertTrue(all(math_finite(g) for g in global_red.grad_sums))


def math_finite(value) -> bool:
    import math

    return isinstance(value, (int, float)) and math.isfinite(value)


class TestConcurrentReporting(unittest.TestCase):
    def test_concurrent_distinct_batches_all_commit_with_contiguous_revisions(self) -> None:
        batch = load_batch()
        pipe = CaustifyAlignmentPipeline(":memory:")
        errors: list = []

        def worker(i: int) -> None:
            records = [dict(r, sample_uid=f"W{i}-{r['sample_uid']}") for r in batch["records"]]
            try:
                pipe.align_batch(
                    batch_id=f"cc-{i}", records=records,
                    window_start_ts=batch["window_start_ts"], window_end_ts=batch["window_end_ts"],
                    micro_batch_size=4,
                )
            except Exception as exc:  # pragma: no cover - asserted below
                errors.append((i, repr(exc)))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])
        checkpoints = pipe.ledger.list_checkpoints()
        self.assertEqual(len(checkpoints), 24)
        self.assertEqual({c.state_revision for c in checkpoints}, set(range(1, 25)))
        self.assertEqual(sum(1 for i in range(24) if pipe.ledger.find_receipt(f"cc-{i}")), 24)
        pipe.close()

    def test_concurrent_identical_batch_storm_produces_one_receipt(self) -> None:
        batch = load_batch()
        pipe = CaustifyAlignmentPipeline(":memory:")
        outcome_ids: list = []
        errors: list = []
        lock = threading.Lock()
        body = dict(
            batch_id="same-storm", records=batch["records"],
            window_start_ts=batch["window_start_ts"], window_end_ts=batch["window_end_ts"],
            micro_batch_size=4,
        )

        def storm() -> None:
            try:
                result = pipe.align_batch(**body)
                with lock:
                    outcome_ids.append(result["checkpoint"]["checkpoint_id"])
            except Exception as exc:  # pragma: no cover - asserted below
                with lock:
                    errors.append(repr(exc))

        threads = [threading.Thread(target=storm) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertEqual(len(outcome_ids), 16)
        self.assertEqual(len(set(outcome_ids)), 1)
        storm_cps = [c for c in pipe.ledger.list_checkpoints() if c.batch_id == "same-storm"]
        self.assertEqual(len(storm_cps), 1)
        pipe.close()

    def test_http_dispatch_concurrency(self) -> None:
        batch = load_batch()
        pipe = CaustifyAlignmentPipeline(":memory:")
        app = CaustifyHttpApp(pipe)
        distinct_results: list = []
        storm_results: list = []
        distinct_lock = threading.Lock()
        storm_lock = threading.Lock()

        def post(batch_id: str, records: list) -> None:
            body = json.dumps(
                {"batch_id": batch_id, "records": records,
                 "window_start_ts": batch["window_start_ts"],
                 "window_end_ts": batch["window_end_ts"]}
            ).encode("utf-8")
            code, payload = app.dispatch("POST", "/api/v1/caustify/align", body)
            with distinct_lock:
                distinct_results.append(
                    (code, payload.get("checkpoint", {}).get("checkpoint_id") if isinstance(payload, dict) else None)
                )

        storm_body = json.dumps(
            {"batch_id": "http-storm", "records": batch["records"],
             "window_start_ts": batch["window_start_ts"],
             "window_end_ts": batch["window_end_ts"]}
        ).encode("utf-8")

        def storm() -> None:
            code, payload = app.dispatch("POST", "/api/v1/caustify/align", storm_body)
            with storm_lock:
                storm_results.append((code, payload.get("checkpoint", {}).get("checkpoint_id")))

        distinct_threads = [
            threading.Thread(
                target=post,
                args=(f"http-cc-{i}", [dict(r, sample_uid=f"H{i}-{r['sample_uid']}") for r in batch["records"]]),
            )
            for i in range(16)
        ]
        storm_threads = [threading.Thread(target=storm) for _ in range(8)]
        for t in distinct_threads + storm_threads:
            t.start()
        for t in distinct_threads + storm_threads:
            t.join(timeout=30)
        self.assertTrue(all(code == 200 for code, _ in distinct_results), distinct_results)
        self.assertEqual(len(distinct_results), 16)
        self.assertTrue(all(code == 200 for code, _ in storm_results), storm_results)
        self.assertEqual(len(storm_results), 8)
        self.assertEqual(len({cid for _, cid in storm_results}), 1)
        pipe.close()

    def test_ephemeral_http_server_concurrent_posts(self) -> None:
        batch = load_batch()
        pipe = CaustifyAlignmentPipeline(":memory:")
        server = build_http_server("127.0.0.1", 0, pipe)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        errors: list = []

        def client(i: int) -> None:
            import http.client

            body = json.dumps(
                {"batch_id": f"srv-{i}", "records": [dict(r, sample_uid=f"S{i}-{r['sample_uid']}")
                                                       for r in batch["records"]],
                 "window_start_ts": batch["window_start_ts"],
                 "window_end_ts": batch["window_end_ts"]}
            ).encode("utf-8")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", "/api/v1/caustify/align", body,
                              headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    errors.append((i, response.status))
                response.read()
                conn.close()
            except Exception as exc:  # pragma: no cover - asserted below
                errors.append((i, repr(exc)))

        clients = [threading.Thread(target=client, args=(i,)) for i in range(12)]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
            for t in clients:
                t.start()
            for t in clients:
                t.join(timeout=30)
            self.assertEqual(errors, [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()


class TestParityAndPersistence(unittest.TestCase):
    def test_five_mode_parity_holds_with_duplicate_and_conflict_records(self) -> None:
        batch = load_batch()
        policy = load_policy()
        rule = fixture_rule()
        guard = KilnGuardPolicy(**policy["guard_policy"])
        base = fixture_base_weights()
        reconciler = AlkaliReconciler(rule, guard)
        report = reconciler.verify_five_mode_parity(
            dup_laden_records(),
            batch["window_start_ts"],
            batch["window_end_ts"],
            base,
            tolerance=1e-12,
        )
        self.assertTrue(report.passed, f"max_w={report.max_weight_delta} max_b={report.max_bias_delta} max_m={report.max_moment_delta}")
        self.assertLessEqual(report.max_weight_delta, 1e-12)
        self.assertLessEqual(report.max_bias_delta, 1e-12)
        counts = {snapshot.active_samples for snapshot in report.modes.values()}
        self.assertEqual(counts, {12})

    def test_file_db_roundtrip_and_legacy_schema_migration(self) -> None:
        policy = load_policy()
        rule = fixture_rule()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ledger.sqlite3"

            # --- legacy schema as shipped in the initial snapshot ---
            legacy = sqlite3.connect(db_path)
            legacy.executescript(
                """
                CREATE TABLE caustic_rule_revisions (
                    rule_version TEXT PRIMARY KEY, feature_centers_json TEXT NOT NULL,
                    feature_scales_json TEXT NOT NULL, learning_rate REAL NOT NULL,
                    weight_decay REAL NOT NULL, max_grad_norm REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE slaker_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY, state_revision INTEGER NOT NULL UNIQUE,
                    rule_version TEXT NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,
                    active_samples INTEGER NOT NULL, batch_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT, retracted INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE batch_idempotency_log (
                    batch_id TEXT PRIMARY KEY, checkpoint_id TEXT NOT NULL, rule_version TEXT NOT NULL,
                    payload_digest TEXT NOT NULL, response_summary_json TEXT NOT NULL);
                CREATE TABLE quarantined_vats (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, vat_code TEXT NOT NULL,
                    rule_version TEXT NOT NULL, reason_code TEXT NOT NULL, residual_z REAL NOT NULL);
                CREATE TABLE ledger_audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_kind TEXT NOT NULL,
                    batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, detail_json TEXT NOT NULL);
                INSERT INTO caustic_rule_revisions VALUES ('caustic-v1','{}','{}',0.04,0.001,4.5,1);
                INSERT INTO slaker_checkpoints VALUES ('chk-000001-legacy',1,'caustic-v1',
                    '[0.18,0.24,-0.09,0.12]',81.5,12,'legacy-batch',NULL,0);
                INSERT INTO batch_idempotency_log VALUES ('legacy-batch','chk-000001-legacy',
                    'caustic-v1','dig-legacy','{"active_samples": 12}');
                """
            )
            legacy.commit()
            legacy.close()

            store = VatLedgerStore(db_path)
            try:
                receipt = store.find_receipt("legacy-batch")
                self.assertIsNotNone(receipt)
                self.assertEqual(receipt.payload_digest, "dig-legacy")
                cp, replayed = store.commit_checkpoint_atomic(
                    batch_id="legacy-batch", rule_version="caustic-v1",
                    weights=(0.1, 0.2, 0.3, 0.4), bias=81.0, active_samples=99,
                    payload_digest="dig-legacy", expected_revision=1,
                )
                self.assertTrue(replayed)
                self.assertEqual(cp.checkpoint_id, "chk-000001-legacy")

                new_cp, new_replayed = store.commit_checkpoint_atomic(
                    batch_id="new-batch", rule_version=rule.rule_version,
                    weights=(0.2, 0.2, 0.2, 0.2), bias=81.2, active_samples=2,
                    payload_digest="dig-new", expected_revision=1,
                    dedup_decisions=[
                        {"sample_uid": "X-1", "resolution_code": "EXACT_DUPLICATE", "rule_code": "r",
                         "winner_digest": "wd", "winner_sampled_ts": 100, "winner_caustic_pct": 81.0,
                         "candidate_count": 2, "evidence": {"basis": "identical"}}
                    ],
                )
                self.assertFalse(new_replayed)
                self.assertEqual(new_cp.state_revision, 2)
                store.attach_receipt_response("new-batch", {"batch_id": "new-batch", "ok": True})
                self.assertEqual(len(store.list_dedup_decisions("new-batch")), 1)
            finally:
                store.close()

            reopened = VatLedgerStore(db_path)
            try:
                self.assertIsNotNone(reopened.find_receipt("new-batch").response_payload)
                decisions = reopened.list_dedup_decisions("new-batch")
                self.assertEqual(decisions[0]["evidence"]["basis"], "identical")
                self.assertEqual(reopened.load_latest_checkpoint().batch_id, "new-batch")
            finally:
                reopened.close()

    def test_benchmark_keeps_current_throughput_budget(self) -> None:
        policy = load_policy()
        rule = fixture_rule()
        guard = KilnGuardPolicy(**policy["guard_policy"])
        reconciler = AlkaliReconciler(rule, guard)
        report = reconciler.benchmark_throughput(
            items_total=600, batches_count=4, base_weights=fixture_base_weights()
        )
        self.assertGreater(report.items_per_second, 300.0)
        self.assertGreater(report.peak_memory_kb, 0.0)


if __name__ == "__main__":
    unittest.main()
