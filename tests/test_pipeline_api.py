"""Integration tests for CaustifyAlignmentPipeline, HTTP API dispatch, and CLI."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from pathlib import Path

from caustify_align.cli import run_bench, run_demo, run_fault_replay
from caustify_align.http_api import CaustifyHttpApp, build_http_server
from caustify_align.pipeline import CaustifyAlignmentPipeline


def _load_sample() -> dict:
    return json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "caustify_batches.json").read_text(encoding="utf-8")
    )


class TestPipelineHttpAndCli(unittest.TestCase):
    def test_http_healthz_and_routes_dispatch(self) -> None:
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            app = CaustifyHttpApp(pipe)
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            code_r, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/caustify/align", paths)
            self.assertIn("/api/v1/caustify/reconcile", paths)
            self.assertIn("/api/v1/caustify/ledger", paths)
        finally:
            pipe.close()

    def test_http_align_idempotency_and_optimistic_lock_conflict(self) -> None:
        sample = _load_sample()
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            app = CaustifyHttpApp(pipe)
            body = json.dumps(sample).encode("utf-8")
            c1, r1 = app.dispatch("POST", "/api/v1/caustify/align", body)
            self.assertEqual(c1, 200)
            self.assertFalse(r1["idempotent_replay"])

            c2, r2 = app.dispatch("POST", "/api/v1/caustify/align", body)
            self.assertEqual(c2, 200)
            self.assertTrue(r2["idempotent_replay"])
            self.assertEqual(r1["checkpoint"]["checkpoint_id"], r2["checkpoint"]["checkpoint_id"])

            conflict_req = dict(sample, batch_id="shift-conflict", expected_revision=0)
            c3, r3 = app.dispatch("POST", "/api/v1/caustify/align", json.dumps(conflict_req).encode("utf-8"))
            self.assertEqual(c3, 409)
            self.assertEqual(r3["error"], "revision_conflict")
        finally:
            pipe.close()

    def test_http_reconcile_and_revision_retraction_roundtrip(self) -> None:
        sample = _load_sample()
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            app = CaustifyHttpApp(pipe)
            c_rec, rec = app.dispatch("POST", "/api/v1/caustify/reconcile", json.dumps(sample).encode("utf-8"))
            self.assertEqual(c_rec, 200)
            self.assertTrue(rec["parity"]["passed"])

            app.dispatch("POST", "/api/v1/caustify/align", json.dumps(sample).encode("utf-8"))
            retract_body = json.dumps({"action": "retract", "batch_id": sample["batch_id"]}).encode("utf-8")
            c_ret, ret = app.dispatch("POST", "/api/v1/caustify/revisions", retract_body)
            self.assertEqual(c_ret, 200)
            self.assertIsNone(ret["restored_checkpoint"])

            c_led, led = app.dispatch("GET", "/api/v1/caustify/ledger")
            self.assertEqual(c_led, 200)
            self.assertIsNone(led["latest_checkpoint"])
        finally:
            pipe.close()

    def test_http_rule_upgrade_switches_active_rule_version(self) -> None:
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            app = CaustifyHttpApp(pipe)
            new_rule = {
                "rule_version": "caustic-v2",
                "feature_centers": {"tta_g_l": 122.0, "lime_ratio": 0.86, "slaker_temp_c": 102.5, "mud_solids_pct": 39.0},
                "feature_scales": {"tta_g_l": 10.0, "lime_ratio": 0.07, "slaker_temp_c": 4.0, "mud_solids_pct": 4.5},
                "learning_rate": 0.03,
            }
            code, res = app.dispatch("POST", "/api/v1/caustify/revisions", json.dumps(new_rule).encode("utf-8"))
            self.assertEqual(code, 200)
            self.assertEqual(res["rule"]["rule_version"], "caustic-v2")
            _, health = app.dispatch("GET", "/healthz")
            self.assertEqual(health["active_rule_version"], "caustic-v2")
        finally:
            pipe.close()

    def test_http_invalid_json_and_unknown_route_return_4xx(self) -> None:
        pipe = CaustifyAlignmentPipeline(":memory:")
        try:
            app = CaustifyHttpApp(pipe)
            c404, _ = app.dispatch("GET", "/does/not/exist")
            self.assertEqual(c404, 404)
            c400, _ = app.dispatch("POST", "/api/v1/caustify/align", b"{bad-json")
            self.assertEqual(c400, 400)
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipe = CaustifyAlignmentPipeline(":memory:")
        server = build_http_server("127.0.0.1", 0, pipe)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["service"], "caustify_align")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()

    def test_cli_demo_bench_and_fault_replay_helpers(self) -> None:
        demo_out = run_demo(":memory:")
        self.assertTrue(demo_out["reconciled"]["parity"]["passed"])
        bench_out = run_bench(items=120, batches=4)
        self.assertGreater(bench_out["metrics"]["items_per_second"], 0.0)
        replay_out = run_fault_replay()
        self.assertTrue(replay_out["summary"]["all_passed"])


if __name__ == "__main__":
    unittest.main()
