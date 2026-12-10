"""Causticizing numerical reconciliation, 5-mode parity verification, and O(N) bench."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Dict, List, Mapping, Sequence

from caustify_align.caustic_accum.contracts import CausticModelWeights
from caustify_align.caustic_accum.service import CausticGradientAccumulator
from caustify_align.kiln_guard.contracts import KilnGuardPolicy
from caustify_align.kiln_guard.service import KilnOutlierGuard
from caustify_align.lime_scale.contracts import ScaleBoundsConfig
from caustify_align.lime_scale.service import LimeFeatureScaler
from caustify_align.liquor_ingest.contracts import SENTINEL_MISSING, LiquorSampleRow, SampleDedupPolicy, WindowPolicy
from caustify_align.liquor_ingest.service import LiquorBatchIngestor
from caustify_align.slaker_reduce.service import SlakerFixedPointReducer
from caustify_align.vat_ledger.contracts import CausticRuleVersion
from caustify_align.vat_ledger.service import VatLedgerStore

from .contracts import (
    ExecutionModeSnapshot,
    FaultReplaySummary,
    FiveModeParityReport,
    PrePostReconcileReport,
    ThroughputBenchReport,
)


class AlkaliReconciler:
    """Validates pre/post causticizing alignment, 5-mode numerical parity, and throughput."""

    def __init__(
        self,
        rule: CausticRuleVersion,
        guard_policy: KilnGuardPolicy | None = None,
        scale_bounds: ScaleBoundsConfig | None = None,
    ) -> None:
        self._rule = rule
        self._guard_policy = guard_policy or KilnGuardPolicy()
        self._scale_bounds = scale_bounds

    def execute_mode(
        self,
        mode_name: str,
        records: Sequence[Mapping[str, object] | LiquorSampleRow],
        window_start_ts: int,
        window_end_ts: int,
        base_weights: CausticModelWeights,
        micro_batch_size: int,
        pad_to_multiple: bool = False,
        dedup_policy: SampleDedupPolicy | None = None,
    ) -> ExecutionModeSnapshot:
        policy = WindowPolicy(window_start_ts, window_end_ts, micro_batch_size, pad_to_multiple)
        ingestor = LiquorBatchIngestor(self._rule, dedup_policy=dedup_policy)
        env = ingestor.ingest(f"parity-{mode_name}", records, policy)
        scaler = LimeFeatureScaler(self._rule, self._scale_bounds) if self._scale_bounds is not None else LimeFeatureScaler(self._rule)
        scaled = scaler.scale_envelope(env)
        raw_red = SlakerFixedPointReducer(self._rule).reduce_micro_batches(scaled, base_weights.weights, base_weights.bias)
        guarded = KilnOutlierGuard(self._rule, self._guard_policy).adjudicate(raw_red)
        accum = CausticGradientAccumulator(self._rule, base_weights.state_revision)
        accum.absorb_reduction(guarded.guarded_reduction)
        step = accum.apply_step(base_weights)
        red = guarded.guarded_reduction
        return ExecutionModeSnapshot(
            mode_name, red.active_count, step.next_weights.weights, step.next_weights.bias,
            red.feature_means, red.feature_variances, red.target_mean, red.target_variance, red.mse,
        )

    def verify_five_mode_parity(
        self,
        records: Sequence[Mapping[str, object] | LiquorSampleRow],
        window_start_ts: int,
        window_end_ts: int,
        base_weights: CausticModelWeights,
        tolerance: float = 1e-12,
        shuffle_seed: int = 202611,
        dedup_policy: SampleDedupPolicy | None = None,
    ) -> FiveModeParityReport:
        shuffled = list(records)
        random.Random(shuffle_seed).shuffle(shuffled)
        padded_records = list(records)
        for idx in range(5):
            padded_records.insert(
                idx * 2,
                {"sample_uid": f"PAD-INJ-{idx}", "vat_code": "VAT-PAD", "sampled_ts": window_start_ts + 60, "tta_g_l": SENTINEL_MISSING, "lime_ratio": None, "slaker_temp_c": float("nan"), "mud_solids_pct": SENTINEL_MISSING, "caustic_pct": SENTINEL_MISSING, "is_padded": True},
            )

        mode_specs = [
            ("single_item", records, 1, False),
            ("micro_batch", records, 3, False),
            ("full_batch", records, max(1, len(records)), False),
            ("shuffled_shards", shuffled, 4, False),
            ("padded_slots", padded_records, 5, True),
        ]
        snapshots = {
            name: self.execute_mode(
                name, recs, window_start_ts, window_end_ts, base_weights, mb, pad, dedup_policy=dedup_policy
            )
            for name, recs, mb, pad in mode_specs
        }
        ref = snapshots["full_batch"]
        max_w = max(abs(a - b) for s in snapshots.values() for a, b in zip(ref.next_weights, s.next_weights))
        max_b = max(abs(ref.next_bias - s.next_bias) for s in snapshots.values())
        max_m = max(
            max(abs(a - b) for a, b in zip(ref.feature_means + ref.feature_variances + (ref.target_variance,), s.feature_means + s.feature_variances + (s.target_variance,)))
            for s in snapshots.values()
        )
        passed = max_w <= tolerance and max_b <= tolerance and max_m <= tolerance and all(s.active_samples == ref.active_samples for s in snapshots.values())
        return FiveModeParityReport(self._rule.rule_version, tolerance, max_w, max_b, max_m, passed, snapshots)

    def reconcile_pre_post(
        self,
        batch_id: str,
        records: Sequence[Mapping[str, object] | LiquorSampleRow],
        window_start_ts: int,
        window_end_ts: int,
        prior_weights: CausticModelWeights,
        post_weights: CausticModelWeights,
        dedup_policy: SampleDedupPolicy | None = None,
    ) -> PrePostReconcileReport:
        env = LiquorBatchIngestor(self._rule, dedup_policy=dedup_policy).ingest(
            batch_id, records, WindowPolicy(window_start_ts, window_end_ts, max(1, len(records)))
        )
        scaled = LimeFeatureScaler(self._rule).scale_envelope(env)
        reducer = SlakerFixedPointReducer(self._rule)
        pre_red = reducer.reduce_micro_batches(scaled, prior_weights.weights, prior_weights.bias)
        post_red = reducer.reduce_micro_batches(scaled, post_weights.weights, post_weights.bias)
        pre_rmse = math.sqrt(max(0.0, pre_red.mse))
        post_rmse = math.sqrt(max(0.0, post_red.mse))
        all_vecs = [v for batch in scaled for v in batch.vectors if v.is_active]
        mean_pred = sum(post_weights.predict_one(v.features) for v in all_vecs) / len(all_vecs) if all_vecs else 0.0
        return PrePostReconcileReport(
            batch_id, self._rule.rule_version, pre_red.active_count, pre_rmse, post_rmse,
            post_rmse - pre_rmse, pre_red.target_mean, mean_pred, math.isfinite(post_rmse) and pre_red.active_count == post_red.active_count,
        )

    def run_fault_replay(
        self, records: Sequence[Mapping[str, object]], window_start_ts: int, window_end_ts: int, base_weights: CausticModelWeights
    ) -> FaultReplaySummary:
        parity = self.verify_five_mode_parity(records, window_start_ts, window_end_ts, base_weights)
        offset_rule = CausticRuleVersion("offset-probe-v1", {"tta_g_l": 0.0, "lime_ratio": 0.0, "slaker_temp_c": 0.0, "mud_solids_pct": 0.0}, {"tta_g_l": 1.0, "lime_ratio": 1.0, "slaker_temp_c": 1.0, "mud_solids_pct": 1.0}, 0.01, 0.0, 10.0)
        base_rows = [LiquorSampleRow(f"O-{i}", "VAT-X", window_start_ts + i * 10, 1e9 + d, 0.85, 102.0, 38.0, 81.0 + d * 0.1) for i, d in enumerate((1.0, 2.0, 3.0, 4.0))]
        env = LiquorBatchIngestor(offset_rule).ingest("offset-check", base_rows, WindowPolicy(window_start_ts, window_end_ts, micro_batch_size=2))
        red = SlakerFixedPointReducer(offset_rule).reduce_micro_batches(LimeFeatureScaler(offset_rule, ScaleBoundsConfig(max_abs_scaled=1e12)).scale_envelope(env), (0.0, 0.0, 0.0, 0.0), 81.0)
        var_delta = abs(red.feature_variances[0] - 1.25)
        huge_offset_ok = var_delta < 1e-12

        ledger = VatLedgerStore(":memory:")
        try:
            ledger.register_rule_version(self._rule, activate=True)
            cp1, _ = ledger.commit_checkpoint_atomic(batch_id="replay-b1", rule_version=self._rule.rule_version, weights=base_weights.weights, bias=base_weights.bias, active_samples=6, payload_digest="dig-1", expected_revision=0)
            ledger.commit_checkpoint_atomic(batch_id="replay-b2", rule_version=self._rule.rule_version, weights=tuple(w + 0.05 for w in base_weights.weights), bias=base_weights.bias + 0.2, active_samples=6, payload_digest="dig-2", expected_revision=cp1.state_revision, quarantined_rows=[("VAT-BAD", "extreme_residual_outlier", 9.4)])
            restored = ledger.retract_batch("replay-b2", reason="dirty_state_replay")
            rollback_ok = restored is not None and restored.checkpoint_id == cp1.checkpoint_id and not ledger.list_quarantined_vats() and ledger.find_receipt("replay-b2") is None
        finally:
            ledger.close()

        return FaultReplaySummary(parity.passed, var_delta, huge_offset_ok, rollback_ok, parity.passed and huge_offset_ok and rollback_ok, {"parity": parity.to_dict(), "expected_offset_var": 1.25, "actual_offset_var": red.feature_variances[0]})

    def benchmark_throughput(self, items_total: int, batches_count: int, base_weights: CausticModelWeights) -> ThroughputBenchReport:
        batches_count = max(1, batches_count)
        per_batch = max(1, items_total // batches_count)
        vats = ("VAT-A", "VAT-B", "VAT-C", "VAT-D")
        base_ts = 1733700000
        synthetic: List[List[LiquorSampleRow]] = [
            [
                LiquorSampleRow(f"B{b}-{b * per_batch + i}", vats[(b * per_batch + i) % 4], base_ts + ((b * per_batch + i) % 3000), 118.0 + ((b * per_batch + i) % 11) * 0.7, 0.82 + ((b * per_batch + i) % 7) * 0.01, 101.0 + ((b * per_batch + i) % 5) * 0.4, 37.0 + ((b * per_batch + i) % 9) * 0.5, 80.5 + ((b * per_batch + i) % 6) * 0.4)
                for i in range(per_batch)
            ]
            for b in range(batches_count)
        ]
        tracemalloc.start()
        t_start = time.perf_counter()
        latencies_ms: List[float] = []
        processed = 0
        for b_idx, rows in enumerate(synthetic):
            b0 = time.perf_counter()
            self.execute_mode(f"bench-{b_idx}", rows, base_ts, base_ts + 3600, base_weights, max(1, per_batch // 4))
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
            processed += len(rows)
        elapsed = max(1e-9, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        return ThroughputBenchReport(processed, batches_count, elapsed, processed / elapsed, latencies_ms[p95_idx], peak_bytes / 1024.0)
