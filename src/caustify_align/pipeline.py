"""End-to-end orchestration pipeline connecting M1..M7 with persistent ledger state."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from caustify_align.alkali_reconcile import AlkaliReconciler
from caustify_align.caustic_accum import CausticGradientAccumulator, CausticModelWeights
from caustify_align.kiln_guard import KilnGuardPolicy, KilnOutlierGuard
from caustify_align.lime_scale import LimeFeatureScaler, ScaleBoundsConfig
from caustify_align.liquor_ingest import (
    LiquorBatchIngestor,
    SampleDedupPolicy,
    WindowPolicy,
)
from caustify_align.slaker_reduce import SlakerFixedPointReducer
from caustify_align.vat_ledger import (
    BatchPayloadChangedError,
    CausticRuleVersion,
    IdempotencyReceipt,
    VatLedgerStore,
)


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


# End-to-end reporting uses a far smaller zero-variance epsilon than the
# standalone scaler default so that legitimate micro-range instruments (feature
# scales down to ~1e-300) are standardized instead of being collapsed to zero.
# The standalone LimeFeatureScaler keeps its historical 1e-18 default and the
# existing unit-test contract.
_PIPELINE_SCALE_BOUNDS = ScaleBoundsConfig(min_std_eps=1e-300)


class CaustifyAlignmentPipeline:
    """Coordinates rule loading, ingestion, scaling, reduction, guarding, stepping, and ledger IO.

    A single re-entrant submission lock serializes the read-compute-commit
    critical section across concurrent work-station threads.  The ledger store
    additionally serializes its own connection access, so multi-process
    writers stay safe through SQLite WAL transactions.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        policy_path: Optional[Path] = None,
    ) -> None:
        self._ledger = VatLedgerStore(db_path)
        self._policy_data = self._load_policy_json(policy_path or (default_data_dir() / "caustify_policy.json"))
        self._guard_policy = KilnGuardPolicy(**self._policy_data["guard_policy"])
        self._initial_weights = tuple(float(x) for x in self._policy_data["initial_weights"])
        self._initial_bias = float(self._policy_data["initial_bias"])
        self._submit_lock = threading.RLock()
        self._scale_bounds = _PIPELINE_SCALE_BOUNDS
        self._dedup_policy = SampleDedupPolicy(
            min_caustic_pct=self._guard_policy.min_caustic_pct,
            max_caustic_pct=self._guard_policy.max_caustic_pct,
            robust_scale_floor=self._guard_policy.min_robust_scale,
        )
        self._ensure_bootstrap_rule()
        active_rule = self._ledger.fetch_active_rule()
        self._accumulator = CausticGradientAccumulator(active_rule, state_revision=self.current_revision())

    @property
    def ledger(self) -> VatLedgerStore:
        return self._ledger

    @property
    def guard_policy(self) -> KilnGuardPolicy:
        return self._guard_policy

    def close(self) -> None:
        self._ledger.close()

    def current_revision(self) -> int:
        cp = self._ledger.load_latest_checkpoint()
        return cp.state_revision if cp is not None else 0

    def active_weights(self) -> CausticModelWeights:
        rule = self._ledger.fetch_active_rule()
        cp = self._ledger.load_latest_checkpoint()
        if cp is not None and cp.rule_version == rule.rule_version:
            return CausticModelWeights(
                rule_version=rule.rule_version,
                state_revision=cp.state_revision,
                weights=cp.weights,
                bias=cp.bias,
            )
        rev = cp.state_revision if cp is not None else 0
        return CausticModelWeights(
            rule_version=rule.rule_version,
            state_revision=rev,
            weights=self._initial_weights,
            bias=self._initial_bias,
        )

    def register_rule(self, payload: Mapping[str, Any], activate: bool = True) -> Dict[str, Any]:
        with self._submit_lock:
            rule = CausticRuleVersion(
                rule_version=str(payload["rule_version"]),
                feature_centers={k: float(v) for k, v in payload["feature_centers"].items()},
                feature_scales={k: float(v) for k, v in payload["feature_scales"].items()},
                learning_rate=float(payload.get("learning_rate", 0.04)),
                weight_decay=float(payload.get("weight_decay", 0.001)),
                max_grad_norm=float(payload.get("max_grad_norm", 4.5)),
                is_active=activate,
            )
            stored = self._ledger.register_rule_version(rule, activate=activate)
            notice = None
            if activate:
                notice = self._accumulator.switch_rule(stored, self.current_revision())
            return {
                "rule": stored.to_dict(),
                "accumulator_reset": asdict(notice) if notice is not None else None,
            }

    def align_batch(
        self,
        *,
        batch_id: str,
        records: Sequence[Mapping[str, Any]],
        window_start_ts: Optional[int] = None,
        window_end_ts: Optional[int] = None,
        micro_batch_size: int = 4,
        pad_to_multiple: bool = False,
        expected_revision: Optional[int] = None,
        rule_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._submit_lock:
            rule = (
                self._ledger.fetch_rule_by_version(rule_version)
                if rule_version
                else self._ledger.fetch_active_rule()
            )
            self._accumulator.switch_rule(rule, self.current_revision())

            w_start = int(window_start_ts if window_start_ts is not None else self._policy_data["window_start_ts"])
            w_end = int(window_end_ts if window_end_ts is not None else self._policy_data["window_end_ts"])
            win_policy = WindowPolicy(
                window_start_ts=w_start,
                window_end_ts=w_end,
                micro_batch_size=max(1, int(micro_batch_size)),
                pad_to_multiple=pad_to_multiple,
            )

            # Ingestion (including same-uid dedup and retest adjudication) runs
            # before the receipt lookup so the submission fingerprint covers the
            # exact material that will train.
            ingestor = LiquorBatchIngestor(rule, dedup_policy=self._dedup_policy)
            envelope = ingestor.ingest(batch_id, records, win_policy)
            submission_digest = envelope.submission_digest

            existing = self._ledger.find_receipt(batch_id)
            if existing is not None:
                if existing.payload_digest != submission_digest:
                    self._ledger.record_audit_event(
                        "BATCH_PAYLOAD_CHANGED_REJECTED",
                        batch_id,
                        rule.rule_version,
                        {
                            "reason": "same_batch_id_material_changed",
                            "stored_payload_digest": existing.payload_digest,
                            "submitted_payload_digest": submission_digest,
                        },
                    )
                    raise BatchPayloadChangedError(batch_id, existing.payload_digest, submission_digest)
                return self._build_replay_response(batch_id, existing)

            scaler = LimeFeatureScaler(rule, self._scale_bounds)
            scaled_batches = scaler.scale_envelope(envelope)
            base_model = self.active_weights()
            if base_model.rule_version != rule.rule_version:
                base_model = CausticModelWeights(
                    rule_version=rule.rule_version,
                    state_revision=base_model.state_revision,
                    weights=self._initial_weights,
                    bias=self._initial_bias,
                )

            reducer = SlakerFixedPointReducer(rule)
            raw_reduction = reducer.reduce_micro_batches(scaled_batches, base_model.weights, base_model.bias)
            guard = KilnOutlierGuard(rule, self._guard_policy)
            guarded_report = guard.adjudicate(raw_reduction)

            self._accumulator.reset_buffer(base_model.state_revision)
            self._accumulator.absorb_reduction(guarded_report.guarded_reduction)
            step_outcome = self._accumulator.apply_step(base_model)

            summary = {
                "active_samples": guarded_report.guarded_reduction.active_count,
                "padded_skipped": envelope.padded_total,
                "future_rejected": len(envelope.future_rejected),
                "late_dropped": len(envelope.late_dropped),
                "quarantined_vats": list(guarded_report.quarantined_vats),
                "downweighted_vats": list(guarded_report.downweighted_vats),
                "tail_preserved_vats": list(guarded_report.tail_preserved_vats),
                "raw_grad_norm": step_outcome.raw_grad_norm,
                "was_clipped": step_outcome.was_clipped,
                "sample_dedup": envelope.dedup_summary(),
            }

            checkpoint, replayed = self._ledger.commit_checkpoint_atomic(
                batch_id=batch_id,
                rule_version=rule.rule_version,
                weights=step_outcome.next_weights.weights,
                bias=step_outcome.next_weights.bias,
                active_samples=guarded_report.guarded_reduction.active_count,
                payload_digest=submission_digest,
                expected_revision=expected_revision,
                quarantined_rows=guarded_report.quarantine_tuples(),
                summary=summary,
                dedup_decisions=[d.to_ledger_mapping() for d in envelope.dedup_decisions],
            )
            if replayed:
                # A concurrent process (or a direct ledger caller) committed the
                # same batch_id first; replay its persisted receipt instead of
                # overwriting it with this thread's computed response.
                receipt = self._ledger.find_receipt(batch_id)
                if receipt is None:
                    return {
                        "batch_id": batch_id,
                        "idempotent_replay": True,
                        "checkpoint": checkpoint.to_dict(),
                        "summary": summary,
                        "verdicts": [asdict(v) for v in guarded_report.verdicts],
                        "dedup": envelope.dedup_summary(),
                        "dedup_decisions": [d.to_dict() for d in envelope.dedup_decisions],
                    }
                if receipt.payload_digest != submission_digest:
                    raise BatchPayloadChangedError(batch_id, receipt.payload_digest, submission_digest)
                return self._build_replay_response(batch_id, receipt)

            response = {
                "batch_id": batch_id,
                "idempotent_replay": False,
                "checkpoint": checkpoint.to_dict(),
                "summary": summary,
                "verdicts": [asdict(v) for v in guarded_report.verdicts],
                "dedup": envelope.dedup_summary(),
                "dedup_decisions": [d.to_dict() for d in envelope.dedup_decisions],
            }
            # Persist the complete first receipt so a byte-for-byte retry
            # replays checkpoint, summary, verdicts and adjudication evidence.
            self._ledger.attach_receipt_response(batch_id, response)
            return response

    def _build_replay_response(self, batch_id: str, receipt: IdempotencyReceipt) -> Dict[str, Any]:
        cp = self._ledger.find_checkpoint_by_id(receipt.checkpoint_id)
        if cp is None:
            for item in self._ledger.list_checkpoints():
                if item.checkpoint_id == receipt.checkpoint_id:
                    cp = item
                    break
        if receipt.response_payload is not None:
            replay = dict(receipt.response_payload)
            replay["idempotent_replay"] = True
            replay["batch_id"] = batch_id
            if cp is not None:
                replay["checkpoint"] = cp.to_dict()
            return replay
        return {
            "batch_id": batch_id,
            "idempotent_replay": True,
            "checkpoint": cp.to_dict() if cp is not None else None,
            "summary": receipt.response_summary,
        }

    def reconcile_batch(
        self,
        *,
        batch_id: str,
        records: Sequence[Mapping[str, Any]],
        window_start_ts: Optional[int] = None,
        window_end_ts: Optional[int] = None,
    ) -> Dict[str, Any]:
        rule = self._ledger.fetch_active_rule()
        w_start = int(window_start_ts if window_start_ts is not None else self._policy_data["window_start_ts"])
        w_end = int(window_end_ts if window_end_ts is not None else self._policy_data["window_end_ts"])
        base = self.active_weights()
        reconciler = AlkaliReconciler(
            rule,
            self._guard_policy,
            scale_bounds=self._scale_bounds,
        )
        parity = reconciler.verify_five_mode_parity(
            records, w_start, w_end, base, dedup_policy=self._dedup_policy
        )
        full_snap = parity.modes["full_batch"]
        post_model = CausticModelWeights(
            rule_version=rule.rule_version,
            state_revision=base.state_revision + 1,
            weights=full_snap.next_weights,
            bias=full_snap.next_bias,
        )
        pre_post = reconciler.reconcile_pre_post(
            batch_id, records, w_start, w_end, base, post_model, dedup_policy=self._dedup_policy
        )
        return {
            "parity": parity.to_dict(),
            "pre_post": asdict(pre_post),
        }

    def retract_batch(self, batch_id: str, reason: str = "api_retraction") -> Dict[str, Any]:
        with self._submit_lock:
            restored = self._ledger.retract_batch(batch_id, reason=reason)
            return {
                "retracted_batch_id": batch_id,
                "restored_checkpoint": restored.to_dict() if restored is not None else None,
            }

    def ledger_snapshot(self) -> Dict[str, Any]:
        rule = self._ledger.fetch_active_rule()
        latest = self._ledger.load_latest_checkpoint()
        dedup_decisions = self._ledger.list_dedup_decisions()
        return {
            "active_rule": rule.to_dict(),
            "latest_checkpoint": latest.to_dict() if latest is not None else None,
            "checkpoints_count": len(self._ledger.list_checkpoints()),
            "quarantined_vats": [asdict(q) for q in self._ledger.list_quarantined_vats()],
            "dedup_decisions": dedup_decisions,
            "sample_dedup_decisions": dedup_decisions,
            "audit_events": [asdict(ev) for ev in self._ledger.list_audit_events()],
        }

    def _ensure_bootstrap_rule(self) -> None:
        try:
            self._ledger.fetch_active_rule()
        except Exception:
            rule = CausticRuleVersion(
                rule_version=str(self._policy_data["rule_version"]),
                feature_centers={k: float(v) for k, v in self._policy_data["feature_centers"].items()},
                feature_scales={k: float(v) for k, v in self._policy_data["feature_scales"].items()},
                learning_rate=float(self._policy_data["learning_rate"]),
                weight_decay=float(self._policy_data["weight_decay"]),
                max_grad_norm=float(self._policy_data["max_grad_norm"]),
                is_active=True,
            )
            self._ledger.register_rule_version(rule, activate=True)

    @staticmethod
    def _load_policy_json(path: Path) -> Dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))
