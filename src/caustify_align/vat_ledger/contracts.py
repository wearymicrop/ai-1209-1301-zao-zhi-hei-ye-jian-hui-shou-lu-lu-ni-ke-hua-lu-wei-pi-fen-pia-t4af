"""Data contracts and domain exceptions for the causticizing ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


class LedgerVersionConflictError(RuntimeError):
    """Raised when an optimistic-lock state revision check fails."""


class BatchPayloadChangedError(RuntimeError):
    """Raised when a batch_id is re-submitted with a different material payload.

    The reporting interface is idempotent on ``batch_id``: an identical retry
    replays the original receipt, while a same-batch ``换料`` (payload change)
    must be rejected instead of silently returning the stale receipt.
    """

    def __init__(self, batch_id: str, stored_digest: str, submitted_digest: str) -> None:
        self.batch_id = batch_id
        self.stored_digest = stored_digest
        self.submitted_digest = submitted_digest
        super().__init__(
            f"Batch {batch_id!r} already has a committed receipt with payload digest "
            f"{stored_digest[:16]}..., but the re-submitted payload digest is "
            f"{submitted_digest[:16]}... (same batch_id with changed material is rejected)"
        )


class LedgerRuleMissingError(KeyError):
    """Raised when a requested causticizing rule revision does not exist."""


@dataclass(frozen=True)
class CausticRuleVersion:
    rule_version: str
    feature_centers: Dict[str, float]
    feature_scales: Dict[str, float]
    learning_rate: float
    weight_decay: float
    max_grad_norm: float
    is_active: bool = True

    def feature_order(self) -> Tuple[str, ...]:
        return ("tta_g_l", "lime_ratio", "slaker_temp_c", "mud_solids_pct")

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "feature_centers": dict(self.feature_centers),
            "feature_scales": dict(self.feature_scales),
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "is_active": self.is_active,
        }


@dataclass(frozen=True)
class SlakerCheckpoint:
    checkpoint_id: str
    state_revision: int
    rule_version: str
    weights: Tuple[float, ...]
    bias: float
    active_samples: int
    batch_id: str
    parent_checkpoint_id: str | None = None
    retracted: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "state_revision": self.state_revision,
            "rule_version": self.rule_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "active_samples": self.active_samples,
            "batch_id": self.batch_id,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "retracted": self.retracted,
        }


@dataclass(frozen=True)
class IdempotencyReceipt:
    batch_id: str
    checkpoint_id: str
    rule_version: str
    payload_digest: str
    response_summary: Dict[str, object] = field(default_factory=dict)
    response_payload: Optional[Dict[str, object]] = None


@dataclass(frozen=True)
class QuarantinedVatEntry:
    entry_id: int
    batch_id: str
    vat_code: str
    rule_version: str
    reason_code: str
    residual_z: float


@dataclass(frozen=True)
class LedgerAuditEvent:
    event_id: int
    event_kind: str
    batch_id: str
    rule_version: str
    detail_json: Dict[str, object]
