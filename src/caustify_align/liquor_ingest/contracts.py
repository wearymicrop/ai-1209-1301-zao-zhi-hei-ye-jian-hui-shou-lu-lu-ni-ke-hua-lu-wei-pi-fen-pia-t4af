"""Input record, time-window policy, and micro-batch contracts for liquor ingest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


SENTINEL_MISSING = -9999.0


@dataclass(frozen=True)
class SampleDedupPolicy:
    """Deterministic same-``sample_uid`` dedup and retest-conflict adjudication policy.

    The adjudicator never depends on submission order or wall-clock time:
    decisions are reproducible from the records alone and carry structured
    evidence that is persisted to the ledger.
    """

    min_caustic_pct: float = 45.0
    max_caustic_pct: float = 96.0
    robust_scale_floor: float = 0.5
    mad_scale_factor: float = 1.4826
    feature_drift_weight: float = 0.25
    retest_tie_band: float = 0.75
    enabled: bool = True

    def validate(self) -> None:
        if self.min_caustic_pct >= self.max_caustic_pct:
            raise ValueError("min_caustic_pct must be below max_caustic_pct")
        if self.robust_scale_floor <= 0.0:
            raise ValueError("robust_scale_floor must be positive")
        if self.feature_drift_weight < 0.0:
            raise ValueError("feature_drift_weight must be non-negative")
        if self.retest_tie_band < 0.0:
            raise ValueError("retest_tie_band must be non-negative")


@dataclass(frozen=True)
class SampleDedupDecision:
    """One adjudicated outcome for every repeated ``sample_uid`` group in a batch."""

    sample_uid: str
    resolution_code: str
    rule_code: str
    winner_digest: str
    winner_sampled_ts: int
    winner_caustic_pct: Optional[float]
    candidate_count: int
    suppressed_digests: Tuple[str, ...] = ()
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_uid": self.sample_uid,
            "resolution_code": self.resolution_code,
            "rule_code": self.rule_code,
            "winner_digest": self.winner_digest,
            "winner_sampled_ts": self.winner_sampled_ts,
            "winner_caustic_pct": self.winner_caustic_pct,
            "candidate_count": self.candidate_count,
            "suppressed_digests": list(self.suppressed_digests),
            "evidence": self.evidence,
        }

    def to_ledger_mapping(self) -> Dict[str, Any]:
        return {
            "sample_uid": self.sample_uid,
            "resolution_code": self.resolution_code,
            "rule_code": self.rule_code,
            "winner_digest": self.winner_digest,
            "winner_sampled_ts": self.winner_sampled_ts,
            "winner_caustic_pct": self.winner_caustic_pct,
            "candidate_count": self.candidate_count,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class WindowPolicy:
    window_start_ts: int
    window_end_ts: int
    micro_batch_size: int = 4
    pad_to_multiple: bool = False
    allow_late_quarantine: bool = True

    def validate(self) -> None:
        if self.window_end_ts < self.window_start_ts:
            raise ValueError("window_end_ts must be >= window_start_ts")
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")


@dataclass(frozen=True)
class LiquorSampleRow:
    sample_uid: str
    vat_code: str
    sampled_ts: int
    tta_g_l: Optional[float]
    lime_ratio: Optional[float]
    slaker_temp_c: Optional[float]
    mud_solids_pct: Optional[float]
    caustic_pct: Optional[float]
    is_padded: bool = False

    def canonical_key(self) -> Tuple[str, int, str]:
        return (self.vat_code, int(self.sampled_ts), self.sample_uid)

    def to_feature_dict(self) -> Dict[str, Optional[float]]:
        return {
            "tta_g_l": self.tta_g_l,
            "lime_ratio": self.lime_ratio,
            "slaker_temp_c": self.slaker_temp_c,
            "mud_solids_pct": self.mud_solids_pct,
        }


@dataclass(frozen=True)
class TimeWindowRejection:
    sample_uid: str
    vat_code: str
    sampled_ts: int
    reason: str


@dataclass(frozen=True)
class MicroBatchSlice:
    slice_index: int
    rule_version: str
    rows: Tuple[LiquorSampleRow, ...]
    active_mask: Tuple[bool, ...]

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.active_mask if flag)


@dataclass(frozen=True)
class IngestEnvelope:
    batch_id: str
    rule_version: str
    slices: Tuple[MicroBatchSlice, ...]
    active_total: int
    padded_total: int
    future_rejected: Tuple[TimeWindowRejection, ...] = field(default_factory=tuple)
    late_dropped: Tuple[TimeWindowRejection, ...] = field(default_factory=tuple)
    payload_digest: str = ""
    submission_digest: str = ""
    raw_in_window_total: int = 0
    dedup_decisions: Tuple[SampleDedupDecision, ...] = field(default_factory=tuple)
    exact_duplicate_groups: int = 0
    conflict_groups: int = 0
    duplicate_rows_suppressed: int = 0

    def dedup_summary(self) -> Dict[str, int]:
        return {
            "repeated_uid_groups": len(self.dedup_decisions),
            "exact_duplicate_groups": self.exact_duplicate_groups,
            "conflict_groups": self.conflict_groups,
            "duplicate_rows_suppressed": self.duplicate_rows_suppressed,
            "raw_in_window_total": self.raw_in_window_total,
            "unique_samples_trained": self.active_total,
        }
