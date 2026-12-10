"""Input record, time-window policy, and micro-batch contracts for liquor ingest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


SENTINEL_MISSING = -9999.0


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
