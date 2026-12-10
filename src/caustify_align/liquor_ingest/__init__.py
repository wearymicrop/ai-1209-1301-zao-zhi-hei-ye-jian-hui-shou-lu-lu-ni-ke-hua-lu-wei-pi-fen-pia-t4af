"""Micro-batch slicing, padding masking, and time-window clipping for kraft liquor."""

from .contracts import (
    IngestEnvelope,
    LiquorSampleRow,
    MicroBatchSlice,
    SampleDedupDecision,
    SampleDedupPolicy,
    TimeWindowRejection,
    WindowPolicy,
)
from .dedup import DedupResult, SampleDedupAdjudicator, row_content_digest
from .service import LiquorBatchIngestor

__all__ = [
    "DedupResult",
    "IngestEnvelope",
    "LiquorBatchIngestor",
    "LiquorSampleRow",
    "MicroBatchSlice",
    "SampleDedupAdjudicator",
    "SampleDedupDecision",
    "SampleDedupPolicy",
    "TimeWindowRejection",
    "WindowPolicy",
    "row_content_digest",
]
