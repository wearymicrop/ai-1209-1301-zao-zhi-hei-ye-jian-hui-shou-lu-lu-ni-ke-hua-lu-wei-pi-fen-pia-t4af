"""Outlier lime-kiln shard downweighting, quarantine, and long-tail preservation."""

from .contracts import (
    GuardedBatchReport,
    KilnGuardPolicy,
    RegimeStatus,
    VatQualityVerdict,
)
from .service import KilnOutlierGuard

__all__ = [
    "GuardedBatchReport",
    "KilnGuardPolicy",
    "KilnOutlierGuard",
    "RegimeStatus",
    "VatQualityVerdict",
]
