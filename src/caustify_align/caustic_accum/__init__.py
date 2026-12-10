"""Version-bound micro-batch gradient accumulation and clipped stepping."""

from .contracts import (
    AccumulationBuffer,
    CausticModelWeights,
    EpochMismatchNotice,
    WeightStepOutcome,
)
from .service import CausticGradientAccumulator

__all__ = [
    "AccumulationBuffer",
    "CausticGradientAccumulator",
    "CausticModelWeights",
    "EpochMismatchNotice",
    "WeightStepOutcome",
]
