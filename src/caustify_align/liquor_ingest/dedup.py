"""Deterministic per-``sample_uid`` dedup and retest-conflict adjudication.

A reporting batch can contain the same sample number several times:

* verbatim retransmissions (identical content digest) — collapsed to one row;
* genuine retest readings whose measurements disagree — adjudicated here using
  only reproducible signals (physical bounds, batch robust consensus of the
  target, versioned feature drift, and a newest-retest tie-break).

Every outcome is returned as a :class:`SampleDedupDecision` carrying the full
candidate evidence so the pipeline can persist it to the ledger.  The resolver
is deliberately order-independent: it never inspects request order, thread
identity, or the wall clock.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from caustify_align.vat_ledger.contracts import CausticRuleVersion

from .contracts import (
    SampleDedupDecision,
    SampleDedupPolicy,
    LiquorSampleRow,
)


EXACT_DUPLICATE = "EXACT_DUPLICATE"
CONFLICT_ROBUST_CONSENSUS = "CONFLICT_ROBUST_CONSENSUS"
CONFLICT_RETEST_PREFERRED = "CONFLICT_RETEST_PREFERRED"

EXACT_RULE_CODE = "sample_uid_exact_retransmission_dedup_v1"
CONFLICT_RULE_CODE = "sample_uid_robust_adjudication_v1"


@dataclass(frozen=True)
class DedupResult:
    accepted: Tuple[LiquorSampleRow, ...]
    decisions: Tuple[SampleDedupDecision, ...]


def row_content_digest(row: LiquorSampleRow) -> str:
    """Stable sha256 over the full canonical measurement content of one row."""
    payload = [
        row.vat_code,
        int(row.sampled_ts),
        row.sample_uid,
        row.tta_g_l,
        row.lime_ratio,
        row.slaker_temp_c,
        row.mud_solids_pct,
        row.caustic_pct,
        bool(row.is_padded),
    ]
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=False, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def median_and_mad(values: Sequence[float], floor: float, mad_factor: float) -> Tuple[float, float]:
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        median = ordered[mid]
    else:
        median = 0.5 * (ordered[mid - 1] + ordered[mid])
    abs_devs = sorted(abs(v - median) for v in ordered)
    if n % 2 == 1:
        mad = abs_devs[mid]
    else:
        mad = 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
    return median, max(float(floor), float(mad_factor) * mad)


class SampleDedupAdjudicator:
    """Collapses repeated sample numbers and adjudicates conflicting retests."""

    def __init__(self, rule: CausticRuleVersion, policy: Optional[SampleDedupPolicy] = None) -> None:
        self._rule = rule
        self._policy = policy or SampleDedupPolicy()
        self._policy.validate()

    @property
    def policy(self) -> SampleDedupPolicy:
        return self._policy

    def adjudicate(self, rows: Sequence[LiquorSampleRow]) -> DedupResult:
        if not self._policy.enabled or not rows:
            return DedupResult(accepted=tuple(rows), decisions=())

        groups: Dict[str, List[LiquorSampleRow]] = {}
        for row in rows:
            groups.setdefault(row.sample_uid, []).append(row)

        # Fast path: every sample number appears exactly once — nothing to
        # deduplicate or adjudicate, and no robust statistics are needed.
        if all(len(candidates) == 1 for candidates in groups.values()):
            ordered = tuple(sorted(rows, key=lambda r: r.canonical_key()))
            return DedupResult(accepted=ordered, decisions=())

        caustic_values = [
            float(r.caustic_pct)
            for r in rows
            if r.caustic_pct is not None and math.isfinite(float(r.caustic_pct))
        ]
        if caustic_values:
            center, robust_scale = median_and_mad(
                caustic_values, self._policy.robust_scale_floor, self._policy.mad_scale_factor
            )
        else:
            center, robust_scale = 0.0, self._policy.robust_scale_floor

        decisions: List[SampleDedupDecision] = []
        accepted: List[LiquorSampleRow] = []

        for uid in sorted(groups):
            candidates = groups[uid]
            if len(candidates) == 1:
                accepted.append(candidates[0])
                continue

            digests = [row_content_digest(r) for r in candidates]
            if len(set(digests)) == 1:
                winner = min(candidates, key=lambda r: (r.canonical_key(), row_content_digest(r)))
                decisions.append(
                    self._exact_decision(uid, candidates, digests, winner)
                )
                accepted.append(winner)
                continue

            decision, winner = self._resolve_conflict(uid, candidates, digests, center, robust_scale)
            decisions.append(decision)
            accepted.append(winner)

        accepted.sort(key=lambda r: r.canonical_key())
        return DedupResult(accepted=tuple(accepted), decisions=tuple(decisions))

    def _exact_decision(
        self,
        uid: str,
        candidates: Sequence[LiquorSampleRow],
        digests: Sequence[str],
        winner: LiquorSampleRow,
    ) -> SampleDedupDecision:
        winner_digest = row_content_digest(winner)
        return SampleDedupDecision(
            sample_uid=uid,
            resolution_code=EXACT_DUPLICATE,
            rule_code=EXACT_RULE_CODE,
            winner_digest=winner_digest,
            winner_sampled_ts=int(winner.sampled_ts),
            winner_caustic_pct=winner.caustic_pct,
            candidate_count=len(candidates),
            suppressed_digests=tuple(d for d in digests if d != winner_digest),
            evidence={
                "selection_basis": "identical_content_digest_keep_one",
                "candidates": [
                    {
                        "digest": d,
                        "sampled_ts": int(r.sampled_ts),
                        "vat_code": r.vat_code,
                        "caustic_pct": r.caustic_pct,
                        "selected": d == winner_digest,
                    }
                    for r, d in zip(candidates, digests)
                ],
            },
        )

    def _resolve_conflict(
        self,
        uid: str,
        candidates: Sequence[LiquorSampleRow],
        digests: Sequence[str],
        center: float,
        robust_scale: float,
    ) -> Tuple[SampleDedupDecision, LiquorSampleRow]:
        pol = self._policy
        metrics: List[Dict[str, object]] = []
        for row, digest in zip(candidates, digests):
            target = float(row.caustic_pct) if row.caustic_pct is not None else float("nan")
            physical_ok = math.isfinite(target) and pol.min_caustic_pct <= target <= pol.max_caustic_pct
            target_z = abs(target - center) / robust_scale if math.isfinite(target) and robust_scale > 0 else 0.0
            feature_drift = self._feature_drift(row)
            score = float(target_z) + pol.feature_drift_weight * feature_drift
            metrics.append(
                {
                    "digest": digest,
                    "sampled_ts": int(row.sampled_ts),
                    "vat_code": row.vat_code,
                    "caustic_pct": row.caustic_pct,
                    "physical_ok": bool(physical_ok),
                    "target_robust_z": round(float(target_z), 9),
                    "feature_drift": round(float(feature_drift), 9),
                    "score": round(float(score), 9),
                }
            )

        physical_indices = [i for i, m in enumerate(metrics) if bool(m["physical_ok"])]
        pool = physical_indices if physical_indices else list(range(len(candidates)))
        best_score = min(float(metrics[i]["score"]) for i in pool)
        credible = [i for i in pool if float(metrics[i]["score"]) <= best_score + pol.retest_tie_band]

        score_winner = min(pool, key=lambda i: (float(metrics[i]["score"]), digests[i]))
        # Newest retest wins among quality-credible candidates (ties / near-ties);
        # digest is the final total order tie-break for deterministic replay.
        winner_idx = min(credible, key=lambda i: (-int(metrics[i]["sampled_ts"]), digests[i]))

        if winner_idx == score_winner or len(credible) == 1:
            resolution = CONFLICT_ROBUST_CONSENSUS
            basis = "minimum_robust_score" if winner_idx == score_winner else "only_credible_candidate"
        else:
            resolution = CONFLICT_RETEST_PREFERRED
            basis = "newest_retest_within_quality_band"

        winner = candidates[winner_idx]
        winner_digest = digests[winner_idx]
        for m in metrics:
            m["selected"] = bool(m["digest"] == winner_digest)

        evidence: Dict[str, object] = {
            "selection_basis": basis,
            "adjudicator_rule": CONFLICT_RULE_CODE,
            "batch_robust_caustic_center": round(center, 9),
            "batch_robust_caustic_scale": round(robust_scale, 9),
            "physical_bounds": [pol.min_caustic_pct, pol.max_caustic_pct],
            "retest_tie_band": pol.retest_tie_band,
            "feature_drift_weight": pol.feature_drift_weight,
            "physical_disqualified_count": len(candidates) - len(physical_indices),
            "candidates": metrics,
        }
        decision = SampleDedupDecision(
            sample_uid=uid,
            resolution_code=resolution,
            rule_code=CONFLICT_RULE_CODE,
            winner_digest=winner_digest,
            winner_sampled_ts=int(winner.sampled_ts),
            winner_caustic_pct=winner.caustic_pct,
            candidate_count=len(candidates),
            suppressed_digests=tuple(d for d in digests if d != winner_digest),
            evidence=evidence,
        )
        return decision, winner

    def _feature_drift(self, row: LiquorSampleRow) -> float:
        """Mean absolute standardized feature deviation vs the versioned centers."""
        values = row.to_feature_dict()
        drifts: List[float] = []
        for name in self._rule.feature_order():
            raw = values.get(name)
            if raw is None or not math.isfinite(float(raw)):
                continue
            center = float(self._rule.feature_centers.get(name, 0.0))
            scale = float(self._rule.feature_scales.get(name, 0.0))
            if not math.isfinite(scale) or abs(scale) <= 1e-300:
                continue
            drifts.append(abs(float(raw) - center) / abs(scale))
        return sum(drifts) / len(drifts) if drifts else 0.0
