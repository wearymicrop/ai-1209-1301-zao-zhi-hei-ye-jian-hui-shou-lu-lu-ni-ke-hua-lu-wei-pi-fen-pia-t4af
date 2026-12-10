"""Deterministic time-window clipping, padding masking, and micro-batch slicing."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from caustify_align.vat_ledger.contracts import CausticRuleVersion

from .contracts import (
    SENTINEL_MISSING,
    IngestEnvelope,
    LiquorSampleRow,
    MicroBatchSlice,
    SampleDedupPolicy,
    TimeWindowRejection,
    WindowPolicy,
)
from .dedup import SampleDedupAdjudicator


RawLiquorInput = Union[LiquorSampleRow, Mapping[str, object]]


class LiquorBatchIngestor:
    """Ingests kraft black/green-liquor samples into canonical masked micro-batches."""

    def __init__(
        self,
        rule: CausticRuleVersion,
        dedup_policy: Optional[SampleDedupPolicy] = None,
    ) -> None:
        self._rule = rule
        self._dedup = SampleDedupAdjudicator(rule, dedup_policy)

    @property
    def rule_version(self) -> str:
        return self._rule.rule_version

    @property
    def dedup_policy(self) -> SampleDedupPolicy:
        return self._dedup.policy

    def parse_record(self, raw: RawLiquorInput) -> LiquorSampleRow:
        if isinstance(raw, LiquorSampleRow):
            return raw
        sample_uid = str(raw.get("sample_uid", "") or "").strip()
        vat_code = str(raw.get("vat_code", "") or "").strip()
        sampled_ts = int(raw.get("sampled_ts", 0))
        is_padded = bool(raw.get("is_padded", False))
        return LiquorSampleRow(
            sample_uid=sample_uid,
            vat_code=vat_code,
            sampled_ts=sampled_ts,
            tta_g_l=self._parse_opt_float(raw.get("tta_g_l")),
            lime_ratio=self._parse_opt_float(raw.get("lime_ratio")),
            slaker_temp_c=self._parse_opt_float(raw.get("slaker_temp_c")),
            mud_solids_pct=self._parse_opt_float(raw.get("mud_solids_pct")),
            caustic_pct=self._parse_opt_float(raw.get("caustic_pct")),
            is_padded=is_padded,
        )

    def ingest(
        self,
        batch_id: str,
        records: Iterable[RawLiquorInput],
        policy: WindowPolicy,
    ) -> IngestEnvelope:
        policy.validate()
        active_rows: List[LiquorSampleRow] = []
        parsed_all: List[LiquorSampleRow] = []
        padded_input_count = 0
        future_rejected: List[TimeWindowRejection] = []
        late_dropped: List[TimeWindowRejection] = []

        for raw in records:
            row = self.parse_record(raw)
            parsed_all.append(row)
            if self._is_padded_or_sentinel_slot(row):
                padded_input_count += 1
                continue
            if row.sampled_ts > policy.window_end_ts:
                future_rejected.append(
                    TimeWindowRejection(
                        sample_uid=row.sample_uid,
                        vat_code=row.vat_code,
                        sampled_ts=row.sampled_ts,
                        reason="future_timestamp_beyond_window",
                    )
                )
                continue
            if row.sampled_ts < policy.window_start_ts:
                late_dropped.append(
                    TimeWindowRejection(
                        sample_uid=row.sample_uid,
                        vat_code=row.vat_code,
                        sampled_ts=row.sampled_ts,
                        reason="late_timestamp_before_window",
                    )
                )
                continue
            active_rows.append(row)

        active_rows.sort(key=lambda item: item.canonical_key())
        future_rejected.sort(key=lambda r: (r.vat_code, r.sampled_ts, r.sample_uid))
        late_dropped.sort(key=lambda r: (r.vat_code, r.sampled_ts, r.sample_uid))

        # Same sample number trains at most once per batch; conflicting retests
        # are adjudicated deterministically with persisted evidence.
        dedup_result = self._dedup.adjudicate(active_rows)
        accepted_rows = list(dedup_result.accepted)
        decisions = dedup_result.decisions
        exact_groups = sum(1 for d in decisions if d.resolution_code == "EXACT_DUPLICATE")
        conflict_groups = len(decisions) - exact_groups
        suppressed = len(active_rows) - len(accepted_rows)

        slices, extra_pads = self._slice_records(accepted_rows, policy)
        digest = self._compute_canonical_digest(accepted_rows, self._rule.rule_version)
        submission_digest = self._compute_submission_digest(parsed_all, policy, self._rule.rule_version)
        return IngestEnvelope(
            batch_id=batch_id,
            rule_version=self._rule.rule_version,
            slices=tuple(slices),
            active_total=len(accepted_rows),
            padded_total=padded_input_count + extra_pads,
            future_rejected=tuple(future_rejected),
            late_dropped=tuple(late_dropped),
            payload_digest=digest,
            submission_digest=submission_digest,
            raw_in_window_total=len(active_rows),
            dedup_decisions=decisions,
            exact_duplicate_groups=exact_groups,
            conflict_groups=conflict_groups,
            duplicate_rows_suppressed=suppressed,
        )

    def _slice_records(
        self,
        active_rows: Sequence[LiquorSampleRow],
        policy: WindowPolicy,
    ) -> Tuple[List[MicroBatchSlice], int]:
        if not active_rows:
            return [], 0
        step = policy.micro_batch_size
        slices: List[MicroBatchSlice] = []
        extra_pads = 0
        for idx in range(0, len(active_rows), step):
            chunk = list(active_rows[idx : idx + step])
            mask = [True] * len(chunk)
            if policy.pad_to_multiple and len(chunk) < step:
                pad_needed = step - len(chunk)
                extra_pads += pad_needed
                for pad_i in range(pad_needed):
                    chunk.append(self._make_pad_row(idx + pad_i))
                    mask.append(False)
            slices.append(
                MicroBatchSlice(
                    slice_index=len(slices),
                    rule_version=self._rule.rule_version,
                    rows=tuple(chunk),
                    active_mask=tuple(mask),
                )
            )
        return slices, extra_pads

    @staticmethod
    def _is_padded_or_sentinel_slot(row: LiquorSampleRow) -> bool:
        if row.is_padded:
            return True
        if not row.sample_uid or not row.vat_code:
            return True
        if row.caustic_pct is None or not math.isfinite(row.caustic_pct):
            return True
        if row.caustic_pct <= SENTINEL_MISSING:
            return True
        return False

    @staticmethod
    def _make_pad_row(pad_seq: int) -> LiquorSampleRow:
        return LiquorSampleRow(
            sample_uid=f"__PAD_{pad_seq}__",
            vat_code="__PAD__",
            sampled_ts=0,
            tta_g_l=SENTINEL_MISSING,
            lime_ratio=SENTINEL_MISSING,
            slaker_temp_c=SENTINEL_MISSING,
            mud_solids_pct=SENTINEL_MISSING,
            caustic_pct=SENTINEL_MISSING,
            is_padded=True,
        )

    @staticmethod
    def _parse_opt_float(val: object) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None

    @staticmethod
    def _compute_canonical_digest(rows: Sequence[LiquorSampleRow], rule_version: str) -> str:
        payload = [
            [
                r.vat_code,
                r.sampled_ts,
                r.sample_uid,
                r.tta_g_l,
                r.lime_ratio,
                r.slaker_temp_c,
                r.mud_solids_pct,
                r.caustic_pct,
            ]
            for r in rows
        ]
        encoded = json.dumps({"rule_version": rule_version, "rows": payload}, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _compute_submission_digest(
        parsed_rows: Sequence[LiquorSampleRow], policy: WindowPolicy, rule_version: str
    ) -> str:
        """Fingerprint of the whole reporting submission used for batch idempotency.

        Covers the resolved rule generation, the time window, and every parsed
        record (including out-of-window/padded/sentinel slots) in canonical
        order, so a same-``batch_id`` 换料 always changes the digest while an
        exact retry or a mere record permutation stays identical.  Execution
        topology (micro-batch size / padding) is intentionally excluded because
        the five execution paths are numerically equivalent by contract.

        Uses a single streaming hash over compact canonical lines to keep the
        O(N) ingestion path at the current version's cost.
        """
        ordered = sorted(parsed_rows, key=lambda r: r.canonical_key())
        hasher = hashlib.sha256()
        hasher.update(
            f"v1|{rule_version}|{int(policy.window_start_ts)}|{int(policy.window_end_ts)}\n".encode("utf-8")
        )
        for r in ordered:
            line = "|".join(
                str(field)
                for field in (
                    r.sample_uid,
                    r.vat_code,
                    int(r.sampled_ts),
                    r.tta_g_l,
                    r.lime_ratio,
                    r.slaker_temp_c,
                    r.mud_solids_pct,
                    r.caustic_pct,
                    int(bool(r.is_padded)),
                )
            )
            hasher.update(line.encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()
