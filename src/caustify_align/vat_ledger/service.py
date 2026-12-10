"""SQLite WAL state ledger for causticizing rules, checkpoints, and rollbacks.

The store owns a single SQLite connection that is shared by the threaded HTTP
server and the pipeline.  Every public operation is serialized by a re-entrant
lock so concurrent work-station reports can never interleave transactions on
the same connection (the previous ``cannot start a transaction within a
transaction`` / vanished-row failures).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .contracts import (
    BatchPayloadChangedError,
    CausticRuleVersion,
    IdempotencyReceipt,
    LedgerAuditEvent,
    LedgerRuleMissingError,
    LedgerVersionConflictError,
    QuarantinedVatEntry,
    SlakerCheckpoint,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS caustic_rule_revisions (
    rule_version TEXT PRIMARY KEY,
    feature_centers_json TEXT NOT NULL,
    feature_scales_json TEXT NOT NULL,
    learning_rate REAL NOT NULL,
    weight_decay REAL NOT NULL,
    max_grad_norm REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS slaker_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    state_revision INTEGER NOT NULL UNIQUE,
    rule_version TEXT NOT NULL REFERENCES caustic_rule_revisions(rule_version),
    weights_json TEXT NOT NULL,
    bias REAL NOT NULL,
    active_samples INTEGER NOT NULL,
    batch_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    retracted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS batch_idempotency_log (
    batch_id TEXT PRIMARY KEY,
    checkpoint_id TEXT NOT NULL,
    rule_version TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    response_summary_json TEXT NOT NULL,
    response_json TEXT
);
CREATE TABLE IF NOT EXISTS quarantined_vats (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    vat_code TEXT NOT NULL,
    rule_version TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    residual_z REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_kind TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    rule_version TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sample_dedup_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    sample_uid TEXT NOT NULL,
    rule_version TEXT NOT NULL,
    resolution_code TEXT NOT NULL,
    rule_code TEXT NOT NULL DEFAULT '',
    winner_digest TEXT NOT NULL,
    winner_sampled_ts INTEGER NOT NULL,
    winner_caustic_pct REAL,
    candidate_count INTEGER NOT NULL,
    evidence_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sample_dedup_batch ON sample_dedup_decisions(batch_id);
"""


class VatLedgerStore:
    """Transactional SQLite WAL store for causticizing alignment state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA busy_timeout = 3000")
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_columns_locked()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate_columns_locked(self) -> None:
        """Add columns introduced after the initial snapshot to existing DBs."""
        columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(batch_idempotency_log)")}
        if "response_json" not in columns:
            self._conn.execute("ALTER TABLE batch_idempotency_log ADD COLUMN response_json TEXT")

    def register_rule_version(self, rule: CausticRuleVersion, activate: bool = True) -> CausticRuleVersion:
        with self._lock, self._conn:
            if activate:
                self._conn.execute("UPDATE caustic_rule_revisions SET is_active = 0")
            self._conn.execute(
                "INSERT INTO caustic_rule_revisions VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(rule_version) DO UPDATE SET feature_centers_json=excluded.feature_centers_json, "
                "feature_scales_json=excluded.feature_scales_json, learning_rate=excluded.learning_rate, "
                "weight_decay=excluded.weight_decay, max_grad_norm=excluded.max_grad_norm, is_active=excluded.is_active",
                (
                    rule.rule_version,
                    json.dumps(rule.feature_centers, sort_keys=True),
                    json.dumps(rule.feature_scales, sort_keys=True),
                    float(rule.learning_rate),
                    float(rule.weight_decay),
                    float(rule.max_grad_norm),
                    1 if activate else 0,
                ),
            )
            self._conn.execute(
                "INSERT INTO ledger_audit_events (event_kind, batch_id, rule_version, detail_json) VALUES (?, ?, ?, ?)",
                ("RULE_REGISTERED", "system", rule.rule_version, json.dumps({"activated": activate})),
            )
        return self.fetch_rule_by_version(rule.rule_version)

    def fetch_rule_by_version(self, rule_version: str) -> CausticRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM caustic_rule_revisions WHERE rule_version = ?", (rule_version,)).fetchone()
        if row is None:
            raise LedgerRuleMissingError(f"Unknown causticizing rule_version: {rule_version}")
        return self._row_to_rule(row)

    def fetch_active_rule(self) -> CausticRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM caustic_rule_revisions WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise LedgerRuleMissingError("No active causticizing rule registered")
        return self._row_to_rule(row)

    def load_latest_checkpoint(self, include_retracted: bool = False) -> Optional[SlakerCheckpoint]:
        clause = "" if include_retracted else "WHERE retracted = 0"
        with self._lock:
            row = self._conn.execute(f"SELECT * FROM slaker_checkpoints {clause} ORDER BY state_revision DESC LIMIT 1").fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self) -> List[SlakerCheckpoint]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM slaker_checkpoints ORDER BY state_revision ASC").fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def find_checkpoint_by_id(self, checkpoint_id: str) -> Optional[SlakerCheckpoint]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM slaker_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def find_receipt(self, batch_id: str) -> Optional[IdempotencyReceipt]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_idempotency_log WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        response_payload = None
        response_json = row["response_json"] if "response_json" in row.keys() else None
        if response_json:
            try:
                response_payload = json.loads(response_json)
            except json.JSONDecodeError:
                response_payload = None
        return IdempotencyReceipt(
            batch_id=row["batch_id"],
            checkpoint_id=row["checkpoint_id"],
            rule_version=row["rule_version"],
            payload_digest=row["payload_digest"],
            response_summary=json.loads(row["response_summary_json"]),
            response_payload=response_payload,
        )

    def record_audit_event(
        self,
        event_kind: str,
        batch_id: str,
        rule_version: str,
        detail: Optional[Dict[str, object]] = None,
    ) -> LedgerAuditEvent:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO ledger_audit_events (event_kind, batch_id, rule_version, detail_json) VALUES (?, ?, ?, ?)",
                (event_kind, batch_id, rule_version, json.dumps(detail or {}, sort_keys=True, ensure_ascii=False)),
            )
            event_id = int(cur.lastrowid)
        return LedgerAuditEvent(event_id, event_kind, batch_id, rule_version, dict(detail or {}))

    def attach_receipt_response(self, batch_id: str, response_payload: Mapping[str, Any]) -> None:
        """Persist the complete first response so identical retries replay the exact receipt."""
        encoded = json.dumps(response_payload, sort_keys=True, ensure_ascii=False, default=str)
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE batch_idempotency_log SET response_json = ? WHERE batch_id = ?",
                (encoded, batch_id),
            )

    def commit_checkpoint_atomic(
        self,
        *,
        batch_id: str,
        rule_version: str,
        weights: Sequence[float],
        bias: float,
        active_samples: int,
        payload_digest: str,
        expected_revision: Optional[int],
        quarantined_rows: Sequence[Tuple[str, str, float]] = (),
        summary: Optional[Dict[str, object]] = None,
        dedup_decisions: Sequence[Mapping[str, Any]] = (),
    ) -> Tuple[SlakerCheckpoint, bool]:
        with self._lock:
            existing = self.find_receipt(batch_id)
            if existing is not None:
                if existing.payload_digest != payload_digest:
                    raise BatchPayloadChangedError(batch_id, existing.payload_digest, payload_digest)
                cp_row = self._conn.execute(
                    "SELECT * FROM slaker_checkpoints WHERE checkpoint_id = ?", (existing.checkpoint_id,)
                ).fetchone()
                if cp_row is not None:
                    return self._row_to_checkpoint(cp_row), True

            self.fetch_rule_by_version(rule_version)
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE")
                latest = cur.execute(
                    "SELECT * FROM slaker_checkpoints WHERE retracted = 0 ORDER BY state_revision DESC LIMIT 1"
                ).fetchone()
                current_rev = int(latest["state_revision"]) if latest is not None else 0
                parent_id = str(latest["checkpoint_id"]) if latest is not None else None
                if expected_revision is not None and current_rev != expected_revision:
                    raise LedgerVersionConflictError(f"Expected rev {expected_revision}, actual {current_rev}")
                next_rev = int(cur.execute("SELECT COALESCE(MAX(state_revision), 0) AS mx FROM slaker_checkpoints").fetchone()["mx"]) + 1
                checkpoint_id = f"chk-{next_rev:06d}-{batch_id[:16]}"
                cur.execute(
                    "INSERT INTO slaker_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                    (checkpoint_id, next_rev, rule_version, json.dumps([float(w) for w in weights]), float(bias), int(active_samples), batch_id, parent_id),
                )
                cur.executemany(
                    "INSERT INTO quarantined_vats (batch_id, vat_code, rule_version, reason_code, residual_z) VALUES (?, ?, ?, ?, ?)",
                    [(batch_id, vc, rule_version, rc, float(rz)) for vc, rc, rz in quarantined_rows],
                )
                cur.executemany(
                    "INSERT INTO sample_dedup_decisions "
                    "(batch_id, sample_uid, rule_version, resolution_code, rule_code, winner_digest, "
                    " winner_sampled_ts, winner_caustic_pct, candidate_count, evidence_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            batch_id,
                            str(d["sample_uid"]),
                            rule_version,
                            str(d["resolution_code"]),
                            str(d.get("rule_code", "")),
                            str(d["winner_digest"]),
                            int(d["winner_sampled_ts"]),
                            d.get("winner_caustic_pct"),
                            int(d["candidate_count"]),
                            json.dumps(d.get("evidence", {}), sort_keys=True, ensure_ascii=False, default=str),
                        )
                        for d in dedup_decisions
                    ],
                )
                cur.execute(
                    "INSERT INTO batch_idempotency_log (batch_id, checkpoint_id, rule_version, payload_digest, response_summary_json, response_json) "
                    "VALUES (?, ?, ?, ?, ?, NULL)",
                    (batch_id, checkpoint_id, rule_version, payload_digest, json.dumps(summary or {}, sort_keys=True, ensure_ascii=False)),
                )
                cur.execute(
                    "INSERT INTO ledger_audit_events (event_kind, batch_id, rule_version, detail_json) VALUES (?, ?, ?, ?)",
                    (
                        "CHECKPOINT_COMMITTED",
                        batch_id,
                        rule_version,
                        json.dumps({"state_revision": next_rev, "quarantined": len(quarantined_rows), "dedup_decisions": len(dedup_decisions)}),
                    ),
                )
                if dedup_decisions:
                    exact = sum(1 for d in dedup_decisions if str(d["resolution_code"]) == "EXACT_DUPLICATE")
                    conflicts = len(dedup_decisions) - exact
                    cur.execute(
                        "INSERT INTO ledger_audit_events (event_kind, batch_id, rule_version, detail_json) VALUES (?, ?, ?, ?)",
                        (
                            "SAMPLE_DEDUP_ADJUDICATED",
                            batch_id,
                            rule_version,
                            json.dumps(
                                {
                                    "repeated_uid_groups": len(dedup_decisions),
                                    "exact_duplicate_groups": exact,
                                    "conflict_groups": conflicts,
                                    "decisions": [
                                        {
                                            "sample_uid": str(d["sample_uid"]),
                                            "resolution_code": str(d["resolution_code"]),
                                            "winner_digest": str(d["winner_digest"]),
                                        }
                                        for d in dedup_decisions
                                    ],
                                },
                                sort_keys=True,
                                ensure_ascii=False,
                            ),
                        ),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            row = self._conn.execute("SELECT * FROM slaker_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        return self._row_to_checkpoint(row), False

    def retract_batch(self, batch_id: str, reason: str = "late_shard_retraction") -> Optional[SlakerCheckpoint]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE")
                target = cur.execute("SELECT * FROM slaker_checkpoints WHERE batch_id = ? AND retracted = 0", (batch_id,)).fetchone()
                if target is None:
                    self._conn.rollback()
                    return self.load_latest_checkpoint()
                target_rev = int(target["state_revision"])
                cur.execute("UPDATE slaker_checkpoints SET retracted = 1 WHERE state_revision >= ?", (target_rev,))
                cur.execute(
                    "DELETE FROM batch_idempotency_log WHERE checkpoint_id IN (SELECT checkpoint_id FROM slaker_checkpoints WHERE state_revision >= ?)",
                    (target_rev,),
                )
                cur.execute("DELETE FROM quarantined_vats WHERE batch_id = ?", (batch_id,))
                cur.execute("DELETE FROM sample_dedup_decisions WHERE batch_id = ?", (batch_id,))
                cur.execute(
                    "INSERT INTO ledger_audit_events (event_kind, batch_id, rule_version, detail_json) VALUES (?, ?, ?, ?)",
                    ("BATCH_RETRACTED", batch_id, str(target["rule_version"]), json.dumps({"retracted_from_revision": target_rev, "reason": reason})),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            return self.load_latest_checkpoint()

    def list_quarantined_vats(self) -> List[QuarantinedVatEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM quarantined_vats ORDER BY entry_id ASC").fetchall()
        return [QuarantinedVatEntry(int(r["entry_id"]), str(r["batch_id"]), str(r["vat_code"]), str(r["rule_version"]), str(r["reason_code"]), float(r["residual_z"])) for r in rows]

    def list_dedup_decisions(self, batch_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if batch_id is None:
                rows = self._conn.execute("SELECT * FROM sample_dedup_decisions ORDER BY decision_id ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM sample_dedup_decisions WHERE batch_id = ? ORDER BY decision_id ASC", (batch_id,)
                ).fetchall()
        return [
            {
                "decision_id": int(r["decision_id"]),
                "batch_id": str(r["batch_id"]),
                "sample_uid": str(r["sample_uid"]),
                "rule_version": str(r["rule_version"]),
                "resolution_code": str(r["resolution_code"]),
                "rule_code": str(r["rule_code"]),
                "winner_digest": str(r["winner_digest"]),
                "winner_sampled_ts": int(r["winner_sampled_ts"]),
                "winner_caustic_pct": r["winner_caustic_pct"],
                "candidate_count": int(r["candidate_count"]),
                "evidence": json.loads(r["evidence_json"]),
            }
            for r in rows
        ]

    def list_audit_events(self) -> List[LedgerAuditEvent]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM ledger_audit_events ORDER BY event_id ASC").fetchall()
        return [LedgerAuditEvent(int(r["event_id"]), str(r["event_kind"]), str(r["batch_id"]), str(r["rule_version"]), json.loads(r["detail_json"])) for r in rows]

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> CausticRuleVersion:
        return CausticRuleVersion(
            rule_version=str(row["rule_version"]),
            feature_centers={k: float(v) for k, v in json.loads(row["feature_centers_json"]).items()},
            feature_scales={k: float(v) for k, v in json.loads(row["feature_scales_json"]).items()},
            learning_rate=float(row["learning_rate"]),
            weight_decay=float(row["weight_decay"]),
            max_grad_norm=float(row["max_grad_norm"]),
            is_active=bool(row["is_active"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> SlakerCheckpoint:
        return SlakerCheckpoint(
            checkpoint_id=str(row["checkpoint_id"]),
            state_revision=int(row["state_revision"]),
            rule_version=str(row["rule_version"]),
            weights=tuple(float(x) for x in json.loads(row["weights_json"])),
            bias=float(row["bias"]),
            active_samples=int(row["active_samples"]),
            batch_id=str(row["batch_id"]),
            parent_checkpoint_id=row["parent_checkpoint_id"],
            retracted=bool(row["retracted"]),
        )
