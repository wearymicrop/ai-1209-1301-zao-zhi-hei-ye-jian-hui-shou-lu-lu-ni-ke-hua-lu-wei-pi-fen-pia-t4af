"""SQLite WAL state ledger for causticizing rules, checkpoints, and rollbacks."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .contracts import (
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
    response_summary_json TEXT NOT NULL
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
"""


class VatLedgerStore:
    """Transactional SQLite WAL store for causticizing alignment state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA busy_timeout = 3000")
        with self._conn:
            self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def register_rule_version(self, rule: CausticRuleVersion, activate: bool = True) -> CausticRuleVersion:
        with self._conn:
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
        row = self._conn.execute("SELECT * FROM caustic_rule_revisions WHERE rule_version = ?", (rule_version,)).fetchone()
        if row is None:
            raise LedgerRuleMissingError(f"Unknown causticizing rule_version: {rule_version}")
        return self._row_to_rule(row)

    def fetch_active_rule(self) -> CausticRuleVersion:
        row = self._conn.execute("SELECT * FROM caustic_rule_revisions WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise LedgerRuleMissingError("No active causticizing rule registered")
        return self._row_to_rule(row)

    def load_latest_checkpoint(self, include_retracted: bool = False) -> Optional[SlakerCheckpoint]:
        clause = "" if include_retracted else "WHERE retracted = 0"
        row = self._conn.execute(f"SELECT * FROM slaker_checkpoints {clause} ORDER BY state_revision DESC LIMIT 1").fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self) -> List[SlakerCheckpoint]:
        rows = self._conn.execute("SELECT * FROM slaker_checkpoints ORDER BY state_revision ASC").fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def find_receipt(self, batch_id: str) -> Optional[IdempotencyReceipt]:
        row = self._conn.execute("SELECT * FROM batch_idempotency_log WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return IdempotencyReceipt(
            batch_id=row["batch_id"],
            checkpoint_id=row["checkpoint_id"],
            rule_version=row["rule_version"],
            payload_digest=row["payload_digest"],
            response_summary=json.loads(row["response_summary_json"]),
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
    ) -> Tuple[SlakerCheckpoint, bool]:
        existing = self.find_receipt(batch_id)
        if existing is not None:
            cp_row = self._conn.execute("SELECT * FROM slaker_checkpoints WHERE checkpoint_id = ?", (existing.checkpoint_id,)).fetchone()
            if cp_row is not None:
                return self._row_to_checkpoint(cp_row), True

        self.fetch_rule_by_version(rule_version)
        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            latest = cur.execute("SELECT * FROM slaker_checkpoints WHERE retracted = 0 ORDER BY state_revision DESC LIMIT 1").fetchone()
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
            cur.execute(
                "INSERT INTO batch_idempotency_log VALUES (?, ?, ?, ?, ?)",
                (batch_id, checkpoint_id, rule_version, payload_digest, json.dumps(summary or {}, sort_keys=True)),
            )
            cur.execute(
                "INSERT INTO ledger_audit_events (event_kind, batch_id, rule_version, detail_json) VALUES (?, ?, ?, ?)",
                ("CHECKPOINT_COMMITTED", batch_id, rule_version, json.dumps({"state_revision": next_rev, "quarantined": len(quarantined_rows)})),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        row = self._conn.execute("SELECT * FROM slaker_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        return self._row_to_checkpoint(row), False

    def retract_batch(self, batch_id: str, reason: str = "late_shard_retraction") -> Optional[SlakerCheckpoint]:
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
        rows = self._conn.execute("SELECT * FROM quarantined_vats ORDER BY entry_id ASC").fetchall()
        return [QuarantinedVatEntry(int(r["entry_id"]), str(r["batch_id"]), str(r["vat_code"]), str(r["rule_version"]), str(r["reason_code"]), float(r["residual_z"])) for r in rows]

    def list_audit_events(self) -> List[LedgerAuditEvent]:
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
