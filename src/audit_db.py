"""SQLite audit store tracking AI draft recommendations and human reviewer sign-offs."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any


class ClaimAuditDB:
    """Persistent SQLite audit ledger ensuring no claim settles without human review."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS claim_review_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    claim_id TEXT NOT NULL,
                    archived_at TEXT NOT NULL,
                    prior_decision TEXT,
                    prior_reviewer TEXT,
                    prior_notes TEXT,
                    prior_reviewed_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS claim_audit_log (
                    claim_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    policy_plan TEXT NOT NULL,
                    diagnosis TEXT NOT NULL,
                    gross_billed_inr REAL NOT NULL,
                    net_payable_inr REAL NOT NULL,
                    ai_recommended_status TEXT NOT NULL,
                    workflow_status TEXT NOT NULL,
                    missing_docs_json TEXT NOT NULL,
                    deductions_json TEXT NOT NULL,
                    human_decision TEXT,
                    reviewer_name TEXT,
                    reviewer_notes TEXT,
                    reviewed_at TEXT
                )
                """
            )

    def record_ai_draft(self, report: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT human_decision, reviewer_name, reviewer_notes, reviewed_at FROM claim_audit_log WHERE claim_id = ?",
                (report["claim_id"],),
            ).fetchone()
            if existing and existing["human_decision"]:
                conn.execute(
                    """
                    INSERT INTO claim_review_history (
                        claim_id, archived_at, prior_decision, prior_reviewer, prior_notes, prior_reviewed_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report["claim_id"],
                        now,
                        existing["human_decision"],
                        existing["reviewer_name"],
                        existing["reviewer_notes"],
                        existing["reviewed_at"],
                    ),
                )
            conn.execute(
                """
                INSERT INTO claim_audit_log (
                    claim_id, created_at, updated_at, policy_plan, diagnosis,
                    gross_billed_inr, net_payable_inr, ai_recommended_status,
                    workflow_status, missing_docs_json, deductions_json,
                    human_decision, reviewer_name, reviewer_notes, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)
                ON CONFLICT(claim_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    policy_plan = excluded.policy_plan,
                    diagnosis = excluded.diagnosis,
                    gross_billed_inr = excluded.gross_billed_inr,
                    net_payable_inr = excluded.net_payable_inr,
                    ai_recommended_status = excluded.ai_recommended_status,
                    workflow_status = excluded.workflow_status,
                    missing_docs_json = excluded.missing_docs_json,
                    deductions_json = excluded.deductions_json,
                    human_decision = NULL,
                    reviewer_name = NULL,
                    reviewer_notes = NULL,
                    reviewed_at = NULL
                """,
                (
                    report["claim_id"],
                    now,
                    now,
                    report["policy_plan"],
                    report["diagnosis"],
                    float(report["gross_billed_inr"]),
                    float(report["net_payable_inr"]),
                    report["recommended_status"],
                    report["workflow_status"],
                    json.dumps(report["missing_docs"]),
                    json.dumps(report["deductions"]),
                ),
            )

    def record_human_decision(
        self,
        claim_id: str,
        decision: str,
        reviewer_name: str,
        notes: str = "",
    ) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        status_map = {
            "APPROVE": "HUMAN_APPROVED",
            "HOLD_FOR_DOCS": "HUMAN_HELD_FOR_DOCS",
            "REJECT": "HUMAN_REJECTED",
        }
        workflow_status = status_map[decision]
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE claim_audit_log
                SET workflow_status = ?,
                    human_decision = ?,
                    reviewer_name = ?,
                    reviewer_notes = ?,
                    reviewed_at = ?,
                    updated_at = ?
                WHERE claim_id = ?
                """,
                (workflow_status, decision, reviewer_name, notes, now, now, claim_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_claim(claim_id)

    def get_claim(self, claim_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM claim_audit_log WHERE claim_id = ?",
                (claim_id,),
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def list_audit_log(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM claim_audit_log ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["missing_docs"] = json.loads(d.pop("missing_docs_json"))
        d["deductions"] = json.loads(d.pop("deductions_json"))
        return d
