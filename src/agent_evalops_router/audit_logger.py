"""Append-only SQLite audit log with keyed HMAC-SHA256 chaining and abort triggers."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Literal

from agent_evalops_router.contracts import AuditAnchor, utc_now_iso
from agent_evalops_router.security import sanitize_payload

GENESIS_HASH = "0" * 64


class HashChainedAuditLogger:
    """Tamper-evident append-only audit logger supporting SHA-256 or keyed HMAC-SHA256."""

    def __init__(self, db_path: str | Path, *, hmac_key: str | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if hmac_key is not None and len(hmac_key) < 32:
            raise ValueError("audit hmac_key must be at least 32 characters when provided.")
        self._hmac_key_bytes = hmac_key.encode("utf-8") if hmac_key is not None else None
        self.hash_algorithm: Literal["SHA-256", "HMAC-SHA256"] = (
            "HMAC-SHA256" if self._hmac_key_bytes is not None else "SHA-256"
        )
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    actor_sub TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_update
                BEFORE UPDATE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE forbidden');
                END;
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_delete
                BEFORE DELETE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE forbidden');
                END;
                """
            )
            conn.commit()

    def _compute_entry_hash(
        self,
        *,
        timestamp_utc: str,
        run_id: str,
        tenant_id: str,
        agent_id: str,
        actor_sub: str,
        event_type: str,
        payload_json: str,
        prev_hash: str,
    ) -> str:
        body = json.dumps(
            {
                "timestamp_utc": timestamp_utc,
                "run_id": run_id,
                "tenant_id": tenant_id,
                "agent_id": agent_id,
                "actor_sub": actor_sub,
                "event_type": event_type,
                "payload_json": payload_json,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        if self._hmac_key_bytes is not None:
            return hmac.new(self._hmac_key_bytes, body, hashlib.sha256).hexdigest()
        return hashlib.sha256(body).hexdigest()

    def append(
        self,
        *,
        run_id: str,
        tenant_id: str,
        agent_id: str,
        actor_sub: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> tuple[int, str]:
        """Sanitize payload, link to previous hash, and append atomically."""
        sanitized = sanitize_payload(payload)
        payload_json = json.dumps(sanitized, sort_keys=True, separators=(",", ":"))
        timestamp_utc = utc_now_iso()

        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT entry_hash FROM audit_log ORDER BY seq_id DESC LIMIT 1;"
                ).fetchone()
                prev_hash = str(row["entry_hash"]) if row is not None else GENESIS_HASH
                entry_hash = self._compute_entry_hash(
                    timestamp_utc=timestamp_utc,
                    run_id=run_id,
                    tenant_id=tenant_id,
                    agent_id=agent_id,
                    actor_sub=actor_sub,
                    event_type=event_type,
                    payload_json=payload_json,
                    prev_hash=prev_hash,
                )
                cursor = conn.execute(
                    """
                    INSERT INTO audit_log (
                        timestamp_utc,
                        run_id,
                        tenant_id,
                        agent_id,
                        actor_sub,
                        event_type,
                        payload_json,
                        prev_hash,
                        entry_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        timestamp_utc,
                        run_id,
                        tenant_id,
                        agent_id,
                        actor_sub,
                        event_type,
                        payload_json,
                        prev_hash,
                        entry_hash,
                    ),
                )
                conn.commit()
                seq_id = int(cursor.lastrowid or 0)
                return seq_id, entry_hash

    def verify_chain(self) -> tuple[bool, str]:
        """Recompute and verify every link from GENESIS_HASH."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY seq_id ASC;").fetchall()

        expected_prev = GENESIS_HASH
        for row in rows:
            if str(row["prev_hash"]) != expected_prev:
                return False, f"Broken prev_hash link at seq_id={row['seq_id']}."
            recomputed = self._compute_entry_hash(
                timestamp_utc=str(row["timestamp_utc"]),
                run_id=str(row["run_id"]),
                tenant_id=str(row["tenant_id"]),
                agent_id=str(row["agent_id"]),
                actor_sub=str(row["actor_sub"]),
                event_type=str(row["event_type"]),
                payload_json=str(row["payload_json"]),
                prev_hash=expected_prev,
            )
            if not hmac.compare_digest(recomputed, str(row["entry_hash"])):
                return False, f"Tampered entry_hash detected at seq_id={row['seq_id']}."
            expected_prev = recomputed
        return True, f"Verified {len(rows)} audit events."

    def get_anchor(self) -> AuditAnchor:
        """Return the cryptographic root anchor snapshot for GET /audit/anchor."""
        chain_valid, detail = self.verify_chain()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total, MAX(seq_id) AS latest_seq FROM audit_log;"
            ).fetchone()
            latest = conn.execute(
                "SELECT entry_hash FROM audit_log ORDER BY seq_id DESC LIMIT 1;"
            ).fetchone()
        total_events = int(row["total"]) if row is not None else 0
        latest_seq = int(row["latest_seq"]) if row is not None and row["latest_seq"] else 0
        latest_hash = str(latest["entry_hash"]) if latest is not None else GENESIS_HASH
        return AuditAnchor(
            chain_valid=chain_valid,
            total_events=total_events,
            latest_seq_id=latest_seq,
            latest_entry_hash=latest_hash,
            hash_algorithm=self.hash_algorithm,
            detail=detail,
        )
