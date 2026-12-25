"""Atomic SQLite HITL checkpoint store and pause/resume run-checkpoint persistence."""

from __future__ import annotations

import hmac
import json
import secrets
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from agent_evalops_router.contracts import (
    CallerClaims,
    CheckpointStatus,
    HITLCheckpoint,
    HITLStatus,
    RunCheckpoint,
    compute_canonical_args_hash,
    utc_now_iso,
)
from agent_evalops_router.security import sanitize_payload


class CheckpointNotFoundError(Exception):
    """Raised when a checkpoint_id does not exist."""


class CheckpointPermissionError(Exception):
    """Raised on cross-tenant access or unauthorized role resolution."""


class CheckpointConflictError(Exception):
    """Raised on invalid state transition, concurrent race, or replay attempt."""


class CheckpointExpiredError(Exception):
    """Raised when a checkpoint has passed its TTL expires_at_utc."""


class CheckpointTamperError(Exception):
    """Raised when execution arguments do not match the locked args_sha256."""


class HITLCheckpointStore:
    """Single-use, argument-locked, TTL-bounded HITL store using BEGIN IMMEDIATE."""

    def __init__(self, db_path: str | Path, *, default_ttl_seconds: int = 900) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_seconds = default_ttl_seconds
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
                CREATE TABLE IF NOT EXISTS hitl_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    requester_sub TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_sha256 TEXT NOT NULL,
                    sanitized_args_json TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    reviewer_sub TEXT,
                    reviewed_at_utc TEXT,
                    review_note TEXT NOT NULL DEFAULT '',
                    consumed_at_utc TEXT
                );
                """
            )
            conn.commit()

    def _row_to_model(self, row: sqlite3.Row) -> HITLCheckpoint:
        status_val: HITLStatus = row["status"]
        return HITLCheckpoint(
            checkpoint_id=str(row["checkpoint_id"]),
            run_id=str(row["run_id"]),
            tenant_id=str(row["tenant_id"]),
            requester_sub=str(row["requester_sub"]),
            agent_id=str(row["agent_id"]),
            tool_name=str(row["tool_name"]),
            args_sha256=str(row["args_sha256"]),
            sanitized_args=json.loads(str(row["sanitized_args_json"])),
            rationale=str(row["rationale"]),
            status=status_val,
            created_at_utc=str(row["created_at_utc"]),
            expires_at_utc=str(row["expires_at_utc"]),
            reviewer_sub=str(row["reviewer_sub"]) if row["reviewer_sub"] is not None else None,
            reviewed_at_utc=(
                str(row["reviewed_at_utc"]) if row["reviewed_at_utc"] is not None else None
            ),
            review_note=str(row["review_note"]),
            consumed_at_utc=(
                str(row["consumed_at_utc"]) if row["consumed_at_utc"] is not None else None
            ),
        )

    def stage(
        self,
        *,
        run_id: str,
        tenant_id: str,
        requester_sub: str,
        agent_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        rationale: str,
        ttl_seconds: int | None = None,
    ) -> HITLCheckpoint:
        """Create a 96-bit random chk_* checkpoint locking canonical args_sha256."""
        checkpoint_id = f"chk_{secrets.token_hex(12)}"
        args_sha256 = compute_canonical_args_hash(arguments)
        sanitized_args = sanitize_payload(arguments)
        now = datetime.now(UTC)
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        created_at = now.isoformat()
        expires_at = (now + timedelta(seconds=ttl)).isoformat()

        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO hitl_checkpoints (
                        checkpoint_id, run_id, tenant_id, requester_sub, agent_id,
                        tool_name, args_sha256, sanitized_args_json, rationale,
                        status, created_at_utc, expires_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?);
                    """,
                    (
                        checkpoint_id,
                        run_id,
                        tenant_id,
                        requester_sub,
                        agent_id,
                        tool_name,
                        args_sha256,
                        json.dumps(sanitized_args, sort_keys=True),
                        rationale,
                        created_at,
                        expires_at,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM hitl_checkpoints WHERE checkpoint_id = ?;",
                    (checkpoint_id,),
                ).fetchone()
                if row is None:
                    raise RuntimeError("Failed to read back staged HITL checkpoint.")
                return self._row_to_model(row)

    def get(self, checkpoint_id: str) -> HITLCheckpoint:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_checkpoints WHERE checkpoint_id = ?;",
                (checkpoint_id,),
            ).fetchone()
        if row is None:
            raise CheckpointNotFoundError(f"Checkpoint '{checkpoint_id}' not found.")
        return self._row_to_model(row)

    def resolve(
        self,
        *,
        checkpoint_id: str,
        reviewer: CallerClaims,
        approve: bool,
        review_note: str = "",
        now_utc: datetime | None = None,
    ) -> HITLCheckpoint:
        """Atomically approve or reject a pending checkpoint with tenant & role checks."""
        if reviewer.role not in {"approver", "admin"}:
            raise CheckpointPermissionError("Only approver or admin roles may resolve HITL.")

        now = datetime.now(UTC) if now_utc is None else now_utc
        target_status: HITLStatus = "approved" if approve else "rejected"

        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT * FROM hitl_checkpoints WHERE checkpoint_id = ?;",
                    (checkpoint_id,),
                ).fetchone()
                if row is None:
                    raise CheckpointNotFoundError(f"Checkpoint '{checkpoint_id}' not found.")
                chk = self._row_to_model(row)
                if chk.tenant_id != reviewer.tenant_id:
                    raise CheckpointPermissionError("Cross-tenant HITL resolution denied.")
                if chk.status != "pending":
                    raise CheckpointConflictError(
                        f"Checkpoint '{checkpoint_id}' is already '{chk.status}'."
                    )
                if now >= datetime.fromisoformat(chk.expires_at_utc):
                    conn.execute(
                        "UPDATE hitl_checkpoints SET status = 'expired' WHERE checkpoint_id = ?;",
                        (checkpoint_id,),
                    )
                    conn.commit()
                    raise CheckpointExpiredError(f"Checkpoint '{checkpoint_id}' has expired.")

                reviewed_at = now.isoformat()
                cursor = conn.execute(
                    """
                    UPDATE hitl_checkpoints
                    SET status = ?, reviewer_sub = ?, reviewed_at_utc = ?, review_note = ?
                    WHERE checkpoint_id = ? AND status = 'pending';
                    """,
                    (target_status, reviewer.sub, reviewed_at, review_note, checkpoint_id),
                )
                conn.commit()
                if cursor.rowcount != 1:
                    raise CheckpointConflictError(
                        f"Concurrent resolution conflict on checkpoint '{checkpoint_id}'."
                    )
                updated = conn.execute(
                    "SELECT * FROM hitl_checkpoints WHERE checkpoint_id = ?;",
                    (checkpoint_id,),
                ).fetchone()
                if updated is None:
                    raise RuntimeError("Failed to reload resolved HITL checkpoint.")
                return self._row_to_model(updated)

    def consume_for_execution(
        self,
        *,
        checkpoint_id: str,
        caller: CallerClaims,
        arguments: dict[str, Any],
        now_utc: datetime | None = None,
    ) -> HITLCheckpoint:
        """Atomically consume an approved checkpoint once, verifying args_sha256 and TTL."""
        now = datetime.now(UTC) if now_utc is None else now_utc
        provided_hash = compute_canonical_args_hash(arguments)

        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT * FROM hitl_checkpoints WHERE checkpoint_id = ?;",
                    (checkpoint_id,),
                ).fetchone()
                if row is None:
                    raise CheckpointNotFoundError(f"Checkpoint '{checkpoint_id}' not found.")
                chk = self._row_to_model(row)
                if chk.tenant_id != caller.tenant_id:
                    raise CheckpointPermissionError("Cross-tenant checkpoint execution denied.")
                if chk.status != "approved":
                    raise CheckpointConflictError(
                        f"Checkpoint '{checkpoint_id}' is '{chk.status}', not 'approved'."
                    )
                if now >= datetime.fromisoformat(chk.expires_at_utc):
                    conn.execute(
                        "UPDATE hitl_checkpoints SET status = 'expired' WHERE checkpoint_id = ?;",
                        (checkpoint_id,),
                    )
                    conn.commit()
                    raise CheckpointExpiredError(f"Checkpoint '{checkpoint_id}' has expired.")
                if not hmac.compare_digest(provided_hash, chk.args_sha256):
                    raise CheckpointTamperError(
                        "Execution arguments do not match locked args_sha256."
                    )

                consumed_at = now.isoformat()
                cursor = conn.execute(
                    """
                    UPDATE hitl_checkpoints
                    SET status = 'consumed', consumed_at_utc = ?
                    WHERE checkpoint_id = ? AND status = 'approved';
                    """,
                    (consumed_at, checkpoint_id),
                )
                conn.commit()
                if cursor.rowcount != 1:
                    raise CheckpointConflictError(
                        f"Concurrent consumption conflict on checkpoint '{checkpoint_id}'."
                    )
                updated = conn.execute(
                    "SELECT * FROM hitl_checkpoints WHERE checkpoint_id = ?;",
                    (checkpoint_id,),
                ).fetchone()
                if updated is None:
                    raise RuntimeError("Failed to reload consumed HITL checkpoint.")
                return self._row_to_model(updated)


class RunCheckpointStore:
    """Durable SQLite pause/resume snapshot store for multi-step EvalOps runs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS run_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    requester_sub TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    staging_id TEXT,
                    state_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def save(
        self,
        *,
        run_id: str,
        tenant_id: str,
        agent_id: str,
        requester_sub: str,
        step_index: int,
        status: CheckpointStatus,
        state: dict[str, Any],
        staging_id: str | None = None,
        checkpoint_id: str | None = None,
    ) -> RunCheckpoint:
        chk_id = checkpoint_id or f"rchk_{secrets.token_hex(8)}"
        sanitized_state = sanitize_payload(state)
        updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_checkpoints (
                    checkpoint_id, run_id, tenant_id, agent_id, requester_sub,
                    step_index, status, staging_id, state_json, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(checkpoint_id) DO UPDATE SET
                    step_index = excluded.step_index,
                    status = excluded.status,
                    staging_id = excluded.staging_id,
                    state_json = excluded.state_json,
                    updated_at_utc = excluded.updated_at_utc;
                """,
                (
                    chk_id,
                    run_id,
                    tenant_id,
                    agent_id,
                    requester_sub,
                    step_index,
                    status,
                    staging_id,
                    json.dumps(sanitized_state, sort_keys=True),
                    updated_at,
                ),
            )
            conn.commit()
        return RunCheckpoint(
            checkpoint_id=chk_id,
            run_id=run_id,
            tenant_id=tenant_id,
            agent_id=agent_id,
            requester_sub=requester_sub,
            step_index=step_index,
            status=status,
            staging_id=staging_id,
            state=sanitized_state,
            updated_at_utc=updated_at,
        )

    def load(self, checkpoint_id: str) -> RunCheckpoint:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM run_checkpoints WHERE checkpoint_id = ?;",
                (checkpoint_id,),
            ).fetchone()
        if row is None:
            raise CheckpointNotFoundError(f"RunCheckpoint '{checkpoint_id}' not found.")
        status_val: CheckpointStatus = row["status"]
        return RunCheckpoint(
            checkpoint_id=str(row["checkpoint_id"]),
            run_id=str(row["run_id"]),
            tenant_id=str(row["tenant_id"]),
            agent_id=str(row["agent_id"]),
            requester_sub=str(row["requester_sub"]),
            step_index=int(row["step_index"]),
            status=status_val,
            staging_id=str(row["staging_id"]) if row["staging_id"] is not None else None,
            state=json.loads(str(row["state_json"])),
            updated_at_utc=str(row["updated_at_utc"]),
        )
