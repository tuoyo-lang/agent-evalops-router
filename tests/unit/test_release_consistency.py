"""Verify release version parity across pyproject.toml, package, config, and /health."""

from __future__ import annotations

import tempfile
import tomllib
from pathlib import Path

from fastapi.testclient import TestClient

from agent_evalops_router import API_VERSION
from agent_evalops_router.app import create_app
from agent_evalops_router.contracts import RouterConfig


def test_release_version_consistency() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    project_version = pyproject["project"]["version"]
    assert API_VERSION == project_version
    assert RouterConfig().api_version == project_version

    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(
            db_path=Path(tmp) / "ver.db",
            jwt_secret="ver-jwt-secret-32bytes-minimum!!!",
            audit_hmac_key="ver-hmac-key-32bytes-minimum!!!!",
        )
        client = TestClient(app)
        health = client.get("/health").json()
        assert health["version"] == project_version
        assert health["status"] == "ok"
        assert health["execution_adapter"] == "dry_run_adapter"
        assert health["hmac_keyed_audit"] is True
