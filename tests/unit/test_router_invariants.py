"""Pytest + Hypothesis property-fuzzing invariants for agent-evalops-router."""

from __future__ import annotations

import tempfile
import time
import unicodedata
from pathlib import Path

from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_evalops_router.app import create_app
from agent_evalops_router.contracts import CallerClaims, compute_canonical_args_hash
from agent_evalops_router.security import canonicalize_text
from benchmarks.benchmark_runner import run_benchmark_suite
from evals.run_evalops_suite import run_extended_evalops_suite


def test_core_20_case_benchmark_passes_100_percent() -> None:
    scorecard = run_benchmark_suite()
    assert scorecard.audit_chain_valid is True
    assert scorecard.pass_rate == 1.0
    assert scorecard.policy_compliance_rate == 1.0
    assert scorecard.tier_counts == {
        "core_security": 6,
        "platform_standard": 6,
        "domain_specific": 8,
    }


def test_extended_12_evalops_suite_passes_100_percent() -> None:
    passed, total, failed = run_extended_evalops_suite()
    assert failed == []
    assert passed == 12
    assert total == 12


@given(text=st.text(max_size=200))
@settings(max_examples=60)
def test_canonicalize_always_strips_cf_and_unicode_tags(text: str) -> None:
    cleaned = canonicalize_text(text)
    for ch in cleaned:
        assert unicodedata.category(ch) != "Cf"
        assert not (0xE0000 <= ord(ch) <= 0xE007F)


@given(
    items=st.lists(
        st.tuples(
            st.text(min_size=1, max_size=12),
            st.one_of(st.integers(), st.text(max_size=20), st.booleans()),
        ),
        min_size=1,
        max_size=8,
        unique_by=lambda pair: pair[0],
    )
)
@settings(max_examples=50)
def test_canonical_args_hash_is_key_order_invariant(
    items: list[tuple[str, int | str | bool]],
) -> None:
    forward = dict(items)
    reversed_dict = dict(reversed(items))
    assert compute_canonical_args_hash(forward) == compute_canonical_args_hash(reversed_dict)


@given(
    complexity=st.floats(min_value=-1.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    tokens=st.integers(min_value=-10, max_value=50_000),
)
@settings(max_examples=30)
def test_route_endpoint_fuzz_never_returns_500(complexity: float, tokens: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(
            db_path=Path(tmp) / "fuzz.db",
            jwt_secret="fuzz-jwt-secret-32bytes-minimum!!",
            audit_hmac_key="fuzz-hmac-key-32bytes-minimum!!!",
        )
        client = TestClient(app)
        tok = app.state.control_plane.jwt_verifier.issue_token(
            CallerClaims(
                sub="fuzz_op",
                tenant_id="tenant_default",
                role="operator",
                scopes=frozenset({"evalops:route"}),
                aud="https://agent-evalops-router.local",
                exp=int(time.time()) + 300,
            )
        )
        resp = client.post(
            "/route",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "run_id": "fuzz_run",
                "tenant_id": "tenant_default",
                "task_complexity": complexity,
                "estimated_input_tokens": tokens,
            },
        )
        assert resp.status_code < 500
