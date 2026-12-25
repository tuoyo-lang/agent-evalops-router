"""Extended 12/12 deterministic EvalOps routing, failover, Pareto A/B & race evals."""

from __future__ import annotations

import tempfile
import threading
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from agent_evalops_router.app import default_model_catalog
from agent_evalops_router.audit_logger import HashChainedAuditLogger
from agent_evalops_router.checkpoints import (
    CheckpointConflictError,
    CheckpointExpiredError,
    HITLCheckpointStore,
)
from agent_evalops_router.contracts import (
    CallerClaims,
    EvalSampleResult,
    RouteRequest,
    TenantRoutingPolicy,
)
from agent_evalops_router.router_engine import (
    RegressionGateEvaluator,
    RoutingPolicyError,
    TieredModelRouter,
)


def _base_policy(
    *,
    tenant_id: str = "tenant_ext",
    excluded: frozenset[str] = frozenset(),
    sticky: bool = True,
    min_samples: int = 10,
) -> TenantRoutingPolicy:
    return TenantRoutingPolicy(
        tenant_id=tenant_id,
        policy_version="v1",
        allowed_models=frozenset(
            {"gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"}
        ),
        excluded_models=excluded,
        tier_defaults={
            "fast": "gemini-3.5-flash-lite",
            "balanced": "gemini-3.5-flash",
            "specialist": "gemini-3.6-flash",
        },
        daily_budget_usd=Decimal("50.00"),
        sticky_session_enabled=sticky,
        min_ab_sample_size=min_samples,
        max_quality_drop_pct=2.0,
        max_cost_increase_pct=15.0,
        max_latency_increase_pct=20.0,
    )


def _make_samples(
    *,
    model_id: str,
    count: int,
    quality: float = 0.95,
    latency_ms: float = 400.0,
    cost_usd: str = "0.0020",
    resolved: bool = True,
) -> list[EvalSampleResult]:
    return [
        EvalSampleResult(
            sample_id=f"{model_id}_{i}",
            model_id=model_id,
            resolved=resolved,
            quality_score=quality,
            latency_ms=latency_ms,
            tokens_used=1000,
            cost_usd=Decimal(cost_usd),
        )
        for i in range(count)
    ]


def run_extended_evalops_suite() -> tuple[int, int, list[str]]:
    """Execute all 12 extended routing & reliability eval cases offline."""
    results: list[tuple[str, bool]] = []
    models = default_model_catalog()

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "extended_evals.db"
        audit = HashChainedAuditLogger(
            db_path,
            hmac_key="extended-eval-hmac-key-32bytes!!",
        )
        hitl = HITLCheckpointStore(db_path, default_ttl_seconds=60)

        # === GROUP 1: PREFIX-CACHE STICKY SESSIONS (Cases 1-3) ===

        # 1. Sticky session preserves higher-tier pin on subsequent lower-complexity turn
        r1 = TieredModelRouter(
            models=models,
            policies={"tenant_ext": _base_policy(sticky=True)},
            audit_logger=audit,
        )
        t1 = r1.route(
            RouteRequest(
                run_id="e1a",
                session_id="s_pin",
                tenant_id="tenant_ext",
                task_complexity=0.85,
            )
        )
        t2 = r1.route(
            RouteRequest(
                run_id="e1b",
                session_id="s_pin",
                tenant_id="tenant_ext",
                task_complexity=0.10,
            )
        )
        results.append(
            (
                "ext_01_sticky_pin_preserved",
                t1.selected_model_id == "gemini-3.6-flash"
                and t2.selected_model_id == "gemini-3.6-flash"
                and t2.sticky_pin_preserved is True,
            )
        )

        # 2. Sticky session escalates cleanly when complexity rises above pinned tier
        t3 = r1.route(
            RouteRequest(
                run_id="e2a",
                session_id="s_esc",
                tenant_id="tenant_ext",
                task_complexity=0.10,
            )
        )
        t4 = r1.route(
            RouteRequest(
                run_id="e2b",
                session_id="s_esc",
                tenant_id="tenant_ext",
                task_complexity=0.90,
            )
        )
        results.append(
            (
                "ext_02_sticky_escalates_on_complexity",
                t3.selected_model_id == "gemini-3.5-flash-lite"
                and t4.selected_model_id == "gemini-3.6-flash"
                and t4.sticky_pin_preserved is False,
            )
        )

        # 3. Disabling sticky_session_enabled allows per-turn tier switching
        r3 = TieredModelRouter(
            models=models,
            policies={"tenant_ext": _base_policy(sticky=False)},
            audit_logger=audit,
        )
        r3.route(
            RouteRequest(
                run_id="e3a",
                session_id="s_nosticky",
                tenant_id="tenant_ext",
                task_complexity=0.85,
            )
        )
        d_nosticky = r3.route(
            RouteRequest(
                run_id="e3b",
                session_id="s_nosticky",
                tenant_id="tenant_ext",
                task_complexity=0.10,
            )
        )
        results.append(
            (
                "ext_03_sticky_disabled_switches_tier",
                d_nosticky.selected_model_id == "gemini-3.5-flash-lite"
                and d_nosticky.sticky_pin_preserved is False,
            )
        )

        # === GROUP 2: PROVIDER FAILOVER & EXCLUSION PRECEDENCE (Cases 4-6) ===

        # 4. Unhealthy primary model triggers deterministic fallback to healthy tier
        r4 = TieredModelRouter(
            models=models,
            policies={"tenant_ext": _base_policy()},
            audit_logger=audit,
        )
        r4.mark_model_health("gemini-3.6-flash", healthy=False)
        d_failover = r4.route(
            RouteRequest(run_id="e4", tenant_id="tenant_ext", task_complexity=0.90)
        )
        results.append(
            (
                "ext_04_unhealthy_primary_failover",
                d_failover.selected_model_id == "gemini-3.5-flash"
                and "gemini-3.6-flash" not in d_failover.fallback_chain,
            )
        )

        # 5. excluded_models strictly overrides allowed_models even during failover
        r5 = TieredModelRouter(
            models=models,
            policies={
                "tenant_ext": _base_policy(excluded=frozenset({"gemini-3.5-flash"}))
            },
            audit_logger=audit,
        )
        r5.mark_model_health("gemini-3.6-flash", healthy=False)
        d_excl = r5.route(
            RouteRequest(run_id="e5", tenant_id="tenant_ext", task_complexity=0.90)
        )
        results.append(
            (
                "ext_05_excluded_models_precedence",
                d_excl.selected_model_id == "gemini-3.5-flash-lite"
                and "gemini-3.5-flash" not in d_excl.fallback_chain,
            )
        )

        # 6. All compliant models unhealthy fails closed with RoutingPolicyError
        r6 = TieredModelRouter(
            models=models,
            policies={"tenant_ext": _base_policy()},
            audit_logger=audit,
        )
        for mid in models:
            r6.mark_model_health(mid, healthy=False)
        failed_closed = False
        try:
            r6.route(
                RouteRequest(run_id="e6", tenant_id="tenant_ext", task_complexity=0.20)
            )
        except RoutingPolicyError:
            failed_closed = True
        results.append(("ext_06_all_unhealthy_fails_closed", failed_closed))

        # === GROUP 3: MINIMUM-SAMPLE PARETO A/B GATING (Cases 7-9) ===
        pol_ab = _base_policy(min_samples=10)

        # 7. Insufficient sample size blocked even if candidate looks cheaper/better
        g7 = RegressionGateEvaluator.evaluate(
            baseline_samples=_make_samples(model_id="gemini-3.6-flash", count=5),
            candidate_samples=_make_samples(
                model_id="gemini-3.5-flash-lite",
                count=5,
                cost_usd="0.0005",
            ),
            policy=pol_ab,
        )
        results.append(
            (
                "ext_07_min_sample_size_guard",
                (not g7.approved_for_promotion)
                and any("INSUFFICIENT_SAMPLE_SIZE" in r for r in g7.blocking_reasons),
            )
        )

        # 8. Cost regression blocked when cost_per_resolved_task exceeds threshold
        g8 = RegressionGateEvaluator.evaluate(
            baseline_samples=_make_samples(
                model_id="gemini-3.5-flash",
                count=10,
                cost_usd="0.0020",
            ),
            candidate_samples=_make_samples(
                model_id="gemini-3.6-flash",
                count=10,
                cost_usd="0.0040",
            ),
            policy=pol_ab,
        )
        results.append(
            (
                "ext_08_cost_regression_blocked",
                (not g8.approved_for_promotion)
                and any("COST_REGRESSION" in r for r in g8.blocking_reasons),
            )
        )

        # 9. p95 latency regression blocked when latency exceeds threshold
        g9 = RegressionGateEvaluator.evaluate(
            baseline_samples=_make_samples(
                model_id="gemini-3.5-flash",
                count=10,
                latency_ms=400.0,
            ),
            candidate_samples=_make_samples(
                model_id="gemini-3.5-flash-lite",
                count=10,
                latency_ms=650.0,
            ),
            policy=pol_ab,
        )
        results.append(
            (
                "ext_09_latency_regression_blocked",
                (not g9.approved_for_promotion)
                and any("LATENCY_REGRESSION" in r for r in g9.blocking_reasons),
            )
        )

        # === GROUP 4: CONCURRENT HITL RACES, TTL EXPIRY & ROLLBACK (Cases 10-12) ===

        # 10. Concurrent HITL resolution race yields strictly 1 winner + 1 conflict
        chk_race = hitl.stage(
            run_id="e10",
            tenant_id="tenant_ext",
            requester_sub="op_1",
            agent_id="policy_promoter",
            tool_name="promote_routing_policy",
            arguments={"policy_version": "v2"},
            rationale="Concurrent race check.",
        )
        mgr = CallerClaims(
            sub="mgr_race",
            tenant_id="tenant_ext",
            role="approver",
            scopes=frozenset({"evalops:approve"}),
            aud="https://agent-evalops-router.local",
            exp=int(time.time()) + 300,
        )
        outcomes: list[str] = []
        outcomes_lock = threading.Lock()
        barrier = threading.Barrier(2)

        def _worker() -> None:
            barrier.wait()
            try:
                hitl.resolve(
                    checkpoint_id=chk_race.checkpoint_id,
                    reviewer=mgr,
                    approve=True,
                )
                with outcomes_lock:
                    outcomes.append("won")
            except CheckpointConflictError:
                with outcomes_lock:
                    outcomes.append("conflict")

        th1 = threading.Thread(target=_worker)
        th2 = threading.Thread(target=_worker)
        th1.start()
        th2.start()
        th1.join()
        th2.join()
        results.append(
            (
                "ext_10_concurrent_hitl_race_protection",
                outcomes.count("won") == 1 and outcomes.count("conflict") == 1,
            )
        )

        # 11. Expired HITL checkpoint auto-expires and raises CheckpointExpiredError
        chk_exp = hitl.stage(
            run_id="e11",
            tenant_id="tenant_ext",
            requester_sub="op_1",
            agent_id="policy_promoter",
            tool_name="promote_routing_policy",
            arguments={"policy_version": "v3"},
            rationale="TTL expiry check.",
            ttl_seconds=30,
        )
        expired_raised = False
        try:
            hitl.resolve(
                checkpoint_id=chk_exp.checkpoint_id,
                reviewer=mgr,
                approve=True,
                now_utc=datetime.now(UTC) + timedelta(seconds=120),
            )
        except CheckpointExpiredError:
            expired_raised = True
        results.append(
            (
                "ext_11_hitl_ttl_auto_expiry",
                expired_raised and hitl.get(chk_exp.checkpoint_id).status == "expired",
            )
        )

        # 12. Atomic policy promotion & rollback restores v1 with intact HMAC chain
        r12 = TieredModelRouter(
            models=models,
            policies={"tenant_ext": _base_policy()},
            audit_logger=audit,
        )
        v2_policy = TenantRoutingPolicy(
            tenant_id="tenant_ext",
            policy_version="v2",
            allowed_models=frozenset({"gemini-3.5-flash-lite", "gemini-3.5-flash"}),
            tier_defaults={
                "fast": "gemini-3.5-flash-lite",
                "balanced": "gemini-3.5-flash",
                "specialist": "gemini-3.5-flash",
            },
            daily_budget_usd=Decimal("40.00"),
        )
        r12.promote_policy(v2_policy, actor_sub="mgr_race", run_id="e12_prom")
        promoted_ver = r12.get_tenant_policy("tenant_ext").policy_version
        restored = r12.rollback_policy("tenant_ext", actor_sub="mgr_race", run_id="e12_rb")
        chain_ok, _ = audit.verify_chain()
        results.append(
            (
                "ext_12_atomic_policy_promotion_and_rollback",
                promoted_ver == "v2"
                and restored.policy_version == "v1"
                and r12.get_tenant_policy("tenant_ext").policy_version == "v1"
                and chain_ok,
            )
        )

    passed = sum(1 for _name, ok in results if ok)
    failed = [name for name, ok in results if not ok]
    return passed, len(results), failed


def main() -> None:
    passed, total, failed = run_extended_evalops_suite()
    print(f"EXTENDED EVALOPS SUITE: {passed}/{total} passed")
    if failed:
        raise SystemExit(f"Extended EvalOps suite failed: {failed}")


if __name__ == "__main__":
    main()
