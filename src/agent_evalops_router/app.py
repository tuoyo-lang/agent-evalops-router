"""Stateless FastAPI control plane for agent-evalops-router."""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import Field, SecretStr, ValidationError

from agent_evalops_router.audit_logger import HashChainedAuditLogger
from agent_evalops_router.checkpoints import (
    CheckpointConflictError,
    CheckpointExpiredError,
    CheckpointNotFoundError,
    CheckpointPermissionError,
    CheckpointTamperError,
    HITLCheckpointStore,
)
from agent_evalops_router.contracts import (
    AgentRuntimePolicy,
    CallerClaims,
    EvalSampleResult,
    ExecutionAdapterMode,
    ModelCandidateSpec,
    RouterConfig,
    RouteRequest,
    SecretContext,
    StrictBaseModel,
    TenantRoutingPolicy,
    ToolCallRequest,
    ToolSpec,
)
from agent_evalops_router.gatekeeper import (
    CloudflareBYOKReplayAdapter,
    DryRunReplayAdapter,
    ReplayExecutionAdapter,
    ToolGatekeeper,
)
from agent_evalops_router.router_engine import (
    RegressionGateEvaluator,
    RoutingPolicyError,
    TelemetrySpanIngestor,
    TieredModelRouter,
)
from agent_evalops_router.security import (
    AuthError,
    HeaderInjectionError,
    InboundToolOutputScanner,
    JWTAuthVerifier,
    ScopeDeniedError,
    enforce_scope,
    validate_header_value,
)


def default_tool_registry() -> dict[str, ToolSpec]:
    """Pinned control-plane tool registry with SHA-256 description integrity."""
    specs = [
        ToolSpec(
            name="ingest_telemetry_span",
            access_tier="read",
            requires_hitl=False,
            required_scope="evalops:ingest",
            description="Ingest an OpenTelemetry TelemetrySpan emitted by mcp-zero-trust-gateway.",
        ),
        ToolSpec(
            name="route_model_request",
            access_tier="read",
            requires_hitl=False,
            required_scope="evalops:route",
            description="Compute a deterministic tiered LLM route decision for a tenant.",
        ),
        ToolSpec(
            name="evaluate_ab_regression",
            access_tier="read",
            requires_hitl=False,
            required_scope="evalops:eval",
            description="Run deterministic Pareto A/B regression gating for candidate models.",
        ),
        ToolSpec(
            name="promote_routing_policy",
            access_tier="destructive",
            requires_hitl=True,
            required_scope="evalops:promote",
            description="Promote a new live TenantRoutingPolicy after HITL approval.",
        ),
    ]
    return {spec.name: spec for spec in specs}


def default_model_catalog() -> dict[str, ModelCandidateSpec]:
    """Default multi-tier model catalog for offline deterministic routing."""
    specs = [
        ModelCandidateSpec(
            model_id="gemini-3.5-flash-lite",
            provider="google",
            tier="fast",
            input_cost_per_1k_usd=Decimal("0.0001"),
            output_cost_per_1k_usd=Decimal("0.0004"),
            max_context_tokens=1_000_000,
        ),
        ModelCandidateSpec(
            model_id="gemini-3.5-flash",
            provider="google",
            tier="balanced",
            input_cost_per_1k_usd=Decimal("0.0003"),
            output_cost_per_1k_usd=Decimal("0.0012"),
            max_context_tokens=1_000_000,
        ),
        ModelCandidateSpec(
            model_id="gemini-3.6-flash",
            provider="google",
            tier="specialist",
            input_cost_per_1k_usd=Decimal("0.0010"),
            output_cost_per_1k_usd=Decimal("0.0030"),
            max_context_tokens=1_000_000,
        ),
    ]
    return {spec.model_id: spec for spec in specs}


def default_tenant_policies() -> dict[str, TenantRoutingPolicy]:
    """Default tenant routing policies for local development and tests."""
    return {
        "tenant_default": TenantRoutingPolicy(
            tenant_id="tenant_default",
            policy_version="v1",
            allowed_models=frozenset(
                {"gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash"}
            ),
            tier_defaults={
                "fast": "gemini-3.5-flash-lite",
                "balanced": "gemini-3.5-flash",
                "specialist": "gemini-3.6-flash",
            },
            daily_budget_usd=Decimal("25.00"),
        )
    }


class EvalGatePayload(StrictBaseModel):
    """Request body for POST /evals/gate."""

    baseline_samples: list[EvalSampleResult] = Field(min_length=1)
    candidate_samples: list[EvalSampleResult] = Field(min_length=1)


class PolicyPromotionPayload(StrictBaseModel):
    """Request body for POST /policies/promote."""

    run_id: str = Field(min_length=1, max_length=64)
    rationale: str = Field(min_length=3, max_length=500)
    new_policy: TenantRoutingPolicy
    checkpoint_id: str | None = Field(default=None, pattern=r"^chk_[a-f0-9]{24}$")


class HITLResolvePayload(StrictBaseModel):
    """Request body for POST /hitl/{checkpoint_id}/resolve."""

    approve: bool
    review_note: str = Field(default="", max_length=300)


@dataclass
class ControlPlaneState:
    """In-process container holding all initialized control-plane components."""

    config: RouterConfig
    jwt_verifier: JWTAuthVerifier
    audit_logger: HashChainedAuditLogger
    hitl_store: HITLCheckpointStore
    gatekeeper: ToolGatekeeper
    ingestor: TelemetrySpanIngestor
    router: TieredModelRouter
    replay_adapter: ReplayExecutionAdapter


def _load_config_from_env() -> RouterConfig:
    raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
    adapter_raw = os.getenv("EXECUTION_ADAPTER", "dry_run_adapter").strip()
    adapter_mode: ExecutionAdapterMode = (
        "byok_http_adapter" if adapter_raw == "byok_http_adapter" else "dry_run_adapter"
    )
    return RouterConfig(
        router_audience=os.getenv("EVALOPS_AUDIENCE", "https://agent-evalops-router.local"),
        allowed_origins=origins,
        dry_run_mode=os.getenv("DRY_RUN_MODE", "false").lower() == "true",
        kill_switch_active=os.getenv("KILL_SWITCH_ACTIVE", "false").lower() == "true",
        execution_adapter=adapter_mode,
        hitl_ttl_seconds=int(os.getenv("HITL_TTL_SECONDS", "900")),
        max_payload_bytes=int(os.getenv("MAX_PAYLOAD_BYTES", "262144")),
        upstream_timeout_seconds=float(os.getenv("UPSTREAM_TIMEOUT_SECONDS", "15.0")),
        cf_account_id=os.getenv("CF_ACCOUNT_ID") or None,
        cf_gateway_id=os.getenv("CF_GATEWAY_ID") or None,
    )


def create_app(
    *,
    config: RouterConfig | None = None,
    db_path: str | Path | None = None,
    jwt_secret: str | None = None,
    audit_hmac_key: str | None = None,
    models: dict[str, ModelCandidateSpec] | None = None,
    policies: dict[str, TenantRoutingPolicy] | None = None,
) -> FastAPI:
    """Factory creating the zero-trust agent-evalops-router FastAPI application."""
    cfg = config or _load_config_from_env()
    resolved_db = Path(db_path or os.getenv("EVALOPS_DB_PATH", "data/evalops_router.db"))
    resolved_jwt = jwt_secret or os.getenv(
        "EVALOPS_JWT_SECRET",
        "local-dev-evalops-jwt-secret-32bytes!",
    )
    resolved_hmac = audit_hmac_key or os.getenv("AUDIT_HMAC_KEY") or None

    verifier = JWTAuthVerifier(
        secret_key=resolved_jwt,
        expected_audience=cfg.router_audience,
    )
    audit = HashChainedAuditLogger(resolved_db, hmac_key=resolved_hmac)
    hitl = HITLCheckpointStore(resolved_db, default_ttl_seconds=cfg.hitl_ttl_seconds)
    gatekeeper = ToolGatekeeper(
        config=cfg,
        tool_registry=default_tool_registry(),
        audit_logger=audit,
        hitl_store=hitl,
    )
    ingestor = TelemetrySpanIngestor(
        audit_logger=audit,
        output_scanner=InboundToolOutputScanner(),
    )
    router = TieredModelRouter(
        models=models or default_model_catalog(),
        policies=policies or default_tenant_policies(),
        audit_logger=audit,
    )

    adapter: ReplayExecutionAdapter
    cf_token = os.getenv("CF_AIG_TOKEN", "")
    if (
        cfg.execution_adapter == "byok_http_adapter"
        and cfg.cf_account_id
        and cfg.cf_gateway_id
        and cf_token
    ):
        adapter = CloudflareBYOKReplayAdapter(
            account_id=cfg.cf_account_id,
            gateway_id=cfg.cf_gateway_id,
            secret_context=SecretContext(
                service_name="cf_ai_gateway",
                api_token=SecretStr(cf_token),
            ),
            timeout_seconds=cfg.upstream_timeout_seconds,
        )
    else:
        adapter = DryRunReplayAdapter()

    state = ControlPlaneState(
        config=cfg,
        jwt_verifier=verifier,
        audit_logger=audit,
        hitl_store=hitl,
        gatekeeper=gatekeeper,
        ingestor=ingestor,
        router=router,
        replay_adapter=adapter,
    )

    app = FastAPI(title="agent-evalops-router", version=cfg.api_version)
    app.state.control_plane = state

    @app.middleware("http")
    async def perimeter_guard(request: Request, call_next: Any) -> Any:
        origin = request.headers.get("origin")
        if origin is not None:
            try:
                validate_header_value("Origin", origin)
            except HeaderInjectionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if origin not in cfg.allowed_origins:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Origin not in allowlist.",
                )

        content_length = request.headers.get("content-length")
        if content_length is not None and content_length.isdigit():
            if int(content_length) > cfg.max_payload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Payload exceeds max_payload_bytes limit.",
                )

        return await call_next(request)

    def get_caller(authorization: str | None = Header(default=None)) -> CallerClaims:
        try:
            return state.jwt_verifier.verify_authorization_header(authorization)
        except HeaderInjectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": cfg.api_version,
            "dry_run_mode": cfg.dry_run_mode,
            "kill_switch_active": cfg.kill_switch_active,
            "execution_adapter": state.replay_adapter.adapter_name,
            "hmac_keyed_audit": state.audit_logger.hash_algorithm == "HMAC-SHA256",
        }

    @app.get("/audit/anchor")
    def audit_anchor() -> dict[str, Any]:
        return state.audit_logger.get_anchor().model_dump()

    @app.get("/metrics/summary")
    def metrics_summary(claims: CallerClaims = Depends(get_caller)) -> dict[str, Any]:  # noqa: B008
        spans = state.ingestor.list_spans(tenant_id=claims.tenant_id)
        total_spans = len(spans)
        total_spend = state.ingestor.tenant_spend_usd(claims.tenant_id)
        avg_latency = (
            round(sum(s.latency_ms for s in spans) / total_spans, 2) if total_spans else 0.0
        )
        resolved_count = sum(1 for s in spans if s.resolved)
        pass_rate = round(resolved_count / total_spans, 4) if total_spans else 0.0
        return {
            "tenant_id": claims.tenant_id,
            "total_spans": total_spans,
            "resolved_spans": resolved_count,
            "pass_rate": pass_rate,
            "avg_latency_ms": avg_latency,
            "total_spend_usd": str(total_spend.quantize(Decimal("0.000001"))),
        }

    @app.post("/telemetry/spans")
    def ingest_span(
        payload: dict[str, Any],
        claims: CallerClaims = Depends(get_caller),  # noqa: B008
    ) -> dict[str, Any]:
        try:
            enforce_scope(claims, "evalops:ingest")
        except ScopeDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        try:
            span, scan = state.ingestor.ingest_otel_attributes(payload, actor_sub=claims.sub)
        except (KeyError, ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if span.tenant_id != claims.tenant_id:
            raise HTTPException(status_code=403, detail="Cross-tenant span ingestion denied.")

        if not scan.quarantined:
            state.router.record_tenant_spend(span.tenant_id, Decimal(str(span.cost_usd)))

        return {
            "ingested": not scan.quarantined,
            "quarantined": scan.quarantined,
            "matched_rules": scan.matched_rules,
            "run_id": span.run_id,
        }

    @app.post("/route")
    def route_request(
        req: RouteRequest,
        claims: CallerClaims = Depends(get_caller),  # noqa: B008
    ) -> dict[str, Any]:
        try:
            enforce_scope(claims, "evalops:route")
        except ScopeDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        if req.tenant_id != claims.tenant_id:
            raise HTTPException(status_code=403, detail="Cross-tenant routing denied.")

        try:
            decision = state.router.route(req, actor_sub=claims.sub)
        except RoutingPolicyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return decision.model_dump()

    @app.post("/evals/gate")
    def evaluate_gate(
        body: EvalGatePayload,
        claims: CallerClaims = Depends(get_caller),  # noqa: B008
    ) -> dict[str, Any]:
        try:
            enforce_scope(claims, "evalops:eval")
        except ScopeDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        try:
            policy = state.router.get_tenant_policy(claims.tenant_id)
            result = RegressionGateEvaluator.evaluate(
                baseline_samples=body.baseline_samples,
                candidate_samples=body.candidate_samples,
                policy=policy,
            )
        except (RoutingPolicyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result.model_dump(mode="json")

    @app.post("/policies/promote")
    def promote_policy(
        body: PolicyPromotionPayload,
        claims: CallerClaims = Depends(get_caller),  # noqa: B008
    ) -> dict[str, Any]:
        if body.new_policy.tenant_id != claims.tenant_id:
            raise HTTPException(status_code=403, detail="Cross-tenant policy promotion denied.")

        policy_args = body.new_policy.model_dump(mode="json")
        if body.checkpoint_id is not None:
            try:
                chk = state.hitl_store.consume_for_execution(
                    checkpoint_id=body.checkpoint_id,
                    caller=claims,
                    arguments=policy_args,
                )
            except CheckpointNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except CheckpointPermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except CheckpointExpiredError as exc:
                raise HTTPException(status_code=410, detail=str(exc)) from exc
            except (CheckpointConflictError, CheckpointTamperError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

            promoted = state.router.promote_policy(
                body.new_policy,
                actor_sub=claims.sub,
                run_id=body.run_id,
            )
            return {
                "status": "promoted",
                "checkpoint_id": chk.checkpoint_id,
                "policy_version": promoted.policy_version,
            }

        agent_policy = AgentRuntimePolicy(
            agent_id="policy_promoter",
            read_only=claims.role == "viewer",
            allowed_tools=frozenset({"promote_routing_policy"}),
        )
        gate_result = state.gatekeeper.evaluate(
            req=ToolCallRequest(
                run_id=body.run_id,
                step_index=1,
                agent_id="policy_promoter",
                requester_id=claims.sub,
                tool_name="promote_routing_policy",
                arguments=policy_args,
                rationale=body.rationale,
            ),
            claims=claims,
            agent_policy=agent_policy,
        )
        if gate_result.decision == "deny":
            raise HTTPException(status_code=403, detail=gate_result.reason)
        return {
            "status": "pending_approval",
            "checkpoint_id": gate_result.staging_id,
            "policy_rule": gate_result.policy_rule,
        }

    @app.post("/hitl/{checkpoint_id}/resolve")
    def resolve_hitl(
        checkpoint_id: str,
        body: HITLResolvePayload,
        claims: CallerClaims = Depends(get_caller),  # noqa: B008
    ) -> dict[str, Any]:
        try:
            chk = state.hitl_store.resolve(
                checkpoint_id=checkpoint_id,
                reviewer=claims,
                approve=body.approve,
                review_note=body.review_note,
            )
        except CheckpointNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except CheckpointPermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except CheckpointExpiredError as exc:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
        except CheckpointConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        state.audit_logger.append(
            run_id=chk.run_id,
            tenant_id=chk.tenant_id,
            agent_id=chk.agent_id,
            actor_sub=claims.sub,
            event_type="HITL_RESOLVED",
            payload={
                "checkpoint_id": chk.checkpoint_id,
                "status": chk.status,
                "review_note": body.review_note,
            },
        )
        return chk.model_dump()

    return app
