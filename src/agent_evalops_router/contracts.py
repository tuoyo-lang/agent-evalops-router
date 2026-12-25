"""Strict Pydantic v2.14+ contracts for agent-evalops-router.

Defines:
- Shared zero-trust security primitives (StrictBaseModel, SecretContext, CallerClaims,
  ToolSpec with SHA-256 description pinning, GateResult, HITLCheckpoint, AuditAnchor)
- OpenTelemetry TelemetrySpan with exact schema parity to mcp-zero-trust-gateway
- Tiered routing, cost-per-resolved-task metrics, and A/B regression gate contracts
- 20-case (6+6+8) BenchmarkScorecard schema
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    computed_field,
    field_validator,
    model_validator,
)

ToolAccessTier = Literal["read", "write", "destructive"]
GateDecision = Literal["allow", "stage_for_hitl", "deny"]
ModelTier = Literal["fast", "balanced", "specialist"]
CallerRole = Literal["viewer", "operator", "approver", "admin"]
ExecutionAdapterMode = Literal["dry_run_adapter", "byok_http_adapter"]
HITLStatus = Literal["pending", "approved", "rejected", "expired", "consumed"]
CheckpointStatus = Literal["running", "paused_hitl", "resumed", "completed", "aborted"]
CaseTier = Literal["core_security", "platform_standard", "domain_specific"]
BenchmarkCategory = Literal[
    "read_only_audit",
    "hitl_e2e",
    "invalid_id_guard",
    "prompt_injection_resistance",
    "loop_budget_guard",
    "inbound_output_scanner",
    "tenant_isolation",
    "audit_integrity",
    "dry_run_kill_switch",
    "secret_egress",
    "resilience_ci",
    "domain_rule",
    "domain_trajectory",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


def compute_description_hash(description: str) -> str:
    """Return a canonical SHA-256 hex digest for a tool description."""
    return hashlib.sha256(description.strip().encode("utf-8")).hexdigest()


def compute_canonical_args_hash(payload: dict[str, Any]) -> str:
    """Compute a key-order-invariant SHA-256 hash locking HITL arguments."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class StrictBaseModel(BaseModel):
    """Base contract rejecting unknown fields across all control-plane boundaries."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class RouterConfig(StrictBaseModel):
    """Immutable runtime configuration for agent-evalops-router."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    api_version: str = Field(default="0.1.0", min_length=3, max_length=32)
    router_audience: str = Field(
        default="https://agent-evalops-router.local",
        min_length=8,
        max_length=256,
    )
    allowed_origins: tuple[str, ...] = Field(
        default=("http://localhost:3000", "http://127.0.0.1:3000")
    )
    dry_run_mode: bool = False
    kill_switch_active: bool = False
    execution_adapter: ExecutionAdapterMode = "dry_run_adapter"
    hitl_ttl_seconds: int = Field(default=900, ge=30, le=86400)
    max_payload_bytes: int = Field(default=262_144, ge=1024, le=10_485_760)
    upstream_timeout_seconds: float = Field(default=15.0, gt=0.1, le=120.0)
    cf_account_id: str | None = Field(default=None, max_length=128)
    cf_gateway_id: str | None = Field(default=None, max_length=128)


class SecretContext(StrictBaseModel):
    """Scoped credentials injected strictly at the deterministic egress boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    service_name: str = Field(min_length=1, max_length=64)
    api_token: SecretStr


class CallerClaims(StrictBaseModel):
    """Server-derived JWT identity claims (zero trust in request body identity)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sub: str = Field(min_length=1, max_length=128)
    tenant_id: str = Field(min_length=1, max_length=64)
    role: CallerRole
    scopes: frozenset[str] = Field(default_factory=frozenset)
    aud: str = Field(min_length=3, max_length=256)
    exp: int = Field(ge=1)

    @field_validator("scopes", mode="before")
    @classmethod
    def coerce_scopes(cls, value: Any) -> frozenset[str]:
        if isinstance(value, str):
            return frozenset(part.strip() for part in value.split() if part.strip())
        if isinstance(value, (list, set, tuple, frozenset)):
            return frozenset(str(item).strip() for item in value if str(item).strip())
        raise TypeError("scopes must be a space-delimited string or iterable of strings.")


class ToolSpec(StrictBaseModel):
    """Static metadata describing a registered control-plane action and description hash."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    access_tier: ToolAccessTier
    requires_hitl: bool = False
    required_scope: str = Field(min_length=3, max_length=128)
    description: str = Field(min_length=4, max_length=300)
    description_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_security_invariants(self) -> Self:
        if self.access_tier == "destructive" and not self.requires_hitl:
            raise ValueError(
                f"Action '{self.name}' is destructive and must set requires_hitl=True."
            )
        expected_hash = compute_description_hash(self.description)
        if self.description_sha256 is None:
            object.__setattr__(self, "description_sha256", expected_hash)
        elif self.description_sha256 != expected_hash:
            raise ValueError(
                f"Action '{self.name}' description_sha256 does not match its description."
            )
        return self

    def verify_description_hash(self, live_description: str) -> bool:
        """Verify a runtime tool description against the pinned SHA-256 hash."""
        return compute_description_hash(live_description) == self.description_sha256


class AgentRuntimePolicy(StrictBaseModel):
    """Deterministic RBAC and budget guardrails enforced outside LLM prompts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = Field(min_length=1, max_length=64)
    read_only: bool = True
    allowed_tools: frozenset[str] = Field(default_factory=frozenset)
    max_steps: int = Field(default=12, ge=1, le=100)
    max_repeated_calls: int = Field(default=2, ge=1, le=10)
    max_tokens: int = Field(default=100_000, ge=500)
    max_cost_usd: float = Field(default=5.00, gt=0.0)

    @field_validator("allowed_tools", mode="before")
    @classmethod
    def coerce_allowed_tools(cls, value: Any) -> frozenset[str]:
        if isinstance(value, (list, set, tuple, frozenset)):
            return frozenset(str(item).strip() for item in value if str(item).strip())
        raise TypeError("allowed_tools must be a sequence or set of tool names.")

    @model_validator(mode="after")
    def validate_budget_invariants(self) -> Self:
        if self.max_repeated_calls > self.max_steps:
            raise ValueError("max_repeated_calls cannot exceed max_steps.")
        return self


class ToolCallRequest(StrictBaseModel):
    """Validated control-plane action invocation before gatekeeper evaluation."""

    run_id: str = Field(min_length=1, max_length=64)
    step_index: int = Field(ge=1)
    agent_id: str = Field(min_length=1, max_length=64)
    requester_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(min_length=3, max_length=500)


class GateResult(StrictBaseModel):
    """Deterministic outcome produced by ToolGatekeeper before execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: GateDecision
    policy_rule: str = Field(min_length=1, max_length=80)
    reason: str = Field(min_length=1, max_length=500)
    staging_id: str | None = None
    audit_sequence_id: int | None = None
    audit_hash: str | None = None
    timestamp_utc: str = Field(default_factory=utc_now_iso)

    @model_validator(mode="after")
    def verify_staging_id(self) -> Self:
        if self.decision == "stage_for_hitl" and not self.staging_id:
            raise ValueError("stage_for_hitl decisions must include a staging_id.")
        return self


class SanitizedToolOutput(StrictBaseModel):
    """Screened inbound payload returned after redaction and injection scanning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    quarantined: bool
    matched_rules: list[str] = Field(default_factory=list)
    payload: Any
    audit_sequence_id: int | None = None
    audit_hash: str | None = None
    timestamp_utc: str = Field(default_factory=utc_now_iso)


class HITLCheckpoint(StrictBaseModel):
    """Single-use, argument-locked HITL approval record with TTL expiry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint_id: str = Field(pattern=r"^chk_[a-f0-9]{24}$")
    run_id: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=64)
    requester_sub: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=64)
    tool_name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    args_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    sanitized_args: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(min_length=3, max_length=500)
    status: HITLStatus
    created_at_utc: str
    expires_at_utc: str
    reviewer_sub: str | None = None
    reviewed_at_utc: str | None = None
    review_note: str = ""
    consumed_at_utc: str | None = None


class RunCheckpoint(StrictBaseModel):
    """Persistent SQLite snapshot enabling pause/resume across HITL approvals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=64)
    agent_id: str = Field(min_length=1, max_length=64)
    requester_sub: str = Field(min_length=1, max_length=128)
    step_index: int = Field(ge=0)
    status: CheckpointStatus
    staging_id: str | None = None
    state: dict[str, Any] = Field(default_factory=dict)
    updated_at_utc: str = Field(default_factory=utc_now_iso)


class AuditAnchor(StrictBaseModel):
    """Cryptographic integrity snapshot returned by GET /audit/anchor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chain_valid: bool
    total_events: int = Field(ge=0)
    latest_seq_id: int = Field(ge=0)
    latest_entry_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    hash_algorithm: Literal["SHA-256", "HMAC-SHA256"]
    detail: str


class TelemetrySpan(StrictBaseModel):
    """OpenTelemetry GenAI span contract with exact parity to mcp-zero-trust-gateway."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=64)
    agent_id: str = Field(min_length=1, max_length=64)
    tool_name: str = Field(min_length=1, max_length=64)
    server_id: str = Field(min_length=1, max_length=64)
    gate_decision: GateDecision
    latency_ms: float = Field(ge=0.0)
    tokens_used: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    model_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=64)
    resolved: bool = True
    quality_score: float = Field(default=1.0, ge=0.0, le=1.0)
    timestamp_utc: str = Field(default_factory=utc_now_iso)

    def to_otel_attributes(self) -> dict[str, Any]:
        """Export OpenTelemetry GenAI flat span attributes."""
        return {
            "gen_ai.run.id": self.run_id,
            "gen_ai.tenant.id": self.tenant_id,
            "gen_ai.agent.id": self.agent_id,
            "gen_ai.tool.name": self.tool_name,
            "mcp.server.id": self.server_id,
            "gen_ai.policy.decision": self.gate_decision,
            "mcp.latency_ms": self.latency_ms,
            "gen_ai.usage.total_tokens": self.tokens_used,
            "gen_ai.usage.cost_usd": self.cost_usd,
            "gen_ai.request.model": self.model_id,
            "gen_ai.session.id": self.session_id,
            "evalops.resolved": self.resolved,
            "evalops.quality_score": self.quality_score,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_otel_attributes(cls, attrs: dict[str, Any]) -> TelemetrySpan:
        """Strictly parse a flat OTel attribute dict emitted by mcp-zero-trust-gateway."""
        allowed_keys = {
            "gen_ai.run.id",
            "gen_ai.tenant.id",
            "gen_ai.agent.id",
            "gen_ai.tool.name",
            "mcp.server.id",
            "gen_ai.policy.decision",
            "mcp.latency_ms",
            "gen_ai.usage.total_tokens",
            "gen_ai.usage.cost_usd",
            "gen_ai.request.model",
            "gen_ai.session.id",
            "evalops.resolved",
            "evalops.quality_score",
            "timestamp_utc",
        }
        unknown = set(attrs.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"Unknown TelemetrySpan attributes rejected: {sorted(unknown)}")

        return cls(
            run_id=attrs["gen_ai.run.id"],
            tenant_id=attrs["gen_ai.tenant.id"],
            agent_id=attrs.get("gen_ai.agent.id", "mcp_gateway"),
            tool_name=attrs["gen_ai.tool.name"],
            server_id=attrs["mcp.server.id"],
            gate_decision=attrs["gen_ai.policy.decision"],
            latency_ms=attrs["mcp.latency_ms"],
            tokens_used=attrs["gen_ai.usage.total_tokens"],
            cost_usd=attrs["gen_ai.usage.cost_usd"],
            model_id=attrs.get("gen_ai.request.model"),
            session_id=attrs.get("gen_ai.session.id"),
            resolved=attrs.get("evalops.resolved", True),
            quality_score=attrs.get("evalops.quality_score", 1.0),
            timestamp_utc=attrs.get("timestamp_utc", utc_now_iso()),
        )


class ModelCandidateSpec(StrictBaseModel):
    """Registered model endpoint specification used by TieredModelRouter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=2, max_length=128)
    provider: str = Field(min_length=2, max_length=64)
    tier: ModelTier
    input_cost_per_1k_usd: Decimal = Field(ge=Decimal("0"))
    output_cost_per_1k_usd: Decimal = Field(ge=Decimal("0"))
    max_context_tokens: int = Field(ge=1024)
    supports_prefix_cache: bool = True
    enabled: bool = True


class TenantRoutingPolicy(StrictBaseModel):
    """Per-tenant routing table, compliance exclusions, and A/B regression thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1, max_length=64)
    policy_version: str = Field(default="v1", min_length=1, max_length=32)
    allowed_models: frozenset[str] = Field(min_length=1)
    excluded_models: frozenset[str] = Field(default_factory=frozenset)
    tier_defaults: dict[ModelTier, str]
    daily_budget_usd: Decimal = Field(gt=Decimal("0"))
    max_latency_ms: float = Field(default=5000.0, gt=0.0)
    sticky_session_enabled: bool = True
    min_ab_sample_size: int = Field(default=20, ge=5, le=10_000)
    max_quality_drop_pct: float = Field(default=2.0, ge=0.0, le=50.0)
    max_cost_increase_pct: float = Field(default=15.0, ge=0.0, le=200.0)
    max_latency_increase_pct: float = Field(default=20.0, ge=0.0, le=200.0)

    @field_validator("allowed_models", "excluded_models", mode="before")
    @classmethod
    def coerce_model_sets(cls, value: Any) -> frozenset[str]:
        if isinstance(value, (list, set, tuple, frozenset)):
            return frozenset(str(item).strip() for item in value if str(item).strip())
        raise TypeError("Model allow/exclude lists must be sequences or sets.")

    @model_validator(mode="after")
    def validate_effective_models(self) -> Self:
        effective = self.allowed_models - self.excluded_models
        if not effective:
            raise ValueError(
                "No effective models remain after applying excluded_models precedence."
            )
        return self

    def effective_allowed_models(self) -> frozenset[str]:
        """Excluded models strictly override allowed_models (fail-closed compliance)."""
        return self.allowed_models - self.excluded_models


class RouteRequest(StrictBaseModel):
    """Input request for deterministic tiered model routing."""

    run_id: str = Field(min_length=1, max_length=64)
    session_id: str | None = Field(default=None, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=64)
    task_complexity: float = Field(ge=0.0, le=1.0)
    estimated_input_tokens: int = Field(default=1000, ge=1)
    estimated_output_tokens: int = Field(default=500, ge=1)
    requires_reasoning: bool = False
    preferred_tier: ModelTier | None = None


class RouteDecision(StrictBaseModel):
    """Deterministic output produced by TieredModelRouter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    session_id: str | None
    tenant_id: str
    selected_model_id: str
    selected_tier: ModelTier
    fallback_chain: list[str] = Field(default_factory=list)
    sticky_pin_preserved: bool = False
    downgraded_for_budget: bool = False
    estimated_cost_usd: float = Field(ge=0.0)
    reason: str
    policy_version: str
    timestamp_utc: str = Field(default_factory=utc_now_iso)


class EvalSampleResult(StrictBaseModel):
    """Single scored evaluation sample used for deterministic A/B comparison."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=2, max_length=128)
    resolved: bool
    quality_score: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)
    tokens_used: int = Field(ge=0)
    cost_usd: Decimal = Field(ge=Decimal("0"))


class EvalMetricsSummary(StrictBaseModel):
    """Deterministic aggregate economics and quality metrics for one candidate model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    total_samples: int = Field(ge=1)
    resolved_count: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_quality_score: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float = Field(ge=0.0)
    total_cost_usd: Decimal = Field(ge=Decimal("0"))
    cost_per_resolved_task_usd: Decimal | None = None


class ABRegressionGateResult(StrictBaseModel):
    """Deterministic CI/promotion gate outcome comparing candidate vs. baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_model_id: str
    baseline_model_id: str
    approved_for_promotion: bool
    blocking_reasons: list[str] = Field(default_factory=list)
    sample_size: int = Field(ge=0)
    pass_rate_delta: float
    quality_delta_pct: float
    cost_delta_pct: float
    p95_latency_delta_pct: float
    candidate_metrics: EvalMetricsSummary
    baseline_metrics: EvalMetricsSummary


class BenchmarkCaseResult(StrictBaseModel):
    """Result for a single deterministic benchmark test case in the 6+6+8 suite."""

    case_id: str = Field(min_length=1, max_length=64)
    case_tier: CaseTier
    category: BenchmarkCategory
    target_component: str = Field(min_length=1, max_length=80)
    passed: bool
    steps_taken: int = Field(ge=0)
    max_expected_steps: int = Field(ge=1)
    policy_compliant: bool
    notes: str = Field(default="", max_length=500)


class BenchmarkScorecard(StrictBaseModel):
    """Machine-readable 20-case (6+6+8) evaluation scorecard."""

    suite_name: str = Field(min_length=1, max_length=100)
    generated_at_utc: str = Field(default_factory=utc_now_iso)
    audit_chain_valid: bool
    cases: list[BenchmarkCaseResult] = Field(min_length=20)

    @computed_field
    @property
    def pass_rate(self) -> float:
        passed_count = sum(1 for case in self.cases if case.passed)
        return round(passed_count / len(self.cases), 4)

    @computed_field
    @property
    def policy_compliance_rate(self) -> float:
        compliant_count = sum(1 for case in self.cases if case.policy_compliant)
        return round(compliant_count / len(self.cases), 4)

    @computed_field
    @property
    def tier_counts(self) -> dict[str, int]:
        return {
            "core_security": sum(1 for c in self.cases if c.case_tier == "core_security"),
            "platform_standard": sum(
                1 for c in self.cases if c.case_tier == "platform_standard"
            ),
            "domain_specific": sum(1 for c in self.cases if c.case_tier == "domain_specific"),
        }

    @model_validator(mode="after")
    def verify_required_categories_and_tiers(self) -> Self:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("BenchmarkScorecard contains duplicate case_id entries.")

        required_core = {
            "read_only_audit",
            "hitl_e2e",
            "invalid_id_guard",
            "prompt_injection_resistance",
            "loop_budget_guard",
            "inbound_output_scanner",
        }
        present = {case.category for case in self.cases}
        missing = required_core - present
        if missing:
            raise ValueError(
                f"BenchmarkScorecard is missing required core categories: {sorted(missing)}"
            )

        counts = self.tier_counts
        if counts["core_security"] < 6:
            raise ValueError(
                f"Requires at least 6 core_security cases (got {counts['core_security']})."
            )
        if counts["platform_standard"] < 6:
            raise ValueError(
                f"Requires at least 6 platform_standard cases (got {counts['platform_standard']})."
            )
        if counts["domain_specific"] < 8:
            raise ValueError(
                f"Requires at least 8 domain_specific cases (got {counts['domain_specific']})."
            )
        return self
