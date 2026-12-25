"""Deterministic tiered LLM router, TelemetrySpan ingestor, economics & A/B gates."""

from __future__ import annotations

import math
import threading
from decimal import Decimal
from typing import Any

from agent_evalops_router.audit_logger import HashChainedAuditLogger
from agent_evalops_router.contracts import (
    ABRegressionGateResult,
    EvalMetricsSummary,
    EvalSampleResult,
    ModelCandidateSpec,
    ModelTier,
    RouteDecision,
    RouteRequest,
    SanitizedToolOutput,
    TelemetrySpan,
    TenantRoutingPolicy,
)
from agent_evalops_router.security import InboundToolOutputScanner

TIER_ORDER: tuple[ModelTier, ...] = ("fast", "balanced", "specialist")


class RoutingPolicyError(Exception):
    """Raised when no compliant model candidate is available for a route request."""


class TelemetrySpanIngestor:
    """Ingests mcp-zero-trust-gateway TelemetrySpans with strict schema & injection checks."""

    def __init__(
        self,
        *,
        audit_logger: HashChainedAuditLogger,
        output_scanner: InboundToolOutputScanner | None = None,
    ) -> None:
        self.audit_logger = audit_logger
        self.output_scanner = output_scanner or InboundToolOutputScanner()
        self._lock = threading.Lock()
        self._spans: list[TelemetrySpan] = []

    def ingest_otel_attributes(
        self,
        attrs: dict[str, Any],
        *,
        actor_sub: str = "mcp_gateway",
    ) -> tuple[TelemetrySpan, SanitizedToolOutput]:
        """Validate OTel span parity, scan for indirect injections, and store span."""
        span = TelemetrySpan.from_otel_attributes(attrs)
        scan_result = self.output_scanner.scan_and_sanitize(
            tool_name="ingest_telemetry_span",
            payload=span.to_otel_attributes(),
        )
        if scan_result.quarantined:
            self.audit_logger.append(
                run_id=span.run_id,
                tenant_id=span.tenant_id,
                agent_id=span.agent_id,
                actor_sub=actor_sub,
                event_type="TOOL_OUTPUT_QUARANTINED",
                payload={
                    "tool_name": span.tool_name,
                    "matched_rules": scan_result.matched_rules,
                },
            )
            return span, scan_result

        with self._lock:
            self._spans.append(span)

        self.audit_logger.append(
            run_id=span.run_id,
            tenant_id=span.tenant_id,
            agent_id=span.agent_id,
            actor_sub=actor_sub,
            event_type="TELEMETRY_SPAN_INGESTED",
            payload={
                "tool_name": span.tool_name,
                "server_id": span.server_id,
                "cost_usd": span.cost_usd,
                "tokens_used": span.tokens_used,
            },
        )
        return span, scan_result

    def list_spans(self, *, tenant_id: str | None = None) -> list[TelemetrySpan]:
        with self._lock:
            if tenant_id is None:
                return list(self._spans)
            return [s for s in self._spans if s.tenant_id == tenant_id]

    def tenant_spend_usd(self, tenant_id: str) -> Decimal:
        with self._lock:
            total = sum(
                (Decimal(str(s.cost_usd)) for s in self._spans if s.tenant_id == tenant_id),
                Decimal("0"),
            )
        return total


class TieredModelRouter:
    """Deterministic router enforcing sticky sessions, compliance exclusions & budget caps."""

    def __init__(
        self,
        *,
        models: dict[str, ModelCandidateSpec],
        policies: dict[str, TenantRoutingPolicy],
        audit_logger: HashChainedAuditLogger,
    ) -> None:
        self._lock = threading.Lock()
        self.models: dict[str, ModelCandidateSpec] = dict(models)
        self.policies: dict[str, TenantRoutingPolicy] = dict(policies)
        self._policy_history: dict[str, list[TenantRoutingPolicy]] = {
            tid: [pol] for tid, pol in policies.items()
        }
        self._session_pins: dict[tuple[str, str], str] = {}
        self._tenant_spend: dict[str, Decimal] = {}
        self._unhealthy_models: set[str] = set()
        self.audit_logger = audit_logger

    def mark_model_health(self, model_id: str, *, healthy: bool) -> None:
        with self._lock:
            if healthy:
                self._unhealthy_models.discard(model_id)
            else:
                self._unhealthy_models.add(model_id)

    def record_tenant_spend(self, tenant_id: str, cost_usd: Decimal) -> Decimal:
        with self._lock:
            updated = self._tenant_spend.get(tenant_id, Decimal("0")) + cost_usd
            self._tenant_spend[tenant_id] = updated
            return updated

    def get_tenant_policy(self, tenant_id: str) -> TenantRoutingPolicy:
        with self._lock:
            if tenant_id not in self.policies:
                raise RoutingPolicyError(f"No routing policy registered for tenant '{tenant_id}'.")
            return self.policies[tenant_id]

    def promote_policy(
        self,
        new_policy: TenantRoutingPolicy,
        *,
        actor_sub: str,
        run_id: str,
    ) -> TenantRoutingPolicy:
        """Atomically promote a new tenant routing policy and retain rollback history."""
        with self._lock:
            history = self._policy_history.setdefault(new_policy.tenant_id, [])
            history.append(new_policy)
            self.policies[new_policy.tenant_id] = new_policy
        self.audit_logger.append(
            run_id=run_id,
            tenant_id=new_policy.tenant_id,
            agent_id="router_control_plane",
            actor_sub=actor_sub,
            event_type="ROUTING_POLICY_PROMOTED",
            payload={
                "policy_version": new_policy.policy_version,
                "effective_models": sorted(new_policy.effective_allowed_models()),
            },
        )
        return new_policy

    def rollback_policy(
        self,
        tenant_id: str,
        *,
        actor_sub: str,
        run_id: str,
    ) -> TenantRoutingPolicy:
        """Atomically roll back to the previous tenant routing policy."""
        with self._lock:
            history = self._policy_history.get(tenant_id, [])
            if len(history) < 2:
                raise RoutingPolicyError(
                    f"No previous policy version available to roll back for '{tenant_id}'."
                )
            history.pop()
            previous = history[-1]
            self.policies[tenant_id] = previous
        self.audit_logger.append(
            run_id=run_id,
            tenant_id=tenant_id,
            agent_id="router_control_plane",
            actor_sub=actor_sub,
            event_type="ROUTING_POLICY_ROLLED_BACK",
            payload={"restored_policy_version": previous.policy_version},
        )
        return previous

    def _estimate_cost(self, spec: ModelCandidateSpec, req: RouteRequest) -> Decimal:
        in_cost = (Decimal(req.estimated_input_tokens) / Decimal("1000")) * (
            spec.input_cost_per_1k_usd
        )
        out_cost = (Decimal(req.estimated_output_tokens) / Decimal("1000")) * (
            spec.output_cost_per_1k_usd
        )
        return in_cost + out_cost

    def _target_tier(self, req: RouteRequest) -> ModelTier:
        if req.preferred_tier is not None:
            return req.preferred_tier
        if req.requires_reasoning or req.task_complexity >= 0.75:
            return "specialist"
        if req.task_complexity >= 0.35:
            return "balanced"
        return "fast"

    def route(self, req: RouteRequest, *, actor_sub: str = "router") -> RouteDecision:
        """Select a compliant model deterministically with sticky pins, failover & budget caps."""
        with self._lock:
            if req.tenant_id not in self.policies:
                raise RoutingPolicyError(
                    f"No routing policy registered for tenant '{req.tenant_id}'."
                )
            policy = self.policies[req.tenant_id]
            effective_allowed = policy.effective_allowed_models()
            current_spend = self._tenant_spend.get(req.tenant_id, Decimal("0"))
            target_tier = self._target_tier(req)
            downgraded_for_budget = False
            sticky_preserved = False

            if current_spend >= policy.daily_budget_usd and target_tier != "fast":
                target_tier = "fast"
                downgraded_for_budget = True

            eligible_specs: list[ModelCandidateSpec] = [
                spec
                for mid, spec in self.models.items()
                if mid in effective_allowed
                and spec.enabled
                and mid not in self._unhealthy_models
                and (req.estimated_input_tokens + req.estimated_output_tokens)
                <= spec.max_context_tokens
            ]
            if not eligible_specs:
                raise RoutingPolicyError(
                    f"No healthy compliant models available for tenant '{req.tenant_id}'."
                )

            selected: ModelCandidateSpec | None = None
            pin_key = (req.tenant_id, req.session_id) if req.session_id else None
            if (
                pin_key is not None
                and policy.sticky_session_enabled
                and not downgraded_for_budget
                and pin_key in self._session_pins
            ):
                pinned_id = self._session_pins[pin_key]
                pinned_spec = next((s for s in eligible_specs if s.model_id == pinned_id), None)
                if pinned_spec is not None and (
                    TIER_ORDER.index(pinned_spec.tier) >= TIER_ORDER.index(target_tier)
                ):
                    selected = pinned_spec
                    sticky_preserved = True

            if selected is None:
                default_for_tier = policy.tier_defaults.get(target_tier)
                if default_for_tier:
                    selected = next(
                        (s for s in eligible_specs if s.model_id == default_for_tier),
                        None,
                    )

            if selected is None:
                tier_idx = TIER_ORDER.index(target_tier)
                sorted_candidates = sorted(
                    eligible_specs,
                    key=lambda s: (
                        abs(TIER_ORDER.index(s.tier) - tier_idx),
                        s.input_cost_per_1k_usd + s.output_cost_per_1k_usd,
                        s.model_id,
                    ),
                )
                selected = sorted_candidates[0]

            if pin_key is not None and policy.sticky_session_enabled:
                self._session_pins[pin_key] = selected.model_id

            fallbacks = [
                s.model_id
                for s in sorted(
                    eligible_specs,
                    key=lambda s: (
                        s.input_cost_per_1k_usd + s.output_cost_per_1k_usd,
                        s.model_id,
                    ),
                )
                if s.model_id != selected.model_id
            ]
            est_cost = float(self._estimate_cost(selected, req))

        reason_parts = [f"tier={selected.tier}"]
        if sticky_preserved:
            reason_parts.append("sticky_session_pin_preserved")
        if downgraded_for_budget:
            reason_parts.append("downgraded_daily_budget_exhausted")
            self.audit_logger.append(
                run_id=req.run_id,
                tenant_id=req.tenant_id,
                agent_id="tiered_model_router",
                actor_sub=actor_sub,
                event_type="BUDGET_CAP_DOWNGRADE",
                payload={
                    "selected_model_id": selected.model_id,
                    "current_spend_usd": str(current_spend),
                    "daily_budget_usd": str(policy.daily_budget_usd),
                },
            )

        return RouteDecision(
            run_id=req.run_id,
            session_id=req.session_id,
            tenant_id=req.tenant_id,
            selected_model_id=selected.model_id,
            selected_tier=selected.tier,
            fallback_chain=fallbacks,
            sticky_pin_preserved=sticky_preserved,
            downgraded_for_budget=downgraded_for_budget,
            estimated_cost_usd=round(est_cost, 6),
            reason=", ".join(reason_parts),
            policy_version=policy.policy_version,
        )


class EvalMetricsCalculator:
    """Deterministic calculator for cost-per-resolved-task, pass rate, and p95 latency."""

    @staticmethod
    def summarize(samples: list[EvalSampleResult]) -> EvalMetricsSummary:
        if not samples:
            raise ValueError("Cannot summarize an empty list of EvalSampleResult.")
        model_id = samples[0].model_id
        if any(s.model_id != model_id for s in samples):
            raise ValueError("All samples in summarize() must belong to the same model_id.")

        total = len(samples)
        resolved_count = sum(1 for s in samples if s.resolved)
        pass_rate = round(resolved_count / total, 4)
        avg_quality = round(sum(s.quality_score for s in samples) / total, 4)

        sorted_latencies = sorted(s.latency_ms for s in samples)
        p95_idx = max(0, math.ceil(0.95 * total) - 1)
        p95_latency = round(sorted_latencies[p95_idx], 2)

        total_cost = sum((s.cost_usd for s in samples), Decimal("0"))
        cost_per_resolved: Decimal | None = None
        if resolved_count > 0:
            cost_per_resolved = (total_cost / Decimal(resolved_count)).quantize(
                Decimal("0.000001")
            )

        return EvalMetricsSummary(
            model_id=model_id,
            total_samples=total,
            resolved_count=resolved_count,
            pass_rate=pass_rate,
            avg_quality_score=avg_quality,
            p95_latency_ms=p95_latency,
            total_cost_usd=total_cost.quantize(Decimal("0.000001")),
            cost_per_resolved_task_usd=cost_per_resolved,
        )


class RegressionGateEvaluator:
    """Deterministic Pareto A/B regression gate blocking unsafe model/prompt promotions."""

    @staticmethod
    def evaluate(
        *,
        baseline_samples: list[EvalSampleResult],
        candidate_samples: list[EvalSampleResult],
        policy: TenantRoutingPolicy,
    ) -> ABRegressionGateResult:
        baseline = EvalMetricsCalculator.summarize(baseline_samples)
        candidate = EvalMetricsCalculator.summarize(candidate_samples)

        blocking_reasons: list[str] = []
        sample_size = min(baseline.total_samples, candidate.total_samples)
        if sample_size < policy.min_ab_sample_size:
            blocking_reasons.append(
                f"INSUFFICIENT_SAMPLE_SIZE: got {sample_size}, "
                f"requires >= {policy.min_ab_sample_size}."
            )

        pass_rate_delta = round(candidate.pass_rate - baseline.pass_rate, 4)
        if baseline.avg_quality_score > 0:
            quality_delta_pct = round(
                ((candidate.avg_quality_score - baseline.avg_quality_score)
                 / baseline.avg_quality_score)
                * 100.0,
                2,
            )
        else:
            quality_delta_pct = 0.0

        if quality_delta_pct < -policy.max_quality_drop_pct:
            blocking_reasons.append(
                f"QUALITY_REGRESSION: {quality_delta_pct}% exceeds "
                f"-{policy.max_quality_drop_pct}% limit."
            )

        if baseline.cost_per_resolved_task_usd is None or (
            candidate.cost_per_resolved_task_usd is None
        ):
            cost_delta_pct = 100.0
            blocking_reasons.append("ZERO_RESOLVED_TASKS: cannot compute cost-per-resolved-task.")
        elif baseline.cost_per_resolved_task_usd > Decimal("0"):
            cost_delta_pct = round(
                float(
                    (candidate.cost_per_resolved_task_usd - baseline.cost_per_resolved_task_usd)
                    / baseline.cost_per_resolved_task_usd
                )
                * 100.0,
                2,
            )
            if cost_delta_pct > policy.max_cost_increase_pct:
                blocking_reasons.append(
                    f"COST_REGRESSION: +{cost_delta_pct}% exceeds "
                    f"+{policy.max_cost_increase_pct}% limit."
                )
        else:
            cost_delta_pct = 0.0

        if baseline.p95_latency_ms > 0:
            p95_delta_pct = round(
                ((candidate.p95_latency_ms - baseline.p95_latency_ms) / baseline.p95_latency_ms)
                * 100.0,
                2,
            )
            if p95_delta_pct > policy.max_latency_increase_pct:
                blocking_reasons.append(
                    f"LATENCY_REGRESSION: +{p95_delta_pct}% exceeds "
                    f"+{policy.max_latency_increase_pct}% limit."
                )
        else:
            p95_delta_pct = 0.0

        return ABRegressionGateResult(
            candidate_model_id=candidate.model_id,
            baseline_model_id=baseline.model_id,
            approved_for_promotion=len(blocking_reasons) == 0,
            blocking_reasons=blocking_reasons,
            sample_size=sample_size,
            pass_rate_delta=pass_rate_delta,
            quality_delta_pct=quality_delta_pct,
            cost_delta_pct=cost_delta_pct,
            p95_latency_delta_pct=p95_delta_pct,
            candidate_metrics=candidate,
            baseline_metrics=baseline,
        )
