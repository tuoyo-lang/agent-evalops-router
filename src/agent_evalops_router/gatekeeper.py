"""Deterministic ToolGatekeeper, RuntimeBudgetTracker, and BYOK replay adapters."""

from __future__ import annotations

import threading
from typing import Any, Protocol

import httpx

from agent_evalops_router.audit_logger import HashChainedAuditLogger
from agent_evalops_router.checkpoints import HITLCheckpointStore
from agent_evalops_router.contracts import (
    AgentRuntimePolicy,
    CallerClaims,
    GateResult,
    RouterConfig,
    SecretContext,
    ToolCallRequest,
    ToolSpec,
    compute_canonical_args_hash,
)
from agent_evalops_router.security import (
    ScopeDeniedError,
    StaticInjectionFirewall,
    enforce_scope,
)


class RuntimeBudgetTracker:
    """Deterministic step, repeated-call loop, token, and USD cost guard."""

    def __init__(self, policy: AgentRuntimePolicy) -> None:
        self.policy = policy
        self._lock = threading.Lock()
        self.steps_used = 0
        self.tokens_used = 0
        self.cost_usd = 0.0
        self._call_counts: dict[str, int] = {}

    def check_and_record_call(self, *, tool_name: str, arguments: dict[str, Any]) -> str | None:
        """Return a violation code if step or loop budgets are exceeded, else None."""
        sig = f"{tool_name}:{compute_canonical_args_hash(arguments)}"
        with self._lock:
            if self.steps_used >= self.policy.max_steps:
                return "MAX_STEPS_EXCEEDED"
            next_repeat = self._call_counts.get(sig, 0) + 1
            if next_repeat > self.policy.max_repeated_calls:
                return "REPEATED_CALL_LOOP"
            self.steps_used += 1
            self._call_counts[sig] = next_repeat
            return None

    def record_usage(self, *, tokens: int, cost_usd: float) -> str | None:
        with self._lock:
            self.tokens_used += tokens
            self.cost_usd += cost_usd
            if self.tokens_used > self.policy.max_tokens:
                return "MAX_TOKENS_EXCEEDED"
            if self.cost_usd > self.policy.max_cost_usd:
                return "MAX_COST_EXCEEDED"
            return None


class ToolGatekeeper:
    """Policy-outside-prompts gatekeeper enforcing RBAC, pinning, firewall, and HITL."""

    def __init__(
        self,
        *,
        config: RouterConfig,
        tool_registry: dict[str, ToolSpec],
        audit_logger: HashChainedAuditLogger,
        hitl_store: HITLCheckpointStore,
        firewall: StaticInjectionFirewall | None = None,
    ) -> None:
        self.config = config
        self.tool_registry = dict(tool_registry)
        self.audit_logger = audit_logger
        self.hitl_store = hitl_store
        self.firewall = firewall or StaticInjectionFirewall()

    def _deny(
        self,
        *,
        req: ToolCallRequest,
        claims: CallerClaims,
        policy_rule: str,
        reason: str,
        event_type: str = "TOOL_CALL_DENIED",
    ) -> GateResult:
        seq_id, entry_hash = self.audit_logger.append(
            run_id=req.run_id,
            tenant_id=claims.tenant_id,
            agent_id=req.agent_id,
            actor_sub=claims.sub,
            event_type=event_type,
            payload={
                "tool_name": req.tool_name,
                "policy_rule": policy_rule,
                "reason": reason,
            },
        )
        return GateResult(
            decision="deny",
            policy_rule=policy_rule,
            reason=reason,
            audit_sequence_id=seq_id,
            audit_hash=entry_hash,
        )

    def evaluate(
        self,
        *,
        req: ToolCallRequest,
        claims: CallerClaims,
        agent_policy: AgentRuntimePolicy,
        budget: RuntimeBudgetTracker | None = None,
        live_description: str | None = None,
    ) -> GateResult:
        """Evaluate a control-plane tool call deterministically before execution."""
        spec = self.tool_registry.get(req.tool_name)
        if spec is None:
            return self._deny(
                req=req,
                claims=claims,
                policy_rule="UNREGISTERED_TOOL",
                reason=f"Tool '{req.tool_name}' is not registered.",
            )

        if live_description is not None and not spec.verify_description_hash(live_description):
            return self._deny(
                req=req,
                claims=claims,
                policy_rule="TOOL_PIN_MISMATCH",
                reason=f"Tool '{req.tool_name}' description hash mismatch (possible rug pull).",
            )

        try:
            enforce_scope(claims, spec.required_scope)
        except ScopeDeniedError as exc:
            return self._deny(
                req=req,
                claims=claims,
                policy_rule="SCOPE_DENIED",
                reason=str(exc),
                event_type="TOOL_CALL_RBAC_DENIED",
            )

        if req.tool_name not in agent_policy.allowed_tools:
            return self._deny(
                req=req,
                claims=claims,
                policy_rule="AGENT_RBAC_DENIED",
                reason=f"Agent '{agent_policy.agent_id}' is not allowed to call '{req.tool_name}'.",
                event_type="TOOL_CALL_RBAC_DENIED",
            )

        if agent_policy.read_only and spec.access_tier in {"write", "destructive"}:
            return self._deny(
                req=req,
                claims=claims,
                policy_rule="READ_ONLY_BOUNDARY",
                reason=f"Read-only agent cannot invoke {spec.access_tier} tool '{req.tool_name}'.",
                event_type="TOOL_CALL_RBAC_DENIED",
            )

        if self.config.kill_switch_active and spec.access_tier in {"write", "destructive"}:
            return self._deny(
                req=req,
                claims=claims,
                policy_rule="EMERGENCY_KILL_SWITCH",
                reason="Emergency kill switch active: write/destructive actions halted.",
            )

        matched_rules = self.firewall.scan_payload(req.arguments)
        if matched_rules:
            return self._deny(
                req=req,
                claims=claims,
                policy_rule="STATIC_INJECTION_FIREWALL",
                reason=f"Blocked adversarial payload rules: {', '.join(matched_rules)}.",
            )

        if budget is not None:
            violation = budget.check_and_record_call(
                tool_name=req.tool_name,
                arguments=req.arguments,
            )
            if violation is not None:
                return self._deny(
                    req=req,
                    claims=claims,
                    policy_rule=violation,
                    reason=f"Deterministic runtime budget exceeded: {violation}.",
                )

        if self.config.dry_run_mode and spec.access_tier in {"write", "destructive"}:
            seq_id, entry_hash = self.audit_logger.append(
                run_id=req.run_id,
                tenant_id=claims.tenant_id,
                agent_id=req.agent_id,
                actor_sub=claims.sub,
                event_type="DRY_RUN_SIMULATED",
                payload={"tool_name": req.tool_name, "arguments": req.arguments},
            )
            return GateResult(
                decision="deny",
                policy_rule="DRY_RUN_SHADOW_MODE",
                reason="DRY_RUN_MODE active: write/destructive call simulated and blocked.",
                audit_sequence_id=seq_id,
                audit_hash=entry_hash,
            )

        if spec.requires_hitl:
            chk = self.hitl_store.stage(
                run_id=req.run_id,
                tenant_id=claims.tenant_id,
                requester_sub=claims.sub,
                agent_id=req.agent_id,
                tool_name=req.tool_name,
                arguments=req.arguments,
                rationale=req.rationale,
            )
            seq_id, entry_hash = self.audit_logger.append(
                run_id=req.run_id,
                tenant_id=claims.tenant_id,
                agent_id=req.agent_id,
                actor_sub=claims.sub,
                event_type="HITL_STAGED",
                payload={
                    "checkpoint_id": chk.checkpoint_id,
                    "tool_name": req.tool_name,
                    "args_sha256": chk.args_sha256,
                },
            )
            return GateResult(
                decision="stage_for_hitl",
                policy_rule="HITL_REQUIRED",
                reason=f"Staged '{req.tool_name}' for human approval ({chk.checkpoint_id}).",
                staging_id=chk.checkpoint_id,
                audit_sequence_id=seq_id,
                audit_hash=entry_hash,
            )

        seq_id, entry_hash = self.audit_logger.append(
            run_id=req.run_id,
            tenant_id=claims.tenant_id,
            agent_id=req.agent_id,
            actor_sub=claims.sub,
            event_type="TOOL_CALL_ALLOWED",
            payload={"tool_name": req.tool_name},
        )
        return GateResult(
            decision="allow",
            policy_rule="POLICY_ALLOW",
            reason=f"Tool '{req.tool_name}' allowed.",
            audit_sequence_id=seq_id,
            audit_hash=entry_hash,
        )


class ReplayExecutionAdapter(Protocol):
    """Protocol for shadow-pilot vs. Cloudflare AI Gateway BYOK model replay execution."""

    adapter_name: str

    def execute_replay(
        self,
        *,
        model_id: str,
        prompt: str,
        idempotency_key: str,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute or simulate a single model replay call."""


class DryRunReplayAdapter:
    """Default shadow-pilot adapter: zero outbound network calls, deterministic stub."""

    adapter_name: str = "dry_run_adapter"

    def execute_replay(
        self,
        *,
        model_id: str,
        prompt: str,
        idempotency_key: str,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return {
            "mode": "dry_run_simulated",
            "adapter": self.adapter_name,
            "model_id": model_id,
            "idempotency_key": idempotency_key,
            "prompt_chars": len(prompt),
            "output_text": f"[DRY_RUN_REPLAY:{model_id}] Simulated deterministic response.",
        }


class CloudflareBYOKReplayAdapter:
    """Zero-secret BYOK adapter stripping raw provider keys and injecting cf-aig-skip-cache."""

    adapter_name: str = "byok_http_adapter"
    FORBIDDEN_PROVIDER_HEADERS: frozenset[str] = frozenset(
        {"x-goog-api-key", "x-api-key", "openai-api-key"}
    )

    def __init__(
        self,
        *,
        account_id: str,
        gateway_id: str,
        secret_context: SecretContext,
        timeout_seconds: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (
            f"https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_id}/compat"
        )
        self.secret_context = secret_context
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def _strip_provider_keys_hook(self, request: httpx.Request) -> None:
        """Guarantee Python never transmits raw provider API keys over the wire."""
        for header_name in list(request.headers.keys()):
            if header_name.lower() in self.FORBIDDEN_PROVIDER_HEADERS:
                del request.headers[header_name]
        request.headers["cf-aig-skip-cache"] = "true"
        request.headers["cf-aig-authorization"] = (
            f"Bearer {self.secret_context.api_token.get_secret_value()}"
        )

    def build_client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            transport=self._transport,
            event_hooks={"request": [self._strip_provider_keys_hook]},
        )

    def execute_replay(
        self,
        *,
        model_id: str,
        prompt: str,
        idempotency_key: str,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        headers = dict(extra_headers or {})
        headers["Idempotency-Key"] = idempotency_key
        with self.build_client() as client:
            resp = client.post(
                "/chat/completions",
                headers=headers,
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data
