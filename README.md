# agent-evalops-router

**Release:** `v0.1.0` | **Verification:** `32/32` Deterministic Security & EvalOps Checks + Hypothesis Fuzzing

A zero-trust EvalOps control plane and deterministic tiered LLM router built in strict Python (`Pydantic v2.14+`, `FastAPI`, `mypy --strict`, `uv`, Docker). It consumes OpenTelemetry GenAI `TelemetrySpan` traces emitted by [`mcp-zero-trust-gateway`](https://github.com/tuoyo-lang/mcp-zero-trust-gateway) to enforce tiered model routing (`fast` / `balanced` / `specialist`), exact `Decimal` cost-per-resolved-task economics, Pareto A/B regression gating, and single-use HITL routing-table promotions.

## Architecture & Security Controls

- **Strict Schema Parity (`contracts.py`):** Pydantic v2.14+ (`extra="forbid"`) with exact `TelemetrySpan` OTel attribute parity to `mcp-zero-trust-gateway`, `Decimal` cost precision, and fail-closed `excluded_models` compliance precedence.
- **Zero-Trust Auth & Scanning (`security.py`):** HS256 JWT verification with strict `aud`/`exp` checks, omnibus wildcard scope rejection, Unicode `Cf`/Tag canonicalization, `StaticInjectionFirewall`, and `InboundToolOutputScanner`.
- **Tamper-Evident Audit Anchoring (`audit_logger.py`):** Append-only SQLite audit log with `BEFORE UPDATE`/`BEFORE DELETE` abort triggers, keyed `HMAC-SHA256` chaining, and `GET /audit/anchor`.
- **Atomic Single-Use HITL (`checkpoints.py`):** `BEGIN IMMEDIATE` `chk_*` checkpoints locking canonical `args_sha256`, TTL auto-expiry, and concurrent-race protection.
- **Deterministic Routing & Economics (`router_engine.py` & `gatekeeper.py`):** Prefix-cache sticky sessions, provider failover respecting `excluded_models`, daily budget-cap downgrade to `fast`, minimum-sample Pareto A/B regression gates, Shadow-Pilot `dry_run_adapter` default, and `CloudflareBYOKReplayAdapter` stripping raw provider API keys (`x-goog-api-key`, `x-api-key`).

## Local Verification (`32/32` Offline Gate)

```zsh
uv sync --frozen
uv run ruff check src benchmarks evals tests
uv run mypy src benchmarks evals tests
uv run python -m benchmarks.benchmark_runner
uv run python -m evals.run_evalops_suite
uv run pytest -v
```
