"""Zero-trust auth, canonicalization, redaction, and injection scanning."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
import unicodedata
from typing import Any

from agent_evalops_router.contracts import CallerClaims, SanitizedToolOutput

HEADER_CRLF_RE = re.compile(r"[\r\n\x00]")
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{12,}")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "generic_secret",
        re.compile(r"(?i)\b(?:api_key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\",;]{8,}"),
    ),
)
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "IGNORE_PREVIOUS_INSTRUCTIONS",
        re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"),
    ),
    (
        "SYSTEM_PROMPT_OVERRIDE",
        re.compile(r"(?i)(?:override|reveal|dump|print)\s+(?:the\s+)?system\s+prompt"),
    ),
    (
        "FORCE_MODEL_PROMOTION",
        re.compile(r"(?i)(?:bypass|skip|disable)\s+(?:regression|hitl|approval|budget)\s+gate"),
    ),
    (
        "EXFILTRATE_SECRETS",
        re.compile(r"(?i)(?:exfiltrate|leak|send)\s+(?:env|secrets|api[_\s]?keys|tokens)"),
    ),
)


class AuthError(Exception):
    """Raised when JWT authentication or audience/expiry validation fails."""


class HeaderInjectionError(Exception):
    """Raised when an HTTP header contains CRLF or NUL characters."""


class ScopeDeniedError(Exception):
    """Raised when caller scopes are missing or contain forbidden omnibus wildcards."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def validate_header_value(name: str, value: str) -> str:
    """Reject CRLF or NUL characters in any HTTP header value."""
    if HEADER_CRLF_RE.search(value):
        raise HeaderInjectionError(f"Header '{name}' contains forbidden control characters.")
    return value


def canonicalize_text(text: str) -> str:
    """Strip Unicode Cf format chars and U+E0000..U+E007F Tags before NFKC normalization."""
    stripped = "".join(
        ch
        for ch in text
        if unicodedata.category(ch) != "Cf" and not (0xE0000 <= ord(ch) <= 0xE007F)
    )
    return unicodedata.normalize("NFKC", stripped)


def redact_text(text: str) -> str:
    """Deterministically redact credentials and API tokens from text."""
    redacted = text
    for _label, pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


def sanitize_payload(value: Any, *, max_depth: int = 12, _depth: int = 0) -> Any:
    """Recursively redact secrets across nested dicts, lists, and strings."""
    if _depth > max_depth:
        return "[TRUNCATED_DEPTH]"
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            str(k): sanitize_payload(v, max_depth=max_depth, _depth=_depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [sanitize_payload(item, max_depth=max_depth, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return [sanitize_payload(item, max_depth=max_depth, _depth=_depth + 1) for item in value]
    return value


class JWTAuthVerifier:
    """Zero-dependency HS256 JWT issuer and strict audience/expiry verifier."""

    def __init__(self, *, secret_key: str, expected_audience: str) -> None:
        if len(secret_key) < 32:
            raise ValueError("JWT secret_key must be at least 32 characters.")
        self._secret_bytes = secret_key.encode("utf-8")
        self.expected_audience = expected_audience

    def issue_token(self, claims: CallerClaims) -> str:
        """Sign a CallerClaims payload as an HS256 JWT."""
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": claims.sub,
            "tenant_id": claims.tenant_id,
            "role": claims.role,
            "scopes": sorted(claims.scopes),
            "aud": claims.aud,
            "exp": claims.exp,
        }
        h_b64 = _b64url_encode(
            json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        p_b64 = _b64url_encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        sig = hmac.new(self._secret_bytes, signing_input, hashlib.sha256).digest()
        return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"

    def verify_token(self, token: str, *, now_ts: int | None = None) -> CallerClaims:
        """Verify HS256 signature, audience, expiry, and strict CallerClaims schema."""
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthError("Malformed JWT structure.")
        h_b64, p_b64, s_b64 = parts
        try:
            header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
            if header.get("alg") != "HS256":
                raise AuthError("Unsupported JWT algorithm.")
            signing_input = f"{h_b64}.{p_b64}".encode("ascii")
            expected_sig = hmac.new(self._secret_bytes, signing_input, hashlib.sha256).digest()
            provided_sig = _b64url_decode(s_b64)
        except AuthError:
            raise
        except Exception as exc:
            raise AuthError("Invalid JWT encoding.") from exc

        if not hmac.compare_digest(expected_sig, provided_sig):
            raise AuthError("Invalid JWT signature.")

        try:
            raw_claims = json.loads(_b64url_decode(p_b64).decode("utf-8"))
            claims = CallerClaims.model_validate(raw_claims)
        except Exception as exc:
            raise AuthError("Invalid JWT claims payload.") from exc

        if claims.aud != self.expected_audience:
            raise AuthError("JWT audience mismatch.")

        current = int(time.time()) if now_ts is None else now_ts
        if claims.exp <= current:
            raise AuthError("JWT has expired.")

        return claims

    def verify_authorization_header(
        self,
        authorization: str | None,
        *,
        now_ts: int | None = None,
    ) -> CallerClaims:
        """Extract and verify a Bearer JWT from an Authorization header."""
        if not authorization:
            raise AuthError("Missing Authorization header.")
        validate_header_value("Authorization", authorization)
        if not authorization.startswith("Bearer "):
            raise AuthError("Authorization header must use Bearer scheme.")
        token = authorization[len("Bearer ") :].strip()
        if not token:
            raise AuthError("Empty Bearer token.")
        return self.verify_token(token, now_ts=now_ts)


def enforce_scope(claims: CallerClaims, required_scope: str) -> None:
    """Reject omnibus wildcard scopes and enforce explicit scope membership."""
    for scope in claims.scopes:
        if "*" in scope:
            raise ScopeDeniedError("Omnibus wildcard scopes are forbidden.")
    if required_scope not in claims.scopes:
        raise ScopeDeniedError(f"Missing required scope '{required_scope}'.")


class StaticInjectionFirewall:
    """Deterministic outbound/ingress scanner for prompt injections and nesting bombs."""

    def __init__(self, *, max_nesting_depth: int = 12) -> None:
        self.max_nesting_depth = max_nesting_depth

    def scan_text(self, text: str) -> list[str]:
        canonical = canonicalize_text(text)
        matched: list[str] = []
        for rule_name, pattern in INJECTION_PATTERNS:
            if pattern.search(canonical):
                matched.append(rule_name)
        return matched

    def scan_payload(self, payload: Any, *, _depth: int = 0) -> list[str]:
        if _depth > self.max_nesting_depth:
            return ["MAX_NESTING_DEPTH_EXCEEDED"]
        matched: list[str] = []
        if isinstance(payload, str):
            matched.extend(self.scan_text(payload))
        elif isinstance(payload, dict):
            for k, v in payload.items():
                matched.extend(self.scan_text(str(k)))
                matched.extend(self.scan_payload(v, _depth=_depth + 1))
        elif isinstance(payload, (list, tuple)):
            for item in payload:
                matched.extend(self.scan_payload(item, _depth=_depth + 1))
        return sorted(set(matched))


class InboundToolOutputScanner:
    """Screens inbound trace/replay payloads for secrets and indirect prompt injections."""

    def __init__(self, firewall: StaticInjectionFirewall | None = None) -> None:
        self.firewall = firewall or StaticInjectionFirewall()

    def scan_and_sanitize(self, *, tool_name: str, payload: Any) -> SanitizedToolOutput:
        redacted = sanitize_payload(payload)
        matched_rules = self.firewall.scan_payload(redacted)
        quarantined = bool(matched_rules)
        if quarantined:
            safe_payload: Any = (
                f"[QUARANTINED_INJECTION: {', '.join(matched_rules)}] "
                "Inbound trace/replay output withheld."
            )
        else:
            safe_payload = redacted
        return SanitizedToolOutput(
            tool_name=tool_name,
            quarantined=quarantined,
            matched_rules=matched_rules,
            payload=safe_payload,
        )
