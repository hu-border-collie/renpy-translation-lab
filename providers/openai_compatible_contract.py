"""Shared contract constants for the direct OpenAI-compatible adapter (#431 S1).

Keeping the structured-output mode list, ``reasoning_effort`` validation and
the generation-param whitelist in one dependency-free module prevents the
config validator, the backend, diagnostics and the GUI from silently drifting
apart.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping
from urllib.parse import urlparse

STRUCTURED_OUTPUT_MODE_ORDER: tuple[str, ...] = (
    "strict_json_schema",
    "json_object",
    "prompt_only_json",
)
STRUCTURED_OUTPUT_MODES = frozenset(STRUCTURED_OUTPUT_MODE_ORDER)
DEFAULT_STRUCTURED_OUTPUT_MODE = "prompt_only_json"

REASONING_EFFORT_ORDER: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
REASONING_EFFORT_LEVELS = frozenset(REASONING_EFFORT_ORDER)

GENERATION_PARAM_KEYS = frozenset({
    "temperature",
    "max_output_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "stop",
    "timeout",
    "stream",
    "reasoning_effort",
})

# Keys that map 1:1 into the Chat Completions JSON body.  ``max_output_tokens``
# is renamed to ``max_tokens``, ``timeout`` is transport-only, and
# ``reasoning_effort`` is validated and serialized explicitly only when set.
REQUEST_BODY_PARAM_KEYS = frozenset({
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "stop",
})

SENSITIVE_HEADER_NAME_MARKERS = (
    "authorization",
    "apikey",
    "api-key",
    "token",
    "secret",
    "password",
    "cookie",
)
SENSITIVE_HEADER_VALUE_MARKERS = (
    "bearer ",
    "api_key=",
    "apikey=",
    "access_token=",
    "token=",
    "secret=",
    "password=",
)
_SK_KEY_PATTERN = re.compile(r"(?:^|[\s,;=:])sk-[a-z0-9_-]{8,}")

_OPENAI_NON_REASONING_PREFIXES = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-turbo",
    "gpt-3.5",
    "chatgpt-4o",
)


@dataclass(frozen=True)
class ReasoningEffortAssessment:
    """Validation and provenance result for an optional ``reasoning_effort`` setting."""

    valid: bool
    requested: str | None = None
    source: str = "server_default"
    capability_basis: str = "server_default"
    verification_status: str = "server_default_unreported"
    allowed_levels: tuple[str, ...] = REASONING_EFFORT_ORDER
    issue_code: str = ""
    message: str = ""

    def to_diagnostics(self) -> dict[str, Any]:
        """Return a credential-free diagnostic snapshot."""
        return {
            "valid": self.valid,
            "reasoning_effort_requested": self.requested,
            "reasoning_effort_source": self.source,
            "reasoning_effort_capability_basis": self.capability_basis,
            "reasoning_effort_verification_status": self.verification_status,
            "allowed_levels": list(self.allowed_levels),
            "issue_code": self.issue_code,
            "message": self.message,
        }


def _url_hostname(base_url: str) -> str:
    try:
        return str(urlparse(str(base_url or "")).hostname or "").casefold()
    except ValueError:
        return ""


def _parse_override_levels(
    capability_overrides: Mapping[str, Any] | None,
) -> tuple[tuple[str, ...] | None, str]:
    if not isinstance(capability_overrides, Mapping):
        return None, ""
    raw = capability_overrides.get("reasoning_effort_levels")
    if raw is None:
        return None, ""
    if not isinstance(raw, (list, tuple)) or not raw:
        return None, "capability_overrides.reasoning_effort_levels must be a non-empty list of valid levels."
    levels: list[str] = []
    for item in raw:
        if not isinstance(item, str) or item.strip() not in REASONING_EFFORT_LEVELS:
            return (
                None,
                "capability_overrides.reasoning_effort_levels must contain only "
                f"{', '.join(REASONING_EFFORT_ORDER)}.",
            )
        level = item.strip()
        if level not in levels:
            levels.append(level)
    return tuple(levels), ""


def validate_reasoning_effort(
    value: Any,
    *,
    provider: str = "",
    base_url: str = "",
    model: str = "",
    capability_overrides: Mapping[str, Any] | None = None,
) -> ReasoningEffortAssessment:
    """Validate optional ``reasoning_effort`` against endpoint and model capabilities.

    Empty string or ``None`` leaves the parameter omitted so legacy configs and
    default profiles never send an unexpected field. Unsupported combinations
    fail explicitly rather than being silently ignored or downgraded.
    """
    overrides = capability_overrides if isinstance(capability_overrides, Mapping) else {}
    override_levels, override_error = _parse_override_levels(overrides)
    if override_error:
        return ReasoningEffortAssessment(
            valid=False,
            requested=str(value).strip() if isinstance(value, str) and value.strip() else None,
            source="profile_param" if value not in (None, "") else "server_default",
            capability_basis="config_override",
            verification_status="invalid_config",
            issue_code="invalid_reasoning_effort_override",
            message=override_error,
        )

    if value is None or (isinstance(value, str) and not value.strip()):
        return ReasoningEffortAssessment(
            valid=True,
            requested=None,
            source="server_default",
            capability_basis="server_default",
            verification_status="server_default_unreported",
            allowed_levels=override_levels or REASONING_EFFORT_ORDER,
        )

    if not isinstance(value, str):
        return ReasoningEffortAssessment(
            valid=False,
            requested=None,
            source="profile_param",
            capability_basis="contract",
            verification_status="invalid_config",
            allowed_levels=override_levels or REASONING_EFFORT_ORDER,
            issue_code="invalid_reasoning_effort",
            message=(
                "reasoning_effort must be a string in "
                f"{', '.join(REASONING_EFFORT_ORDER)} or left empty."
            ),
        )

    level = value.strip()
    if level not in REASONING_EFFORT_LEVELS:
        return ReasoningEffortAssessment(
            valid=False,
            requested=level,
            source="profile_param",
            capability_basis="contract",
            verification_status="invalid_config",
            allowed_levels=override_levels or REASONING_EFFORT_ORDER,
            issue_code="invalid_reasoning_effort",
            message=(
                f"Unsupported reasoning_effort '{level}'. "
                f"Expected one of: {', '.join(REASONING_EFFORT_ORDER)}."
            ),
        )

    if overrides.get("reasoning_request") is False:
        return ReasoningEffortAssessment(
            valid=False,
            requested=level,
            source="profile_param",
            capability_basis="config_override",
            verification_status="unsupported",
            allowed_levels=(),
            issue_code="reasoning_effort_disabled_by_profile",
            message=(
                "Profile disables reasoning_request via capability_overrides; "
                "clear reasoning_effort or enable reasoning_request."
            ),
        )

    if override_levels is not None:
        if level not in override_levels:
            return ReasoningEffortAssessment(
                valid=False,
                requested=level,
                source="profile_param",
                capability_basis="config_override",
                verification_status="unsupported",
                allowed_levels=override_levels,
                issue_code="reasoning_effort_unsupported_level",
                message=(
                    f"reasoning_effort '{level}' is not allowed by profile override; "
                    f"allowed: {', '.join(override_levels)}."
                ),
            )
        return ReasoningEffortAssessment(
            valid=True,
            requested=level,
            source="profile_param",
            capability_basis="config_override",
            verification_status="unverified_by_server",
            allowed_levels=override_levels,
        )

    provider_key = str(provider or "").strip().casefold()
    host = _url_hostname(base_url)
    model_key = str(model or "").strip().casefold()
    model_leaf = model_key.rsplit("/", 1)[-1]

    if provider_key == "deepseek" or host == "api.deepseek.com":
        allowed = ("low", "high", "max")
        supported = level in allowed
        return ReasoningEffortAssessment(
            valid=supported,
            requested=level,
            source="profile_param",
            capability_basis="endpoint_rule",
            verification_status="unverified_by_server" if supported else "unsupported",
            allowed_levels=allowed,
            issue_code="" if supported else "reasoning_effort_unsupported_level",
            message="" if supported else (
                "Use a native DeepSeek reasoning_effort level (low, high, max) "
                "or leave it empty for the server default."
            ),
        )

    if provider_key == "openai" or host == "api.openai.com":
        if level == "max":
            return ReasoningEffortAssessment(
                valid=False,
                requested=level,
                source="profile_param",
                capability_basis="endpoint_rule",
                verification_status="unsupported",
                allowed_levels=tuple(v for v in REASONING_EFFORT_ORDER if v != "max"),
                issue_code="reasoning_effort_unsupported_level",
                message="OpenAI Chat Completions does not accept the DeepSeek max level.",
            )
        if model_leaf == "gpt-4" or model_leaf.startswith(_OPENAI_NON_REASONING_PREFIXES):
            return ReasoningEffortAssessment(
                valid=False,
                requested=level,
                source="profile_param",
                capability_basis="model_rule",
                verification_status="unsupported",
                allowed_levels=(),
                issue_code="reasoning_effort_unsupported_model",
                message=(
                    f"OpenAI model '{model}' does not support reasoning_effort; "
                    "leave it empty or select a reasoning model."
                ),
            )
        if re.match(r"^(?:o1|o3|o4-mini)(?:[-.]|$)", model_leaf):
            allowed = ("low", "medium", "high")
            if level not in allowed:
                return ReasoningEffortAssessment(
                    valid=False,
                    requested=level,
                    source="profile_param",
                    capability_basis="model_rule",
                    verification_status="unsupported",
                    allowed_levels=allowed,
                    issue_code="reasoning_effort_unsupported_level",
                    message=(
                        f"OpenAI model '{model}' supports reasoning_effort in "
                        f"{', '.join(allowed)}, not '{level}'."
                    ),
                )
            return ReasoningEffortAssessment(
                valid=True,
                requested=level,
                source="profile_param",
                capability_basis="model_rule",
                verification_status="unverified_by_server",
                allowed_levels=allowed,
            )
        if re.match(r"^gpt-5(?:$|-(?:mini|nano|chat))", model_leaf):
            allowed = ("minimal", "low", "medium", "high")
            if level not in allowed:
                return ReasoningEffortAssessment(
                    valid=False,
                    requested=level,
                    source="profile_param",
                    capability_basis="model_rule",
                    verification_status="unsupported",
                    allowed_levels=allowed,
                    issue_code="reasoning_effort_unsupported_level",
                    message=(
                        f"OpenAI model '{model}' supports reasoning_effort in "
                        f"{', '.join(allowed)}, not '{level}'."
                    ),
                )
            return ReasoningEffortAssessment(
                valid=True,
                requested=level,
                source="profile_param",
                capability_basis="model_rule",
                verification_status="unverified_by_server",
                allowed_levels=allowed,
            )
        return ReasoningEffortAssessment(
            valid=True,
            requested=level,
            source="profile_param",
            capability_basis="endpoint_rule",
            verification_status="unverified_by_server",
            allowed_levels=REASONING_EFFORT_ORDER,
        )

    if provider_key == "xai" or host == "api.x.ai":
        if model_leaf.startswith("grok-3-mini"):
            allowed = ("low", "high")
            if level not in allowed:
                return ReasoningEffortAssessment(
                    valid=False,
                    requested=level,
                    source="profile_param",
                    capability_basis="model_rule",
                    verification_status="unsupported",
                    allowed_levels=allowed,
                    issue_code="reasoning_effort_unsupported_level",
                    message=(
                        f"xAI model '{model}' supports reasoning_effort in "
                        f"{', '.join(allowed)}, not '{level}'."
                    ),
                )
            return ReasoningEffortAssessment(
                valid=True,
                requested=level,
                source="profile_param",
                capability_basis="model_rule",
                verification_status="unverified_by_server",
                allowed_levels=allowed,
            )
        if model_leaf.startswith("grok-2") or model_leaf == "grok-3":
            return ReasoningEffortAssessment(
                valid=False,
                requested=level,
                source="profile_param",
                capability_basis="model_rule",
                verification_status="unsupported",
                allowed_levels=(),
                issue_code="reasoning_effort_unsupported_model",
                message=f"xAI model '{model}' does not support reasoning_effort.",
            )

    return ReasoningEffortAssessment(
        valid=True,
        requested=level,
        source="profile_param",
        capability_basis="gateway_unverified",
        verification_status="unverified_by_server",
        allowed_levels=REASONING_EFFORT_ORDER,
    )


def inspect_reasoning_effort_response(
    response_payload: Mapping[str, Any] | None,
    *,
    requested: str | None,
) -> dict[str, Any]:
    """Extract safe effective ``reasoning_effort`` metadata from a provider response.

    Never reads or echoes reasoning body text (``reasoning_content``) or secrets.
    """
    verified: str | None = None
    if isinstance(response_payload, Mapping):
        direct = response_payload.get("reasoning_effort")
        if isinstance(direct, str) and direct.strip() in REASONING_EFFORT_LEVELS:
            verified = direct.strip()
        else:
            nested = response_payload.get("reasoning")
            if isinstance(nested, Mapping):
                effort = nested.get("effort")
                if isinstance(effort, str) and effort.strip() in REASONING_EFFORT_LEVELS:
                    verified = effort.strip()

    if verified is not None:
        status = "verified"
    elif requested:
        status = "unverified_by_server"
    else:
        status = "server_default_unreported"
    return {
        "reasoning_effort_requested": requested,
        "reasoning_effort_source": "profile_param" if requested else "server_default",
        "reasoning_effort_verified": verified,
        "reasoning_effort_verification_status": status,
    }


def is_sensitive_header(name: object, value: object) -> bool:
    """Return whether a header name/value pair looks credential-bearing.

    Shared by config validation and the backend so an unvalidated/tolerated
    config path cannot smuggle a credential into ``extra_headers`` or override
    the ``Authorization`` header derived from ``credential_ref``.
    """

    normalized_name = re.sub(
        r"[^a-z0-9]",
        "",
        str(name or "").casefold(),
    )
    if any(
        re.sub(r"[^a-z0-9]", "", marker) in normalized_name
        for marker in SENSITIVE_HEADER_NAME_MARKERS
    ):
        return True
    lowered_value = str(value or "").casefold()
    if any(marker in lowered_value for marker in SENSITIVE_HEADER_VALUE_MARKERS):
        return True
    return bool(_SK_KEY_PATTERN.search(lowered_value))
