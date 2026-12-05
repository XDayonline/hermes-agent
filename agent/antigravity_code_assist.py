"""Antigravity Code Assist control-plane helpers.

The new Antigravity CLI uses the same v1internal Code Assist family as
gemini-cli, but with Antigravity OAuth scopes, metadata and model catalog. This
module keeps that provider-specific surface separate from
``agent.google_code_assist``.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from agent.google_code_assist import CodeAssistError

logger = logging.getLogger(__name__)

# Antigravity CLI 1.1.1 routes consumer accounts to the non-sandbox daily
# endpoint. Keep prod and sandbox as fallbacks for account/rollout differences.
ANTIGRAVITY_CODE_ASSIST_ENDPOINT = "https://daily-cloudcode-pa.googleapis.com"
ANTIGRAVITY_MODEL_ENDPOINTS = [
    ANTIGRAVITY_CODE_ASSIST_ENDPOINT,
    "https://cloudcode-pa.googleapis.com",
    "https://daily-cloudcode-pa.sandbox.googleapis.com",
    "https://autopush-cloudcode-pa.sandbox.googleapis.com",
]

ANTIGRAVITY_CLIENT_METADATA = {
    "ideType": "ANTIGRAVITY",
    "platform": "PLATFORM_UNSPECIFIED",
    "pluginType": "GEMINI",
}
ANTIGRAVITY_USER_AGENT = "antigravity/cli/1.4.12 windows/amd64"
ANTIGRAVITY_X_GOOG_API_CLIENT = "google-cloud-sdk vscode_cloudshelleditor/0.1"

DEFAULT_AGENT_MODEL_IDS = [
    "gemini-4-neon-medium",
    "gemini-4-argon-medium",
    "gemini-4-hydrogen-medium",
    "gemini-pro-orchestrator-neon",
    "gemini-pro-orchestrator-argon",
    "claude-opus-5-5-medium",
    "claude-sonnet-5-5-medium",
    "gpt-oss-120b-medium",
]

# No remapping needed: the picker now uses the real upstream IDs directly.
# ANTIGRAVITY_MODEL_ALIASES in gemini_cloudcode_adapter.py handles the
# dispatch-time translation for the few IDs that still need it (e.g.
# gemini-3.1-pro-high → gemini-pro-agent for backward compat).


@dataclass
class AntigravityProjectInfo:
    project_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProjectContext:
    project_id: str = ""
    managed_project_id: str = ""
    tier_id: str = ""
    source: str = ""


def _client_metadata() -> dict[str, str]:
    return dict(ANTIGRAVITY_CLIENT_METADATA)


def build_headers(access_token: str, *, accept: str = "application/json") -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "Accept": accept,
        "Authorization": f"Bearer {access_token}",
        "User-Agent": ANTIGRAVITY_USER_AGENT,
        "X-Goog-Api-Client": ANTIGRAVITY_X_GOOG_API_CLIENT,
        "Client-Metadata": json.dumps(_client_metadata(), separators=(",", ":")),
        "x-activity-request-id": str(uuid.uuid4()),
    }


def _post_json(
    url: str,
    body: dict[str, Any],
    access_token: str,
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers=build_headers(access_token),
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise CodeAssistError(
            f"Antigravity Code Assist HTTP {exc.code}: {detail or exc.reason}",
            code=f"antigravity_code_assist_http_{exc.code}",
        ) from exc
    except urllib.error.URLError as exc:
        raise CodeAssistError(
            f"Antigravity Code Assist request failed: {exc}",
            code="antigravity_code_assist_network_error",
        ) from exc


def load_code_assist(
    access_token: str,
    *,
    project_id: str = "",
    endpoint: str = ANTIGRAVITY_CODE_ASSIST_ENDPOINT,
) -> AntigravityProjectInfo:
    metadata = _client_metadata()
    if project_id:
        metadata["duetProject"] = project_id
    body: dict[str, Any] = {"metadata": metadata}
    if project_id:
        body["cloudaicompanionProject"] = project_id
    resp = _post_json(f"{endpoint}/v1internal:loadCodeAssist", body, access_token)
    project = (
        str(resp.get("cloudaicompanionProject") or "").strip()
        or str(resp.get("project") or "").strip()
    )
    return AntigravityProjectInfo(project_id=project, raw=resp)


def resolve_project_context(
    access_token: str,
    *,
    configured_project_id: str = "",
    env_project_id: str = "",
) -> ProjectContext:
    if configured_project_id:
        return ProjectContext(project_id=configured_project_id, source="config")
    if env_project_id:
        return ProjectContext(project_id=env_project_id, source="env")
    info = load_code_assist(access_token)
    if info.project_id:
        return ProjectContext(
            project_id=info.project_id,
            managed_project_id=info.project_id,
            source="discovered",
        )
    # Discovery returned no project (common on fresh consumer accounts that
    # haven't been onboarded). Fall back to the public default project so the
    # call chain still succeeds — mirrors the Antigravity CLI reference flow.
    from agent.antigravity_oauth import DEFAULT_PROJECT_ID
    return ProjectContext(
        project_id=DEFAULT_PROJECT_ID,
        managed_project_id=DEFAULT_PROJECT_ID,
        source="default",
    )


def fetch_available_models(
    access_token: str,
    *,
    project_id: str = "",
    endpoint: str = ANTIGRAVITY_CODE_ASSIST_ENDPOINT,
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if project_id:
        body["project"] = project_id
    return _post_json(f"{endpoint}/v1internal:fetchAvailableModels", body, access_token)


def fetch_available_models_with_fallbacks(
    access_token: str,
    *,
    project_id: str = "",
    endpoints: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    last_err: Optional[Exception] = None
    for endpoint in endpoints or ANTIGRAVITY_MODEL_ENDPOINTS:
        try:
            return fetch_available_models(
                access_token,
                project_id=project_id,
                endpoint=endpoint,
            )
        except Exception as exc:
            last_err = exc
            logger.debug("Antigravity fetchAvailableModels failed on %s: %s", endpoint, exc)
    if last_err:
        raise last_err
    return {}


def _model_id_from_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("modelId", "model_id", "id", "name"):
            candidate = str(value.get(key) or "").strip()
            if candidate:
                return candidate
    return ""


def _ids_from_sort(sort: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ("modelIds", "model_ids", "models", "modelSorts"):
        value = sort.get(key)
        if isinstance(value, list):
            for item in value:
                mid = _model_id_from_value(item)
                if mid:
                    ids.append(mid)
        elif isinstance(value, dict):
            mid = _model_id_from_value(value)
            if mid:
                ids.append(mid)

    groups = sort.get("groups")
    if isinstance(groups, list):
        for group in groups:
            if isinstance(group, dict):
                ids.extend(_ids_from_sort(group))
            else:
                mid = _model_id_from_value(group)
                if mid:
                    ids.append(mid)
    elif isinstance(groups, dict):
        ids.extend(_ids_from_sort(groups))

    return ids


def _is_recommended_sort(sort: dict[str, Any]) -> bool:
    label = " ".join(
        str(sort.get(key) or "")
        for key in ("name", "displayName", "title", "category", "group")
    ).lower()
    return "recommended" in label


def _raw_model_ids(payload: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    models = payload.get("models")
    if isinstance(models, list):
        for item in models:
            mid = _model_id_from_value(item)
            if mid:
                ids.append(mid)
    return ids


def filter_agent_model_ids(
    ids: Iterable[str],
    models_meta: Optional[dict[str, Any]] = None,
    deprecated_model_ids: Optional[dict[str, Any]] = None,
) -> list[str]:
    seen: set[str] = set()
    filtered: list[str] = []
    raw = [str(mid).strip() for mid in ids if str(mid).strip()]
    for mid in raw:
        if mid in seen:
            continue
        # Keep the picker focused on the currently selected Gemini families.
        # The unqualified orchestrator is the Carbon variant.
        if "flash" in mid.lower() or mid.startswith("gemini-4-carbon-") or mid == "gemini-pro-orchestrator":
            continue
        if mid.startswith(("chat_", "tab_")) or mid.endswith("-disabled"):
            continue
        if isinstance(deprecated_model_ids, dict) and mid in deprecated_model_ids:
            continue
        if isinstance(models_meta, dict):
            meta = models_meta.get(mid)
            if isinstance(meta, dict) and meta.get("disabled") is True:
                continue
        seen.add(mid)
        filtered.append(mid)
    return filtered


def parse_agent_model_ids(payload: dict[str, Any]) -> list[str]:
    """Return the user-facing Antigravity agent model list in display order."""
    sorts = payload.get("agentModelSorts")
    ordered: list[str] = []
    if isinstance(sorts, list):
        recommended = [s for s in sorts if isinstance(s, dict) and _is_recommended_sort(s)]
        rest = [s for s in sorts if isinstance(s, dict) and not _is_recommended_sort(s)]
        for sort in recommended + rest:
            ordered.extend(_ids_from_sort(sort))

    if not ordered:
        default_id = str(payload.get("defaultAgentModelId") or "").strip()
        if default_id:
            ordered.append(default_id)
        ordered.extend(DEFAULT_AGENT_MODEL_IDS)
        ordered.extend(_raw_model_ids(payload))

    models_meta = payload.get("models") if isinstance(payload.get("models"), dict) else None
    deprecated_model_ids = payload.get("deprecatedModelIds")
    filtered = filter_agent_model_ids(
        ordered,
        models_meta,
        deprecated_model_ids if isinstance(deprecated_model_ids, dict) else None,
    )
    if filtered:
        return filtered
    return filter_agent_model_ids(
        DEFAULT_AGENT_MODEL_IDS,
        models_meta,
        deprecated_model_ids if isinstance(deprecated_model_ids, dict) else None,
    )

# retrieve_user_quota_antigravity — for /quota command
# ---------------------------------------------------------------------------


def retrieve_user_quota_antigravity(
    access_token: str,
    *,
    project_id: str = "",
    endpoint: str = ANTIGRAVITY_CODE_ASSIST_ENDPOINT,
) -> list[QuotaBucket]:
    """Fetch quota buckets for the Antigravity provider.

    Same ``v1internal:retrieveUserQuota`` endpoint as ``/gquota``,
    but using the Antigravity OAuth token and endpoint.
    """
    from agent.google_code_assist import QuotaBucket

    body: dict[str, Any] = {}
    if project_id:
        body["project"] = project_id
    url = f"{endpoint}/v1internal:retrieveUserQuota"
    resp = _post_json(url, body, access_token)
    raw_buckets = resp.get("buckets") or []
    buckets: list[QuotaBucket] = []
    if not isinstance(raw_buckets, list):
        return buckets
    for b in raw_buckets:
        if not isinstance(b, dict):
            continue
        buckets.append(QuotaBucket(
            model_id=str(b.get("modelId") or ""),
            token_type=str(b.get("tokenType") or ""),
            remaining_fraction=float(b.get("remainingFraction") or 0.0),
            reset_time_iso=str(b.get("resetTime") or ""),
            raw=b,
        ))
    return buckets


def retrieve_user_quota_summary_antigravity(
    access_token: str,
    *,
    project_id: str = "",
    endpoint: str = ANTIGRAVITY_CODE_ASSIST_ENDPOINT,
) -> dict[str, Any]:
    """Fetch Antigravity quota summary groups used by the CLI /usage view."""
    body: dict[str, Any] = {}
    if project_id:
        body["project"] = project_id
    url = f"{endpoint}/v1internal:retrieveUserQuotaSummary"
    return _post_json(url, body, access_token)
