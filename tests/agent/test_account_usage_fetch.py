import concurrent.futures
import contextvars
import threading
import time
from datetime import datetime, timezone, UTC

import pytest

from agent import account_usage
from agent.account_usage import (
    AccountUsageSnapshot,
    AccountUsageWindow,
    fetch_account_usage,
    render_account_usage_lines,
)
from agent.account_usage_nous import _fetch_portal_account
from agent.billing_usage import fetch_nous_account as _billing_fetch_nous_account
from providers.base import ProviderProfile


class _UsageProfile(ProviderProfile):
    def __init__(self, snapshot=None, error=None, name="plugin-usage"):
        super().__init__(name=name)
        self.snapshot = snapshot
        self.error = error
        self.calls = 0

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        self.calls += 1
        if self.error:
            raise self.error
        return self.snapshot


class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _Client:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url, headers=None):
        return _Response(self._payload)


class _RoutingClient:
    def __init__(self, payloads):
        self._payloads = payloads

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url, headers=None):
        return _Response(self._payloads[url])


def test_fetch_account_usage_codex(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_codex_runtime_credentials",
        lambda refresh_if_expiring=True: {
            "provider": "openai-codex",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "api_key": "access-token",
        },
    )
    monkeypatch.setattr(
        "agent.account_usage._read_codex_tokens",
        lambda: {"tokens": {"account_id": "acct_123"}},
    )
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=15.0: _Client(
            {
                "plan_type": "pro",
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 15,
                        "reset_at": 1_900_000_000,
                        "limit_window_seconds": 18000,
                    },
                    "secondary_window": {
                        "used_percent": 40,
                        "reset_at": 1_900_500_000,
                        "limit_window_seconds": 604800,
                    },
                },
                "credits": {"has_credits": True, "balance": 12.5},
            }
        ),
    )

    snapshot = fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert snapshot.plan == "Pro"
    assert len(snapshot.windows) == 2
    assert snapshot.windows[0].label == "Session"
    assert snapshot.windows[0].used_percent == 15.0
    assert snapshot.windows[0].reset_at == datetime.fromtimestamp(1_900_000_000, tz=UTC)
    assert "Credits balance: $12.50" in snapshot.details


def _register_profile(monkeypatch, profile):
    import providers

    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)  # else the fixture profile outlives the test
    providers.register_provider(profile)


def test_fetch_account_usage_reaches_registered_plugin_profile_and_fails_open(monkeypatch):
    """A profile registered through the public registry (as a plugin does) feeds /usage; a profile
    without the hook, or one whose hook raises, is indistinguishable from today's empty block."""
    snapshot = AccountUsageSnapshot(
        provider="plugin-usage", source="plugin", fetched_at=datetime.now(UTC),
        details=("Credit: 10/100",),
    )
    profile = _UsageProfile(snapshot)
    _register_profile(monkeypatch, profile)
    _register_profile(monkeypatch, ProviderProfile(name="plugin-silent"))
    _register_profile(monkeypatch, _UsageProfile(error=RuntimeError("nope"), name="plugin-broken"))

    assert fetch_account_usage("plugin-usage", base_url="https://plugin.test", api_key="key") is snapshot
    assert profile.calls == 1
    assert fetch_account_usage("plugin-silent") is None
    assert fetch_account_usage("plugin-broken") is None


class _OpaqueError(Exception):
    pass


@pytest.mark.parametrize("error_type", [_OpaqueError, OSError])
def test_fetch_account_usage_reports_the_failure_without_its_opaque_text(monkeypatch, caplog, error_type):
    """#154150: a raising fetch still fails open, but the cause reaches the caller and the log. A
    non-httpx exception keeps only its class name: an opaque credential in its message must reach
    neither surface (review on #154173)."""
    from agent import account_usage

    def raising(_base_url, _api_key):
        raise error_type("opaque-SECRET-marker")

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openrouter", raising)
    failures = []
    with caplog.at_level("WARNING", logger="agent.account_usage"):
        assert account_usage.fetch_account_usage("openrouter", on_error=failures.append) is None
    assert [type(exc) for exc in failures] == [error_type]
    assert any(error_type.__name__ in record.getMessage() for record in caplog.records)
    assert all("opaque-SECRET-marker" not in record.getMessage() for record in caplog.records)


def test_fetch_account_usage_prefers_builtin_fetcher_over_profile(monkeypatch):
    builtin = AccountUsageSnapshot(
        provider="openrouter", source="builtin", fetched_at=datetime.now(UTC),
    )
    profile = _UsageProfile(
        AccountUsageSnapshot(provider="openrouter", source="plugin", fetched_at=datetime.now(UTC)),
        name="openrouter",
    )
    monkeypatch.setattr("agent.account_usage._USAGE_FETCHERS", {"openrouter": lambda base_url, api_key: builtin})
    _register_profile(monkeypatch, profile)

    assert fetch_account_usage("openrouter") is builtin
    assert profile.calls == 0


def test_render_account_usage_lines_includes_reset_and_provider():
    snapshot = AccountUsageSnapshot(
        provider="openai-codex",
        source="usage_api",
        fetched_at=datetime.now(UTC),
        plan="Pro",
        windows=(
            AccountUsageWindow(
                label="Session",
                used_percent=25,
                reset_at=datetime.now(UTC),
            ),
        ),
        details=("Credits balance: $9.99",),
    )
    lines = render_account_usage_lines(snapshot)

    assert lines[0] == "📈 Account limits"
    assert "openai-codex (Pro)" in lines[1]
    assert "Session: 75% remaining (25% used)" in lines[2]
    assert "Credits balance: $9.99" in lines[3]


def test_fetch_account_usage_antigravity_renders_weekly_and_five_hour_limits(request, monkeypatch):
    import time

    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    request.addfinalizer(time.tzset)  # monkeypatch restores TZ first; re-read it afterwards
    monkeypatch.setattr(
        account_usage,
        "_utc_now",
        lambda: datetime(2026, 7, 16, 22, 0, tzinfo=UTC),
    )
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "google-antigravity",
            "api_key": "fake-access-token",
            "project_id": "my-project",
        },
    )
    monkeypatch.setattr(
        "agent.antigravity_code_assist.retrieve_user_quota_summary_antigravity",
        lambda token, project_id="": {
            "groups": [
                {
                    "displayName": "Gemini Models",
                    "buckets": [
                        {
                            "displayName": "Weekly Limit",
                            "remainingFraction": 0.46,
                            "resetTime": "2030-01-13T16:39:32Z",
                        },
                        {
                            "displayName": "Five Hour Limit",
                            "remainingFraction": 0.95,
                            "resetTime": "2030-01-12T17:32:17Z",
                        },
                    ],
                },
            ],
        },
    )

    snapshot = fetch_account_usage("google-antigravity")

    assert snapshot is not None
    assert snapshot.provider == "google-antigravity"
    assert snapshot.source == "oauth_quota_summary_api"
    assert snapshot.details == (
        "Gemini Models",
        "  Weekly Limit",
        "    46% left",
        "    Resets in 1276d 18h (2030-01-13 16:39 UTC)",
        "  Five Hour Limit",
        "    95% left",
        "    Resets in 1275d 19h (2030-01-12 17:32 UTC)",
    )


def test_fetch_account_usage_antigravity_keeps_valid_quota_when_reset_is_malformed(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "google-antigravity",
            "api_key": "fake-access-token",
            "project_id": "my-project",
        },
    )
    monkeypatch.setattr(
        "agent.antigravity_code_assist.retrieve_user_quota_summary_antigravity",
        lambda token, project_id="": {
            "groups": [
                {
                    "displayName": "Gemini Models",
                    "buckets": [
                        {
                            "displayName": "Weekly Limit",
                            "remainingFraction": 0.75,
                            "resetTime": [],
                        },
                        {
                            "displayName": "Five Hour Limit",
                            "remainingFraction": 0.5,
                            "resetTime": 10**30,
                        },
                    ],
                },
            ],
        },
    )

    snapshot = fetch_account_usage("google-antigravity")

    assert snapshot is not None
    assert snapshot.available
    assert snapshot.details == (
        "Gemini Models",
        "  Weekly Limit",
        "    75% left",
        "  Five Hour Limit",
        "    50% left",
    )


def test_fetch_account_usage_antigravity_ignores_malformed_groups_and_remaining_values(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "google-antigravity",
            "api_key": "fake-access-token",
            "project_id": "my-project",
        },
    )
    monkeypatch.setattr(
        "agent.antigravity_code_assist.retrieve_user_quota_summary_antigravity",
        lambda token, project_id="": {
            "groups": [
                None,
                {"displayName": "Broken", "buckets": "not-a-list"},
                {
                    "displayName": "Gemini Models",
                    "buckets": [
                        [],
                        {"displayName": "NaN", "remainingFraction": float("nan")},
                        {"displayName": "Infinity", "remainingFraction": float("inf")},
                        {"displayName": "Weekly Limit", "remainingFraction": 0.25},
                    ],
                },
            ],
        },
    )

    snapshot = fetch_account_usage("google-antigravity")

    assert snapshot is not None
    assert snapshot.available
    assert snapshot.details == (
        "Gemini Models",
        "  Weekly Limit",
        "    25% left",
    )


def test_fetch_account_usage_antigravity_reports_unavailable_for_non_dict_payload(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "google-antigravity",
            "api_key": "fake-access-token",
            "project_id": "my-project",
        },
    )
    monkeypatch.setattr(
        "agent.antigravity_code_assist.retrieve_user_quota_summary_antigravity",
        lambda token, project_id="": ["not-a-dict"],
    )

    snapshot = fetch_account_usage("google-antigravity")

    assert snapshot is not None
    assert not snapshot.available
    assert "No quota groups reported." in snapshot.unavailable_reason


def test_fetch_account_usage_openrouter_uses_limit_remaining_and_ignores_deprecated_rate_limit(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "sk-test",
        },
    )
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=10.0: _RoutingClient(
            {
                "https://openrouter.ai/api/v1/credits": {
                    "data": {"total_credits": 300.0, "total_usage": 10.92}
                },
                "https://openrouter.ai/api/v1/key": {
                    "data": {
                        "limit": 100.0,
                        "limit_remaining": 70.0,
                        "limit_reset": "monthly",
                        "usage": 12.5,
                        "usage_daily": 0.5,
                        "usage_weekly": 2.0,
                        "usage_monthly": 8.0,
                        "rate_limit": {"requests": -1, "interval": "10s"},
                    }
                },
            }
        ),
    )

    snapshot = fetch_account_usage("openrouter")

    assert snapshot is not None
    assert snapshot.windows == (
        AccountUsageWindow(
            label="API key quota",
            used_percent=30.0,
            detail="$70.00 of $100.00 remaining • resets monthly",
        ),
    )
    assert "Credits balance: $289.08" in snapshot.details
    assert "API key usage: $12.50 total • $0.50 today • $2.00 this week • $8.00 this month" in snapshot.details
    assert all("-1 requests / 10s" not in line for line in render_account_usage_lines(snapshot))


def test_fetch_account_usage_openrouter_omits_quota_window_when_key_has_no_limit(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "sk-test",
        },
    )
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=10.0: _RoutingClient(
            {
                "https://openrouter.ai/api/v1/credits": {
                    "data": {"total_credits": 100.0, "total_usage": 25.5}
                },
                "https://openrouter.ai/api/v1/key": {
                    "data": {
                        "limit": None,
                        "limit_remaining": None,
                        "usage": 25.5,
                        "usage_daily": 1.25,
                        "usage_weekly": 4.5,
                        "usage_monthly": 18.0,
                    }
                },
            }
        ),
    )

    snapshot = fetch_account_usage("openrouter")

    assert snapshot is not None
    assert snapshot.windows == ()
    assert "Credits balance: $74.50" in snapshot.details
    assert "API key usage: $25.50 total • $1.25 today • $4.50 this week • $18.00 this month" in snapshot.details


def test_fetch_account_usage_deepseek_uses_runtime_credentials_without_env_key(monkeypatch):
    """DeepSeek quota discovery must use the runtime resolver like OpenRouter."""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    resolver_calls = []

    def resolve_runtime(requested, explicit_base_url=None, explicit_api_key=None):
        resolver_calls.append((requested, explicit_base_url, explicit_api_key))
        return {"api_key": "runtime-token"}

    monkeypatch.setattr(account_usage, "resolve_runtime_provider", resolve_runtime)
    monkeypatch.setattr(
        account_usage.httpx,
        "Client",
        lambda timeout=10.0: _Client(
            {
                "is_available": True,
                "balance_infos": [{"currency": "USD", "total_balance": "12.34"}],
            }
        ),
    )

    snapshot = fetch_account_usage("deepseek")

    assert resolver_calls == [("deepseek", None, None)]
    assert snapshot is not None
    assert snapshot.provider == "deepseek"
    assert snapshot.details == ("Balance (USD): $12.34",)


def test_fetch_account_usage_deepseek_derives_balance_endpoint_from_runtime_base_url(monkeypatch):
    """A configured DeepSeek-compatible endpoint is used instead of the default host."""
    requested_urls = []

    class CapturingClient(_Client):
        def get(self, url, headers=None):
            requested_urls.append(url)
            return super().get(url, headers=headers)

    monkeypatch.setattr(
        account_usage,
        "resolve_runtime_provider",
        lambda **kwargs: {
            "api_key": "runtime-token",
            "base_url": "https://deepseek-proxy.example/v1/",
        },
    )
    monkeypatch.setattr(
        account_usage.httpx,
        "Client",
        lambda timeout=10.0: CapturingClient(
            {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "12.34"}]}
        ),
    )

    snapshot = fetch_account_usage("deepseek")

    assert snapshot is not None
    assert requested_urls == ["https://deepseek-proxy.example/user/balance"]


def test_fetch_account_usage_opencode_go_reads_dashboard_windows(monkeypatch):
    """The personal-only OpenCode Go scraper exposes parsed dashboard limits."""
    monkeypatch.setenv("OPENCODE_GO_WORKSPACE_ID", "workspace id")
    monkeypatch.setenv("OPENCODE_GO_AUTH_COOKIE", "session-cookie")
    calls = []

    class DashboardResponse:
        text = "rollingUsage:$R[1]={usagePercent:25,resetInSec:3600} weeklyUsage:$R[2]={resetInSec:7200,usagePercent:40}"

        def raise_for_status(self):
            return None

    def fake_get(url, headers, timeout, follow_redirects):
        calls.append((url, headers, timeout, follow_redirects))
        return DashboardResponse()

    monkeypatch.setattr(account_usage.httpx, "get", fake_get)

    snapshot = fetch_account_usage("opencode-go")

    assert snapshot is not None
    assert snapshot.provider == "opencode-go"
    assert [(window.label, window.used_percent) for window in snapshot.windows] == [("5h", 25.0), ("Weekly", 40.0)]
    assert calls[0][0] == "https://opencode.ai/workspace/workspace%20id/go"
    assert calls[0][1]["Cookie"] == "auth=session-cookie"


def test_fetch_account_usage_opencode_go_skips_missing_dashboard_credentials(monkeypatch):
    monkeypatch.delenv("OPENCODE_GO_WORKSPACE_ID", raising=False)
    monkeypatch.delenv("OPENCODE_GO_AUTH_COOKIE", raising=False)

    assert fetch_account_usage("opencode-go") is None


def test_plugin_usage_hook_is_bounded_and_fails_open(monkeypatch):
    """A plugin hook that overruns the shared deadline yields None within deadline+1 s on every surface
    (gateway/TUI call ``fetch_account_usage`` with no bound of their own); built-in fetchers are untouched."""
    import threading
    import time

    from agent import account_usage

    started = threading.Event()

    class _Hang(ProviderProfile):
        def fetch_account_usage(self, *, base_url=None, api_key=None):
            started.set()
            time.sleep(5)
            return AccountUsageSnapshot(provider=self.name, source="late", fetched_at=datetime.now(UTC))

    _register_profile(monkeypatch, _Hang(name="plugin-hang"))
    monkeypatch.setattr(account_usage, "PLUGIN_USAGE_HOOK_DEADLINE_S", 0.3)
    builtin_calls = []
    monkeypatch.setattr(account_usage, "_USAGE_FETCHERS",
                        {"openrouter": lambda base_url, api_key: builtin_calls.append(1)})

    t0 = time.monotonic()
    assert account_usage.fetch_account_usage("plugin-hang") is None
    assert time.monotonic() - t0 < 1.3 and started.is_set()
    account_usage.fetch_account_usage("openrouter")
    assert builtin_calls == [1]


def test_plugin_usage_hook_failure_never_reaches_threading_excepthook(monkeypatch):
    """A raising hook fails open in the caller — it must not die on a worker thread, where
    ``threading.excepthook`` prints a traceback into every ``/usage`` surface."""
    import threading

    from agent import account_usage

    class _Boom(ProviderProfile):
        def fetch_account_usage(self, *, base_url=None, api_key=None):
            raise RuntimeError("boom from plugin")

    _register_profile(monkeypatch, _Boom(name="plugin-boom"))
    monkeypatch.setattr(account_usage, "_USAGE_FETCHERS", {})
    escaped = []
    monkeypatch.setattr(threading, "excepthook", lambda args: escaped.append(args.exc_value))

    assert account_usage.fetch_account_usage("plugin-boom") is None
    for t in threading.enumerate():
        if t is not threading.current_thread() and "account-usage" in t.name:
            t.join(2)
    assert escaped == []


@pytest.mark.parametrize("fetch", [_fetch_portal_account, _billing_fetch_nous_account])
def test_fetch_portal_account_is_wall_clock_bounded(monkeypatch, fetch):
    """A portal that accepts the connection but never answers must release the
    caller at ``timeout``, not when the wedged worker finishes on its own
    (``Executor.__exit__`` used to join it via ``shutdown(wait=True)``) — on the
    /usage path and the /billing path alike (#115982)."""
    release = threading.Event()

    def hanging_portal_fetch(*, force_fresh):
        release.wait(timeout=30)
        return object()

    monkeypatch.setattr(
        "hermes_cli.nous_account.get_nous_portal_account_info", hanging_portal_fetch
    )
    started = time.monotonic()
    try:
        with pytest.raises(concurrent.futures.TimeoutError):
            fetch(timeout=0.5)
    finally:
        release.set()
    assert time.monotonic() - started < 10


def test_fetch_portal_account_returns_value_and_keeps_caller_context(monkeypatch):
    marker = contextvars.ContextVar("portal_fetch_test_marker", default="unset")
    sentinel = object()
    seen = {}

    def probing_portal_fetch(*, force_fresh):
        seen["force_fresh"] = force_fresh
        seen["marker"] = marker.get()
        return sentinel

    monkeypatch.setattr(
        "hermes_cli.nous_account.get_nous_portal_account_info", probing_portal_fetch
    )
    token = marker.set("profile-scope")
    try:
        assert _fetch_portal_account(timeout=5) is sentinel
    finally:
        marker.reset(token)
    assert seen == {"force_fresh": True, "marker": "profile-scope"}


@pytest.mark.parametrize("exc_type", ["ConnectError", "ReadTimeout", "TransportError", "HTTPError"])
def test_fetch_error_cause_carries_no_free_text_from_a_non_status_httpx_error(exc_type):
    """A transport/plugin can put anything in an httpx error's message; only the class is named."""
    import httpx

    from agent.account_usage import describe_fetch_error

    opaque = "opaque-credential-7f3a9c"
    assert describe_fetch_error(getattr(httpx, exc_type)(f"proxy said {opaque}")) == exc_type
