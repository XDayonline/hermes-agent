"""Antigravity model catalog and routing aliases."""

from agent.antigravity_code_assist import parse_agent_model_ids
from agent.gemini_cloudcode_adapter import _resolve_antigravity_model_id
from hermes_cli.models import _PROVIDER_MODELS


def test_antigravity_catalog_has_unique_nonempty_ids():
    models = _PROVIDER_MODELS["google-antigravity"]

    assert models
    assert all(isinstance(model, str) and model for model in models)
    assert len(models) == len(set(models))
    assert not any("flash" in model.lower() for model in models)
    assert not any(model.startswith("gemini-4-carbon-") for model in models)
    assert "gemini-pro-orchestrator" not in models


def test_current_gemini_tier_ids_pass_through():
    # Tier ids encode the thinking level; the upstream wire id is identical.
    for tier in (
        "gemini-4-neon-medium",
        "gemini-4-argon-high", "gemini-4-argon-medium", "gemini-4-argon-low",
        "gemini-4-hydrogen-xhigh", "gemini-4-hydrogen-high", "gemini-4-hydrogen-medium", "gemini-4-hydrogen-low",
        "gemini-pro-orchestrator-neon", "gemini-pro-orchestrator-argon",
    ):
        assert _resolve_antigravity_model_id(tier) == tier


def test_antigravity_flash_tiers_route_to_upstream_ids():
    # Legacy aliases stay available for configs pinned before the tier rename.
    assert _resolve_antigravity_model_id("gemini-3.5-flash-low") == "gemini-3.5-flash-extra-low"
    assert _resolve_antigravity_model_id("gemini-3.5-flash-medium") == "gemini-3.5-flash-low"
    assert _resolve_antigravity_model_id("gemini-3.5-flash-high") == "gemini-3-flash-agent"


def test_antigravity_pro_tiers_pass_through():
    # Keep the picker clean and translate the high tier to the Antigravity
    # upstream wire id only at dispatch time.
    assert _resolve_antigravity_model_id("gemini-3.1-pro-low") == "gemini-3.1-pro-low"
    assert _resolve_antigravity_model_id("gemini-3.1-pro-high") == "gemini-pro-agent"
    assert _resolve_antigravity_model_id("gemini-pro-agent") == "gemini-pro-agent"


def test_antigravity_live_agent_model_groups_preserve_ids_and_filter_noise():
    payload = {
        "agentModelSorts": [
            {
                "displayName": "Recommended",
                "groups": [
                    {
                        "modelIds": [
                            "gemini-4-neon-medium",
                            "gemini-4-hydrogen-medium",
                            "gemini-pro-orchestrator-neon",
                            "gemini-3.8-flash-medium",
                            "chat_23310",
                            "tab_flash_lite_preview",
                            "gemini-4-carbon-disabled",
                        ]
                    }
                ],
            }
        ],
        "models": {
            "gemini-4-carbon-disabled": {"disabled": True},
        },
    }

    # parse_agent_model_ids returns the real upstream IDs directly (no renaming)
    assert parse_agent_model_ids(payload) == [
        "gemini-4-neon-medium",
        "gemini-4-hydrogen-medium",
        "gemini-pro-orchestrator-neon",
    ]
