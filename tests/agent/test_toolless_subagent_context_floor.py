"""Local mod (27/11/2026): a toolless delegated subagent (writer-pro) may run below the 64K floor,
down to TOOLLESS_SUBAGENT_MINIMUM_CONTEXT_LENGTH; every other agent keeps the 64K floor."""
from types import SimpleNamespace

import pytest

from agent.agent_init import _enforce_minimum_context


def _agent(ctx, platform="subagent", tools=None):
    return SimpleNamespace(
        context_compressor=SimpleNamespace(context_length=ctx), _ollama_num_ctx=None,
        base_url="http://localhost:13305/v1", provider="custom", _config_context_length=None,
        model="gemma-4-12B", platform=platform, tools=tools,
    )


def test_toolless_subagent_runs_on_16k():
    _enforce_minimum_context(_agent(16_384))
    _enforce_minimum_context(_agent(16_384, tools=[]))


def test_toolless_subagent_still_has_a_floor():
    with pytest.raises(ValueError, match="below the minimum"):
        _enforce_minimum_context(_agent(8_192))


def test_subagent_with_tools_keeps_the_64k_floor():
    with pytest.raises(ValueError, match="below the minimum"):
        _enforce_minimum_context(_agent(16_384, tools=[{"function": {"name": "web_search"}}]))


@pytest.mark.parametrize("platform", ["telegram", "cron", "cli"])
def test_sessions_and_crons_keep_the_64k_floor(platform):
    with pytest.raises(ValueError, match="below the minimum"):
        _enforce_minimum_context(_agent(16_384, platform=platform))
