"""Per-platform streaming defaults + dashboard exposure.

Streaming is smooth on Telegram (native sendMessageDraft) but flickers on
edit-only platforms like Discord and Slack (repeated editMessage). The shipped
defaults encode that: display.platforms.telegram.streaming=true,
.discord.streaming=false, .slack.streaming=false. These are gap-fillers (user
values win via deep-merge) and, because the dashboard schema is generated from
DEFAULT_CONFIG, they automatically appear as editable toggles in the web UI.
"""

from __future__ import annotations


def test_default_per_platform_streaming_flags():
    from hermes_cli.config import DEFAULT_CONFIG
    plats = DEFAULT_CONFIG["display"]["platforms"]
    assert plats["telegram"]["streaming"] is True
    assert plats["discord"]["streaming"] is False
    assert plats["slack"]["streaming"] is False
    # WeCom: native streaming via msgtype: "stream" / aibot_respond_msg.
    assert plats["wecom"]["streaming"] is True




def test_platform_override_false_beats_global_streaming_enabled():
    """LOCAL MOD 2026-10-18: why Koitrin's Telegram never streamed. An explicit
    display.platforms.telegram.streaming: false wins over streaming.enabled:
    true; the turn then builds an interim-commentary-only stream consumer."""
    from gateway.display_config import resolve_display_setting

    cfg = {
        "streaming": {"enabled": True},
        "display": {"streaming": False, "platforms": {"telegram": {"streaming": False}}},
    }
    assert resolve_display_setting(cfg, "telegram", "streaming") is False
    cfg["display"]["platforms"]["telegram"]["streaming"] = True
    assert resolve_display_setting(cfg, "telegram", "streaming") is True
    # display.streaming (CLI-only) never gates the gateway.
    del cfg["display"]["platforms"]
    assert resolve_display_setting(cfg, "telegram", "streaming") is None
