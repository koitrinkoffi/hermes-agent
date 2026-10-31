"""hermes-mods: Koitrin decides when Hermes learns (two opt-in config switches).

- memory.tool_learning_hints: false drops the memory-tool description lines that route
  task-learned knowledge to skill_manage and present memory as a place for lessons.
- security.protect_hermes_self_files: true gates write_file/patch into SOUL.md, memories/,
  skills/ (except .hub) and prompts/ through the protected-instruction approval, and flags
  shell writes to the same paths as dangerous.
"""
import os
from unittest.mock import patch

import pytest

import tools.approval_detection as ad
import tools.file_tools_write_guards as guards
import tools.memory_tool as mt


class TestMemoryLearningHints:
    def _description(self, hints):
        with patch.object(mt, "_memory_tool_learning_hints", return_value=hints):
            return mt._build_memory_schema_overrides()["description"]

    def test_default_keeps_upstream_text(self):
        text = self._description(True)
        assert "skill_manage" in text
        assert "lessons" in text

    def test_off_drops_skill_routing_and_lessons(self):
        text = self._description(False)
        assert "via skill_manage" not in text
        assert "lessons" not in text
        assert "Memory is injected into every turn and must stay small." in text

    def test_config_read(self):
        with patch("hermes_cli.config.load_config_readonly",
                   return_value={"memory": {"tool_learning_hints": False}}):
            assert mt._memory_tool_learning_hints() is False
        with patch("hermes_cli.config.load_config_readonly", return_value={}):
            assert mt._memory_tool_learning_hints() is True


class TestProtectHermesSelfFiles:
    @pytest.fixture
    def home(self, tmp_path, monkeypatch):
        home = tmp_path / "hermes"
        (home / "skills" / ".hub").mkdir(parents=True)
        (home / "memories").mkdir()
        real = os.path.realpath(home)
        monkeypatch.setattr(guards, "_hermes_exempt_homes", lambda: (real,))
        return home

    @pytest.mark.parametrize("rel, label", [
        ("SOUL.md", "SOUL.md"),
        ("memories/MEMORY.md", os.path.join("memories", "MEMORY.md")),
        ("skills/x/SKILL.md", os.path.join("skills", "x", "SKILL.md")),
        ("prompts/p.md", os.path.join("prompts", "p.md")),
        ("skills/.hub/cache.json", None),
        ("cron/jobs.json", None),
    ])
    def test_switch_on_gates_steering_files(self, home, rel, label):
        with patch.object(guards, "_protect_hermes_self_files", return_value=True):
            reason = guards._protected_instruction_reason(
                str(home / rel), enabled=True, extra_patterns=[])
        assert reason == label

    def test_switch_off_keeps_home_exemption(self, home):
        with patch.object(guards, "_protect_hermes_self_files", return_value=False):
            assert guards._protected_instruction_reason(
                str(home / "skills" / "x" / "SKILL.md"), enabled=True, extra_patterns=[]) is None

    @pytest.mark.parametrize("command, dangerous", [
        ("sed -i s/a/b/ ~/.hermes/skills/x/SKILL.md", True),
        ("cp notes.md ~/.hermes/memories/MEMORY.md", True),
        ("tee -a $HERMES_HOME/prompts/p.md < x", True),
        ("rm ~/.hermes/skills/x/SKILL.md", True),
        ("cat ~/.hermes/skills/x/SKILL.md", False),
        ("echo x > ~/.hermes/skills/.hub/cache.json", False),
    ])
    def test_terminal_writes_flagged_when_on(self, command, dangerous):
        with patch.object(ad, "_protect_hermes_self_files_enabled", return_value=True):
            assert ad.detect_dangerous_command(command)[0] is dangerous

    def test_terminal_write_not_flagged_when_off(self):
        with patch.object(ad, "_protect_hermes_self_files_enabled", return_value=False):
            assert ad.detect_dangerous_command("sed -i s/a/b/ ~/.hermes/skills/x/SKILL.md")[0] is False
