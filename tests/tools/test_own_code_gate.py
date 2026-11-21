"""Local mod (backlog 134 / 104, 21/11/2026): an unattended session never edits Hermes's own code, and a
pip/uv install into Hermes's own Python environment is flagged in every session."""

import os

import pytest

from tools import approval as A
from tools import file_tools_write_guards as G
from tools.approval_detection import (
    RUNTIME_INSTALL_DESCRIPTION, code_installs_packages, detect_dangerous_command, detect_own_code_write,
    detect_runtime_package_install,
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    for name in ("plugins/capgemini", "hermes-agent/tools", "scripts", "agents", "local-tools", "hooks",
                 "skills/freelance/sweep/scripts", "skills/.hub", "cron/workspaces/sweep", "state", "work", "cache"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(G, "_hermes_exempt_homes", lambda: (os.path.realpath(root),))
    monkeypatch.setattr(G, "_own_code_gate_enabled", lambda: True)
    monkeypatch.setattr(G, "_protect_hermes_self_files", lambda: True)
    return root


@pytest.fixture
def asked(monkeypatch):
    """Koitrin's answer to the approval card, mocked: ``asked.answer`` is None (yes) or the reason it was not
    granted; ``asked.calls`` holds what he was shown."""
    class Asked:
        answer = None
        calls: list = []
    Asked.calls = []
    monkeypatch.setattr(G, "ask_own_code_approval", lambda display, description: Asked.calls.append(
        (display, description)) or Asked.answer)
    return Asked


OWN = ["plugins/x.py", "plugins/capgemini/ops.py", "hermes-agent/tools/a.py", "scripts/a.py", "agents/writer.md",
       "local-tools/b.py", "hooks/h.py", "cron/jobs.json", "skills/freelance/sweep/scripts/collect.py"]
FREE = ["cron/workspaces/sweep/note.md", "state/a.json", "work/a.md", "cache/a", "skills/.hub/index.json"]


@pytest.mark.parametrize("rel", OWN)
def test_cron_write_to_own_code_is_refused_with_the_next_step(home, rel):
    msg = G._check_own_code_write([str(home / rel)], unattended=True)
    assert msg and "Hermès's own code" in msg and "A cron session never edits it" in msg
    assert "one line about the error" in msg and f"~/.hermes/{rel}" in msg


INTERACTIVE_ASK = [rel for rel in OWN if not rel.startswith("skills/")]


@pytest.mark.parametrize("rel", INTERACTIVE_ASK)
def test_interactive_write_asks_koitrin_with_path_and_summary_and_runs_on_yes(home, asked, rel):
    out = G._check_own_code_write([str(home / rel)], unattended=False, summary="patch : +12 −9 lignes")
    assert out is None
    display, description = asked.calls[0]
    assert display == f"modifier ~/.hermes/{rel}"
    assert description == (f"Hermès veut modifier son propre code : ~/.hermes/{rel} (patch : +12 −9 lignes). "
                           "Rien n'est écrit sans ton accord.")


@pytest.mark.parametrize("why", ["he refused.", "he did not answer in time (silence is not consent)."])
def test_interactive_write_denied_or_unanswered_is_refused(home, asked, why):
    asked.answer = why
    out = G._check_own_code_write([str(home / "hermes-agent/tools/a.py")], unattended=False)
    assert "Koitrin n'a pas autorisé cette modification (~/.hermes/hermes-agent/tools/a.py)" in out
    assert why in out and "Nothing was written" in out and "Do NOT retry" in out


def test_every_write_asks_again_and_another_file_is_never_covered(home, asked):
    for rel in ("plugins/x.py", "plugins/x.py", "scripts/a.py"):
        assert G._check_own_code_write([str(home / rel)], unattended=False) is None
    assert [d for d, _ in asked.calls] == ["modifier ~/.hermes/plugins/x.py", "modifier ~/.hermes/plugins/x.py",
                                           "modifier ~/.hermes/scripts/a.py"]


def test_multi_file_patch_asks_once_for_all_its_own_code_paths(home, asked, tmp_path):
    G._check_own_code_write([str(home / "plugins/x.py"), str(tmp_path / "other.py"), str(home / "scripts/a.py")],
                            unattended=False)
    assert [d for d, _ in asked.calls] == ["modifier ~/.hermes/plugins/x.py, ~/.hermes/scripts/a.py"]


def test_skills_are_left_to_the_existing_always_ask_gate_and_free_paths_ask_nothing(home, asked, monkeypatch):
    assert G._check_own_code_write([str(home / "skills/freelance/sweep/scripts/collect.py")], unattended=False) is None
    assert G._check_own_code_write([str(home / "state/a.json"), str(home / "work/a.md")], unattended=False) is None
    assert asked.calls == []
    monkeypatch.setattr(G, "_protect_hermes_self_files", lambda: False)  # that gate off: this one asks for skills
    G._check_own_code_write([str(home / "skills/freelance/sweep/scripts/collect.py")], unattended=False)
    assert len(asked.calls) == 1


def test_cron_never_asks(home, asked):
    assert "A cron session never edits it" in G._check_own_code_write([str(home / "plugins/x.py")], unattended=True)
    assert asked.calls == []




def _gateway(monkeypatch, decision):
    """A Telegram-like session: a notify callback is registered, the button round-trip returns ``decision``."""
    approval = A
    import tools.approval_context as ctx
    import tools.approval_gateway_wait as wait
    sent = {}
    monkeypatch.setattr(ctx, "_no_user_can_answer", lambda: False)
    monkeypatch.setattr(ctx, "get_current_session_key", lambda default="default": "sess-1")
    monkeypatch.setitem(approval._gateway_notify_cbs, "sess-1", lambda data: None)

    def fake_wait(session_key, notify_cb, approval_data, surface="gateway"):
        sent.update(approval_data, session_key=session_key)
        return decision
    monkeypatch.setattr(wait, "_await_gateway_decision", fake_wait)
    return sent


def test_gateway_card_has_no_session_or_permanent_button_and_yes_grants_one_operation(monkeypatch):
    sent = _gateway(monkeypatch, {"resolved": True, "choice": "once"})
    assert G.ask_own_code_approval("modifier ~/.hermes/plugins/x.py", "Hermès veut modifier son propre code : …") is None
    assert sent["command"] == "modifier ~/.hermes/plugins/x.py" and sent["session_key"] == "sess-1"
    assert sent["allow_session"] is False and sent["allow_permanent"] is False
    assert sent["pattern_key"] == "hermes_own_code_write"


@pytest.mark.parametrize("decision, fragment", [
    ({"resolved": True, "choice": "deny"}, "he refused"),
    ({"resolved": False, "choice": None}, "did not answer in time"),
    ({"notify_failed": True}, "could not be delivered"),
    ({"cancelled": "turn interrupted"}, "withdrawn"),
])
def test_gateway_no_or_silence_is_not_consent(monkeypatch, decision, fragment):
    _gateway(monkeypatch, decision)
    assert fragment in G.ask_own_code_approval("modifier x", "…")


def test_no_human_channel_fails_closed(monkeypatch):
    import tools.approval_context as ctx
    monkeypatch.setattr(ctx, "_no_user_can_answer", lambda: True)
    assert "nobody is present" in G.ask_own_code_approval("modifier x", "…")


def test_yolo_allowlist_and_smart_mode_do_not_answer_for_him(home, monkeypatch):
    """The file gate never consults them; the terminal gate runs before yolo / mode / allowlist are read."""
    asked_cmds = []
    monkeypatch.setattr(G, "is_unattended_session", lambda: False)
    monkeypatch.setattr(G, "ask_own_code_approval", lambda d, desc: asked_cmds.append(d) or "he refused.")
    monkeypatch.setattr(A, "_yolo_active", lambda: True)
    monkeypatch.setattr(A, "_command_matches_permanent_allowlist", lambda command: True)
    monkeypatch.setattr(A.approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(A, "_smart_verdict", lambda *a, **k: pytest.fail("the guardian must not decide this"))
    command = "sed -i 's/a/b/' ~/.hermes/plugins/capgemini/ops.py"
    for check in (A.check_all_command_guards, A.check_dangerous_command):
        result = check(command, "local")
        assert result["approved"] is False and "Koitrin n'a pas autorisé cette modification" in result["message"]
    assert asked_cmds == [command, command]


def test_summaries_for_the_card(home):
    target = home / "plugins/x.py"
    assert G.write_summary(str(target), "a\nb\n") == "nouveau fichier, 2 lignes"
    target.write_text("1\n2\n3\n")
    assert G.write_summary(str(target), "a\nb\n") == "réécriture complète : 3 → 2 lignes"
    assert G.patch_summary("replace", "old\nline", "    new = 1\nb\nc", None) == (
        "remplacement : −2 +3 lignes, commence par « new = 1 »")
    v4a = "*** Begin Patch\n*** Update File: x.py\n@@\n-old\n+new\n+more\n*** End Patch"
    assert G.patch_summary("patch", None, None, v4a) == "patch : +2 −1 lignes"


@pytest.mark.parametrize("rel", FREE)
def test_cron_workspaces_and_state_stay_writable(home, rel, tmp_path):
    assert G._check_own_code_write([str(home / rel), str(tmp_path / "atlas/note.md")], unattended=True) is None


def test_symlink_into_own_code_is_refused(home, tmp_path):
    link = tmp_path / "shortcut.py"
    link.symlink_to(home / "plugins/capgemini/ops.py")
    assert G._check_own_code_write([str(link)], unattended=True)


def test_config_key_turns_the_gate_off(home, monkeypatch):
    monkeypatch.setattr(G, "_own_code_gate_enabled", lambda: False)
    assert G._check_own_code_write([str(home / "plugins/x.py")], unattended=True) is None


def test_cron_session_is_unattended_and_a_plain_session_is_not(monkeypatch):
    for name in ("HERMES_CRON_SESSION", "HERMES_KANBAN_TASK", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    assert G.is_unattended_session() is False
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    assert G.is_unattended_session() is False
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    assert G.is_unattended_session() is True


def test_patch_tool_precheck_refuses_in_cron_and_asks_in_an_interactive_session(home, asked, monkeypatch):
    from tools import file_tools
    target = str(home / "plugins/x.py")
    monkeypatch.setattr(file_tools, "_check_protected_instruction_write", lambda paths, task_id="default": None)
    monkeypatch.setattr(G, "is_unattended_session", lambda: True)
    assert "Hermès's own code" in file_tools._write_precheck_error([target], [], "default", False)
    assert asked.calls == []
    monkeypatch.setattr(G, "is_unattended_session", lambda: False)
    assert file_tools._write_precheck_error([target], [], "default", False, "patch : +1 −1 lignes") is None
    assert "(patch : +1 −1 lignes)" in asked.calls[0][1]
    asked.answer = "he refused."
    assert "Koitrin n'a pas autorisé" in file_tools._write_precheck_error([target], [], "default", False)


# ── terminal side ──────────────────────────────────────────────────────

H = "~/.hermes"
SHELL_WRITES = [
    f"sed -i 's/a/b/' {H}/plugins/capgemini/ops.py",
    f"echo x > {H}/scripts/a.py",
    f"echo x >> {H}/cron/jobs.json",
    f"cat <<'EOF' > {H}/plugins/x.py\nprint(1)\nEOF",
    f"cp /tmp/ops.py {H}/plugins/capgemini/ops.py",
    f"mv /tmp/a {H}/hermes-agent/tools/a.py && echo ok",
    f"rm {H}/plugins/capgemini/ops.py",
    f"tee {H}/local-tools/x.py < /tmp/x",
    f"python3 -c \"open('{H}/plugins/capgemini/ops.py','w').write('x')\"",
    f"python3 - <<'PY'\nfrom pathlib import Path\nPath('{H}/plugins/x.py').write_text('a')\nPY",
    f"cd {H}/plugins/capgemini && sed -i 's/a/b/' ops.py",
    f"cd {H}/plugins/capgemini; echo x > ops.py",
    f"cd {H}/hermes-agent && git apply /tmp/p.diff",
    f"echo x > {H}/skills/freelance/sweep/scripts/collect.py",
    "echo x > $HERMES_HOME/plugins/a.py",
]
SHELL_READS = [
    f"cat {H}/plugins/capgemini/ops.py",
    f"python3 {H}/skills/freelance/sweep/scripts/collect.py > {H}/cron/workspaces/freelance-sweep/out.json 2>&1",
    f"cd {H}/skills/freelance/sweep && python3 scripts/collect.py --out /tmp/x.json > /tmp/log 2>&1",
    f"cp {H}/plugins/capgemini/ops.py /tmp/ops.py && echo ok",
    f"grep -rn foo {H}/hermes-agent/tools | head",
    f"echo x > {H}/state/a.json",
    f"echo x >> {H}/cron/workspaces/sweep/note.md",
    "sed -i s/a/b/ ~/atlas/note.md",
    f"cd {H}/plugins/capgemini && python3 -m pytest tests -q 2>&1 | tail -5",
    f"python3 -c \"import json;print(json.load(open('{H}/cron/jobs.json')))\"",
    f"cd {H}/scripts && python3 x.py 2>/dev/null",
    f"echo x > {H}/skills/.hub/cache.json",
]


@pytest.mark.parametrize("command", SHELL_WRITES)
def test_shell_write_into_own_code_is_detected(command):
    assert detect_own_code_write(command)


def test_absolute_home_spelling_is_detected():
    absolute = os.path.join(os.path.expanduser("~"), ".hermes", "plugins", "capgemini", "ops.py")
    assert detect_own_code_write(f"sed -i 's/a/b/' {absolute}")


@pytest.mark.parametrize("command", SHELL_READS)
def test_reads_and_workspace_writes_are_not(command):
    assert detect_own_code_write(command) is None


def test_terminal_guard_refuses_in_cron_and_asks_in_an_interactive_session(monkeypatch):
    command = f"sed -i 's/a/b/' {H}/plugins/capgemini/ops.py"
    shown = []
    answer = {"why": None}
    monkeypatch.setattr(G, "_own_code_gate_enabled", lambda: True)
    monkeypatch.setattr(G, "ask_own_code_approval", lambda d, desc: shown.append((d, desc)) or answer["why"])
    monkeypatch.setattr(G, "is_unattended_session", lambda: True)
    blocked = A._own_code_block(command)
    assert blocked["approved"] is False and "A cron session never edits it" in blocked["message"]
    assert shown == [] and A._own_code_block(f"cat {H}/plugins/capgemini/ops.py") is None
    monkeypatch.setattr(G, "is_unattended_session", lambda: False)
    granted = A._own_code_block(command)
    assert granted["approved"] is True and granted["user_approved"] is True
    assert shown[0] == (command, "Hermès veut modifier son propre code par le terminal. Rien n'est exécuté sans ton accord.")
    answer["why"] = "he did not answer in time (silence is not consent)."
    refused = A._own_code_block(command)
    assert refused["approved"] is False and "Koitrin n'a pas autorisé cette modification" in refused["message"]
    assert A._own_code_block(f"cat {H}/plugins/capgemini/ops.py") is None and len(shown) == 2
    monkeypatch.setattr(G, "_own_code_gate_enabled", lambda: False)  # the kill switch
    assert A._own_code_block(command) is None


# ── pip / uv into Hermes's own environment ─────────────────────────────

INSTALLS = [
    "pip install -q vastai", "pip3 install vastai", "python -m pip install x", "python3 -m pip install --upgrade x",
    "uv pip install x", "uv add requests", "cd /tmp && pip install x", "sudo pip install x",
    f"{H}/hermes-agent/venv/bin/pip install x", f"{H}/hermes-agent/venv/bin/python -m pip install x",
    f"uv pip install --python {H}/installs/53d/environments/06/venv/bin/python x",
    f"source {H}/hermes-agent/venv/bin/activate && pip install x", "venv/bin/pip install x",
]
OTHER_ENVS = [
    "python3 -m venv /tmp/v && /tmp/v/bin/pip install vastai",
    "python3 -m venv /tmp/v && source /tmp/v/bin/activate && pip install vastai",
    "uv venv /tmp/v && uv pip install --python /tmp/v/bin/python x",
    "pip install --target /tmp/libs x", "VIRTUAL_ENV=/tmp/v uv pip install x",
    "cd ~/Documents/projects/foo && uv add x", "cd ~/Documents/projects/foo && .venv/bin/pip install x",
    "pip list", "pip show x", "pip download x", "uv run --with x script.py", "uv tool install ruff",
    'echo "pip install x"', 'grep -rn "pip install" .', "npm install x", 'git commit -m "docs: pip install note"',
]


@pytest.mark.parametrize("command", INSTALLS)
def test_install_into_hermes_runtime_is_flagged(command):
    assert detect_runtime_package_install(command) == RUNTIME_INSTALL_DESCRIPTION
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", OTHER_ENVS)
def test_install_into_a_named_other_environment_is_not(command):
    assert detect_runtime_package_install(command) is None


def test_the_07_11_command_is_flagged_under_the_install_key():
    assert detect_dangerous_command("pip install -q vastai") == (
        True, RUNTIME_INSTALL_DESCRIPTION, RUNTIME_INSTALL_DESCRIPTION)


def test_execute_code_script_that_installs_is_recognised():
    assert code_installs_packages("subprocess.run(['pip', 'install', '-q', 'vastai'])")
    assert code_installs_packages("subprocess.run([sys.executable, '-m', 'pip', 'install', 'x'])")
    assert code_installs_packages("os.system('uv pip install x')")
    assert not code_installs_packages("print('pip is a package manager')")
