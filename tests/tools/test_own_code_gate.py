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
    return root


OWN = ["plugins/x.py", "plugins/capgemini/ops.py", "hermes-agent/tools/a.py", "scripts/a.py", "agents/writer.md",
       "local-tools/b.py", "hooks/h.py", "cron/jobs.json", "skills/freelance/sweep/scripts/collect.py"]
FREE = ["cron/workspaces/sweep/note.md", "state/a.json", "work/a.md", "cache/a", "skills/.hub/index.json"]


@pytest.mark.parametrize("rel", OWN)
def test_cron_write_to_own_code_is_refused_with_the_next_step(home, rel):
    msg = G._check_own_code_write([str(home / rel)], unattended=True)
    assert msg and "Hermès's own code" in msg and "A cron session never edits it" in msg
    assert "one line about the error" in msg and f"~/.hermes/{rel}" in msg


@pytest.mark.parametrize("rel", OWN)
def test_interactive_session_keeps_todays_behaviour(home, rel):
    assert G._check_own_code_write([str(home / rel)], unattended=False) is None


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


def test_patch_tool_precheck_refuses_in_cron_only(home, monkeypatch):
    from tools import file_tools
    target = str(home / "plugins/x.py")
    monkeypatch.setattr(file_tools, "_check_protected_instruction_write", lambda paths, task_id="default": None)
    monkeypatch.setattr(G, "is_unattended_session", lambda: True)
    assert "Hermès's own code" in file_tools._write_precheck_error([target], [], "default", False)
    monkeypatch.setattr(G, "is_unattended_session", lambda: False)
    assert file_tools._write_precheck_error([target], [], "default", False) is None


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


def test_terminal_guard_refuses_in_cron_and_not_in_an_interactive_session(monkeypatch):
    command = f"sed -i 's/a/b/' {H}/plugins/capgemini/ops.py"
    monkeypatch.setattr(G, "_own_code_gate_enabled", lambda: True)
    monkeypatch.setattr(G, "is_unattended_session", lambda: True)
    blocked = A._own_code_block(command)
    assert blocked["approved"] is False and "A cron session never edits it" in blocked["message"]
    assert A._own_code_block(f"cat {H}/plugins/capgemini/ops.py") is None
    monkeypatch.setattr(G, "is_unattended_session", lambda: False)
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
