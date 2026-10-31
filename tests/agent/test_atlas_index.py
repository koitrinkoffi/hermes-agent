"""Local mod: the Atlas index rendered right after SOUL.md."""

from agent.atlas_index import MAX_CHARS, render


def _note(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_lines_hold_description_and_headings(tmp_path):
    _note(tmp_path, "2 AREAS/Freelance/Profil freelance.md",
          "# Profil\n## TJM\nx\n## Disponibilité pour les appels (lundi-vendredi)\ny\n")
    _note(tmp_path, "1 PROJECTS/Mission/Mission.md",
          "---\ndescription: Trouver une mission\n---\n## Summary\n## Objectif\n")
    _note(tmp_path, "0 INBOX/capture.md", "a")
    _note(tmp_path, "9 ARCHIVE/Old/Old.md", "a")
    _note(tmp_path, "_REVIEW/draft.md", "## Hidden")
    out = render(tmp_path)
    assert "- 2 AREAS/Freelance/Profil freelance.md — TJM · Disponibilité pour les appels" in out
    assert "- 1 PROJECTS/Mission/ (context note) — Trouver une mission | Objectif" in out
    assert "- 0 INBOX/ — 1 captured note(s) not filed yet" in out
    assert "- 9 ARCHIVE/ — Old" in out
    assert "Hidden" not in out and "Summary" not in out


def test_missing_folder_renders_nothing(tmp_path):
    assert render(tmp_path / "nope") == ""


def test_large_atlas_stays_under_budget(tmp_path):
    for i in range(200):
        _note(tmp_path, f"3 RESOURCES/2026-10-{i:03d} note.md",
              "".join(f"## Heading number {j}\n" for j in range(12)))
    assert len(render(tmp_path)) <= MAX_CHARS


def _agent(tmp_path, **kw):
    from types import SimpleNamespace
    base = dict(_atlas_index=True, _atlas_every_turn=True, _atlas_path=str(tmp_path),
                load_soul_identity=False, skip_context_files=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_system_prompt_part_follows_soul_only(tmp_path):
    from agent.system_prompt import _atlas_index_parts
    _note(tmp_path, "2 AREAS/A.md", "## TJM\n")
    assert _atlas_index_parts(_agent(tmp_path), True)[0].startswith("# Atlas index")
    assert _atlas_index_parts(_agent(tmp_path), False) == []  # no SOUL.md: default identity, no index
    assert _atlas_index_parts(_agent(tmp_path, _atlas_index=False), True) == []
    assert _atlas_index_parts(_agent(tmp_path / "missing"), True) == []


def test_every_turn_appends_after_plugin_context(tmp_path):
    from agent.turn_context import _append_atlas_index
    _note(tmp_path, "2 AREAS/A.md", "## TJM\n")
    out = _append_atlas_index(_agent(tmp_path), "plugin ctx")
    assert out.startswith("plugin ctx\n\n# Atlas index")
    assert _append_atlas_index(_agent(tmp_path), "").startswith("# Atlas index")
    assert _append_atlas_index(_agent(tmp_path, _atlas_every_turn=False), "x") == "x"
    # Subagents (context files skipped, no SOUL identity) never get it.
    assert _append_atlas_index(_agent(tmp_path, skip_context_files=True), "x") == "x"
    assert _append_atlas_index(
        _agent(tmp_path, skip_context_files=True, load_soul_identity=True), "").startswith("# Atlas index")


def test_config_defaults_and_overrides():
    from types import SimpleNamespace
    from agent.agent_init import _apply_atlas_config
    a = SimpleNamespace()
    _apply_atlas_config(a, {})
    assert (a._atlas_index, a._atlas_every_turn, a._atlas_path) == (True, True, "~/atlas")
    _apply_atlas_config(a, {"atlas": {"index": False, "every_turn": False, "path": "/x"}})
    assert (a._atlas_index, a._atlas_every_turn, a._atlas_path) == (False, False, "/x")
