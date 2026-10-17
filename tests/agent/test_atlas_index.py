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
