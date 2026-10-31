"""Local mod: the Atlas index, one line per note, rendered right after SOUL.md.

Atlas is Koitrin's folder of facts (config ``atlas.path``, default ~/atlas).
The index is rebuilt every time the system prompt is built (session start,
compaction, resume), so there is nothing to maintain: a line is the note's
path, its frontmatter ``description`` when it has one, and its ``##``
headings. A note added, renamed or given a new section shows up in the next
build. ``atlas.index: false`` turns it off.
"""

import re
from pathlib import Path

SKIP_DIRS = {"_REVIEW", "transcripts", ".obsidian", ".git", ".trash"}
# Template headings every context note has; they say nothing about the content.
SKIP_HEADINGS = {"Summary", "Contents", "Key Notes"}
# ~1,000 tokens. Past it, lines get shorter (see _line) rather than dropped.
MAX_CHARS = 4000

HEADER = (
    "# Atlas index\n"
    "Built from {root} when this conversation started. Each line is a note "
    "and the sections it holds. These notes are Koitrin's facts: when a task "
    "touches a section listed here (an hour to propose, a rate, a person, a "
    "project), read that note before acting or drafting."
)


def _line(root, path, level=0):
    """level 0: description + headings; 1: dated notes lose their headings;
    2: at most 5 headings; 3: path only for dated notes, description only elsewhere."""
    text = path.read_text(encoding="utf-8", errors="replace")
    desc = ""
    fm = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if fm:
        m = re.search(r"^description:\s*(.+)$", fm.group(1), re.MULTILINE)
        if m:
            desc = m.group(1).strip().strip("\"'")
    heads = [re.sub(r"\s*\(.*?\)", "", h) for h in re.findall(r"^## +(.+?)\s*$", text, re.MULTILINE)
             if h not in SKIP_HEADINGS]
    if level >= 1 and re.match(r"\d{4}-\d{2}-\d{2}", path.stem):
        heads = []
    if level >= 2:
        heads = heads[:5]
    if level >= 3 and desc:
        heads = []
    rel = path.relative_to(root).as_posix()
    if path.stem == path.parent.name:  # the folder's context note
        rel = path.parent.relative_to(root).as_posix() + "/ (context note)"
    parts = [p for p in (desc, " · ".join(heads)) if p]
    return f"- {rel}" + (f" — {' | '.join(parts)}" if parts else "")


def render(root):
    """The index text, or "" when the folder does not exist."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return ""
    notes, archived, inbox = [], [], 0
    for p in sorted(root.rglob("*.md")):
        rel = p.relative_to(root)
        if SKIP_DIRS & set(rel.parts):
            continue
        top = rel.parts[0]
        if top.startswith("0"):
            inbox += 1
        elif top.startswith("9"):
            archived.append(rel.parent.name if len(rel.parts) > 2 else p.stem)
        else:
            notes.append(p)
    tail = []
    if inbox:
        tail.append(f"- 0 INBOX/ — {inbox} captured note(s) not filed yet")
    if archived:
        tail.append("- 9 ARCHIVE/ — " + ", ".join(sorted(set(archived))))
    header = HEADER.format(root=root)
    for level in range(4):
        text = "\n".join([header, *(_line(root, p, level) for p in notes), *tail])
        if len(text) <= MAX_CHARS:
            return text
    return text[:MAX_CHARS].rsplit("\n", 1)[0]
