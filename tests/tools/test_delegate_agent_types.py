"""Local mod: named subagent types and per-block prompt overrides (tools/delegate_agent_types.py,
agent/system_prompt.py). Ported from the 0.21 fork on 2026-10-31: test_agent_types_and_prompt_overrides.py
and tests/tools/test_delegate_context_files.py."""

import json
import threading
import types
from unittest.mock import MagicMock, patch

import pytest

from tools import delegate_agent_types as T


# ── Prompt block overrides ──────────────────────────────────────────────

@pytest.fixture
def sp(tmp_path, monkeypatch):
    from agent import system_prompt
    monkeypatch.setattr(system_prompt, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(system_prompt, "_agent_home", lambda agent: None)
    (tmp_path / "prompts").mkdir()
    return system_prompt


def test_prompt_override_absent_file_keeps_upstream(sp):
    assert sp._prompt_override(object(), "task_completion", "DEFAULT") == "DEFAULT"


def test_prompt_override_file_replaces_and_empty_file_drops(sp, tmp_path):
    (tmp_path / "prompts/task_completion.md").write_text("# Mine\ncustom text\n", encoding="utf-8")
    (tmp_path / "prompts/google_guidance.md").write_text("", encoding="utf-8")
    assert sp._prompt_override(object(), "task_completion", "DEFAULT") == "# Mine\ncustom text"
    assert sp._prompt_override(object(), "google_guidance", "DEFAULT") == ""
    assert sp._prompt_override(object(), "skills_index", None) is None


def test_tool_guidance_blocks_are_overridden(sp, tmp_path):
    (tmp_path / "prompts/session_search_guidance.md").write_text("MY SEARCH", encoding="utf-8")
    (tmp_path / "prompts/skills_guidance.md").write_text("", encoding="utf-8")
    agent = types.SimpleNamespace(valid_tool_names={"session_search", "skill_manage"}, _kanban_worker_guidance=None)
    assert sp._tool_guidance_block(agent) == "MY SEARCH"


def test_skills_index_override_replaces_the_generated_index(sp, tmp_path):
    (tmp_path / "prompts/skills_index.md").write_text("# Skills\ncurated", encoding="utf-8")
    agent = types.SimpleNamespace(valid_tool_names={"skill_view"})
    assert sp._skills_prompt(agent) == "# Skills\ncurated"
    assert sp._skills_prompt(types.SimpleNamespace(valid_tool_names={"terminal"})) == ""


def test_bare_prompt_agent_gets_empty_tiers():
    from agent import system_prompt
    agent = types.SimpleNamespace(_bare_prompt=True)
    assert system_prompt.build_system_prompt_parts(agent) == {"stable": "", "context": "", "volatile": ""}


# ── Agent-type definitions ──────────────────────────────────────────────

@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    (tmp_path / "agents").mkdir()
    return tmp_path


def _write_type(home, name, content):
    (home / "agents" / f"{name}.md").write_text(content, encoding="utf-8")


def test_load_parses_none_tools_sync_and_body(home):
    _write_type(home, "writer", "---\ntools: none\nsync: true\n---\nBody text.\n")
    t = T.load_agent_type("writer")
    assert (t["tools"], t["sync"], t["model"], t["prompt"]) == ("none", True, None, "Body text.")


def test_load_parses_tool_list_model_fallback_and_context(home):
    _write_type(home, "w", "---\ntools: file, web\nmodel: ollama-cloud:gemma4:31b\nfallback: inherit\n"
                           "context_files:\n  - path: /x/{lang}.md\n    title: T\ncontext_command: ~/c.py\n---\nb")
    t = T.load_agent_type("w")
    assert t["tools"] == ["file", "web"] and t["model"] == "ollama-cloud:gemma4:31b" and t["fallback"] == "inherit"
    assert t["context_files"] == [{"path": "/x/{lang}.md", "title": "T"}] and t["context_command"] == "~/c.py"


def test_load_unknown_lists_available_and_bad_values_refuse(home):
    _write_type(home, "writer", "---\ntools: none\n---\nBody.\n")
    _write_type(home, "bad", "---\ntools: 42\n---\nBody.\n")
    _write_type(home, "bad2", "---\nfallback: other\n---\nBody.\n")
    with pytest.raises(ValueError, match="writer"):
        T.load_agent_type("nope")
    for name in ("bad", "bad2"):
        with pytest.raises(ValueError):
            T.load_agent_type(name)


def test_reasoning_effort_is_parsed_validated_and_applied_to_the_route(home):
    from tools.delegate_tool_routes import TaskRoute
    _write_type(home, "w", "---\nreasoning_effort: high\n---\nb")
    _write_type(home, "plain", "---\n---\nb")
    _write_type(home, "bad", "---\nreasoning_effort: loud\n---\nb")
    w, plain = T.load_agent_type("w"), T.load_agent_type("plain")
    assert w["reasoning_effort"] == "high" and plain["reasoning_effort"] is None
    with pytest.raises(ValueError, match="reasoning_effort"):
        T.load_agent_type("bad")
    route = TaskRoute({"model": "m"}, {}, reasoning_effort="xhigh")
    assert T.apply_type_reasoning(route, w).reasoning_effort == "high"
    assert T.apply_type_reasoning(route, plain).reasoning_effort == "xhigh"
    assert T.apply_type_reasoning(route, None) is route


def test_resolve_task_types_per_task_beats_top_level(home):
    _write_type(home, "a", "---\n---\nA")
    _write_type(home, "b", "---\n---\nB")
    got, err = T.resolve_task_types([{"agent_type": "b"}, {}], "a")
    assert err is None and [g["name"] for g in got] == ["b", "a"]
    assert T.resolve_task_types([{"agent_type": "zz"}])[1].startswith("Unknown agent_type 'zz'")


def test_typed_child_prompt_is_the_type_body_only():
    p = T.child_system_prompt({"prompt": "TYPE BODY"}, "G", "C")
    assert p == "TYPE BODY\n\nYOUR TASK:\nG\n\nCONTEXT:\nC"


def test_child_toolsets_whitelist_only_when_none_asked():
    assert T.child_toolsets({"tools": ["file"]}, None) == ["file"]
    assert T.child_toolsets({"tools": "none"}, None) is None  # applied after the generic resolution
    assert T.child_toolsets(None, ["web"]) == ["web"]


# ── context_files / context_command ─────────────────────────────────────

@pytest.fixture
def writer_type(tmp_path):
    (tmp_path / "rules-fr.md").write_text("RÈGLES FR", encoding="utf-8")
    (tmp_path / "rules-en.md").write_text("RULES EN", encoding="utf-8")
    guide = tmp_path / "guide.md"
    guide.write_text("---\ntags: [x]\n---\n# Guide\nligne entière du guide", encoding="utf-8")
    return {"name": "writer-test", "context_files": [{"path": str(tmp_path / "rules-{lang}.md")},
                                                     {"path": str(guide), "title": "GUIDE :"}]}


def test_parent_text_before_brief_is_replaced_by_the_files(writer_type):
    out = T.compose_context(writer_type, "RÈGLES résumées par le parent\n\nBRIEF :\nLANGUE : fr\nCANAL : linkedin")
    assert out == ("RÈGLES FR\n\nGUIDE :\n---\n# Guide\nligne entière du guide\n---\n\n"
                   "BRIEF :\nLANGUE : fr\nCANAL : linkedin")


def test_language_label_picks_rules_and_unknown_falls_back_to_english(writer_type):
    assert T.compose_context(writer_type, "BRIEF :\nLANGUAGE : en").startswith("RULES EN")
    assert T.compose_context(writer_type, "BRIEF :\nLANGUE : de").startswith("RULES EN")
    assert T.compose_context(writer_type, "BRIEF :\nCHANNEL : email").startswith("RÈGLES FR")


def test_missing_file_refuses_and_untyped_context_is_untouched(writer_type, tmp_path):
    assert T.compose_context({"name": "reader"}, "texte libre") == "texte libre"
    writer_type["context_files"].append({"path": str(tmp_path / "absent.md")})
    with pytest.raises(ValueError, match="cannot read"):
        T.compose_context(writer_type, "BRIEF :\nLANGUE : fr")


def _script(tmp_path, body):
    p = tmp_path / "ctx.py"
    p.write_text("import sys\nbrief = sys.stdin.read()\n" + body, encoding="utf-8")
    return str(p)


def test_command_output_goes_between_files_and_brief(writer_type, tmp_path):
    writer_type["context_command"] = _script(tmp_path, "print('THE THREAD :', 'THREAD' in brief)")
    out = T.compose_context(writer_type, "résumé du parent\nBRIEF :\nCHANNEL : linkedin\nTHREAD : x")
    assert "résumé du parent" not in out
    assert out.index("GUIDE :") < out.index("THE THREAD : True") < out.index("BRIEF :")


def test_command_refusal_refuses_the_call(writer_type, tmp_path):
    writer_type["context_command"] = _script(tmp_path, "print('The BRIEF has no THREAD line'); sys.exit(2)")
    tasks, err = T.compose_task_contexts([{"goal": "g", "context": "BRIEF :\nCHANNEL : linkedin"}], [writer_type])
    assert tasks == [] and "no THREAD line" in err


# ── model route ─────────────────────────────────────────────────────────

def test_provider_prefix_split(monkeypatch):
    monkeypatch.setattr(T, "_known_provider_slugs", lambda: {"ollama-cloud", "custom", "custom:lemonade"})
    assert T.split_provider_model("ollama-cloud:gemma4:31b") == ("ollama-cloud", "gemma4:31b")
    assert T.split_provider_model("custom:lemonade:Qwen3.5-4B") == ("custom:lemonade", "Qwen3.5-4B")
    assert T.split_provider_model("gemma4:31b") == (None, "gemma4:31b")


def test_openrouter_prefix_is_known():
    # openrouter lives outside PROVIDER_REGISTRY; writer-pro pins it since 17/11.
    assert "openrouter" in T._known_provider_slugs()
    assert T.split_provider_model("openrouter:google/gemma-4-26b-a4b-it:free") == (
        "openrouter", "google/gemma-4-26b-a4b-it:free")


def test_route_config_pins_the_model_and_inherits_the_session_model_as_fallback(monkeypatch):
    monkeypatch.setattr(T, "_known_provider_slugs", lambda: {"ollama-cloud"})
    parent = types.SimpleNamespace(provider="custom:halogen", model="halogen-qwen", base_url="http://h/v1")
    cfg = T.route_config({"model": "ollama-cloud:gemma4:31b", "fallback": "inherit"}, parent)
    assert cfg == {"model": "gemma4:31b", "provider": "ollama-cloud", "fallback_providers": [
        {"provider": "custom:halogen", "model": "halogen-qwen", "base_url": "http://h/v1"}]}
    assert T.route_config({"model": "x"}, parent)["fallback_providers"] == []
    assert T.route_config({"model": None}, parent) is None


# ── writer ledger ───────────────────────────────────────────────────────

def test_writer_outputs_are_recorded_for_the_send_guard(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(T, "WRITER_LEDGER", str(ledger))
    kinds = [{"name": "writer-pro", "context_files": [{"path": "x"}]}, {"name": "reader"}]
    tasks = [{"context": "BRIEF :\nCHANNEL : linkedin\nRECIPIENT : Daniel\nTHREAD : 2-abc"}, {"context": ""}]
    result = json.dumps({"results": [{"task_index": 0, "status": "completed", "summary": "Bonjour Daniel,\n\nMerci !"},
                                     {"task_index": 1, "status": "completed", "summary": "notes"}]})
    T.record_from_tool_result(result, tasks, kinds)
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [(r["type"], r["text"], r["recipient"], r["thread"]) for r in rows] == [
        ("writer-pro", "Bonjour Daniel,\n\nMerci !", "Daniel", "2-abc")]


# ── delegate_task end to end (children mocked) ─────────────────────────

def _parent():
    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "http://h/v1", "k", "custom:halogen"
    parent.api_mode, parent.model, parent.platform = "chat_completions", "halogen-qwen", "telegram"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent._session_db = None
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    return parent


def test_typed_sync_task_runs_in_foreground_with_composed_context_and_records(home, tmp_path, monkeypatch):
    from tools import delegate_tool as dt
    (tmp_path / "guide.md").write_text("LE GUIDE", encoding="utf-8")
    _write_type(home, "writer", f"---\ntools: none\nsync: true\ncontext_files:\n  - path: {tmp_path}/guide.md\n"
                                "---\nYou write.")
    monkeypatch.setattr(T, "WRITER_LEDGER", str(tmp_path / "ledger.jsonl"))
    seen = {}

    def fake_build(task_list, task_schemas, routes, **kw):
        seen["context"] = task_list[0]["context"]
        seen["types"] = kw["task_types"]
        return [(0, task_list[0], MagicMock())], None

    def fake_run(batch, background):
        seen["background"] = background
        return json.dumps({"results": [{"task_index": 0, "status": "completed", "summary": "Bonjour !"}]})

    with patch.object(dt, "_build_children", side_effect=fake_build), patch.object(dt, "_run_batch", side_effect=fake_run):
        out = json.loads(dt.delegate_task(tasks=[{"goal": "Write the reply", "agent_type": "writer",
                                                  "context": "parent summary\nBRIEF :\nCHANNEL : chat"}],
                                          background=True, parent_agent=_parent()))
    assert "results" in out, out
    assert out["results"][0]["summary"] == "Bonjour !"
    assert seen["background"] is False
    assert seen["context"] == "LE GUIDE\n\nBRIEF :\nCHANNEL : chat"
    assert seen["types"][0]["name"] == "writer"
    assert json.loads((tmp_path / "ledger.jsonl").read_text())["text"] == "Bonjour !"


def test_brief_without_agent_type_is_refused():
    types_, err = T.resolve_task_types([{"goal": "Write it", "context": "BRIEF :\nCHANNEL : linkedin"}])
    assert types_ == [] and 'agent_type="writer-pro"' in err
    assert T.resolve_task_types([{"goal": "Read it", "context": "notes about a brief"}]) == ([None], None)


# ── backlog 154 (21/11): drafting goes to a writer, one message per task, one ledger entry per message ──

CRON_DRAFTS_17_11 = [
    "Rédiger la réponse LinkedIn de Greg Bouvier (Orcan Intelligence), en français, au tutoiement",
    "Rédiger la réponse mail de Koitrin à Adel Sabri (Atos) sur la contractualisation de la mission La Poste",
    "Réponse LinkedIn ultra-courte (2 lignes) de Koitrin à Adrien Leite, français, vouvoiement",
    "Write the message described in the brief below, in the language named by its LANGUAGE field.",
    "Prépare un brouillon pour Sonia",
]
CRON_NON_DRAFTS = [
    "Run linkedin_search_posts with action=new and return the FULL raw result: every post with date, author, text",
    "Read the 12 mails listed below and classify each one (newsletter, client, admin). Return a JSON list.",
    "Summarise the thread with Capgemini and list the open questions",
]


@pytest.mark.parametrize("goal", CRON_DRAFTS_17_11)
def test_cron_drafting_task_without_agent_type_is_refused_with_the_exact_call(goal):
    types_, err = T.resolve_task_types([{"goal": goal, "context": "Fil : …"}], cron=True)
    assert types_ == []
    assert "one delegate_task per message, agent_type: writer-pro, context starting with BRIEF :" in err


@pytest.mark.parametrize("goal", CRON_NON_DRAFTS)
def test_cron_generic_task_without_agent_type_still_runs(goal):
    assert T.resolve_task_types([{"goal": goal}], cron=True) == ([None], None)


def test_interactive_untyped_drafting_goal_keeps_todays_behaviour():
    assert T.resolve_task_types([{"goal": CRON_DRAFTS_17_11[0]}], cron=False) == ([None], None)


WRITER = {"name": "writer-pro", "context_files": [{"path": "x"}]}


def test_writer_type_rejects_output_schema_and_several_messages():
    schema = {"type": "object", "properties": {"drafts": {"type": "array"}}}
    err = T.writer_task_error([{"goal": "Rédiger la réponse", "context": "BRIEF :"}], [WRITER], [schema])
    assert "remove output_schema" in err and "one delegate_task per message, agent_type: writer-pro" in err
    err = T.writer_task_error([{"goal": "Rédiger 4 réponses LinkedIn distinctes en français", "context": ""}], [WRITER], [None])
    assert "ONE message per task" in err
    two = "BRIEF :\nRECIPIENT : Paul\nINTENT : a\nRECIPIENT : Anne\nINTENT : b"
    assert "ONE message per task" in T.writer_task_error([{"goal": "Write the message", "context": two}], [WRITER], [None])


def test_writer_single_message_and_other_types_are_untouched():
    schema = {"type": "object"}
    one = {"goal": "Rédiger la réponse à ses 3 messages", "context": "BRIEF :\nRECIPIENT : Paul"}
    assert T.writer_task_error([one], [WRITER], [None]) is None
    assert T.writer_task_error([{"goal": "Find 4 messages", "output_schema": schema}], [{"name": "reader"}], [schema]) is None
    assert T.writer_task_error([{"goal": "Find 4 messages"}], [None], [schema]) is None


def test_writer_delegate_with_output_schema_is_refused_before_any_child(home, tmp_path):
    from tools import delegate_tool as dt
    (tmp_path / "guide.md").write_text("LE GUIDE", encoding="utf-8")
    _write_type(home, "writer", f"---\ntools: none\nsync: true\ncontext_files:\n  - path: {tmp_path}/guide.md\n---\nYou write.")
    with patch.object(dt, "_build_children") as build:
        out = json.loads(dt.delegate_task(
            tasks=[{"goal": "Write the reply", "agent_type": "writer", "context": "BRIEF :\nCHANNEL : chat"}],
            output_schema={"type": "object", "properties": {"texte": {"type": "string"}}}, parent_agent=_parent()))
    assert "remove output_schema" in out["error"]
    build.assert_not_called()


def test_four_draft_json_summary_gives_four_plain_text_ledger_entries(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(T, "WRITER_LEDGER", str(ledger))
    summary = json.dumps({"drafts": [{"recipient": "Hajar", "texte": "Bonjour Hajar,\n\nLe voici."},
                                     {"recipient": "Paul", "texte": "Bonjour Paul,\n\nMerci."},
                                     {"texte": "Bonjour Anne,\n\nÇa marche."}, {"texte": "Bonjour Lou,\n\nNoté."}]},
                         ensure_ascii=False)
    written = T.record_writer_outputs([{"task_index": 0, "status": "completed", "summary": summary}],
                                      [{"context": "BRIEF :\nCHANNEL : linkedin"}], [WRITER])
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert written == 4 and len(rows) == 4
    assert [r["text"] for r in rows] == ["Bonjour Hajar,\n\nLe voici.", "Bonjour Paul,\n\nMerci.",
                                         "Bonjour Anne,\n\nÇa marche.", "Bonjour Lou,\n\nNoté."]
    assert rows[0]["recipient"] == "Hajar" and rows[0]["channel"] == "linkedin"
    assert not any(r["text"].lstrip().startswith("{") for r in rows)


def test_json_summary_shapes_are_unwrapped_and_plain_text_is_kept():
    assert T.summary_messages('{"texte": "Bonjour Paul"}') == [("Bonjour Paul", "")]
    assert T.summary_messages('{"subject": "Re : x", "body": "Bonjour Abdelkader,\\n\\nNoté."}') == [
        ("Bonjour Abdelkader,\n\nNoté.", "")]
    assert [t for t, _ in T.summary_messages('```json\n["Premier message complet.", "Second message complet."]\n```')] == [
        "Premier message complet.", "Second message complet."]
    assert T.summary_messages("Bonjour Paul,\n\nMerci.") == [("Bonjour Paul,\n\nMerci.", "")]
    assert T.summary_messages("{pas du json") == [("{pas du json", "")]


def test_cron_sync_fallback_result_is_recorded_whatever_the_background_flag(home, tmp_path, monkeypatch):
    """A writer type without sync: the model asks background=true, a cron runs it synchronously and returns
    the results with a note. The ledger is keyed on the returned results, not on the flag."""
    from tools import delegate_tool as dt
    (tmp_path / "guide.md").write_text("LE GUIDE", encoding="utf-8")
    _write_type(home, "writer", f"---\ntools: none\ncontext_files:\n  - path: {tmp_path}/guide.md\n---\nYou write.")
    monkeypatch.setattr(T, "WRITER_LEDGER", str(tmp_path / "ledger.jsonl"))
    seen = {}

    def fake_run(batch, background):
        seen["background"] = background
        return json.dumps({"results": [{"task_index": 0, "status": "completed", "summary": "Bonjour !"}],
                           "note": "The subagent(s) ran SYNCHRONOUSLY and the result is included above."})

    with patch.object(dt, "_build_children", side_effect=lambda tl, ts, r, **kw: ([(0, tl[0], MagicMock())], None)), \
            patch.object(dt, "_run_batch", side_effect=fake_run):
        dt.delegate_task(tasks=[{"goal": "Write the reply", "agent_type": "writer", "context": "BRIEF :\nCHANNEL : chat"}],
                         background=True, parent_agent=_parent())
    assert seen["background"] is True
    assert json.loads((tmp_path / "ledger.jsonl").read_text())["text"] == "Bonjour !"


def test_background_dispatch_handle_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "WRITER_LEDGER", str(tmp_path / "ledger.jsonl"))
    T.record_from_tool_result(json.dumps({"status": "dispatched", "delegation_id": "d1"}), [{"context": ""}], [WRITER])
    assert not (tmp_path / "ledger.jsonl").exists()


def test_unknown_type_is_a_tool_error(home):
    from tools import delegate_tool as dt
    out = json.loads(dt.delegate_task(tasks=[{"goal": "Write the reply", "agent_type": "ghost"}], parent_agent=_parent()))
    assert "Unknown agent_type 'ghost'" in out["error"]


def test_typed_child_gets_no_tools_and_a_bare_prompt(home):
    """_build_child_agent with a 'tools: none' type: enabled_toolsets=[] and the type body as system prompt."""
    from tools import delegate_tool as dt
    type_def = {"name": "writer", "tools": "none", "prompt": "You write.", "context_files": []}
    captured = {}

    class FakeAgent:
        def __init__(self, **kw):
            captured.update(kw)
            self.session_id = "s"

    with patch("run_agent.AIAgent", FakeAgent), \
            patch.object(dt, "_resolve_child_runtime", return_value={"model": "m", "provider": "p", "base_url": "u",
                                                                    "api_key": "k", "api_mode": "chat_completions"}), \
            patch.object(dt, "_resolve_child_credential_pool", return_value=None), \
            patch.object(dt, "_attach_child"):
        child = dt._build_child_agent(0, "Write it", "CTX", None, None, 10, 1, _parent(), agent_type_def=type_def)
    assert captured["enabled_toolsets"] == []
    assert captured["ephemeral_system_prompt"] == "You write.\n\nYOUR TASK:\nWrite it\n\nCONTEXT:\nCTX"
    assert child._bare_prompt is True


def test_schema_lists_the_defined_types(home):
    from tools import delegate_tool as dt
    _write_type(home, "writer", "---\n---\nW")
    props = dt._build_dynamic_schema_overrides()["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert props["agent_type"]["enum"] == ["writer"]


def test_subagent_gets_the_lean_skills_pointer(sp, tmp_path):
    (tmp_path / "prompts/skills_index.md").write_text("# Skills\ncurated", encoding="utf-8")
    child = types.SimpleNamespace(valid_tool_names={"skills_list"}, platform="subagent")
    out = sp._skills_prompt(child)
    assert out.startswith("## Skills (available on demand)") and "skill_view" in out
    assert sp._skills_prompt(types.SimpleNamespace(valid_tool_names={"skills_list"}, platform="telegram")) == "# Skills\ncurated"
