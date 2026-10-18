"""LOCAL MOD 2026-10-18: stringified structured args of agent-level tools."""
import json

import model_tools
from agent.tool_executor import _coerce_agent_level_args

Q = [{"question": "Ce créneau, c'est pour quoi ?", "choices": ["Un appel", "Un rendez-vous"]}]


def test_trailing_brace_is_tolerated():
    assert model_tools._loads_tolerating_extra_closers(json.dumps(Q) + "}") == Q
    assert model_tools._loads_tolerating_extra_closers(json.dumps(Q) + " ]}") == Q


def test_missing_final_closer_is_added():
    assert model_tools._loads_tolerating_extra_closers(json.dumps(Q)[:-1]) == Q
    assert model_tools._loads_tolerating_extra_closers(json.dumps(Q)[:-2]) == Q


def test_text_cut_inside_a_string_still_fails():
    try:
        model_tools._loads_tolerating_extra_closers('[{"question": "Ce cr')
    except ValueError:
        return
    raise AssertionError("a value cut inside a string must not be completed")


def test_other_trailing_text_still_fails():
    try:
        model_tools._loads_tolerating_extra_closers(json.dumps(Q) + ' {"x": 1}')
    except ValueError:
        return
    raise AssertionError("trailing non-bracket text must not be accepted")


def test_clarify_questions_string_is_coerced():
    model_tools.get_tool_definitions(enabled_toolsets=["clarify"], quiet_mode=True)
    out = _coerce_agent_level_args("clarify", {"questions": json.dumps(Q, ensure_ascii=False) + "}"})
    assert out["questions"] == Q


def test_other_tools_untouched():
    args = {"command": "[1]}"}
    assert _coerce_agent_level_args("terminal", args) is args


def test_unparsable_json_string_is_left_for_the_tool_error():
    model_tools.get_tool_definitions(enabled_toolsets=["clarify"], quiet_mode=True)
    broken = '[{"question": "x", "choices": ["a"}]'
    assert _coerce_agent_level_args("clarify", {"questions": broken})["questions"] == broken
