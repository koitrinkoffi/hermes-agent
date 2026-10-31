"""hermes-mods: stringified structured args of agent-level tools (clarify, memory, todo,
delegate) and the two bracket slips Qwen-family models make in a JSON-encoded array."""
import json

import pytest

import model_tools
from agent.inline_tool_executors import _coerce_inline_args
from tools.arg_coercion import _loads_tolerating_bracket_slips

Q = [{"question": "Ce créneau, c'est pour quoi ?", "choices": ["Un appel", "Un rendez-vous"]}]


def test_trailing_brace_is_tolerated():
    assert _loads_tolerating_bracket_slips(json.dumps(Q) + "}") == Q
    assert _loads_tolerating_bracket_slips(json.dumps(Q) + " ]}") == Q


def test_missing_final_closer_is_added():
    assert _loads_tolerating_bracket_slips(json.dumps(Q)[:-1]) == Q
    assert _loads_tolerating_bracket_slips(json.dumps(Q)[:-2]) == Q


def test_text_cut_inside_a_string_still_fails():
    with pytest.raises(ValueError):
        _loads_tolerating_bracket_slips('[{"question": "Ce cr')


def test_other_trailing_text_still_fails():
    with pytest.raises(ValueError):
        _loads_tolerating_bracket_slips(json.dumps(Q) + ' {"x": 1}')


def test_clarify_questions_string_is_coerced():
    model_tools.get_tool_definitions(enabled_toolsets=["clarify"], quiet_mode=True)
    out = _coerce_inline_args("clarify", {"questions": json.dumps(Q, ensure_ascii=False) + "}"})
    assert out["questions"] == Q


def test_unparsable_json_string_is_left_for_the_tool_error():
    model_tools.get_tool_definitions(enabled_toolsets=["clarify"], quiet_mode=True)
    broken = '[{"question": "x", "choices": ["a"}]'
    assert _coerce_inline_args("clarify", {"questions": broken})["questions"] == broken


def test_plain_string_for_an_array_is_still_wrapped():
    model_tools.get_tool_definitions(enabled_toolsets=["clarify"], quiet_mode=True)
    from tools.registry import registry
    props = registry.get_schema("clarify")["parameters"]["properties"]
    key = next(k for k, v in props.items() if v.get("type") == "array")
    assert _coerce_inline_args("clarify", {key: "plain"})[key] == ["plain"]
