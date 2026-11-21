"""Local mod (backlog 111 / 113, 21/11/2026): tool_call says which element is malformed and shows the valid shape;
a deferred tool called directly is told how to reach it, not that it « does not exist »."""

from agent.conversation_loop import _invalid_tool_name_error_content
from tools.tool_search_validation import CALLS_EXAMPLE, normalize_tool_call_entries

# The exact `calls` string of the 09/11 12:34 sweep: the first element is never closed and has no "name".
BROKEN_09_11 = ('[{"arguments": {"action": "companies", "name": "IZYFREE"}, {"arguments": {"action": "people", '
                '"company_id": "10354075", "titles": "Caroline MENARD"}}]')


def test_broken_calls_string_names_the_element_and_shows_the_valid_shape():
    entries, err = normalize_tool_call_entries({"calls": BROKEN_09_11})
    assert entries == []
    assert "not valid JSON" in err and "element 0 (calls[0]) is malformed" in err
    assert '"name": "<tool name>"' in err and "real array" in err and "Do not resend it unchanged" in err


def test_error_in_a_later_element_is_located():
    _, err = normalize_tool_call_entries({"calls": '[{"name": "x", "arguments": {}}, {"name": "y" "arguments": {}}]'})
    assert "element 1 (calls[1])" in err


def test_a_real_list_is_accepted_and_a_valid_json_string_still_is():
    calls = [{"name": "linkedin_search", "arguments": {"action": "companies", "name": "IZYFREE"}}]
    assert normalize_tool_call_entries({"calls": calls}) == (calls, None)
    assert normalize_tool_call_entries({"calls": '[{"name": "x", "arguments": {"a": 1}}]'}) == (
        [{"name": "x", "arguments": {"a": 1}}], None)


def test_element_without_name_says_what_it_has_and_shows_the_shape():
    _, err = normalize_tool_call_entries({"calls": [{"arguments": {"action": "companies"}}]})
    assert "calls[0] requires a 'name'" in err and "it only has: arguments" in err and CALLS_EXAMPLE in err
    _, err = normalize_tool_call_entries({"calls": [{"name": "x", "arguments": 42}]})
    assert "calls[0] ('x')" in err and "must be an object" in err and CALLS_EXAMPLE in err


def test_deferred_tool_called_directly_is_told_how_to_call_it():
    valid = ["read_file", "tool_call", "tool_describe", "tool_search"]
    msg = _invalid_tool_name_error_content("icloud_status", valid, frozenset({"icloud_status", "read_file"}))
    assert "does not exist" not in msg
    assert "'icloud_status' is a deferred tool" in msg
    assert 'tool_describe(names=["icloud_status"])' in msg and 'tool_call(calls=[{"name": "icloud_status"' in msg


def test_unknown_tool_keeps_the_catalog_message():
    valid = ["read_file", "tool_call"]
    assert _invalid_tool_name_error_content("ghost_tool", valid, frozenset({"icloud_status"})).startswith(
        "Tool 'ghost_tool' does not exist. Available tools: read_file, tool_call")
    # no bridge in this session: a deferred name cannot be reached, so the old message stays
    assert "does not exist" in _invalid_tool_name_error_content("icloud_status", ["read_file"], frozenset({"icloud_status"}))
    assert "does not exist" in _invalid_tool_name_error_content("icloud_status", valid)
    assert "tool name was empty" in _invalid_tool_name_error_content("", valid, frozenset({"icloud_status"}))
