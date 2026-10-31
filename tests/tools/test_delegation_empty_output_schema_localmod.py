"""Local mod: an empty output_schema means no schema (it used to force a JSON contract)."""
from tools.delegation_output_schema import coerce_output_schema


def test_empty_schema_is_no_schema():
    assert coerce_output_schema({}) == (None, None)
    assert coerce_output_schema("{}") == (None, None)


def test_real_schema_still_passes():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    assert coerce_output_schema(schema) == (schema, None)
