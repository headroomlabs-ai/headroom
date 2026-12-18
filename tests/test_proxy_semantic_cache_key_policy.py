"""Tests for pure proxy semantic-cache key policy."""

from __future__ import annotations

import hashlib
import json

import pytest

from headroom.proxy.semantic_cache_key_policy import (
    compute_semantic_cache_key,
    strip_cache_control,
)

MESSAGES = [{"role": "user", "content": "hello"}]
MODEL = "claude-haiku-4-5"


def test_semantic_cache_key_distinguishes_response_shaping_fields() -> None:
    assert compute_semantic_cache_key(MESSAGES, MODEL, partition="p_test", system="French") != (
        compute_semantic_cache_key(MESSAGES, MODEL, partition="p_test", system="English")
    )
    assert compute_semantic_cache_key(MESSAGES, MODEL, partition="p_test", temperature=0.0) != (
        compute_semantic_cache_key(MESSAGES, MODEL, partition="p_test", temperature=1.0)
    )


def test_semantic_cache_key_keeps_schema_property_order() -> None:
    def schema(*names: str) -> dict:
        return {"type": "object", "properties": {name: {"type": "string"} for name in names}}

    def response_format(*names: str) -> dict:
        return {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema(*names)}}

    def tools(*names: str) -> list[dict]:
        return [{"name": "lookup", "input_schema": schema(*names)}]

    def key(**fields: object) -> str:
        return compute_semantic_cache_key(MESSAGES, MODEL, partition="p_test", **fields)

    # Reordered properties are a different request, in any schema-bearing field.
    assert key(response_format=response_format("a", "b")) != key(
        response_format=response_format("b", "a")
    )
    assert key(tools=tools("a", "b")) != key(tools=tools("b", "a"))
    assert key(tools=tools("a", "b")) == key(tools=tools("a", "b"))
    # Every other mapping stays order-insensitive.
    reordered_keywords = {
        "json_schema": {"schema": schema("a", "b"), "name": "reply"},
        "type": "json_schema",
    }
    assert key(response_format=reordered_keywords) == key(response_format=response_format("a", "b"))


def test_semantic_cache_key_keeps_literal_types_in_tool_defaults() -> None:
    def tools(default: object) -> list[dict]:
        schema = {
            "type": "object",
            "properties": {"config": {"type": "object", "default": default}},
        }
        return [{"name": "lookup", "input_schema": schema}]

    def key(default: object) -> str:
        return compute_semantic_cache_key(MESSAGES, MODEL, partition="p_test", tools=tools(default))

    # An object default and a list of the same pairs are different JSON values.
    assert key({"properties": {"a": 1}}) != key({"properties": [["a", 1]]})
    # A default is data, not a schema: only schema property maps record order.
    assert key({"properties": {"a": 1, "b": 2}}) == key({"properties": {"b": 2, "a": 1}})


@pytest.mark.parametrize("named_map", ["$defs", "definitions", "patternProperties"])
@pytest.mark.parametrize("name", ["default", "enum", "address"])
def test_semantic_cache_key_walks_named_subschemas_by_value(named_map: str, name: str) -> None:
    def response_format(*names: str) -> dict:
        subschema = {"type": "object", "properties": {n: {"type": "string"} for n in names}}
        schema = {"type": "object", named_map: {name: subschema}}
        return {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}

    def key(*names: str) -> str:
        return compute_semantic_cache_key(
            MESSAGES, MODEL, partition="p_test", response_format=response_format(*names)
        )

    # A subschema's name is chosen by the application, even when it matches a
    # data keyword, so its property order still counts.
    assert key("a", "b") != key("b", "a")
    assert key("a", "b") == key("a", "b")


@pytest.mark.parametrize(
    "named_map",
    ["$defs", "definitions", "dependencies", "dependentSchemas", "patternProperties"],
)
def test_semantic_cache_key_named_subschema_called_properties(named_map: str) -> None:
    def subschema(*names: str, keywords_first: bool = False) -> dict:
        properties = {n: {"type": "string"} for n in names}
        if keywords_first:
            return {"required": sorted(names), "type": "object", "properties": properties}
        return {"type": "object", "properties": properties, "required": sorted(names)}

    def key(definition: dict) -> str:
        schema = {"type": "object", named_map: {"properties": definition}}
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "schema": schema},
        }
        return compute_semantic_cache_key(
            MESSAGES, MODEL, partition="p_test", response_format=response_format
        )

    # A subschema named "properties" is a schema, not a property map: the order
    # of its keywords is ignored and the order of its own properties counts.
    assert key(subschema("a", "b")) == key(subschema("a", "b", keywords_first=True))
    assert key(subschema("a", "b")) != key(subschema("b", "a"))
    assert key(subschema("a", "b")) == key(subschema("a", "b"))


def test_semantic_cache_key_without_schema_properties_is_unchanged() -> None:
    fields = {"system": "Be brief.", "temperature": 0.5, "tools": [{"name": "noop"}]}
    expected = json.dumps(
        {"partition": "p_test", "model": MODEL, "messages": MESSAGES, **fields}, sort_keys=True
    )
    assert (
        compute_semantic_cache_key(MESSAGES, MODEL, partition="p_test", **fields)
        == (hashlib.sha256(expected.encode()).hexdigest()[:32])
    )


def test_semantic_cache_key_ignores_moved_cache_control() -> None:
    with_cache_control = [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    without_cache_control = [{"type": "text", "text": "sys"}]

    assert compute_semantic_cache_key(
        MESSAGES, MODEL, partition="p_test", system=with_cache_control
    ) == (
        compute_semantic_cache_key(
            MESSAGES, MODEL, partition="p_test", system=without_cache_control
        )
    )


def test_semantic_cache_key_ignores_moved_message_cache_control() -> None:
    """cache_control on a message must not fragment the key either (#327 intent)."""
    messages_with_cc = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}],
        }
    ]
    messages_without_cc = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    assert compute_semantic_cache_key(messages_with_cc, MODEL, partition="p_test") == (
        compute_semantic_cache_key(messages_without_cc, MODEL, partition="p_test")
    )


def test_strip_cache_control_recurses_through_dicts_and_lists() -> None:
    assert strip_cache_control(
        {
            "system": [
                {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}},
            ],
            "tools": [{"name": "read", "cache_control": {"type": "ephemeral"}}],
        }
    ) == {
        "system": [{"type": "text", "text": "sys"}],
        "tools": [{"name": "read"}],
    }


def test_strip_cache_control_preserves_user_defined_schema_property() -> None:
    schema = {
        "type": "object",
        "properties": {
            "cache_control": {
                "type": "boolean",
                "description": "Flush the application cache",
            }
        },
    }

    assert strip_cache_control(schema) == schema


def test_semantic_cache_key_requires_a_partition() -> None:
    """The partition is mandatory, not defaulted: a shared proxy must never
    answer one caller from another caller's cached response."""
    with pytest.raises(ValueError, match="requires a caller partition"):
        compute_semantic_cache_key(MESSAGES, MODEL, partition="")
