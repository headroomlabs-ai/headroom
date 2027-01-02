from __future__ import annotations

import asyncio
import json
import threading
import time
from types import MethodType, SimpleNamespace

import pytest

from headroom.proxy.handlers import openai as openai_handler
from headroom.proxy.handlers.openai import OpenAIHandlerMixin
from headroom.tokenizers import get_tokenizer
from headroom.transforms.compression_units import UnitCompressionResult
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    RouterCompressionResult,
)


def test_cached_ccr_store_failure_does_not_log_sensitive_details(monkeypatch, caplog):
    from headroom.cache import compression_store

    def exists(hash_key):
        raise RuntimeError("PRIVATE_CREDENTIAL_CANARY")

    monkeypatch.setattr(
        compression_store, "get_compression_store", lambda: SimpleNamespace(exists=exists)
    )
    result = SimpleNamespace(original="tool output", compressed="<<ccr:abcdef123456>>")
    with caplog.at_level("DEBUG", logger="headroom.proxy"):
        assert openai_handler._openai_responses_cached_ccr_markers_live(result) is True

    assert "CCR liveness check for a cached Responses unit failed" in caplog.text
    assert "PRIVATE_CREDENTIAL_CANARY" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


class TokenCounter:
    def count_text(self, text: str) -> int:
        return len(text.split())


def _handler_with_router(router: ContentRouter) -> OpenAIHandlerMixin:
    handler = OpenAIHandlerMixin()
    handler.openai_pipeline = SimpleNamespace(transforms=[router])
    handler.openai_provider = SimpleNamespace(
        get_token_counter=lambda _model: TokenCounter(),
    )
    return handler


def test_openai_responses_unit_parallelism_env_defaults_and_clamps(monkeypatch):
    monkeypatch.delenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", raising=False)
    assert openai_handler._openai_responses_unit_parallelism() == 4

    monkeypatch.setenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", "bad")
    assert openai_handler._openai_responses_unit_parallelism() == 4

    monkeypatch.setenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", "0")
    assert openai_handler._openai_responses_unit_parallelism() == 1

    monkeypatch.setenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", "999")
    assert openai_handler._openai_responses_unit_parallelism() == 16


def test_openai_responses_cached_unit_handles_results_without_router_result():
    result = UnitCompressionResult(
        original="original",
        compressed="compressed",
        modified=True,
        tokens_before=2,
        tokens_after=1,
        tokens_saved=1,
        transforms_applied=[],
        strategy="none",
        router_result=None,
    )

    assert openai_handler._openai_responses_result_with_cache_hit(result) is result


def test_openai_responses_unit_cache_evicts_oldest_entry(monkeypatch):
    monkeypatch.setattr(openai_handler, "_OPENAI_RESPONSES_UNIT_CACHE_MAX_ENTRIES", 1)
    handler = OpenAIHandlerMixin()
    first = UnitCompressionResult(
        original="first",
        compressed="first compressed",
        modified=True,
        tokens_before=2,
        tokens_after=1,
        tokens_saved=1,
        transforms_applied=[],
        strategy="none",
        router_result=None,
    )
    second = UnitCompressionResult(
        original="second",
        compressed="second compressed",
        modified=True,
        tokens_before=2,
        tokens_after=1,
        tokens_saved=1,
        transforms_applied=[],
        strategy="none",
        router_result=None,
    )

    handler._store_openai_responses_cached_unit("first", first)
    handler._store_openai_responses_cached_unit("second", second)

    assert handler._get_openai_responses_cached_unit("first") is None
    assert handler._get_openai_responses_cached_unit("second") is second


def test_openai_responses_adapter_compresses_only_live_text_slots():
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="kept words",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    long_text = " ".join(f"word{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "reasoning", "encrypted_content": long_text},
            {"type": "function_call", "arguments": long_text},
            {"type": "local_shell_call_output", "call_id": "c1", "output": long_text},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": long_text}],
            },
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is True
    assert saved > 0
    assert new_payload["input"][0]["encrypted_content"] == long_text
    assert new_payload["input"][1]["arguments"] == long_text
    assert new_payload["input"][2]["output"] == "kept words"
    assert new_payload["input"][3]["content"][0]["text"] == long_text
    assert any(t.startswith("router:openai:responses:") for t in transforms)
    assert units_by_category == {"applied": 1}
    assert strategy_chain == []


def test_openai_responses_adapter_compresses_custom_tool_call_output():
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="custom output summary",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    long_text = " ".join(f"word{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "custom_tool_call_output",
                "call_id": "c1",
                "output": long_text,
            }
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is True
    assert saved > 0
    assert new_payload["input"][0]["output"] == "custom output summary"
    assert "router:openai:responses:custom_tool_call_output:kompress" in transforms
    assert units_by_category == {"applied": 1}
    assert strategy_chain == []


def test_openai_responses_adapter_compresses_array_input_text_output():
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="custom output summary",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    metadata = "Chunk ID: abc\nWall time: 1s"
    long_text = " ".join(f"word{i}" for i in range(180))
    image_part = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "custom_tool_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": metadata},
                    {"type": "input_text", "text": long_text},
                    image_part,
                ],
            }
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is True
    assert saved > 0
    output = new_payload["input"][0]["output"]
    assert output[0]["text"] == metadata
    assert output[1]["text"] == "custom output summary"
    assert output[2] == image_part
    assert "router:openai:responses:custom_tool_call_output:kompress" in transforms
    assert units_by_category == {"size_floor": 1, "applied": 1}
    assert strategy_chain == []


def test_openai_responses_adapter_compresses_output_text_content_parts():
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="content part output summary",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    long_text = " ".join(f"part{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "output_text", "text": long_text}],
            }
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_content_parts",
        )
    )

    assert modified is True
    assert saved > 0
    assert new_payload["input"][0]["output"] == [
        {"type": "output_text", "text": "content part output summary"}
    ]
    assert "router:openai:responses:function_call_output:kompress" in transforms
    assert units_by_category == {"applied": 1}
    assert strategy_chain == []


def test_openai_responses_adapter_batches_small_outputs_once():
    router = ContentRouter()
    calls: list[str] = []
    floor = OpenAIHandlerMixin.OPENAI_RESPONSES_ROUTER_MIN_BYTES
    outputs = [" ".join(f"unit{index}_{token}" for token in range(30)) for index in range(4)]
    assert all(len(output.encode("utf-8")) < floor for output in outputs)
    assert sum(len(output.encode("utf-8")) for output in outputs) >= floor

    def compress(self, content: str, **_kwargs):
        calls.append(content)
        compressed = content
        for output in outputs:
            compressed = compressed.replace(output, "x")
        return RouterCompressionResult(
            compressed=compressed,
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    payload = {
        "previous_response_id": "resp_1",  # only new items, never sent before
        "model": "gpt-5",
        "input": [
            {
                "type": "local_shell_call_output",
                "call_id": f"c{index}",
                "output": output,
            }
            for index, output in enumerate(outputs)
        ],
    }

    new_payload, modified, saved, _, units_by_category, _, attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_small_batch",
        )
    )

    assert len(calls) == 1
    assert all(output in calls[0] for output in outputs)
    assert modified is True
    assert saved > 0
    assert attempted == 120
    assert units_by_category == {"applied": 4}
    assert [item["output"] for item in new_payload["input"]] == ["x"] * 4


def test_openai_responses_adapter_batches_small_array_parts_without_touching_images():
    router = ContentRouter()
    calls = {"count": 0}

    def compress(self, content: str, **_kwargs):
        calls["count"] += 1
        return RouterCompressionResult(
            compressed=content.replace("word " * 30, "x"),
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    image_part = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
    payload = {
        "previous_response_id": "resp_1",  # only new items, never sent before
        "model": "gpt-5",
        "input": [
            {
                "type": "custom_tool_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "word " * 30},
                    image_part,
                    {"type": "input_text", "text": "word " * 30},
                    {"type": "input_text", "text": "word " * 30},
                    {"type": "input_text", "text": "word " * 30},
                ],
            }
        ],
    }

    new_payload, modified, saved, *_ = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_small_array_batch",
        )
    )

    assert calls["count"] == 1
    assert modified is True
    assert saved > 0
    output = new_payload["input"][0]["output"]
    assert [output[index]["text"] for index in (0, 2, 3, 4)] == ["x"] * 4
    assert output[1] == image_part


def test_openai_responses_adapter_skips_under_floor_small_batch():
    router = ContentRouter()
    calls = {"count": 0}

    def compress(self, content: str, **_kwargs):
        calls["count"] += 1
        return RouterCompressionResult(
            compressed="x",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": f"c{index}",
                "output": "word " * 30,
            }
            for index in range(3)
        ],
    }

    new_payload, modified, saved, _, units_by_category, _, attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_under_floor_batch",
        )
    )

    assert calls["count"] == 0
    assert new_payload == payload
    assert modified is False
    assert saved == 0
    assert attempted == 0
    assert units_by_category == {"size_floor": 3}


def test_openai_responses_adapter_reuses_exact_tool_output_cache():
    router = ContentRouter()
    calls = {"count": 0}

    def compress(self, content: str, **_kwargs):
        calls["count"] += 1
        return RouterCompressionResult(
            compressed="cached output summary",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    long_text = " ".join(f"word{i}" for i in range(180))

    payload_one = {
        "model": "gpt-5",
        "input": [
            {"type": "local_shell_call_output", "call_id": "c1", "output": long_text},
        ],
    }
    payload_two = {
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": "changed envelope"},
            {"type": "local_shell_call_output", "call_id": "c2", "output": long_text},
        ],
    }

    new_payload_one, modified_one, saved_one, *_ = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload_one,
            model="gpt-5",
            request_id="req_cache_one",
        )
    )
    new_payload_two, modified_two, saved_two, *_ = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload_two,
            model="gpt-5",
            request_id="req_cache_two",
        )
    )

    assert calls["count"] == 1
    assert modified_one is True
    assert modified_two is True
    assert saved_one > 0
    assert saved_two == saved_one
    assert new_payload_one["input"][0]["output"] == "cached output summary"
    assert new_payload_two["input"][1]["output"] == "cached output summary"


def _marker_compressing_handler(store):
    """Handler whose router stores each original in ``store`` and emits a kompress marker."""
    router = ContentRouter()
    calls = {"count": 0}

    def compress(self, content: str, **_kwargs):
        calls["count"] += 1
        hash_key = store.store(content, "summary", compression_strategy="kompress")
        return RouterCompressionResult(
            compressed=f"summary [Retrieve more: hash={hash_key}]",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    return _handler_with_router(router), calls


def _compress_shell_output(handler, text: str, request_id: str):
    payload = {
        "model": "gpt-5",
        "input": [{"type": "local_shell_call_output", "call_id": request_id, "output": text}],
    }
    new_payload, *_ = handler._compress_openai_responses_live_text_units_with_router(
        payload,
        model="gpt-5",
        request_id=request_id,
    )
    return new_payload["input"][0]["output"]


@pytest.mark.parametrize(
    "marker",
    ["<<ccr:deadbeefdead>>", "[Retrieve more: hash=deadbeefdead]"],
)
def test_openai_responses_unit_cache_reuses_result_with_missing_inherited_marker(marker):
    from headroom.cache.compression_store import (
        CompressionStore,
        clear_request_compression_store,
        set_request_compression_store,
    )

    store = CompressionStore(max_entries=100, default_ttl=60)
    set_request_compression_store(store)
    try:
        handler, calls = _marker_compressing_handler(store)
        text = " ".join(f"word{i}" for i in range(180)) + "\n" + marker
        outputs = [_compress_shell_output(handler, text, f"req_inherited_{i}") for i in range(3)]

        assert outputs[0] == outputs[1] == outputs[2]
        assert marker in outputs[0]
        assert not store.exists("deadbeefdead")
        assert calls["count"] == 1
    finally:
        clear_request_compression_store()


@pytest.mark.parametrize("same_hash", [True, False])
@pytest.mark.parametrize("marker_format", ["<<ccr:{hash}>>", "[Retrieve more: hash={hash}]"])
def test_openai_responses_unit_cache_renews_generated_hash_with_inherited_marker(
    same_hash, marker_format
):
    from headroom.cache.compression_store import (
        CompressionStore,
        clear_request_compression_store,
        set_request_compression_store,
    )

    store = CompressionStore(max_entries=100, default_ttl=60)
    set_request_compression_store(store)
    try:
        handler, calls = _marker_compressing_handler(store)
        text = " ".join(f"word{i}" for i in range(180))
        seeded = _compress_shell_output(handler, text, "req_seed")
        generated_hash = seeded.rsplit("hash=", 1)[1].rstrip("]")
        inherited_hash = generated_hash if same_hash else store.store("other original", "other")
        marker = marker_format.format(hash=inherited_hash)
        # Both marker-free spans generate the same hash; neither may be hidden
        # by the preserved inherited marker or the last router result.
        mixed = f"{text}\n{marker}\n{text}"
        first = _compress_shell_output(handler, mixed, "req_mixed_one")
        assert first == f"{seeded}\n{marker}\n{seeded}"
        assert calls["count"] == 3
        assert _compress_shell_output(handler, mixed, "req_mixed_cached") == first
        assert calls["count"] == 3

        entry = store.retrieve(generated_hash)
        assert entry is not None
        assert entry.original_content == text
        entry.created_at -= entry.ttl + 1
        store._backend.set(generated_hash, entry)
        assert store.retrieve(generated_hash) is None
        if not same_hash:
            assert store.exists(inherited_hash)

        second = _compress_shell_output(handler, mixed, "req_mixed_expired")
        assert calls["count"] == 5
        assert second == first
        renewed = store.retrieve(generated_hash)
        assert renewed is not None
        assert renewed.original_content == text
    finally:
        clear_request_compression_store()


def test_openai_responses_unit_cache_recompresses_when_ccr_entry_expired():
    # The unit cache has no TTL; the CCR entry behind its marker does. Reusing the
    # cached result after the entry expired would ship a marker no retrieval can
    # redeem, so the unit must be compressed (and its entry stored) again.
    from headroom.cache.compression_store import (
        CompressionStore,
        clear_request_compression_store,
        set_request_compression_store,
    )

    store = CompressionStore(max_entries=100, default_ttl=60)
    set_request_compression_store(store)
    try:
        handler, calls = _marker_compressing_handler(store)
        long_text = " ".join(f"word{i}" for i in range(180))

        first = _compress_shell_output(handler, long_text, "req_expire_one")
        hash_key = first.rsplit("hash=", 1)[1].rstrip("]")
        assert store.exists(hash_key)

        store._backend.delete(hash_key)  # what TTL expiry does to the entry
        assert not store.exists(hash_key)

        second = _compress_shell_output(handler, long_text, "req_expire_two")

        assert calls["count"] == 2
        assert second == first
        assert store.exists(hash_key)
    finally:
        clear_request_compression_store()


def test_openai_responses_unit_cache_reuses_result_while_ccr_entry_live():
    from headroom.cache.compression_store import (
        CompressionStore,
        clear_request_compression_store,
        set_request_compression_store,
    )

    store = CompressionStore(max_entries=100, default_ttl=60)
    set_request_compression_store(store)
    try:
        handler, calls = _marker_compressing_handler(store)
        long_text = " ".join(f"word{i}" for i in range(180))

        first = _compress_shell_output(handler, long_text, "req_live_one")
        second = _compress_shell_output(handler, long_text, "req_live_two")

        assert calls["count"] == 1
        assert second == first
    finally:
        clear_request_compression_store()


def test_openai_responses_adapter_reuses_identical_tool_output_in_same_request():
    router = ContentRouter()
    calls = {"count": 0}

    def compress(self, content: str, **_kwargs):
        calls["count"] += 1
        return RouterCompressionResult(
            compressed="same request cached summary",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    long_text = " ".join(f"word{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "function_call_output", "call_id": "c1", "output": long_text},
            {"type": "function_call_output", "call_id": "c2", "output": long_text},
        ],
    }

    new_payload, modified, saved, *_ = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_same_request_cache",
        )
    )

    assert calls["count"] == 1
    assert modified is True
    assert saved > 0
    assert [item["output"] for item in new_payload["input"]] == [
        "same request cached summary",
        "same request cached summary",
    ]


def test_openai_responses_adapter_parallelizes_cache_misses_preserving_order(monkeypatch):
    monkeypatch.setenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", "4")
    router = ContentRouter()
    lock = threading.Lock()
    release = threading.Event()
    active = {"count": 0, "max": 0}

    def compress(self, content: str, **_kwargs):
        with lock:
            active["count"] += 1
            active["max"] = max(active["max"], active["count"])
            if active["count"] >= 2:
                release.set()
        release.wait(0.05)
        try:
            marker = content.rsplit(" marker", 1)[1]
            return RouterCompressionResult(
                compressed=f"summary marker{marker}",
                original=content,
                strategy_used=CompressionStrategy.KOMPRESS,
            )
        finally:
            with lock:
                active["count"] -= 1

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)

    def long_text(index: int) -> str:
        return " ".join(f"word{index}_{j}" for j in range(180)) + f" marker{index}"

    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "local_shell_call_output",
                "call_id": f"c{i}",
                "output": long_text(i),
            }
            for i in range(4)
        ],
    }

    new_payload, modified, saved, *_ = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_parallel",
        )
    )

    assert active["max"] >= 2
    assert modified is True
    assert saved > 0
    assert [item["output"] for item in new_payload["input"]] == [
        "summary marker0",
        "summary marker1",
        "summary marker2",
        "summary marker3",
    ]


def test_openai_responses_adapter_accepts_empty_input_list():
    router = ContentRouter()
    handler = _handler_with_router(router)
    payload = {"model": "gpt-5", "input": [], "tools": []}

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert new_payload == payload
    assert modified is False
    assert saved == 0
    assert transforms == []
    assert units_by_category == {}
    assert strategy_chain == []


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("mcp__headroom__headroom_retrieve", "{}"),
        # Hermes' single-underscore MCP alias and OpenCode's doubled prefix,
        # which the old ``== / endswith("__headroom_retrieve")`` check missed.
        ("mcp_headroom_headroom_retrieve", "{}"),
        ("headroom_headroom_retrieve", "{}"),
        # Hermes deferred-tool bridge, batch shape (#3837).
        (
            "tool_call",
            '{"calls": [{"name": "headroom_retrieve", "arguments": {"hash": "abc"}}]}',
        ),
    ],
)
def test_openai_responses_adapter_preserves_headroom_retrieve_outputs(name, arguments):
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="compressed retrieve output",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    retrieved = " ".join(f"retrieved{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_retrieve",
                "name": name,
                "arguments": arguments,
            },
            {
                "type": "function_call_output",
                "call_id": "call_retrieve",
                "output": retrieved,
            },
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is False
    assert saved == 0
    assert transforms == []
    assert new_payload == payload
    assert units_by_category == {}
    assert strategy_chain == []


def test_openai_responses_adapter_preserves_excluded_tool_outputs():
    """Regression for #940: outputs for HEADROOM_EXCLUDE_TOOLS tools stay raw.

    The Responses path carries the tool name on the ``function_call`` item and
    the originating ``call_id`` on the matching ``function_call_output``; the
    adapter must correlate them and skip compression for excluded tools.
    """
    router = ContentRouter()
    router.config.exclude_tools = {"serena.find_symbol", "find_symbol"}

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="should not be used",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    output = " ".join(f"sym{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "serena.find_symbol",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": output,
            },
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is False
    assert saved == 0
    assert transforms == []
    assert new_payload == payload
    assert units_by_category == {}
    assert strategy_chain == []


def test_openai_responses_adapter_losslessly_folds_excluded_grep_output():
    """Excluded tools skip *lossy* compression, but grep/log/json output is still
    byte/data-losslessly compacted on the Responses path (matches chat/Anthropic).
    """
    from headroom.transforms.lossless_compaction import search_unheading

    router = ContentRouter()
    router.config.exclude_tools = {"grep"}
    handler = _handler_with_router(router)
    grep_out = "".join(
        f"src/mod_{f}.py:{ln}:some matching content on this line here\n"
        for f in range(8)
        for ln in range(6)
    )
    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": "grep", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": grep_out},
        ],
    }

    new_payload, modified, saved, transforms, _units, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is True
    assert saved >= 0  # token accounting never goes negative
    assert "router:excluded:lossless" in transforms
    folded = new_payload["input"][1]["output"]
    assert len(folded) < len(grep_out)  # byte-smaller (real guarantee)
    assert search_unheading(folded) == grep_out  # byte-exact recovery


def test_openai_responses_adapter_losslessly_folds_excluded_output_content_parts():
    from headroom.transforms.lossless_compaction import search_unheading

    router = ContentRouter()
    router.config.exclude_tools = {"grep"}
    handler = _handler_with_router(router)
    grep_out = "".join(
        f"src/part_{f}.py:{ln}:matching content in a content part\n"
        for f in range(8)
        for ln in range(6)
    )
    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": "grep", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "output_text", "text": grep_out}],
            },
        ],
    }

    new_payload, modified, saved, transforms, _units, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_content_part_fold",
        )
    )

    assert modified is True
    assert saved >= 0
    assert "router:excluded:lossless" in transforms
    folded = new_payload["input"][1]["output"]
    # Output must remain a list (content-part array) — not replaced with a string
    assert isinstance(folded, list), f"expected list, got {type(folded).__name__}"
    assert len(folded) == 1
    assert isinstance(folded[0], dict) and folded[0].get("type") == "output_text"
    assert len(folded[0]["text"]) < len(grep_out)
    assert search_unheading(folded[0]["text"]) == grep_out


def test_openai_responses_adapter_losslessly_folds_excluded_grep_output_content_parts_with_non_text():
    """Excluded tool output with content-part array preserves non-text parts.

    When output is a content-part array that includes non-text parts (images,
    refusals), the lossless fold should only update output_text/input_text parts
    and leave everything else intact.
    """
    from headroom.transforms.lossless_compaction import search_unheading

    router = ContentRouter()
    router.config.exclude_tools = {"grep"}
    handler = _handler_with_router(router)
    grep_out = "".join(
        f"src/part_{f}.py:{ln}:matching content in a content part\n"
        for f in range(8)
        for ln in range(6)
    )

    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": "grep", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "output_text", "text": grep_out},
                    {"type": "input_image", "image_url": "https://example.com/img.png"},
                    {"type": "refusal", "refusal": "I cannot process this request"},
                ],
            },
        ],
    }

    new_payload, modified, saved, transforms, _units, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_content_part_non_text",
        )
    )

    assert modified is True
    assert saved >= 0
    assert "router:excluded:lossless" in transforms
    folded_list = new_payload["input"][1]["output"]
    # Structure preserved: list with same length and part types
    assert isinstance(folded_list, list), f"expected list, got {type(folded_list).__name__}"
    assert len(folded_list) == 3
    # output_text part was compressed
    assert folded_list[0]["type"] == "output_text"
    assert len(folded_list[0]["text"]) < len(grep_out)
    assert search_unheading(folded_list[0]["text"]) == grep_out
    # Non-text parts are byte-identical
    assert folded_list[1]["type"] == "input_image"
    assert folded_list[1]["image_url"] == "https://example.com/img.png"
    assert folded_list[2]["type"] == "refusal"
    assert folded_list[2]["refusal"] == "I cannot process this request"


@pytest.mark.parametrize("tool", ["read", "Read"])
@pytest.mark.parametrize("as_content_part", [False, True], ids=["plain", "content_part"])
def test_openai_responses_adapter_never_folds_a_file_read(tool, as_content_part):
    """A file read stays byte-exact on the Responses wire too.

    This is the Codex wire, where `read` genuinely returns raw file bytes rather
    than Claude Code's `cat -n` rendering — so it is the shape where folding a
    read really does destroy the `Edit(old_string=…)` anchor the model is about
    to type. See DEFAULT_BYTE_EXACT_EXCLUDE_TOOLS. The grep folds above must keep
    working; only reads opt out.
    """
    router = ContentRouter()
    handler = _handler_with_router(router)
    # Pretty-printed JSON: json-min is the fold that used to eat this.
    file_bytes = json.dumps(
        {"deps": [{"name": f"pkg{i}", "version": "1.0.0"} for i in range(40)]}, indent=2
    )
    output = [{"type": "output_text", "text": file_bytes}] if as_content_part else file_bytes
    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": tool, "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": output},
        ],
    }

    new_payload, _modified, _saved, transforms, _units, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id=f"req_read_verbatim_{tool}_{as_content_part}",
        )
    )

    assert "router:excluded:lossless" not in transforms
    assert new_payload["input"][1]["output"] == output


def test_openai_responses_adapter_excludes_tool_case_insensitively():
    """Excluded match is case-insensitive.

    The configured name is lowercase only; the call advertises a mixed-case
    name, so the protection must hit via the lowercased fallback.
    """
    router = ContentRouter()
    router.config.exclude_tools = {"serena.find_symbol"}

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="should not be used",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    output = " ".join(f"sym{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "Serena.Find_Symbol",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": output,
            },
        ],
    }

    new_payload, modified, saved, *_ = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is False
    assert saved == 0
    assert new_payload == payload


def test_openai_responses_adapter_keeps_websearch_output_verbatim():
    """Default-excluded web tools must bypass both lossy and lossless rewrites."""
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="should not be used",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    output = (
        "{\n"
        '  "results": [\n'
        '    {"title": "Headroom", "snippet": "structured web payload with spacing that must remain verbatim"}\n'
        "  ]\n"
        "}"
    )
    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": "WebSearch", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": output},
        ],
    }

    new_payload, modified, saved, *_ = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is False
    assert saved == 0
    assert new_payload == payload


def test_openai_responses_adapter_compresses_non_excluded_tool_outputs():
    """Only excluded tools are protected; other tool outputs still compress."""
    router = ContentRouter()
    router.config.exclude_tools = {"serena.find_symbol"}

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="compressed tool output",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    output = " ".join(f"word{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "some.other_tool",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": output,
            },
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is True
    assert saved > 0
    assert new_payload["input"][1]["output"] == "compressed tool output"
    assert "router:openai:responses:function_call_output:kompress" in transforms
    assert units_by_category == {"applied": 1}


def test_openai_responses_adapter_keeps_small_and_opaque_items():
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="short",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    payload = {
        "model": "gpt-5",
        "input": [
            {"type": "local_shell_call_output", "call_id": "c1", "output": "too small"},
            {"type": "compaction", "encrypted_content": " ".join(["secret"] * 200)},
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is False
    assert saved == 0
    assert transforms == []
    assert new_payload == payload
    assert units_by_category == {"size_floor": 1}
    assert strategy_chain == []


def test_openai_responses_payload_routes_through_content_router_without_rust(
    monkeypatch,
):
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="compressed fallback",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)

    import headroom._core as core

    def rust_must_not_run(*_args, **_kwargs):
        raise AssertionError("Responses payload compression should route through ContentRouter")

    monkeypatch.setattr(core, "compress_openai_responses_live_zone", rust_must_not_run)

    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "local_shell_call_output",
                "call_id": "c1",
                "output": " ".join(f"word{i}" for i in range(180)),
            }
        ],
    }

    new_payload, modified, saved, transforms, reason, _, _, _ = (
        handler._compress_openai_responses_payload(
            payload,
            model="gpt-5",
            request_id="req_router",
        )
    )

    assert modified is True
    assert saved > 0
    assert reason is None
    assert new_payload["input"][0]["output"] == "compressed fallback"
    assert any(t.startswith("router:openai:responses:") for t in transforms)


def test_openai_responses_adapter_batches_small_tool_outputs_before_floor():
    """Regression for #2050: many individually-small tool outputs whose combined
    size clears the floor must still reach the router.

    The Responses path extracts each ``function_call_output`` as its own unit.
    A per-item size floor would reject every unit in a session made of many
    small tool outputs (the Codex shape), yielding 0% savings even though the
    aggregate compressible text is large. The floor must be evaluated against
    the aggregate of the extracted group, matching the batch (Anthropic) path.
    """
    router = ContentRouter()
    calls: list[str] = []

    def compress(self, content: str, **_kwargs):
        calls.append(content)
        compressed = content
        for output in outputs:
            compressed = compressed.replace(output, "tiny summary")
        return RouterCompressionResult(
            compressed=compressed,
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)

    # Each output is individually below OPENAI_RESPONSES_ROUTER_MIN_BYTES (512),
    # but the four combined exceed it — exactly the case that used to floor to
    # zero savings. Guard the premise so the test stays honest if the byte
    # shapes drift.
    floor = OpenAIHandlerMixin.OPENAI_RESPONSES_ROUTER_MIN_BYTES
    outputs = [" ".join(f"tok{i}_{j}" for j in range(30)) for i in range(4)]
    assert all(len(o.encode("utf-8")) < floor for o in outputs)
    assert sum(len(o.encode("utf-8")) for o in outputs) >= floor

    payload = {
        "previous_response_id": "resp_1",  # only new items, never sent before
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": f"c{i}",
                "output": output,
            }
            for i, output in enumerate(outputs)
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, _strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_aggregate_floor",
        )
    )

    assert len(calls) == 1
    assert all(output in calls[0] for output in outputs)
    assert modified is True
    assert saved > 0
    # No unit should be size-floored; every extracted unit is compressed.
    assert "size_floor" not in units_by_category
    assert units_by_category == {"applied": len(outputs)}
    assert all(item["output"] == "tiny summary" for item in new_payload["input"])


def test_openai_responses_adapter_floors_when_aggregate_below_threshold():
    """Complement to #2050: when the *whole* group is below the floor the units
    are still skipped, so trivially small payloads don't churn the router.
    """
    router = ContentRouter()

    def compress(self, content: str, **_kwargs):  # pragma: no cover - must not run
        raise AssertionError("aggregate below floor should skip compression")

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)

    floor = OpenAIHandlerMixin.OPENAI_RESPONSES_ROUTER_MIN_BYTES
    outputs = ["ok", "done"]
    assert sum(len(o.encode("utf-8")) for o in outputs) < floor

    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": f"c{i}",
                "output": output,
            }
            for i, output in enumerate(outputs)
        ],
    }

    new_payload, modified, saved, _transforms, units_by_category, _strategy_chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_aggregate_below",
        )
    )

    assert modified is False
    assert saved == 0
    assert units_by_category == {"size_floor": len(outputs)}
    assert new_payload == payload


def test_openai_responses_adapter_preserves_excluded_custom_tool_outputs():
    """Codex freeform tools pair ``custom_tool_call`` with its output by call_id.

    The exclude check must resolve their names exactly like ``function_call``.
    """
    router = ContentRouter()
    router.config.exclude_tools = {"serena.find_symbol", "find_symbol"}

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="should not be used",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    output = " ".join(f"sym{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "custom_tool_call",
                "call_id": "call_1",
                "name": "serena.find_symbol",
                "input": "find_symbol main",
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_1",
                "output": output,
            },
        ],
    }

    new_payload, modified, saved, transforms, _units, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is False
    assert saved == 0
    assert transforms == []
    assert new_payload == payload


def test_openai_responses_adapter_excludes_custom_tool_beside_compressed_function_call():
    """An excluded custom tool stays raw while a non-excluded function call compresses."""
    router = ContentRouter()
    router.config.exclude_tools = {"exec"}

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="compressed tool output",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    excluded_output = " ".join(f"line{i}" for i in range(180))
    other_output = " ".join(f"word{i}" for i in range(180))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "custom_tool_call",
                "call_id": "call_exec",
                "name": "exec",
                "input": "cat build.log",
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_exec",
                "output": excluded_output,
            },
            {
                "type": "function_call",
                "call_id": "call_other",
                "name": "some.other_tool",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_other",
                "output": other_output,
            },
        ],
    }

    new_payload, modified, _saved, _transforms, _units, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5",
            request_id="req_test",
        )
    )

    assert modified is True
    assert new_payload["input"][1]["output"] == excluded_output
    assert new_payload["input"][3]["output"] == "compressed tool output"


@pytest.mark.parametrize("mode, prefix_mode", [("cache", "track"), ("token", "replay")])
def test_openai_responses_cache_mode_never_batches_old_small_outputs(
    monkeypatch, mode, prefix_mode
):
    """Cache mode or prefix replay: an appended output must not pull earlier outputs into a batch.

    Turn 1 forwards four small outputs raw (under the batch floor). Turn 2
    appends two more, crossing the floor. Batching then would rewrite the
    four outputs already in the provider's cached prefix.
    """
    router = ContentRouter()
    calls: list[str] = []
    floor = OpenAIHandlerMixin.OPENAI_RESPONSES_ROUTER_MIN_BYTES
    outputs = [" ".join(f"unit{index}_{token}" for token in range(12)) for index in range(6)]
    assert sum(len(output.encode("utf-8")) for output in outputs[:4]) < floor
    assert sum(len(output.encode("utf-8")) for output in outputs) >= floor

    def compress(self, content: str, **_kwargs):
        calls.append(content)
        compressed = content
        for output in outputs:
            compressed = compressed.replace(output, "x")
        return RouterCompressionResult(
            compressed=compressed,
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    handler.config = SimpleNamespace(mode=mode)
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)

    def turn(count: int) -> dict:
        return {
            "model": "gpt-5",
            "input": [
                {"type": "local_shell_call_output", "call_id": f"c{index}", "output": output}
                for index, output in enumerate(outputs[:count])
            ],
        }

    first, *_ = handler._compress_openai_responses_live_text_units_with_router(
        turn(4), model="gpt-5", request_id="req_turn_1"
    )
    second, modified, *_ = handler._compress_openai_responses_live_text_units_with_router(
        turn(6), model="gpt-5", request_id="req_turn_2"
    )

    assert calls == []
    assert modified is False
    assert second["input"][:4] == first["input"]


def test_openai_responses_replay_batches_small_outputs_of_an_incremental_continuation(
    monkeypatch,
):
    """Prefix replay: a ``previous_response_id`` body carries only new outputs.

    None of them was forwarded before, so batching them cannot rewrite bytes
    the provider already holds; six small outputs crossing the batch floor
    are compressed together.
    """
    router = ContentRouter()
    calls: list[str] = []
    floor = OpenAIHandlerMixin.OPENAI_RESPONSES_ROUTER_MIN_BYTES
    outputs = [" ".join(f"unit{index}_{token}" for token in range(12)) for index in range(6)]
    assert all(len(output.encode("utf-8")) < floor for output in outputs)
    assert sum(len(output.encode("utf-8")) for output in outputs) >= floor

    def compress(self, content: str, **_kwargs):
        calls.append(content)
        compressed = content
        for output in outputs:
            compressed = compressed.replace(output, "x")
        return RouterCompressionResult(
            compressed=compressed,
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    handler.config = SimpleNamespace(mode="token")
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    payload = {
        "model": "gpt-5",
        "previous_response_id": "resp_1",
        "input": [
            {"type": "local_shell_call_output", "call_id": f"c{index}", "output": output}
            for index, output in enumerate(outputs)
        ],
    }

    new_payload, modified, *_ = handler._compress_openai_responses_live_text_units_with_router(
        payload, model="gpt-5", request_id="req_continuation"
    )

    assert len(calls) == 1
    assert modified is True
    assert new_payload["input"] != payload["input"]


def test_openai_responses_adapter_compresses_historical_messages_not_current_user():
    router = ContentRouter()

    def compress(self, content: str, **_kwargs) -> RouterCompressionResult:
        return RouterCompressionResult(
            compressed="compressed history",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    historical_text = " ".join(f"history{i}" for i in range(2000))
    current_text = " ".join(f"current{i}" for i in range(2000))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": historical_text}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": historical_text}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": current_text}],
            },
        ],
    }

    new_payload, modified, saved, transforms, units_by_category, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload, model="gpt-5", request_id="req_history"
        )
    )

    assert modified is True
    assert saved > 0
    assert new_payload["input"][0]["content"][0]["text"] == "compressed history"
    assert new_payload["input"][1]["content"][0]["text"] == "compressed history"
    assert new_payload["input"][2]["content"][0]["text"] == current_text
    assert units_by_category == {"applied": 2}
    assert any(t.startswith("router:openai:responses:message:") for t in transforms)


class _RecordingKompress:
    """Stands in for KompressCompressor, recording the deadline origin it gets."""

    shares_request_deadline = True

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.deadlines: list[float | None] = []

    def is_ready(self) -> bool:
        return True

    def compress(self, content: str, **kwargs):
        self.deadlines.append(kwargs.get("_deadline_started_at"))
        time.sleep(self.delay)
        compressed = " ".join(content.split()[:20])
        return SimpleNamespace(compressed=compressed, compressed_tokens=20)


def _kompress_payload(units: int) -> dict:
    return {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": f"call_{i}",
                "output": "\n".join(
                    " ".join(f"unit{i}line{line}word{j}" for j in range(10)) for line in range(70)
                ),
            }
            for i in range(units)
        ],
    }


def _compress_through_executor(router: ContentRouter, payload: dict) -> tuple:
    handler = _handler_with_router(router)

    async def _run_compression(fn, *, timeout):  # noqa: ANN001, ANN202
        return fn()

    handler._run_compression_in_executor = _run_compression
    return asyncio.run(
        handler._compress_openai_responses_payload_in_executor(
            payload, model="gpt-5", request_id="req_deadline"
        )
    )


def test_openai_responses_units_share_one_kompress_deadline(monkeypatch):
    """The fan-out must draw down ONE request deadline (#3693), pool threads too.

    Each unit is its own ContentRouter.compress call, and Kompress started a
    fresh HEADROOM_COMPRESSION_DEADLINE_MS clock in every one, so a request
    that blew its timeout kept running inference for minutes afterwards.
    """
    monkeypatch.setenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", "4")
    monkeypatch.setenv("HEADROOM_COMPRESSION_DEADLINE_MS", "20000")
    router = ContentRouter()
    kompress = _RecordingKompress()
    monkeypatch.setattr(router, "_get_kompress", lambda: kompress)

    _compress_through_executor(router, _kompress_payload(6))

    assert len(kompress.deadlines) >= 6, kompress.deadlines
    assert None not in kompress.deadlines, kompress.deadlines
    assert len(set(kompress.deadlines)) == 1, kompress.deadlines


def test_openai_responses_units_after_the_deadline_pass_through_unchanged(monkeypatch):
    """Finished units are kept; units not started by the deadline are not started."""
    monkeypatch.setenv("HEADROOM_TOOL_OUTPUT_COMPRESSION_PARALLELISM", "1")
    monkeypatch.setenv("HEADROOM_COMPRESSION_DEADLINE_MS", "200")
    router = ContentRouter()
    kompress = _RecordingKompress(delay=0.3)
    monkeypatch.setattr(router, "_get_kompress", lambda: kompress)
    payload = _kompress_payload(4)
    original = json.loads(json.dumps(payload))

    result = _compress_through_executor(router, payload)

    assert len(kompress.deadlines) == 1
    outputs = [item["output"] for item in result[0]["input"]]
    assert outputs[0] != original["input"][0]["output"]
    assert outputs[1:] == [item["output"] for item in original["input"][1:]]
    assert result[2] > 0


@pytest.mark.parametrize(
    ("deadline_ms", "timeout", "budget"),
    [("20000", 30.0, 20.0), ("20000", 5.0, 3.75), ("0", 30.0, None)],
    ids=["deadline-binds", "timeout-binds", "disabled"],
)
def test_openai_responses_deadline_budget_stays_inside_the_timeout(
    monkeypatch, deadline_ms, timeout, budget
):
    monkeypatch.setenv("HEADROOM_COMPRESSION_DEADLINE_MS", deadline_ms)
    before = time.perf_counter()
    origin = openai_handler._openai_responses_deadline_started_at(timeout)
    after = time.perf_counter()

    if budget is None:
        assert origin is None
        return
    expires_at = origin + int(deadline_ms) / 1000
    assert before + budget <= expires_at <= after + budget


@pytest.mark.parametrize(
    ("compress_user_messages", "expected_user_text"),
    [(False, None), (None, "compressed history")],
)
def test_openai_responses_adapter_historical_user_follows_compress_user_messages(
    compress_user_messages, expected_user_text
):
    # An explicit off (HEADROOM_COMPRESS_USER_MESSAGES=0) keeps earlier user
    # turns verbatim on Responses too; unset keeps the coding profile's default.
    from headroom.proxy.models import ProxyConfig

    router = ContentRouter()

    def compress(self, content: str, **_kwargs) -> RouterCompressionResult:
        return RouterCompressionResult(
            compressed="compressed history",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    handler = _handler_with_router(router)
    handler.config = ProxyConfig(
        savings_profile="coding", compress_user_messages=compress_user_messages
    )
    historical_text = " ".join(f"history{i}" for i in range(2000))
    tool_output = " ".join(f"line{i}" for i in range(2000))
    current_text = " ".join(f"current{i}" for i in range(2000))
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": historical_text}],
            },
            {"type": "function_call_output", "call_id": "c1", "output": tool_output},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": current_text}],
            },
        ],
    }

    new_payload, modified, _saved, _transforms, _units, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload, model="gpt-5", request_id="req_user_flag"
        )
    )

    assert modified is True
    assert new_payload["input"][0]["content"][0]["text"] == (expected_user_text or historical_text)
    assert new_payload["input"][1]["output"] == "compressed history"
    assert new_payload["input"][2]["content"][0]["text"] == current_text


def _shell_turns(*turns: tuple[str, str]) -> dict:
    items: list[dict] = []
    for n, (command, output) in enumerate(turns):
        call = {"type": "function_call", "call_id": f"c{n}", "name": "shell"}
        items.append({**call, "arguments": json.dumps({"command": command})})
        items.append({"type": "function_call_output", "call_id": f"c{n}", "output": output})
    return {"model": "gpt-5", "input": items}


def _sent_outputs(payload: dict) -> list[str]:
    handler = _handler_with_router(ContentRouter())
    handler.openai_provider = SimpleNamespace(get_token_counter=get_tokenizer)
    sent, *_ = handler._compress_openai_responses_live_text_units_with_router(
        payload, model="gpt-5", request_id="req_small"
    )
    return [i["output"] for i in sent["input"] if i["type"] == "function_call_output"]


def test_small_output_keeps_its_bytes_when_a_later_turn_adds_another():
    search = "\n".join(f"src/app/handlers.py:{n}: call {n}" for n in range(1, 12))
    first = ("rg -n call src", search)
    alone = _sent_outputs(_shell_turns(first))
    later = _sent_outputs(_shell_turns(first, ("rg -n call lib", search.replace("src", "lib"))))
    assert later[0] == alone[0]


def test_small_file_read_keeps_its_bytes():
    source = "items = [\n" + "    None,\n" * 10 + "]\n"
    assert _sent_outputs(_shell_turns(("cat items.py", source))) == [source]


def test_small_output_of_a_tool_that_may_read_files_keeps_its_bytes():
    source = "items = [\n" + "    None,\n" * 10 + "]\n"
    payload = _shell_turns(("unused", source))
    payload["input"][0].update(name="mcp__fs__read_text_file", arguments='{"path": "a.py"}')
    assert _sent_outputs(payload) == [source]
