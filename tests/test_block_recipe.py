"""HEADROOM_REPLAY_CACHE=recipe: the router's block cache rebuilds output from the original and holds no text."""

from __future__ import annotations

import copy
import json
import random
import re

import pytest

from headroom.cache import block_recipe as br
from headroom.tokenizer import Tokenizer
from headroom.tokenizers.estimator import EstimatingTokenCounter
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    ContentRouterConfig,
)

CANARY = "Zorblaxquim"


def _canary(i: int) -> str:
    return f"{CANARY}{chr(97 + i % 26)}{chr(97 + (i * 7) % 26)}{i}"


def _inputs() -> dict[str, str]:
    """One block per compressor family, every line carrying a unique canary."""
    rows = [
        {"id": i, "name": _canary(i), "status": "ok" if i % 9 else "failed", "note": "steady"}
        for i in range(120)
    ]
    log = "\n".join(
        f"2026-01-01 12:00:{i % 60:02d} {'ERROR' if i % 50 == 0 else 'INFO'} worker {_canary(i)} done"
        for i in range(300)
    )
    diff = "diff --git a/f.py b/f.py\n--- a/f.py\n+++ b/f.py\n@@ -1,240 +1,240 @@\n" + "\n".join(
        (
            f"-old_{_canary(i)} = {i}\n+new_{_canary(i)} = {i}"
            if i % 15 == 0
            else f" keep_{_canary(i)} = {i}"
        )
        for i in range(240)
    )
    code = "\n\n".join(
        f'def fn_{_canary(i)}(x):\n    """Doc {_canary(i)}."""\n    y = x + {i}\n    return y * 2'
        for i in range(60)
    )
    search = "\n".join(f"src/pkg/mod_{i % 7}.py:{i}: value = {_canary(i)}()" for i in range(200))
    html = (
        "<html><body>"
        + "".join(
            f"<div class='row'><span>{_canary(i)}</span><a href='/x/{i}'>link</a></div>"
            for i in range(120)
        )
        + "</body></html>"
    )
    text = " ".join(f"The {_canary(i)} paragraph keeps going with plain words." for i in range(200))
    pytest_out = "\n".join(
        [f"tests/test_{_canary(i)}.py::test_case PASSED" for i in range(150)]
        + ["150 passed in 1.2s"]
    )
    return {
        "json": json.dumps(rows),
        "log": log,
        "diff": diff,
        "code": code,
        "search": search,
        "html": html,
        "text": text,
        "pytest": pytest_out,
    }


def _random_blocks(n: int, seed: int = 3) -> list[str]:
    rnd = random.Random(seed)
    words = [
        "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rnd.randint(4, 9)))
        for _ in range(400)
    ]
    blocks = []
    for _ in range(n):
        lines = [
            " ".join(rnd.choice(words) for _ in range(rnd.randint(3, 10)))
            for _ in range(rnd.randint(40, 200))
        ]
        lines += [lines[rnd.randrange(len(lines))]] * rnd.randint(0, 30)  # repeats to fold
        blocks.append("\n".join(lines))
    return blocks


def _run(router: ContentRouter, texts: list[str]):
    messages = [{"role": "user", "content": "check these"}]
    for i, t in enumerate(texts):
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": "{}"},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": t})
    messages.append({"role": "user", "content": "thanks"})
    return router.apply(
        copy.deepcopy(messages), Tokenizer(EstimatingTokenCounter()), min_tokens_to_compress=10
    )


def _router(monkeypatch, mode: str) -> ContentRouter:
    monkeypatch.setenv("HEADROOM_REPLAY_CACHE", mode)
    return ContentRouter(ContentRouterConfig(ccr_inject_marker=False, enable_kompress=False))


def test_recipe_cache_holds_no_input_text(monkeypatch):
    inputs = list(_inputs().values()) + _random_blocks(20)
    router = _router(monkeypatch, "recipe")
    _run(router, inputs)
    br.drain()  # recipes are derived off the request path
    cache = router._cache
    cached = {strategy for _, _, strategy, *_ in cache._results.values()}
    # Every rule-based compressor that changed a block left a recipe.
    assert {"smart_crusher", "log", "search", "html", "diff", "lossless"} <= cached
    labels = {s.value for s in CompressionStrategy}
    dump = []
    for key, (stored, ratio, strategy, *_rest) in cache._results.items():
        recipe = br.unpack(stored)
        assert re.fullmatch(r"[0-9a-f]{32}", key)  # an HMAC, not a content digest
        assert strategy in labels or re.fullmatch(r"lossless_[a-z_]+(\+[a-z_]+)*", strategy)
        assert br.is_content_free(recipe)
        dump.append(br.serialise(recipe))
        dump.append(repr(ratio))
    dump += list(cache._skip)
    text = "\n".join(dump)
    assert CANARY not in text and CANARY.lower() not in text.lower()
    # Not even a 4-letter run survives: recipes are numbers and punctuation.
    assert (
        re.search(
            r"[A-Za-z]{4}",
            "\n".join(br.serialise(br.unpack(r)) for r, *_ in cache._results.values()),
        )
        is None
    )
    letters = set(re.findall(r"[A-Za-z]{4,}", text))
    corpus = "\n".join(inputs)
    assert not [w for w in letters if w in corpus and not re.fullmatch(r"[0-9a-f]+", w)]


def test_a_recipe_hit_returns_the_compressors_bytes(monkeypatch):
    inputs = list(_inputs().values()) + _random_blocks(10)
    reference = _run(_router(monkeypatch, "none"), inputs).messages
    router = _router(monkeypatch, "recipe")
    first = _run(router, inputs).messages
    br.drain()
    hits_before = router._cache.stats["cache_hits"]
    second = _run(router, inputs).messages
    assert first == reference
    assert second == reference
    assert router._cache.stats["cache_hits"] > hits_before


def test_rewritten_content_gets_no_recipe():
    # A compressor that rewrites text (new letters, rounded numbers) cannot be expressed.
    assert br.derive("alpha beta gamma\n", "alpha BETA\n") is None
    assert br.derive("pi = 3.14159\n", "pi = 3.1416\n") is None
    # Moving, dropping and punctuation are fine.
    recipe = br.derive("one\ntwo\nthree\nfour\n", "three\n[2 lines omitted]\n{one}")
    assert recipe is not None
    assert br.apply(recipe, "one\ntwo\nthree\nfour\n") == "three\n[2 lines omitted]\n{one}"
    assert br.is_content_free(recipe)


@pytest.mark.parametrize("literal", ["a", "Z", "7", "é", "ab"])
def test_literals_never_carry_letters_or_digits(literal):
    assert not br.literal_allowed(literal)
    assert br._intern_literal(literal) == -1
    assert all(br.literal_allowed(t) for t in br.literal_table())


def test_every_marker_template_is_anchored_by_fixed_words():
    for t in br.TEMPLATES:
        assert re.search(r"[A-Za-z]{4}", t.fmt), t.fmt


def test_tail_memo_holds_no_text_and_replays_the_same_bytes(monkeypatch):
    from headroom.cache.prefix_replay import RecipeMemo, replay_compress

    monkeypatch.setenv("HEADROOM_REPLAY_CACHE", "recipe")
    blocks = list(_inputs().values())
    router = _router(monkeypatch, "recipe")
    tokenizer = Tokenizer(EstimatingTokenCounter())

    def run(msgs, frozen):
        res = router.apply(msgs, tokenizer, min_tokens_to_compress=10, frozen_message_count=frozen)
        return res.messages, res

    convo = [{"role": "user", "content": "go"}]
    for i, b in enumerate(blocks):
        convo += [
            {
                "role": "assistant",
                "content": f"step {i}",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{i}", "content": b},
        ]
    memo = RecipeMemo(1 << 26)
    strict, _ = replay_compress(copy.deepcopy(convo), run)
    replay_compress(copy.deepcopy(convo), run, memo=memo)
    br.drain()
    hit, _ = replay_compress(copy.deepcopy(convo), run, memo=memo)
    assert hit == strict
    br.drain()  # puts from the replayed run may still be deriving
    assert memo._data
    for key, stored in memo._data.items():
        assert isinstance(key, bytes) and len(key) == 16
        recipe = br.unpack(stored)
        assert br.is_content_free_json(recipe)
        texts = [r for _, r in br._json_parts(recipe)] if recipe[:1] == b"T" else [recipe[1:]]
        assert all(re.search(r"[A-Za-z]{4}", br.serialise(r)) is None for r in texts)


def test_a_recipe_finished_after_clear_does_not_come_back():
    import threading

    from headroom.transforms.content_router import CompressionCache

    cache = CompressionCache(mode="recipe")
    original = "line one\nline two\nline three\n" * 20
    compressed = "line one\n[59 lines omitted]"
    gate = threading.Event()
    br._deriver.submit(gate.wait)  # hold the deriver so put() is still pending
    cache.put("k", compressed, 0.1, "log", content=original)
    cache.clear()
    gate.set()
    br.drain()
    assert cache.get("k", content=original) is None

    cache.put("k", compressed, 0.1, "log", content=original)
    br.drain()
    assert cache.get("k", content=original) == (compressed, 0.1, "log")


@pytest.mark.parametrize(
    ("prefix_mode", "setting", "expected"),
    [
        ("replay", None, "recipe"),
        ("track", None, "memo"),
        ("replay", "memo", "memo"),
        ("track", "bogus", "memo"),
    ],
)
def test_stateless_deployments_default_to_recipes(monkeypatch, prefix_mode, setting, expected):
    from headroom.cache.prefix_replay import replay_cache_mode

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)
    if setting is None:
        monkeypatch.delenv("HEADROOM_REPLAY_CACHE", raising=False)
    else:
        monkeypatch.setenv("HEADROOM_REPLAY_CACHE", setting)
    assert replay_cache_mode() == expected


def test_a_tail_resent_with_another_key_order_is_a_miss_not_wrong_text():
    from headroom.cache.prefix_replay import RecipeMemo

    memo = RecipeMemo(1 << 20)
    text = "line one\nline two\nline three\n" * 20
    raw = [{"role": "tool", "tool_call_id": "c1", "content": text}]
    value = [{"role": "tool", "tool_call_id": "c1", "content": "line one\n[59 lines omitted]"}]
    memo.put("k", value, raw)
    br.drain()
    reordered = [{"tool_call_id": "c1", "role": "tool", "content": text}]
    assert memo.get("k", reordered) is None  # recomputed, never offsets into other text
    assert memo.get("k", raw) == value


def test_a_failing_derivation_is_logged_and_costs_only_a_recompute(monkeypatch, caplog):
    from headroom.transforms.content_router import CompressionCache

    def broken(original, output, **kwargs):
        raise IndexError("boom")

    monkeypatch.setattr(br, "derive", broken)
    cache = CompressionCache(mode="recipe")
    with caplog.at_level("ERROR", logger="headroom.cache.block_recipe"):
        for i in range(br._MAX_PENDING + 5):  # more than the permits: none may leak
            cache.put(f"k{i}", "out", 0.5, "log", content=f"original {i}")
            br.drain()
    assert cache.get("k0", content="original 0") is None
    assert "recipe derivation failed" in caplog.text
    assert br._pending.acquire(blocking=False)
    br._pending.release()


def test_tail_recipes_expire_after_idle_time(monkeypatch):
    import headroom.cache.prefix_replay as pr

    clock = [1000.0]
    monkeypatch.setattr(pr.time, "monotonic", lambda: clock[0])
    memo = pr.RecipeMemo(1 << 20, idle_s=60)
    text = "line one\nline two\nline three\n" * 20
    raw = [{"role": "tool", "tool_call_id": "c1", "content": text}]
    value = [{"role": "tool", "tool_call_id": "c1", "content": "line one\n[59 lines omitted]"}]
    for key in ("used", "idle"):
        memo.put(key, value, raw)
    br.drain()
    clock[0] += 61  # one period: both kept, the older generation
    assert memo.get("used", raw) == value
    clock[0] += 61  # the idle one was not used for two periods
    assert memo.get("idle", raw) is None
    assert memo.get("used", raw) == value
    clock[0] += 200  # nothing used for longer than two periods
    assert memo.get("used", raw) is None
    assert memo.size_bytes == 0


def test_json_recipe_maps_nested_strings_in_order():
    import json

    log = "INFO ok\n" * 40
    src = [
        {"role": "assistant", "content": [{"type": "text", "text": "a"}], "n": 1},
        {"role": "tool", "content": [{"type": "text", "text": log}, {"meta": ["x", "y"]}]},
    ]
    dst = json.loads(json.dumps(src))
    dst[1]["content"][0]["text"] = "INFO ok\n[39 lines omitted]"
    original, output = json.dumps(src, ensure_ascii=False), json.dumps(dst, ensure_ascii=False)
    recipe = br.derive_json(original, output)
    assert recipe is not None and recipe[:1] == b"T"
    assert br.is_content_free_json(recipe)
    assert br.apply_json(recipe, original) == output


@pytest.mark.parametrize("bad", [b"\x03", b"\x80", b"\x04\x01", b"\x00\x80"])
def test_malformed_recipes_are_not_content_free(bad):
    # op 3 does not exist; a cut varint; a keep before offset 0; a cut length.
    assert not br.is_content_free(bad)


def test_tail_memo_byte_count_survives_eviction_across_generations(monkeypatch):
    import headroom.cache.prefix_replay as pr

    clock = [0.0]
    monkeypatch.setattr(pr.time, "monotonic", lambda: clock[0])
    memo = pr.RecipeMemo(3 * (pr._RECIPE_ENTRY_OVERHEAD + 40), idle_s=60)
    for i in range(3):
        memo._store(bytes([i]) * 16, b"\x00" + bytes(range(30)) + bytes([i]))
    clock[0] = 61
    for i in range(3, 6):  # rotation moves the first three to the older generation
        memo._store(bytes([i]) * 16, b"\x00" + bytes(range(30)) + bytes([i]))
    live = [*memo._old.values(), *memo._data.values()]
    assert memo.size_bytes == sum(len(v) + pr._RECIPE_ENTRY_OVERHEAD for v in live)
    assert memo.size_bytes <= memo.max_bytes
    assert not memo._old  # the older generation is evicted first
