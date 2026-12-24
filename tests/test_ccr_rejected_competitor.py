"""STAGE 0 competition against a full CCR store: what loses or is refused leaves no trace.

The lossless fold competes with a compressor that cuts text behind a retrieval
marker. These run ``ContentRouter.apply`` with a real ``CompressionStore`` and
stub only the detector, the fold and the tabular compressor.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from headroom.cache import compression_store as cs
from headroom.cache.prefix_replay import ReplayMemo, replay_compress
from headroom.transforms import content_router as cr
from headroom.transforms.content_detector import ContentType, DetectionResult

# Units: words of the tool result, its fold and the marked competitor.
_INPUT, _FOLD, _LOSES, _WINS = 100, 80, 77, 10


class _Words:
    def count_text(self, text: object) -> int:
        return len(str(text).split())


def _result(name: str) -> str:
    # Long enough to pass the block path's min_chars floor for lossy compressors.
    return " ".join([name] + ["access-log-row"] * (_INPUT - 1))


def _fold(content: str) -> str:
    return " ".join(content.split()[:_FOLD])


class _MarkingCompressor:
    """Cuts each result to its size in ``sizes`` behind a marker; verbatim when refused."""

    def __init__(self, sizes: dict[str, int]) -> None:
        self.sizes = sizes
        self.gates: list[bool] = []

    def compress(self, content: str, *args: object, **kwargs: object) -> SimpleNamespace:
        self.gates.append(cr._REVERSIBILITY_GATED.get())
        size = self.sizes[content.split()[0]]
        try:
            key = cs.get_compression_store().store(content, "cut")
        except cs.StorageError:
            return SimpleNamespace(compressed=content)
        return SimpleNamespace(compressed=" ".join(["cut"] * (size - 1) + [f"<<ccr:{key}>>"]))


def _router(
    monkeypatch: pytest.MonkeyPatch, sizes: dict[str, int]
) -> tuple[cr.ContentRouter, _MarkingCompressor]:
    monkeypatch.setattr(cr, "_estimate_tokens", lambda text: max(1, len(text.split())))
    monkeypatch.setattr(
        cr, "_detect_content", lambda content: DetectionResult(ContentType.TABULAR, 1.0, {})
    )
    monkeypatch.setattr(cr, "is_mixed_content", lambda content: False)
    router = cr.ContentRouter(cr.ContentRouterConfig())
    compressor = _MarkingCompressor(sizes)
    monkeypatch.setattr(router, "_get_tabular_compressor", lambda: compressor)
    monkeypatch.setattr(
        router, "_lossless_first", lambda content, strategy: (_fold(content), "lossless_text")
    )
    return router, compressor


def _messages(shape: str, *names: str) -> list[dict[str, object]]:
    if shape == "string":
        return [{"role": "tool", "tool_call_id": n, "content": _result(n)} for n in names]
    blocks = [{"type": "tool_result", "tool_use_id": n, "content": _result(n)} for n in names]
    return [{"role": "user", "content": blocks}]


def _send(
    router: cr.ContentRouter,
    store: cs.CompressionStore,
    messages: list[dict[str, object]],
) -> list[str]:
    with cs.request_compression_store(store), cs.pin_request_entries():
        sent = router.apply(
            messages, _Words(), protect_recent=0, protect_analysis_context=False
        ).messages
    if sent[0]["role"] == "tool":
        return [m["content"] for m in sent]
    return [b["content"] for b in sent[0]["content"]]


@pytest.fixture(params=["replay", "track"])
def prefix_mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", request.param)
    return request.param


@pytest.mark.parametrize("shape", ["string", "block"])
def test_a_rejected_competitor_takes_no_ccr_room(
    monkeypatch: pytest.MonkeyPatch, prefix_mode: str, shape: str
) -> None:
    # One storage slot. The first result keeps its fold, so its entry must not
    # occupy the slot the second needs: cold and warm runs send the same bytes.
    monkeypatch.setenv("HEADROOM_COMPRESS_WORKERS", "1")
    router, _ = _router(monkeypatch, {"first": _LOSES, "second": _WINS})
    messages = _messages(shape, "first", "second")

    cold = _send(router, cs.CompressionStore(max_entries=1), messages)
    warm = _send(router, cs.CompressionStore(max_entries=1), messages)

    assert [len(text.split()) for text in cold] == [_FOLD, _WINS]
    assert warm == cold


@pytest.mark.parametrize("shape", ["string", "block"])
def test_a_fold_sent_because_the_store_was_full_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, prefix_mode: str, shape: str
) -> None:
    router, _ = _router(monkeypatch, {"first": _WINS, "second": _WINS})
    messages = _messages(shape, "first", "second")

    monkeypatch.setenv("HEADROOM_COMPRESS_WORKERS", "1")
    refused = _send(router, cs.CompressionStore(max_entries=1), messages)
    recovered = _send(router, cs.CompressionStore(max_entries=10), messages)

    assert [len(text.split()) for text in refused] == [_WINS, _FOLD]
    assert [len(text.split()) for text in recovered] == [_WINS, _WINS]


def test_the_replay_memo_skips_a_tail_rendered_while_the_store_was_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    router, _ = _router(monkeypatch, {"first": _WINS, "second": _WINS})
    first, second = _messages("string", "first", "second")
    messages = [first, {"role": "assistant", "content": "next"}, second]
    memo = ReplayMemo(1 << 20)

    def send(max_entries: int) -> list[int]:
        def run(msgs, frozen):
            res = router.apply(
                msgs,
                _Words(),
                protect_recent=0,
                protect_analysis_context=False,
                frozen_message_count=frozen,
            )
            return res.messages, res

        store = cs.CompressionStore(max_entries=max_entries)
        with cs.request_compression_store(store):
            sent, _ = replay_compress(messages + tail, run, memo=memo)
        return [len(m["content"].split()) for m in sent if m["role"] == "tool"]

    tail: list[dict[str, object]] = []
    assert send(1) == [_WINS, _FOLD]
    tail = [{"role": "assistant", "content": "done"}, {"role": "user", "content": "go on"}]
    assert send(10) == [_WINS, _WINS]


def test_ordered_admission_retry_keeps_the_reversibility_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The second result's write is refused, so it is compressed again on the
    # request thread; that retry must see the tool result's gate too.
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    monkeypatch.setenv("HEADROOM_COMPRESS_WORKERS", "4")
    router, compressor = _router(monkeypatch, {"first": _WINS, "second": _WINS})

    _send(router, cs.CompressionStore(max_entries=1), _messages("string", "first", "second"))

    assert compressor.gates == [True, True, True]  # two workers, then the retry
