"""Local query budgeting without loading model weights."""

from types import SimpleNamespace

import pytest

from headroom.memory.adapters.embedders import LocalEmbedder


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def num_special_tokens_to_add(self):
        return 2


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 9, 0])
async def test_prepare_query_respects_model_window_or_fallback(limit):
    embedder = LocalEmbedder()
    embedder._model = SimpleNamespace(max_seq_length=limit, tokenizer=CharacterTokenizer())
    result = await embedder.prepare_query("a" * 300, "b" * 300)
    expected = embedder.max_tokens if limit is None else limit
    assert len(result) == max(0, expected - 2)
    if expected:
        assert result.startswith("a") and result.endswith("b")
