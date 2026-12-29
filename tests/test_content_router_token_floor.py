"""An explicit zero token floor turns the size gate off instead of meaning 50."""

import json

import pytest

from headroom.agent_savings import proxy_pipeline_kwargs
from headroom.proxy.models import ProxyConfig
from headroom.tokenizers import get_tokenizer
from headroom.transforms.content_router import ContentRouter

MODEL = "gpt-4o"
# A short JSON record, well under the router's 50-token default.
SHORT_CHUNK = json.dumps({"port": 8192, "owner": "Cedar"})


def _is_size_gated(**kwargs):
    result = ContentRouter().apply(
        [
            {"role": "user", "content": "Who owns Orchid?"},
            {"role": "tool", "tool_call_id": "c1", "content": SHORT_CHUNK},
        ],
        get_tokenizer(MODEL),
        kompress_model="disabled",
        collect_diagnostics=True,
        **{"protect_recent": 0, **kwargs},
    )
    return result.message_decisions[1].action == "passthrough:small"


@pytest.mark.parametrize(
    ("kwargs", "gated"),
    [
        ({}, True),
        ({"min_tokens_to_compress": None}, True),
        ({"min_tokens_to_compress": 0}, False),
        ({"min_tokens_to_compress": 1}, False),
        ({"min_tokens_to_compress": 50}, True),
    ],
)
def test_token_floor_values(kwargs, gated):
    assert 1 < get_tokenizer(MODEL).count_text(SHORT_CHUNK) < 50
    assert _is_size_gated(**kwargs) is gated


def test_proxy_zero_floor_reaches_the_router(monkeypatch):
    """HEADROOM_MIN_TOKENS=0 lands on min_tokens_to_crush; it must stay 0."""
    monkeypatch.delenv("HEADROOM_MIN_CHARS_FOR_BLOCK", raising=False)
    kwargs = proxy_pipeline_kwargs(ProxyConfig(min_tokens_to_crush=0))
    assert kwargs["min_tokens_to_compress"] == 0
    assert _is_size_gated(**kwargs) is False
