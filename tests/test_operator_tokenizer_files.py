"""Operator-configured local tokenizer files (``tokenizers`` in HEADROOM_MODEL_LIMITS).

An inference provider serves open models under its own names (``prima/qwen3-coder``)
that the built-in mapping cannot resolve, often on hosts that cannot reach the
Hub. Savings are "original - compressed" tokens, so counting with the wrong
vocabulary misstates them. The operator points Headroom at the same
``tokenizer.json`` / model directory the serving engine loads; the request's
model name only ever selects among those configured entries.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from headroom.providers.openai import OpenAIProvider
from headroom.tokenizers import EstimatingTokenCounter, TokenizerRegistry, get_tokenizer
from headroom.tokenizers import huggingface as hf

# Whitespace word-level vocabulary: every word is exactly one token, so the
# right tokenizer gives a count no estimator lands on by accident.
WORDS = ["alpha", "bravo", "charlie", "delta"]
TEXT = " ".join(["supercalifragilistic"] * 30)  # 30 tokens; ~600 chars


def _write_tokenizer(path: Path) -> Path:
    vocab = {"[UNK]": 0, **{w: i + 1 for i, w in enumerate(WORDS)}}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return path


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Fresh registry state and no developer ``models.json``; restored afterwards."""
    empty_home = tmp_path / "home"
    empty_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))
    monkeypatch.delenv("HEADROOM_CONFIG_DIR", raising=False)
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
    reg = TokenizerRegistry()
    for attr in ("_tokenizers", "_model_factories"):
        monkeypatch.setattr(reg, attr, getattr(reg, attr).copy())
    monkeypatch.setattr(reg, "_cache", {})
    monkeypatch.setattr(TokenizerRegistry, "_configured_encodings", None)
    monkeypatch.setattr(TokenizerRegistry, "_configured_tokenizer_files", None)
    loader = hf._load_local_tokenizer  # a test may replace it with a spy
    loader.cache_clear()
    yield
    loader.cache_clear()


def _configure(monkeypatch: pytest.MonkeyPatch, files: dict[str, str]) -> None:
    monkeypatch.setenv("HEADROOM_MODEL_LIMITS", json.dumps({"tokenizers": files}))
    TokenizerRegistry.clear_cache()


def test_configured_name_and_prefix_count_with_the_local_tokenizer(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = str(_write_tokenizer(tmp_path / "qwen3" / "tokenizer.json"))
    _configure(monkeypatch, {"prima/qwen3-coder": path, "acme-llama-4-": path})

    assert get_tokenizer("prima/qwen3-coder").count_text(TEXT) == 30
    assert get_tokenizer("PRIMA/Qwen3-Coder").count_text(TEXT) == 30
    assert get_tokenizer("acme-llama-4-scout-17b").count_text(TEXT) == 30


def test_a_model_directory_brings_its_chat_template(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_dir = tmp_path / "served-model"
    _write_tokenizer(model_dir / "tokenizer.json")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "[UNK]",
                "chat_template": "{% for m in messages %}alpha {{ m['content'] }} bravo {% endfor %}",
            }
        )
    )
    _configure(monkeypatch, {"prima/served": str(model_dir)})

    counter = get_tokenizer("prima/served")
    assert counter.count_text(TEXT) == 30
    # Template adds 2 tokens per message around 30 content tokens.
    messages = [{"role": "user", "content": TEXT}, {"role": "assistant", "content": TEXT}]
    assert counter.count_messages(messages) == 64


def test_unconfigured_models_are_unchanged(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    before = {m: get_tokenizer(m).count_text(TEXT) for m in ("gpt-4o", "prima/other-model")}

    path = str(_write_tokenizer(tmp_path / "tokenizer.json"))
    _configure(monkeypatch, {"prima/qwen3-coder": path})

    after = {m: get_tokenizer(m).count_text(TEXT) for m in ("gpt-4o", "prima/other-model")}
    assert after == before
    assert get_tokenizer("prima/qwen3-coder").count_text(TEXT) == 30


def test_a_missing_file_warns_once_and_keeps_the_built_in_counter(
    registry: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing = str(tmp_path / "nope" / "tokenizer.json")
    _configure(monkeypatch, {"prima/custom-model": missing})

    with caplog.at_level(logging.WARNING, logger="headroom.tokenizers.huggingface"):
        first = get_tokenizer("prima/custom-model")
        TokenizerRegistry()._cache.clear()  # force a second resolution
        second = get_tokenizer("prima/custom-model")

    assert isinstance(first, EstimatingTokenCounter)
    assert isinstance(second, EstimatingTokenCounter)
    warnings = [r for r in caplog.records if missing in r.getMessage()]
    assert len(warnings) == 1


def test_a_request_model_name_never_loads_an_unconfigured_file(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configured = str(_write_tokenizer(tmp_path / "configured" / "tokenizer.json"))
    elsewhere = _write_tokenizer(tmp_path / "elsewhere" / "tokenizer.json")
    _configure(monkeypatch, {"prima/qwen3-coder": configured})

    loaded: list[str] = []
    real = hf._load_local_tokenizer
    monkeypatch.setattr(hf, "_load_local_tokenizer", lambda p: loaded.append(p) or real(p))

    for name in (str(elsewhere), str(elsewhere.parent), "file://" + str(elsewhere)):
        counter = get_tokenizer(name)
        assert getattr(counter, "tokenizer_file", None) is None
        assert counter.count_text(TEXT) != 30
    assert loaded == []


def test_provider_and_registry_agree_on_a_configured_openai_like_name(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``gpt-oss-120b`` would get a tiktoken encoding by name; the file must win in both."""
    path = str(_write_tokenizer(tmp_path / "tokenizer.json"))
    _configure(monkeypatch, {"gpt-oss-120b": path})

    messages = [{"role": "user", "content": TEXT}]
    provider_count = OpenAIProvider().get_token_counter("gpt-oss-120b").count_messages(messages)
    assert provider_count == get_tokenizer("gpt-oss-120b").count_messages(messages)
    assert get_tokenizer("gpt-oss-120b").count_text(TEXT) == 30


def test_env_entries_beat_models_json_entries(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    good = str(_write_tokenizer(tmp_path / "good" / "tokenizer.json"))
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "models.json").write_text(
        json.dumps({"tokenizers": {"prima/a": str(tmp_path / "missing"), "prima/b": good}})
    )
    monkeypatch.setenv("HEADROOM_CONFIG_DIR", str(config_dir))
    _configure(monkeypatch, {"prima/a": good})

    assert get_tokenizer("prima/a").count_text(TEXT) == 30  # env wins
    assert get_tokenizer("prima/b").count_text(TEXT) == 30  # models.json still read


@pytest.mark.parametrize(
    "files",
    [["/models/x/tokenizer.json"], {"prima/a": ""}, {"prima/a": 3}, {"": "/models/x"}],
)
def test_malformed_tokenizer_entries_warn_and_are_skipped(
    registry: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    files: object,
) -> None:
    baseline = get_tokenizer("gpt-4o").count_text(TEXT)
    monkeypatch.setenv("HEADROOM_MODEL_LIMITS", json.dumps({"tokenizers": files}))
    TokenizerRegistry.clear_cache()

    with caplog.at_level(logging.WARNING, logger="headroom.model_limits"):
        assert get_tokenizer("gpt-4o").count_text(TEXT) == baseline
        assert isinstance(get_tokenizer("prima/a"), EstimatingTokenCounter)
    assert any("Ignoring tokenizer settings" in r.getMessage() for r in caplog.records)


STRING_TEMPLATE = "{% for m in messages %}alpha {{ m['content'] }} bravo {% endfor %}"
BLOCK_TEMPLATE = (
    "{% for m in messages %}alpha "
    "{% for part in m.content %}{% if part.type == 'text' %}{{ part.text }} {% endif %}{% endfor %}"
    "bravo {% endfor %}"
)
# Block consumers that are not a plain ``for part in m.content`` loop.
GET_TEMPLATE = BLOCK_TEMPLATE.replace("m.content", "m.get('content', [])")
MAP_TEMPLATE = (
    "{% for m in messages %}alpha "
    "{{ m.content | map(attribute='text') | join(' ') }} bravo {% endfor %}"
)
# Emits a quoted ``type`` field of its own; still a block consumer.
JSON_BLOCK_TEMPLATE = (
    "{% for m in messages %}alpha "
    "{% for part in m.content %}{{ {'type': 'text'} | tojson }} {{ part.text }} {% endfor %}"
    "bravo {% endfor %}"
)
# Escapes the interpolated content; still string-only.
ESCAPED_STRING_TEMPLATE = (
    "{% for m in messages %}alpha {{ m['content'] | escape }} bravo {% endfor %}"
)
GENERATION_STRING_TEMPLATE = (
    "{% for m in messages %}alpha "
    "{% generation %}{{ m['content'] }}{% endgeneration %} bravo {% endfor %}"
)
AS_STRING = [{"role": "user", "content": "charlie delta\ncharlie"}]
AS_BLOCKS = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "charlie delta"}, {"type": "text", "text": "charlie"}],
    }
]


def _configured_counter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, template: str | dict[str, str]
):
    if isinstance(template, dict):  # named templates, as tokenizer_config.json stores them
        template = [{"name": name, "template": body} for name, body in template.items()]
    model_dir = tmp_path / "served-model"
    _write_tokenizer(model_dir / "tokenizer.json")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "[UNK]",
                "chat_template": template,
            }
        )
    )
    _configure(monkeypatch, {"prima/served": str(model_dir)})
    return get_tokenizer("prima/served")


def _ordinary_counter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, template: str | dict[str, str]
):
    """A plain (Hub-resolved) HuggingFaceTokenizer holding the same vocabulary."""
    from transformers import PreTrainedTokenizerFast

    loaded = PreTrainedTokenizerFast(
        tokenizer_file=str(_write_tokenizer(tmp_path / "hub" / "tokenizer.json")),
        unk_token="[UNK]",
    )
    loaded.chat_template = template
    counter = hf.HuggingFaceTokenizer("qwen2.5-7b")
    counter._tokenizer = loaded  # stands in for the Hub download
    return counter


@pytest.mark.parametrize(
    "template", [STRING_TEMPLATE, GENERATION_STRING_TEMPLATE, ESCAPED_STRING_TEMPLATE]
)
@pytest.mark.parametrize("make_counter", [_configured_counter, _ordinary_counter])
def test_string_template_counts_text_blocks_like_the_same_text(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_counter, template: str
) -> None:
    """A string-only template must not render a list of text blocks verbatim."""
    counter = make_counter(monkeypatch, tmp_path, template)
    assert counter.count_messages(AS_BLOCKS) == counter.count_messages(AS_STRING) == 5
    assert counter.count_message(AS_BLOCKS[0]) == 5


@pytest.mark.parametrize(
    "template", [BLOCK_TEMPLATE, GET_TEMPLATE, MAP_TEMPLATE, JSON_BLOCK_TEMPLATE]
)
@pytest.mark.parametrize("make_counter", [_configured_counter, _ordinary_counter])
def test_block_aware_template_keeps_structured_parts(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_counter, template: str
) -> None:
    """A template that consumes content parts must receive the parts, not a string."""
    counter = make_counter(monkeypatch, tmp_path, template)
    tok = counter.tokenizer
    direct = tok.apply_chat_template(AS_BLOCKS, tokenize=False)
    assert "charlie delta" in direct and "charlie" in direct
    expected = len(tok.encode(direct, add_special_tokens=False))
    assert counter.count_messages(AS_BLOCKS) == expected
    assert counter.count_message(AS_BLOCKS[0]) == expected


@pytest.mark.parametrize("make_counter", [_configured_counter, _ordinary_counter])
def test_named_templates_are_probed_on_the_default_one(
    registry: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_counter
) -> None:
    """With named templates, the string-only ``default`` decides, not ``tool_use``."""
    counter = make_counter(
        monkeypatch, tmp_path, {"default": STRING_TEMPLATE, "tool_use": BLOCK_TEMPLATE}
    )
    assert counter.count_messages(AS_BLOCKS) == counter.count_messages(AS_STRING) == 5
    assert counter.count_message(AS_BLOCKS[0]) == 5
