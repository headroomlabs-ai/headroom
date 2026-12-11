"""The PyTorch Kompress path must build the encoder the repo was fine-tuned from.

Regression: ``KompressConfig(model_id="chopratejas/kompress-v2-large")`` on the
PyTorch backend built a ModernBERT-base encoder, failed to load large's
1024-wide weights, and every call passed text through uncut while reporting
``model_used`` as kompress-v2-base.
"""

from __future__ import annotations

import json

import pytest
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from headroom.transforms import kompress_compressor as kc
from headroom.transforms.kompress_compressor import (
    KompressCompressor,
    KompressConfig,
)


def _serve(monkeypatch, tmp_path, files: dict[str, dict]):
    def fake_artifact(model_id, filename, *, allow_network):
        if filename not in files:
            raise EntryNotFoundError(f"{filename} not in {model_id}")
        path = tmp_path / filename
        path.write_text(json.dumps(files[filename]))
        return str(path)

    monkeypatch.setattr(kc, "_hf_artifact", fake_artifact)


def test_encoder_comes_from_repo_config(monkeypatch, tmp_path):
    _serve(
        monkeypatch, tmp_path, {"config.json": {"base_model_name": "answerdotai/ModernBERT-large"}}
    )
    assert kc._encoder_name("chopratejas/kompress-v2-large", allow_download=True) == (
        "answerdotai/ModernBERT-large"
    )


@pytest.mark.parametrize("files", [{}, {"config.json": {"model_type": "kompress"}}])
def test_repo_without_encoder_name_keeps_modernbert_base(monkeypatch, tmp_path, files):
    _serve(monkeypatch, tmp_path, files)
    assert kc._encoder_name("chopratejas/kompress-base", allow_download=True) == (
        "answerdotai/ModernBERT-base"
    )


def test_uncached_config_keeps_modernbert_base(monkeypatch):
    """A host cached before config.json was read must keep loading base offline."""

    def not_cached(model_id, filename, *, allow_network):
        assert allow_network is False
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(kc, "_hf_artifact", not_cached)
    assert kc._encoder_name("chopratejas/kompress-v2-base", allow_download=False) == (
        "answerdotai/ModernBERT-base"
    )


def test_pytorch_loader_builds_the_configured_encoder(monkeypatch, tmp_path):
    _serve(
        monkeypatch, tmp_path, {"config.json": {"base_model_name": "answerdotai/ModernBERT-large"}}
    )
    built: list[str] = []

    class FakeModel:
        def __init__(self, model_name, *, allow_download):
            built.append(model_name)
            raise RuntimeError("stop after construction")

    monkeypatch.setattr(kc, "_kompress_cache", {})
    monkeypatch.setattr(kc, "_get_model_class", lambda: FakeModel)
    with pytest.raises(RuntimeError, match="stop after construction"):
        kc._load_kompress_pytorch("chopratejas/kompress-v2-large")
    assert built == ["answerdotai/ModernBERT-large"]


def test_passthrough_reports_the_configured_model():
    comp = KompressCompressor(KompressConfig(model_id="chopratejas/kompress-v2-large"))
    assert comp._passthrough("short text", 2).model_used == "chopratejas/kompress-v2-large"
