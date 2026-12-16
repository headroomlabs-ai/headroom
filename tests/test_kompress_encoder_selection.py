"""The PyTorch Kompress path must build the encoder the repo was fine-tuned from.

Regression: ``KompressConfig(model_id="chopratejas/kompress-v2-large")`` on the
PyTorch backend built a ModernBERT-base encoder, failed to load large's
1024-wide weights, and every call passed text through uncut while reporting
``model_used`` as kompress-v2-base.
"""

from __future__ import annotations

import json

import httpx
import pytest
from huggingface_hub.errors import (
    EntryNotFoundError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)

from headroom.onnx_runtime import _resolve_revision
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


def _build_encoder(monkeypatch, model_id: str) -> list[str]:
    """Run the PyTorch loader up to encoder construction; return what it built."""
    built: list[str] = []

    class FakeModel:
        def __init__(self, model_name, *, allow_download):
            built.append(model_name)
            raise RuntimeError("stop after construction")

    monkeypatch.setattr(kc, "_kompress_cache", {})
    monkeypatch.setattr(kc, "_get_model_class", lambda: FakeModel)
    with pytest.raises(RuntimeError, match="stop after construction"):
        kc._load_kompress_pytorch(model_id)
    return built


def test_pytorch_loader_builds_the_configured_encoder(monkeypatch, tmp_path):
    _serve(
        monkeypatch, tmp_path, {"config.json": {"base_model_name": "answerdotai/ModernBERT-large"}}
    )
    assert _build_encoder(monkeypatch, "chopratejas/kompress-v2-large") == [
        "answerdotai/ModernBERT-large"
    ]


def _private_repo(monkeypatch, tmp_path, *, cached: set[str]):
    """Hub answers 401 for anything uncached, as for a private repo without a token."""

    def fake_artifact(model_id, filename, *, allow_network):
        if filename in cached:
            path = tmp_path / filename
            path.write_bytes(b"weights")
            return str(path)
        if not allow_network:
            raise LocalEntryNotFoundError(f"{filename} not cached")
        response = httpx.Response(401, request=httpx.Request("GET", "https://hf.example/x"))
        raise RepositoryNotFoundError(f"{model_id} is private", response=response)

    monkeypatch.setattr(kc, "_hf_artifact", fake_artifact)


def test_warm_private_checkpoint_without_cached_config_keeps_modernbert_base(monkeypatch, tmp_path):
    """Cached merged.pt, no cached config.json, Hub 401: load as the old loader did."""
    _private_repo(monkeypatch, tmp_path, cached={"merged.pt"})
    assert _build_encoder(monkeypatch, "acme/private-kompress") == ["answerdotai/ModernBERT-base"]


def test_cold_private_checkpoint_surfaces_the_hub_error(monkeypatch, tmp_path):
    _private_repo(monkeypatch, tmp_path, cached=set())
    with pytest.raises(RepositoryNotFoundError):
        kc._encoder_name("acme/private-kompress", allow_download=True)


@pytest.mark.parametrize("name", ["attacker/encoder", ["answerdotai/ModernBERT-large"]])
def test_unsupported_encoder_name_is_refused(monkeypatch, tmp_path, name):
    _serve(monkeypatch, tmp_path, {"config.json": {"base_model_name": name}})
    with pytest.raises(RuntimeError, match="does not support"):
        kc._encoder_name("acme/kompress", allow_download=True)


def test_every_supported_encoder_is_pinned(monkeypatch):
    monkeypatch.delenv("HEADROOM_HF_PIN", raising=False)
    assert all(_resolve_revision(name, None) for name in kc._KOMPRESS_ENCODERS)


def test_passthrough_reports_the_configured_model():
    comp = KompressCompressor(KompressConfig(model_id="chopratejas/kompress-v2-large"))
    assert comp._passthrough("short text", 2).model_used == "chopratejas/kompress-v2-large"
