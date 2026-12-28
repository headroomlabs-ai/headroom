from __future__ import annotations

from pathlib import Path

import pytest

from headroom.providers.mcode.config import (
    MCODE_PROVIDER_NAME,
    MCodeConfigError,
    derive_anthropic_upstream,
    inject_mcode_provider_config,
    mcode_config_path,
    preview_mcode_provider_block,
    read_mcode_source_base_url,
    restore_mcode_provider_config,
    strip_provider_block,
)

CONFIG = """\
logLevel: info
provider:
  minimax:
    name: MiniMax
    npm: '@ai-sdk/anthropic'
    options:
      apiKey: sk-test
      baseURL: https://agent.minimaxi.com/mavis/api/v1/llm/v1
    models:
      MiniMax-M3:
        name: M3
defaultModel: minimax/MiniMax-M3
"""


def _write(tmp_path: Path, text: str = CONFIG) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(text, encoding="utf-8")
    return config


def test_derive_anthropic_upstream_strips_trailing_v1() -> None:
    assert (
        derive_anthropic_upstream("https://agent.minimaxi.com/mavis/api/v1/llm/v1")
        == "https://agent.minimaxi.com/mavis/api/v1/llm"
    )


def test_derive_anthropic_upstream_keeps_base_without_v1() -> None:
    assert derive_anthropic_upstream("https://api.anthropic.com") == "https://api.anthropic.com"


def test_derive_anthropic_upstream_strips_only_one_v1() -> None:
    assert derive_anthropic_upstream("https://x.dev/v1") == "https://x.dev"


def test_derive_anthropic_upstream_ignores_trailing_slash() -> None:
    assert derive_anthropic_upstream("https://x.dev/v1/") == "https://x.dev"


def test_inject_adds_new_provider_and_keeps_original(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, source_provider="minimax", data_dir=tmp_path)
    text = config.read_text(encoding="utf-8")
    assert "  minimax:\n" in text
    assert f"  {MCODE_PROVIDER_NAME}:\n" in text
    assert "baseURL: http://127.0.0.1:8787/v1" in text
    assert "defaultModel: minimax/MiniMax-M3" in text
    # The copied block keeps the models map, otherwise MCode offers no
    # model to pick under the new provider.
    assert text.count("MiniMax-M3:") == 2


def test_inject_keeps_source_base_url_untouched(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    text = config.read_text(encoding="utf-8")
    assert "baseURL: https://agent.minimaxi.com/mavis/api/v1/llm/v1" in text


def test_inject_is_idempotent(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    first = config.read_text(encoding="utf-8")
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    assert config.read_text(encoding="utf-8") == first
    assert first.count(f"  {MCODE_PROVIDER_NAME}:") == 1


def test_inject_updates_port_on_second_run(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    inject_mcode_provider_config(9999, data_dir=tmp_path)
    text = config.read_text(encoding="utf-8")
    assert "baseURL: http://127.0.0.1:9999/v1" in text
    assert "baseURL: http://127.0.0.1:8787/v1" not in text


def test_strip_removes_only_the_headroom_provider(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    stripped = strip_provider_block(config.read_text(encoding="utf-8"), MCODE_PROVIDER_NAME)
    assert MCODE_PROVIDER_NAME not in stripped
    assert "  minimax:\n" in stripped
    assert "defaultModel: minimax/MiniMax-M3" in stripped


def test_restore_returns_file_to_original_bytes(tmp_path: Path) -> None:
    config = _write(tmp_path)
    original = CONFIG
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    status, _ = restore_mcode_provider_config(data_dir=tmp_path)
    assert status == "restored"
    assert config.read_text(encoding="utf-8") == original


def test_restore_without_backup_strips_the_block(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    (tmp_path / ("config.yaml" + ".headroom-backup")).unlink()
    status, _ = restore_mcode_provider_config(data_dir=tmp_path)
    assert status == "cleaned"
    assert MCODE_PROVIDER_NAME not in config.read_text(encoding="utf-8")


def test_inject_raises_when_source_provider_is_missing(tmp_path: Path) -> None:
    _write(tmp_path)
    with pytest.raises(MCodeConfigError):
        inject_mcode_provider_config(8787, source_provider="nope", data_dir=tmp_path)


def test_preview_does_not_write(tmp_path: Path) -> None:
    config = _write(tmp_path)
    before = config.read_text(encoding="utf-8")
    block = preview_mcode_provider_block(8787, "minimax", data_dir=tmp_path)
    assert f"  {MCODE_PROVIDER_NAME}:" in block
    assert "baseURL: http://127.0.0.1:8787/v1" in block
    assert config.read_text(encoding="utf-8") == before


def test_config_path_defaults_to_minimax_home() -> None:
    assert mcode_config_path().name == "config.yaml"
    assert mcode_config_path().parent.name == ".minimax"


def test_read_source_base_url(tmp_path: Path) -> None:
    _write(tmp_path)
    assert (
        read_mcode_source_base_url("minimax", data_dir=tmp_path)
        == "https://agent.minimaxi.com/mavis/api/v1/llm/v1"
    )
