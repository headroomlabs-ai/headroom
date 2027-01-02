from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from headroom.providers.mcode.config import (
    HEADROOM_MARKER,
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
from headroom.providers.mcode.state import (
    MCODE_STATE_FILENAME,
    read_mcode_state,
    remove_mcode_state,
    write_mcode_state,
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


def test_inject_marks_the_block_it_adds(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    assert HEADROOM_MARKER in config.read_text(encoding="utf-8")


def test_inject_refuses_to_replace_a_provider_the_user_wrote(tmp_path: Path) -> None:
    config = _write(
        tmp_path,
        CONFIG.replace(
            "defaultModel: minimax/MiniMax-M3",
            "  minimax-headroom:\n"
            "    name: Mine\n"
            "    options:\n"
            "      apiKey: sk-other\n"
            "      baseURL: https://my.own/v1\n"
            "defaultModel: minimax/MiniMax-M3",
        ),
    )
    with pytest.raises(MCodeConfigError):
        inject_mcode_provider_config(8787, data_dir=tmp_path)
    text = config.read_text(encoding="utf-8")
    assert "name: Mine" in text
    assert "sk-other" in text


def test_inject_keeps_the_models_when_a_comment_splits_the_provider(tmp_path: Path) -> None:
    # A comment carries no structure: it does not close the provider block,
    # so the copy keeps the models map and the models do not end up under
    # the wrong provider.
    config = _write(
        tmp_path,
        CONFIG.replace("    models:\n", "# models of the native provider\n    models:\n"),
    )
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    providers = yaml.safe_load(config.read_text(encoding="utf-8"))["provider"]
    assert "models" in providers["minimax"]
    assert "models" in providers[MCODE_PROVIDER_NAME]


def test_inject_appends_the_block_when_the_config_has_no_trailing_newline(tmp_path: Path) -> None:
    config = _write(tmp_path, CONFIG.rstrip("\n"))
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    providers = yaml.safe_load(config.read_text(encoding="utf-8"))["provider"]
    assert MCODE_PROVIDER_NAME in providers
    assert "models" in providers[MCODE_PROVIDER_NAME]


def test_strip_removes_only_the_headroom_provider(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    stripped = strip_provider_block(config.read_text(encoding="utf-8"), MCODE_PROVIDER_NAME)
    assert MCODE_PROVIDER_NAME not in stripped
    assert "  minimax:\n" in stripped
    assert "defaultModel: minimax/MiniMax-M3" in stripped


def test_restore_removes_only_the_headroom_block(tmp_path: Path) -> None:
    # Every change the user made after the wrap survives the uninstall.
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "defaultModel: minimax/MiniMax-M3", "defaultModel: minimax/MiniMax-M4"
        ),
        encoding="utf-8",
    )
    status, _ = restore_mcode_provider_config(data_dir=tmp_path)
    assert status == "cleaned"
    text = config.read_text(encoding="utf-8")
    assert MCODE_PROVIDER_NAME not in text
    assert "defaultModel: minimax/MiniMax-M4" in text


def test_restore_returns_the_file_to_the_original_bytes(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    status, _ = restore_mcode_provider_config(data_dir=tmp_path)
    assert status == "cleaned"
    assert config.read_text(encoding="utf-8") == CONFIG


def test_restore_uses_the_backup_when_the_config_is_gone(tmp_path: Path) -> None:
    config = _write(tmp_path)
    inject_mcode_provider_config(8787, data_dir=tmp_path)
    config.unlink()
    status, _ = restore_mcode_provider_config(data_dir=tmp_path)
    assert status == "restored"
    assert config.read_text(encoding="utf-8") == CONFIG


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


def test_preview_masks_secret_values(tmp_path: Path) -> None:
    _write(tmp_path)
    block = preview_mcode_provider_block(8787, "minimax", data_dir=tmp_path)
    assert "sk-test" not in block
    assert "apiKey: ***redacted***" in block


def test_config_path_defaults_to_minimax_home() -> None:
    assert mcode_config_path().name == "config.yaml"
    assert mcode_config_path().parent.name == ".minimax"


def test_read_source_base_url(tmp_path: Path) -> None:
    _write(tmp_path)
    assert (
        read_mcode_source_base_url("minimax", data_dir=tmp_path)
        == "https://agent.minimaxi.com/mavis/api/v1/llm/v1"
    )


def test_state_round_trip(tmp_path: Path) -> None:
    path = write_mcode_state(
        port=8787,
        upstream="https://agent.minimaxi.com/mavis/api/v1/llm",
        provider="minimax",
        data_dir=tmp_path,
    )
    assert path.exists()
    state = read_mcode_state(tmp_path)
    assert state is not None
    assert state.port == 8787
    assert state.upstream == "https://agent.minimaxi.com/mavis/api/v1/llm"
    assert state.provider == "minimax"
    assert remove_mcode_state(tmp_path) is True
    assert read_mcode_state(tmp_path) is None


def test_state_file_holds_no_credentials(tmp_path: Path) -> None:
    write_mcode_state(port=8787, upstream="https://x.dev", provider="minimax", data_dir=tmp_path)
    text = (tmp_path / MCODE_STATE_FILENAME).read_text(encoding="utf-8")
    assert "apiKey" not in text


def test_state_is_ignored_when_it_is_broken(tmp_path: Path) -> None:
    (tmp_path / MCODE_STATE_FILENAME).write_text("not json", encoding="utf-8")
    assert read_mcode_state(tmp_path) is None
