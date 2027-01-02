from __future__ import annotations

from headroom.providers.mcode.runtime import build_proxy_targets, render_setup_lines


def test_build_proxy_targets() -> None:
    targets = build_proxy_targets(8787, "https://agent.minimaxi.com/mavis/api/v1/llm/v1")
    assert targets.anthropic_base_url == "http://127.0.0.1:8787/v1"
    assert targets.upstream_anthropic_url == "https://agent.minimaxi.com/mavis/api/v1/llm"


def test_build_proxy_targets_applies_project_prefix() -> None:
    targets = build_proxy_targets(
        9999, "https://agent.minimaxi.com/mavis/api/v1/llm/v1", project="frontend"
    )
    assert targets.anthropic_base_url == "http://127.0.0.1:9999/p/frontend/v1"


def test_render_setup_lines_mentions_switching_provider() -> None:
    lines = render_setup_lines(
        8787, "https://agent.minimaxi.com/mavis/api/v1/llm/v1", "minimax-headroom"
    )
    text = "\n".join(lines)
    assert "minimax-headroom" in text
    assert "http://127.0.0.1:8787/v1" in text
    assert "default model are unchanged" in text


def test_render_setup_lines_mentions_hooks_when_installed() -> None:
    lines = render_setup_lines(
        8787,
        "https://agent.minimaxi.com/mavis/api/v1/llm/v1",
        "minimax-headroom",
        hooks_installed=True,
    )
    text = "\n".join(lines)
    assert "Keep-alive hooks installed" in text
