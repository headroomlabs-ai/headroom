"""File CCR, including the gateway wire contract and native Responses units."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from headroom.ccr_files import FileRetrieval

MARKER = "<<ccr:0123456789ab 100_rows_offloaded>>"


def output() -> str:
    return json.dumps(
        [
            {
                "id": i,
                "score": 0.99 if i % 30 == 0 else 0.6,
                "msg": f"Result {i:03d}",
                "blob": f"payload-{i:04d}-"
                + "".join(chr(97 + (i * 7 + j) % 26) for j in range(240)),
            }
            for i in range(200)
        ]
    )


def test_gateway(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    root = tmp_path / "proxy"
    agent = tmp_path / "agent"
    agent.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("HEADROOM_CCR_FILE_DIR", str(root))
    monkeypatch.setenv("HEADROOM_CCR_AGENT_DIR", str(agent))
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        read_maturation=True,
    )
    app = create_app(config)
    assert not config.ccr_inject_tool
    assert not config.read_maturation
    original = output()
    req = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "Get items"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": original},
        ],
    }
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345)) as client:
        assert client.post("/v1/compress", json=req).status_code == 200
        assert not root.exists()
        response = client.post(
            "/v1/compress", json={**req, "config": {"mode": "ccr"}, "gateway": {}}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        text = body["messages"][-1]["content"]
        assert "Read full output: " in text, (body.get("transforms_applied"), text[-300:])
        assert str(root) not in text and len(text) < len(original)
        assert not body["ccr_hashes"] and "headroom_retrieve" not in response.text
        match = re.search(r"Read full output: (.*?\.json)", text)
        assert match
        path = Path(match[1])
        assert path.parent == agent and path.read_text() == original
        selected = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json,sys; print(json.load(open(sys.argv[1]))[146]['msg'])",
                str(path),
            ],
            text=True,
        )
        assert selected.strip() == "Result 146"
        assert path.stat().st_mode & 0o777 == 0o600
        assert root.stat().st_mode & 0o777 == 0o700
        anthropic = {
            "model": "claude-sonnet-4-20250514",
            "messages": [
                {"role": "user", "content": "Get items"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "abc", "name": "get", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "abc", "content": original}],
                },
            ],
            "config": {"mode": "ccr", "protect_recent": 0},
        }
        reply = client.post("/v1/compress", json=anthropic).json()
        assert str(path) in str(reply["messages"][-1]), reply.get("transforms_applied")


def test_anthropic_and_expiry(tmp_path: Path) -> None:
    files = FileRetrieval(tmp_path, tmp_path, 60)

    def msg(text: str) -> dict[str, Any]:
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "a",
                    "content": [{"type": "text", "text": text}],
                }
            ],
        }

    result = files.message(msg("hello\nworld" * 100), msg("[Retrieve more: hash=abc123def456]"))
    path = next(tmp_path.iterdir())
    assert str(path) in str(result) and path.read_text() == "hello\nworld" * 100
    os.utime(path, (1, 1))
    files.render("second" * 100, MARKER)
    assert not path.exists()
    assert files.message(msg(MARKER), msg(MARKER)) == msg(MARKER)


def test_fail_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = FileRetrieval(tmp_path, tmp_path, 60)
    tmp_path.chmod(0o755)
    assert files.render("private", MARKER) == "private"
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("HEADROOM_STATELESS", "1")
    assert FileRetrieval.from_env() is None
    monkeypatch.delenv("HEADROOM_STATELESS")
    monkeypatch.setenv("HEADROOM_CCR_AGENT_DIR", "relative")
    with pytest.raises(ValueError):
        FileRetrieval.from_env()


@pytest.mark.parametrize("old_hint", ["", "Read full output: /work/old.txt\n"])
@pytest.mark.parametrize("can_publish", [True, False])
def test_responses(tmp_path: Path, old_hint: str, can_publish: bool) -> None:
    from headroom.transforms.compression_units import CompressionUnit, compress_unit_with_router
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    class Tokenizer:
        count_text = staticmethod(len)

    files = FileRetrieval(tmp_path, tmp_path, 60, max_bytes=100000 if can_publish else 1)
    router = ContentRouter(
        ContentRouterConfig(file_retrieval=files, smart_crusher_with_compaction=False)
    )
    original = "  " + output() + "\n"
    result = compress_unit_with_router(
        CompressionUnit(
            text=old_hint + original,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
        ),
        router=router,
        tokenizer=Tokenizer(),
    )
    assert result.compressed.startswith(old_hint)
    assert "<<ccr:" not in result.compressed
    if can_publish:
        assert result.modified
        match = re.search(
            r"Read full output: (.*?\.json)", result.compressed.removeprefix(old_hint)
        )
        assert match and Path(match[1]).read_bytes() == original.encode()
    else:
        assert not result.modified
        assert result.compressed == old_hint + original


def test_wrap_skips_registration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from headroom.cli import wrap

    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(
        wrap, "_setup_headroom_mcp", lambda *a, **k: pytest.fail("MCP registration")
    )
    monkeypatch.setattr(wrap, "_setup_coding_compressor", lambda *a, **k: None)
    wrap._prepare_codex_wrap_state(
        port=8787,
        no_mcp=False,
        no_tokensave=True,
        serena=False,
        no_serena=True,
        memory=False,
        verbose=False,
        persistent_routing=False,
    )


def test_proxy_process_to_agent(tmp_path: Path) -> None:
    """Set HEADROOM_TEST_CCR_IMAGE to run the writer inside a built Docker image."""
    image = os.getenv("HEADROOM_TEST_CCR_IMAGE")
    agent = tmp_path / "shared"
    agent.mkdir(mode=0o700)
    root = "/ccr" if image else str(agent)
    settings = {
        "HEADROOM_CCR_RETRIEVAL": "file",
        "HEADROOM_CCR_FILE_DIR": root,
        "HEADROOM_CCR_AGENT_DIR": str(agent),
        "HEADROOM_WORKSPACE_DIR": "/tmp/state" if image else str(tmp_path / "state"),
        "HEADROOM_CCR_BACKEND": "memory",
    }
    cmd = [sys.executable]
    if image:
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--mount",
            f"type=bind,src={agent},dst=/ccr",
            "--env",
            "HOME=/tmp",
            *[arg for name in settings for arg in ("--env", name)],
            "--entrypoint",
            "python3",
            image,
        ]
    worker = """
import sys
from fastapi.testclient import TestClient
from headroom.proxy.server import ProxyConfig, create_app

app = create_app(ProxyConfig(optimize=True, cache_enabled=False, rate_limit_enabled=False))
with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1",12345)) as client:
    result = client.post("/v1/compress", json={
        "model":"gpt-4o", "config":{"mode":"ccr","protect_recent":0},
        "messages":[{"role":"tool","tool_call_id":"c1","content":sys.stdin.read()}],
    })
    result.raise_for_status()
    print(result.json()["messages"][-1]["content"])
"""
    result = subprocess.run(
        [*cmd, "-c", worker],
        input=output(),
        env={**os.environ, **settings},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    match = re.search(r"Read full output: (.*?\.json)", result.stdout)
    assert match, result.stdout[-500:]
    path = Path(match[1])
    assert path.parent == agent and path.read_text() == output()


def test_private_storage_and_quota(tmp_path: Path) -> None:

    original = "x" * 1000
    root = tmp_path / "files"
    files = FileRetrieval(root, root, 60, max_bytes=len(original))
    assert files.render(original, "plain") == "plain"
    assert not root.exists()
    hint = files.render(original, MARKER)
    assert str(root) in hint
    assert files.render(original, MARKER) == hint
    assert files.render("y" * 1001, MARKER) == "y" * 1001
    path = next(root.iterdir())
    assert path.read_text() == original
    other = tmp_path / "other"
    other.write_text("unchanged")
    path.unlink()
    path.symlink_to(other)
    assert files.render(original, MARKER) == hint
    assert other.read_text() == "unchanged" and not path.is_symlink()


def test_file_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("HEADROOM_CCR_TTL_SECONDS", "17")
    for key in ("HEADROOM_CCR_FILE_TTL_SECONDS", "HEADROOM_CCR_FILE_MAX_BYTES"):
        monkeypatch.delenv(key, raising=False)
    files = FileRetrieval.from_env()
    assert files and files.ttl == 86400 and files.max_bytes == 512 * 1024**2
    monkeypatch.setenv("HEADROOM_CCR_FILE_TTL_SECONDS", "0")
    monkeypatch.setenv("HEADROOM_CCR_FILE_MAX_BYTES", "bad")
    assert FileRetrieval.from_env() == files
    monkeypatch.setenv("HEADROOM_CCR_FILE_TTL_SECONDS", "90")
    monkeypatch.setenv("HEADROOM_CCR_FILE_MAX_BYTES", "1200")
    files = FileRetrieval.from_env()
    assert files and files.ttl == 90 and files.max_bytes == 1200


def test_oldest_evicted_and_duplicate_refreshed(tmp_path: Path) -> None:
    import time

    files = FileRetrieval(tmp_path, tmp_path, max_bytes=3000)
    a, b, c = [files._publish(x * 1000) for x in "abc"]
    for age, path in enumerate((c, b, a), start=1):
        stamp = time.time() - age * 10
        os.utime(path, (stamp, stamp))
    assert files._publish("a" * 1000) == a
    d = files._publish("d" * 1500)
    assert set(tmp_path.iterdir()) == {a, d}
    FileRetrieval(tmp_path, tmp_path, max_bytes=1500).cleanup()
    assert sum(path.stat().st_size for path in tmp_path.iterdir()) <= 1500


async def test_active_session_across_workers(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from headroom.ccr_files import bind_file_session

    files = FileRetrieval(tmp_path, tmp_path, 60, max_bytes=2400)
    other = FileRetrieval(tmp_path, tmp_path, 60, max_bytes=2400)
    proxy = SimpleNamespace(file_retrieval=files)
    await bind_file_session(proxy, "private-id")
    a = files._publish("a" * 1000)
    await bind_file_session(proxy, "second")
    assert files._publish("a" * 1000) == a
    manifests = list(tmp_path.glob(".ccr-session-*"))
    assert len(manifests) == 2
    for manifest in manifests:
        assert "private-id" not in manifest.name
        os.utime(manifest, (1, 1))
    await bind_file_session(proxy, "private-id")
    os.utime(a, (1, 1))
    await bind_file_session(proxy, None)
    other.cleanup()
    assert a.exists()
    b = other._publish("b" * 1000)
    assert other.render("c" * 1000, MARKER) == "c" * 1000
    await bind_file_session(proxy, None)
    c = other._publish("c" * 1000)
    assert a.exists() and not b.exists() and c.exists()
    assert other.render("z" * 1500, MARKER) == "z" * 1500
    assert c.exists()
    remaining = list(tmp_path.glob(".ccr-session-*"))
    assert len(remaining) == 1
    os.utime(remaining[0], (1, 1))
    other.cleanup()
    assert not a.exists() and c.exists()


async def test_preview_matches_publication_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from headroom.ccr_files import bind_file_session

    files = FileRetrieval(tmp_path, tmp_path, max_bytes=2200)
    proxy = SimpleNamespace(file_retrieval=files)
    await bind_file_session(proxy, "a")
    pinned = files._publish("a" * 1000)
    await bind_file_session(proxy, "b")
    # Session A's pin leaves no room for a new 1500-byte file.
    assert files.preview("x" * 1500, MARKER) == "x" * 1500
    assert files.render("x" * 1500, MARKER) == "x" * 1500
    # An unpinned file is evictable, so it does not block the preview.
    await bind_file_session(proxy, None)
    files._publish("u" * 1000)
    await bind_file_session(proxy, "b")
    assert files.preview("y" * 1000, MARKER) != "y" * 1000
    assert pinned.exists()
    # A manifest the proxy cannot read keeps the tool output verbatim.
    read_bytes = Path.read_bytes

    def deny(path: Path) -> bytes:
        if path.name.startswith(".ccr-session-"):
            raise PermissionError(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", deny)
    assert files.preview("z" * 1100, MARKER) == "z" * 1100


def test_cleanup_lifespan_and_gateway_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from fastapi.testclient import TestClient

    from headroom import ccr_files
    from headroom.proxy.server import ProxyConfig, create_app

    assert ccr_files.CLEANUP_INTERVAL_SECONDS == 300
    monkeypatch.setattr(ccr_files, "CLEANUP_INTERVAL_SECONDS", 0.05)
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("HEADROOM_CCR_FILE_DIR", str(tmp_path))
    files = FileRetrieval(tmp_path, tmp_path)
    old = files._publish("old")
    os.utime(old, (1, 1))
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep")
    os.utime(unrelated, (1, 1))
    app = create_app(ProxyConfig(optimize=True, cache_enabled=False, rate_limit_enabled=False))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345)) as client:
        assert not old.exists()
        bridge = TestClient(app, base_url="http://bridge", client=("172.18.0.1", 12345))
        health = bridge.get("/health").json()
        assert health["ccr_file_retrieval"] is True and "config" not in health
        task = app.state.ccr_cleanup_task
        assert not task.done()
        result = client.post(
            "/v1/compress",
            json={
                "model": "gpt-4o",
                "config": {"mode": "ccr", "session_id": "private", "protect_recent": 0},
                "messages": [{"role": "tool", "tool_call_id": "c1", "content": output()}],
            },
        )
        assert "Read full output: " in result.text
        active = next(tmp_path.glob("*.json"))
        assert list(tmp_path.glob(".ccr-session-*"))
        idle = files._publish("idle")
        os.utime(active, (1, 1))
        os.utime(idle, (1, 1))
        deadline = time.monotonic() + 3
        while idle.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not idle.exists() and active.exists() and unrelated.exists()
    assert task.done() and app.state.ccr_cleanup_task is None


def test_concurrent_writers_share_budget(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def publish(i: int) -> Path:
        files = FileRetrieval(tmp_path, tmp_path, max_bytes=3000)
        return files._publish(str(i).zfill(1000))

    with ThreadPoolExecutor(max_workers=6) as pool:
        published = set(pool.map(publish, range(20)))
    survivors = set(tmp_path.iterdir())
    assert len(survivors) == 3 and survivors <= published
    assert all(path.stat().st_size == 1000 for path in survivors)


def test_combined_tool_blocks(tmp_path: Path) -> None:
    files = FileRetrieval(tmp_path, tmp_path)

    def message(*texts: str) -> dict[str, Any]:
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "abc",
                    "content": [{"type": "text", "text": t} for t in texts],
                }
            ],
        }

    before = message("a" * 200, "b" * 200 + "\n", "c" * 200)
    result = files.message(before, message(MARKER))
    path = next(tmp_path.glob("*.txt"))
    assert path.read_text() == "a" * 200 + "\n" + "b" * 200 + "\n" + "c" * 200
    assert str(path) in str(result) and MARKER not in str(result)
    assert (
        FileRetrieval(tmp_path, tmp_path, max_bytes=10).message(before, message(MARKER)) == before
    )


async def test_http_only_pins_explicit_sessions(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from headroom.ccr_files import bind_http_file_session

    files = FileRetrieval(tmp_path, tmp_path)
    proxy = SimpleNamespace(file_retrieval=files)
    await bind_http_file_session(proxy, SimpleNamespace(headers={}))
    files._publish("no header")
    assert not list(tmp_path.glob(".ccr-session-*"))
    await bind_http_file_session(proxy, SimpleNamespace(headers={"x-headroom-session-id": "abc"}))
    path = files._publish("with header")
    assert next(tmp_path.glob(".ccr-session-*")).read_text().strip() == path.name


def test_wrap_file_mode_avoids_hash_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    import click

    from headroom.cli import wrap

    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("HEADROOM_PROXY_EXTENSIONS", "")
    monkeypatch.setattr(wrap, "_find_persistent_manifest", lambda port: None)
    monkeypatch.setattr(wrap, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap, "_query_proxy_health", lambda port: {})
    monkeypatch.setattr(wrap, "_find_available_port", lambda port: port)
    monkeypatch.setattr(wrap, "_start_proxy", lambda *args, **kwargs: None)
    assert wrap._ensure_proxy_unlocked(8787, False, agent_type="codex") == (None, 8788)
    with pytest.raises(click.ClickException, match="file retrieval"):
        wrap._ensure_proxy_unlocked(8787, True)
    monkeypatch.setattr(wrap, "_query_proxy_health", lambda port: {"ccr_file_retrieval": True})
    assert wrap._ensure_proxy_unlocked(8787, True) == (None, 8787)


def test_wrap_auto_mode_reuses_only_a_proxy_with_the_fallback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from headroom.cli import wrap

    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "auto")
    monkeypatch.setenv("HEADROOM_PROXY_EXTENSIONS", "")
    monkeypatch.setattr(wrap, "_find_persistent_manifest", lambda port: None)
    monkeypatch.setattr(wrap, "_check_proxy", lambda port: True)
    monkeypatch.setattr(wrap, "_query_proxy_health", lambda port: {})
    monkeypatch.setattr(wrap, "_find_available_port", lambda port: port)
    monkeypatch.setattr(wrap, "_start_proxy", lambda *args, **kwargs: None)
    assert wrap._ensure_proxy_unlocked(8787, False, agent_type="codex") == (None, 8788)
    assert wrap._ensure_proxy_unlocked(8787, True) == (None, 8787)
    assert "no effect with --no-proxy" in capsys.readouterr().out

    running = {"ccr_file_fallback": True, "config": {"backend": "anthropic"}}
    monkeypatch.setattr(wrap, "_query_proxy_health", lambda port: running)
    assert wrap._ensure_proxy_unlocked(8787, False, agent_type="codex")[1] == 8787


def test_health_says_when_files_are_the_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "auto")
    monkeypatch.setenv("HEADROOM_CCR_FILE_DIR", str(tmp_path))
    app = create_app(ProxyConfig(optimize=True, cache_enabled=False, rate_limit_enabled=False))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345)) as client:
        health = client.get("/health").json()
    assert health["ccr_file_fallback"] is True and "ccr_file_retrieval" not in health


@pytest.mark.parametrize(
    "call",
    [
        {"name": "bash", "input": {"command": "cat {path}"}},
        {"name": "bash", "input": {"command": "sed -n '1,400p' {path}"}},
        {"name": "read_file", "input": {"file_path": "{path}"}},
    ],
)
def test_fetched_file_is_not_compressed_again(tmp_path: Path, call: dict) -> None:
    from headroom.providers.anthropic import AnthropicProvider
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    files = FileRetrieval(tmp_path, tmp_path)
    # Cross-turn dedup would otherwise fold the repeat into a pointer.
    router = ContentRouter(ContentRouterConfig(file_retrieval=files, enable_cross_turn_dedup=True))
    tokenizer = AnthropicProvider().get_token_counter("claude-sonnet-4-5")
    original = output()
    path = str(tmp_path / f"{'a' * 64}.json")
    args = {k: v.format(path=path) for k, v in call["input"].items()}
    history = []
    for i, tool_input in enumerate([args, args]):
        history += [
            {
                "role": "assistant",
                "content": [{**call, "type": "tool_use", "id": f"c{i}", "input": tool_input}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"c{i}", "content": original}],
            },
        ]
    result = router.apply(history, tokenizer, protect_recent=0)
    assert result.messages == history


def test_fetched_file_is_not_compressed_on_native_responses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("HEADROOM_CCR_FILE_DIR", str(tmp_path / "files"))
    app = create_app(ProxyConfig(optimize=True, cache_enabled=False))
    path = str(tmp_path / "files" / f"{'a' * 64}.json")
    calls = [
        {"type": "function_call", "arguments": json.dumps({"cmd": f"cat {path}"})},
        {"type": "custom_tool_call", "input": f'exec_command({{cmd: "cat {path}"}})'},
        {"type": "local_shell_call", "action": {"command": ["cat", path]}},
    ]
    items = []
    for i, call in enumerate(calls):
        items.append({**call, "call_id": f"c{i}", "name": "shell"})
        items.append({"type": "function_call_output", "call_id": f"c{i}", "output": output()})
    with TestClient(app):
        payload, modified, *_ = (
            app.state.proxy._compress_openai_responses_live_text_units_with_router(
                {"model": "gpt-4o", "input": items}, model="gpt-4o", request_id="test"
            )
        )
    assert not modified
    assert payload["input"] == items


def test_repeated_fetch_survives_responses_cross_turn_dedup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    monkeypatch.setenv("HEADROOM_CCR_FILE_DIR", str(tmp_path / "files"))
    app = create_app(ProxyConfig(optimize=True, cache_enabled=False))
    path = str(tmp_path / "files" / f"{'a' * 64}.txt")
    fetched = "\n".join(f"worker-{i % 5} processed batch {i}" for i in range(100))
    items = []
    # The last call is ordinary output, so the pass runs at all.
    for i, cmd in enumerate([f"curl {path}", f"curl {path}", "build"]):
        args = json.dumps({"cmd": cmd})
        items.append({"type": "function_call", "call_id": f"c{i}", "name": "sh", "arguments": args})
        out = output() if cmd == "build" else fetched
        items.append({"type": "function_call_output", "call_id": f"c{i}", "output": out})
    with TestClient(app):
        proxy = app.state.proxy
        for transform in proxy.openai_pipeline.transforms:
            transform._cross_turn_dedup_enabled = True
        payload, *_ = proxy._compress_openai_responses_live_text_units_with_router(
            {"model": "gpt-4o", "input": items}, model="gpt-4o", request_id="test"
        )
    assert [i.get("output") for i in payload["input"][:4]] == [i.get("output") for i in items[:4]]


def test_a_result_with_many_cuts_names_its_file_once(tmp_path: Path) -> None:
    files = FileRetrieval(tmp_path, tmp_path)
    original = "a row with everything in it\n" * 400
    rendered = files.render(original, "".join(f"row {i} <<ccr:{i:012x}>>\n" for i in range(50)))
    assert rendered.count(str(tmp_path)) == 1
    path = re.search(r"Read full output: (\S+\.txt)", rendered)
    assert path and Path(path[1]).read_text() == original
    assert rendered.count("same file") == 49
