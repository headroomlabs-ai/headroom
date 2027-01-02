"""Shared pytest fixtures for Headroom tests."""

# CRITICAL: Must be set before ANY imports that could trigger sentence_transformers
# The Rust tokenizers use parallelism that deadlocks with pytest-asyncio
import logging
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
# litellm fetches its model-cost map from raw.githubusercontent.com on import
# unless told to use the copy bundled in the wheel; tests must not reach out.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import atexit
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests._skip_helpers import external_model_skip_reason

# Modules resolve paths such as ``headroom.ccr.mcp_server.SHARED_STATS_FILE``
# (``session_stats.jsonl``) at import time, and ``maybe_check_async`` writes
# ``update_check.json`` from a thread that can outlive its test. Both run outside
# the per-test and per-session fixtures, so point the whole process at a scratch
# workspace before any headroom module is imported; the fixtures below layer
# their own directories on top of it.
_PROCESS_WORKSPACE = tempfile.mkdtemp(prefix="headroom-pytest-workspace-")
os.environ["HEADROOM_WORKSPACE_DIR"] = os.path.join(_PROCESS_WORKSPACE, ".headroom")
atexit.register(shutil.rmtree, _PROCESS_WORKSPACE, ignore_errors=True)


@pytest.fixture
def gemini_request():
    """A real ASGI request whose JSON arrives in two stream messages."""
    from starlette.requests import Request

    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}).encode()
    middle = len(body) // 2
    messages = iter(
        [
            {"type": "http.request", "body": body[:middle], "more_body": True},
            {"type": "http.request", "body": body[middle:], "more_body": False},
        ]
    )

    async def receive():
        return next(messages, {"type": "http.disconnect"})

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1beta/models/gemini-pro:generateContent",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "scheme": "https",
            "server": ("gemini.example", 443),
        },
        receive,
    )


@pytest.fixture(autouse=True)
def _fresh_upstream_resolver(monkeypatch):
    """Give each test its own upstream-name memory and an unbound client.

    Tests stub ``getaddrinfo`` per name, so an answer remembered by one test
    must not decide a check in the next.
    """
    from headroom.proxy import upstream_guard

    monkeypatch.setattr(upstream_guard, "_RESOLVER", upstream_guard._Resolver())
    token = upstream_guard._UPSTREAM_CLIENT.set(upstream_guard._INTERNAL_CLIENT)
    yield
    upstream_guard._UPSTREAM_CLIENT.reset(token)


@pytest.fixture(autouse=True)
def _context_mode_default_stays_in_its_test(monkeypatch):
    """Starting the proxy makes context mode the default for the whole process."""
    try:
        from headroom.ccr import context_mode
    except ModuleNotFoundError:
        return  # native-wrapper jobs install only pytest
    monkeypatch.setattr(context_mode, "_in_proxy", context_mode._in_proxy)


@pytest.fixture(autouse=True)
def _undo_process_trust_injection():
    """Undo ``truststore.inject_into_ssl()`` after any test that triggered it.

    Invoking the CLI (``CliRunner`` on ``main``) or starting the proxy calls
    ``ensure_process_trust()``, which swaps ``ssl.SSLContext`` process-wide.
    Left in place it leaks into later tests (server-side test contexts, OpenSSL
    store stats), so restore the stdlib class after each test.
    """
    yield
    try:
        from headroom.proxy import ssl_context
    except Exception:
        return
    os.environ.pop(ssl_context.PROCESS_TRUST_ENV, None)
    ssl_context._system_ctx_cache.clear()
    if ssl_context._process_trust_injected:
        import truststore

        truststore.extract_from_ssl()
        ssl_context._process_trust_injected = False


# A live `headroom` dev session exports HEADROOM_* into the shell (and the
# Claude wrap adds ANTHROPIC_CUSTOM_HEADERS). Click `envvar=` options pick
# those up inside CliRunner, so assertions would see the developer's proxy
# config instead of the test's. Scrub them so local runs match CI; tests
# that need a value set it explicitly via monkeypatch or CliRunner env.
@pytest.fixture(autouse=True)
def _skip_proxy_dependency_gate_unless_exercised(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Most CLI tests run without headroom-ai[proxy] extras installed."""
    if request.node.get_closest_marker("proxy_dependency_gate") is not None:
        return
    try:
        from headroom.cli import proxy
    except ModuleNotFoundError:
        # Native-wrapper jobs intentionally install only pytest and exercise the
        # installer scripts without importing Headroom's runtime dependencies.
        return
    monkeypatch.setattr(proxy, "ensure_proxy_dependencies", lambda: None)


# `headroom proxy` refuses to start when its port is already bound. Tests that
# invoke it with a stubbed run_server use the default 8787, which a developer's
# own running proxy holds, so the check is off unless a test exercises it.
@pytest.fixture(autouse=True)
def _skip_proxy_port_preflight_unless_exercised(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("proxy_port_preflight") is not None:
        return
    try:
        from headroom.cli import proxy
    except ModuleNotFoundError:
        return
    monkeypatch.setattr(proxy, "_refuse_busy_port", lambda *args, **kwargs: None)


# Credentials the Copilot code reads from the environment (copilot_quota.py,
# copilot_auth.py). Any test that enters the proxy lifespan starts the Copilot
# quota poller, which sends such a token to api.github.com; a developer's real
# GITHUB_TOKEN must never be used by a test. A test that needs one sets it with
# monkeypatch.setenv, which runs after this fixture.
_COPILOT_TOKEN_ENV_VARS = (
    "GITHUB_COPILOT_GITHUB_TOKEN",
    "GITHUB_COPILOT_TOKEN",
    "COPILOT_GITHUB_TOKEN",
    "GITHUB_COPILOT_API_TOKEN",
    "GITHUB_COPILOT_API_TOKEN_EXPIRES_AT",
    "GITHUB_COPILOT_REFRESH_OAUTH_TOKEN",
    "COPILOT_PROVIDER_BEARER_TOKEN",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)


@pytest.fixture(autouse=True)
def _scrub_developer_copilot_tokens(monkeypatch):
    for key in _COPILOT_TOKEN_ENV_VARS:
        monkeypatch.delenv(key, raising=False)


# The CCR retrieval store defaults to the developer's ~/.headroom/ccr_store.db (or
# an exported HEADROOM_CCR_SQLITE_PATH), and reset_compression_store() empties
# it, wiping a live proxy's entries. The global store outlives a single test and
# module-scoped fixtures (a proxy polling /stats) can open it before any
# function-scoped fixture runs, so point it at one temp file for the whole
# session, set before every other fixture.
@pytest.fixture(scope="session", autouse=True)
def _ccr_store_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("ccr-store") / "ccr_store.db")
    with pytest.MonkeyPatch.context() as session_patch:
        session_patch.setenv("HEADROOM_CCR_SQLITE_PATH", path)
        yield path


# Module- and session-scoped fixtures (a proxy kept alive for a whole file) start
# before any function-scoped fixture, so the workspace root they write logs and
# caches under is redirected for the whole session too; every test then gets its
# own below.
@pytest.fixture(scope="session", autouse=True)
def _session_workspace_dir(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("session-workspace") / ".headroom")
    with pytest.MonkeyPatch.context() as session_patch:
        session_patch.setenv("HEADROOM_WORKSPACE_DIR", path)
        yield path


@pytest.fixture(autouse=True)
def _scrub_developer_headroom_env(monkeypatch, tmp_path, tmp_path_factory, _ccr_store_path):
    for key in list(os.environ):
        if key.startswith("HEADROOM_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    # Clearing HEADROOM_* alone leaves file-backed settings active. Give every
    # test its own store so proxy/CLI startup cannot load developer settings and
    # saves cannot rewrite them. Tests of path precedence can override this.
    monkeypatch.setenv("HEADROOM_SETTINGS_PATH", str(tmp_path / "headroom-settings.json"))
    # The proxy's compression cache keeps results on disk; never in the
    # developer's ~/.headroom, never shared between tests, and not in tmp_path,
    # which tests assert stays empty when nothing is persisted.
    cache_dir = tmp_path_factory.mktemp("compression-cache")
    monkeypatch.setenv("HEADROOM_COMPRESSION_CACHE_PATH", str(cache_dir / "compression_cache.db"))
    # Everything else the proxy and CLI write (logs/, savings_events.jsonl,
    # subscription_state.json, ...) resolves under the workspace root; a test
    # that asserts a default path computes it from headroom.paths, which follows
    # this variable. A test that needs the real default deletes it itself.
    monkeypatch.setenv(
        "HEADROOM_WORKSPACE_DIR", str(tmp_path_factory.mktemp("workspace") / ".headroom")
    )
    # The scrub just deleted the session CCR store path; put it back.
    monkeypatch.setenv("HEADROOM_CCR_SQLITE_PATH", _ccr_store_path)
    # The scrub also deletes the HEADROOM_HARD_WATCHDOG_SECS=0 opt-out CI sets
    # (#3845), so every test that enters the proxy lifespan armed the 90s
    # production watchdog inside pytest; it hard-exits the process with code 1
    # and no summary. Tests of the watchdog set the variable themselves.
    monkeypatch.setenv("HEADROOM_HARD_WATCHDOG_SECS", "0")
    # Same reasoning for the event-loop watchdog: it only ever logs and dumps,
    # but a test that parks the loop on purpose would spray thread stacks into
    # every other test's captured output. Tests of the watchdog set it back.
    monkeypatch.setenv("HEADROOM_LOOP_WATCHDOG_SECS", "0")


# The scrub above deletes every HEADROOM_* var — which includes HEADROOM_BEACON,
# and the beacon defaults to ON. So scrubbing for hermeticity is precisely what
# switches it on, and with HEADROOM_TELEMETRY_ENDPOINT scrubbed too it falls back
# to the real production endpoint. Every test that reaches the outcome funnel
# then POSTs a session event for real: observed writing into the live corpus
# during a local run, and CI would do the same on every push.
#
# Depends on the scrub fixture so it is guaranteed to run after it rather than
# relying on declaration order. A test that wants the beacon on just sets the
# var itself — monkeypatch inside the test wins over this.
@pytest.fixture(autouse=True)
def _disable_telemetry_beacon(monkeypatch, _scrub_developer_headroom_env):
    monkeypatch.setenv("HEADROOM_BEACON", "off")


# Same reason: every test that enters the proxy lifespan would otherwise
# download LiteLLM's price table from GitHub on a background thread.
@pytest.fixture(autouse=True)
def _disable_price_refresh(monkeypatch, _scrub_developer_headroom_env):
    monkeypatch.setenv("HEADROOM_PRICE_REFRESH", "off")


# `wrap`/`init`/`doctor` probe loopback ports (and read deployment manifests)
# to find a live Headroom proxy when --port is left at its default. A
# developer's running proxy would make CLI tests non-deterministic, so
# discovery is off unless a test turns it back on. A developer's CODEX_HOME
# would likewise redirect every Codex path helper away from the test's tmp home.
@pytest.fixture(autouse=True)
def _disable_live_proxy_discovery(monkeypatch, _scrub_developer_headroom_env):
    monkeypatch.setenv("HEADROOM_PORT_DISCOVERY", "0")
    monkeypatch.delenv("CODEX_HOME", raising=False)


# The MCP install ledger defaults to ``~/.headroom/mcp_installs.json``, so any
# test that registers a server (directly or through `wrap`) writes into the
# developer's REAL ledger — observed adding a live `claude/serena` entry during a
# local run. Since the scrub above deletes HEADROOM_WORKSPACE_DIR, the default is
# always the real home. Redirect the ledger per-test instead: every writer
# (`record_install` / `clear_install` / `headroom_installed_matching`) resolves it
# through this module-global, so one patch covers them all. Patched here rather
# than pointing workspace_dir() at a tmp path, which would break the tests that
# assert the default workspace layout.
@pytest.fixture(autouse=True)
def _isolate_mcp_ledger(monkeypatch, tmp_path_factory):
    # Same guard as _reset_copilot_routing_flag below: the macos/windows-native-
    # wrapper CI jobs install only pytest and drive the installer shell scripts
    # via subprocess, so headroom isn't importable and there is no ledger to
    # redirect. Skip there instead of erroring at setup.
    try:
        from headroom.mcp_registry import ledger
    except ModuleNotFoundError:
        return

    ledger_file = tmp_path_factory.mktemp("mcp-ledger") / "mcp_installs.json"
    monkeypatch.setattr(ledger, "ledger_path", lambda: ledger_file)


# The Copilot "routed to Copilot" flag is a module-global ContextVar that
# build_copilot_upstream_url() sets as a side effect. Unit tests that call that
# builder directly (or otherwise run in the shared root context) would leave it
# set and mislabel a later test's request outcome as "copilot". Reset it around
# every test so build-time side effects can't leak between tests.
@pytest.fixture(autouse=True)
def _reset_copilot_routing_flag():
    # The macos/windows-native-wrapper CI jobs run the installer tests with only
    # pytest installed (no headroom): they drive the installer shell scripts via
    # subprocess, so headroom isn't importable and there's no routing flag to
    # reset. Skip the reset there instead of erroring at setup.
    try:
        from headroom.copilot_auth import reset_request_routed_to_copilot
    except ModuleNotFoundError:
        yield
        return

    reset_request_routed_to_copilot()
    yield
    reset_request_routed_to_copilot()


# Copilot identity-header defaults read the developer's installed VS Code
# Copilot Chat extension (cached per process). Point discovery at no install so
# the header assertions do not depend on the machine running the suite.
@pytest.fixture(autouse=True)
def _no_installed_copilot_chat(monkeypatch):
    try:
        from headroom import copilot_auth
    except ModuleNotFoundError:
        yield
        return

    monkeypatch.setattr(copilot_auth, "_vscode_extension_roots", lambda: ())
    copilot_auth._installed_copilot_chat_identity.cache_clear()
    yield
    copilot_auth._installed_copilot_chat_identity.cache_clear()


# `savings_tracker._resolve_litellm_model` is an `lru_cache`d, module-global,
# process-lifetime cache keyed by model name (bounded — see #2860). Many test
# files monkeypatch `savings_tracker.litellm` to a fake with different
# `model_cost`/`cost_per_token` behavior per test, but reuse common model
# names like "gpt-4o" across them. Without a reset, whichever test resolves
# "gpt-4o" first "wins" the cache entry for the rest of the run, and later
# tests silently stop exercising their own fake — a real-not-hypothetical
# order-dependence bug once the cache is process-lifetime instead of per-call.
# Clear before AND after so a test's own within-test resolutions never leak
# in from, or leak out to, a neighboring test either.
@pytest.fixture(autouse=True)
def _reset_litellm_model_resolution_cache():
    try:
        from headroom.proxy.savings_tracker import _resolve_litellm_model
    except ModuleNotFoundError:
        yield
        return

    _resolve_litellm_model.cache_clear()
    yield
    _resolve_litellm_model.cache_clear()


# =============================================================================
# Global test hooks
# =============================================================================


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Wrap test execution to skip transient or offline external model failures.

    This handles model-loading failures that occur when:
    - HuggingFace Hub is slow during model downloads (sentence-transformers)
    - Required HuggingFace model files were not restored into the offline CI cache
    - External embedding APIs timeout
    - Network connectivity issues in CI
    """
    outcome = yield

    if outcome.excinfo is not None:
        exc_type, exc_value, exc_tb = outcome.excinfo
        reason = external_model_skip_reason(exc_value)
        if reason is not None:
            pytest.skip(reason)


@pytest.fixture(autouse=True)
def _null_binary_pins():
    """Null the tools.json SHA-256 pins during tests.

    Installer tests fetch small mock archives, whose digests can't match the
    real published pins. Nulling the pins lets those download/extract mechanics
    tests run; the tests that specifically exercise verification set their own
    pin explicitly. Production keeps the real pins (this fixture is test-only)
    and the tools-hash-refresh CI gate guarantees they stay correct.

    Nulling a pin used to mean "fall back to HTTPS trust". It now means
    "refuse", so the escape hatch has to be set alongside it or every test that
    reaches a real download fails closed -- which is what happened to
    test_bundled_tools_savings.py on a cold CI cache, while passing locally
    against an already-populated one. Setting both together keeps this fixture
    saying one thing: "verification is not what these tests are about."
    Verification tests delenv it in their own fixture.
    """
    try:
        from headroom import binaries
    except Exception:
        # Lean CI environments (e.g. the native-installer jobs) omit heavy deps
        # such as opentelemetry that importing `binaries` pulls in. There are no
        # tool pins to null there, so skip cleanly rather than erroring at setup.
        yield
        return

    saved = [
        (asset, asset.get("sha256"))
        for tool in binaries._registry().get("tools", {}).values()
        for asset in tool.get("assets", {}).values()
    ]
    for asset, _original in saved:
        asset["sha256"] = None
    previous = os.environ.get("HEADROOM_BINARIES_ALLOW_UNVERIFIED")
    os.environ["HEADROOM_BINARIES_ALLOW_UNVERIFIED"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HEADROOM_BINARIES_ALLOW_UNVERIFIED", None)
        else:
            os.environ["HEADROOM_BINARIES_ALLOW_UNVERIFIED"] = previous
        for asset, original in saved:
            asset["sha256"] = original


@pytest.fixture(autouse=True)
def _reset_headroom_logger_propagation():
    """Keep `headroom.*` log records flowing to pytest's caplog handler.

    A benchmark helper disables propagation on the headroom logger tree and
    never restores it, which then makes later `caplog`-based assertions flaky in
    full-suite runs (caplog attaches to root, so a `propagate=False` anywhere
    on the chain silently drops the records):

    - ``benchmarks.claude_session_mode_benchmark._disable_headroom_benchmark_logging``
      (exercised by ``test_claude_session_mode_benchmark``) sets
      ``propagate = False`` + ``CRITICAL`` on ``headroom``, ``headroom.proxy``,
      ``headroom.transforms``, ``headroom.cache`` (and children).

    Resetting only ``"headroom"`` is not enough — a child like
    ``"headroom.proxy"`` left non-propagating blocks the record before it
    reaches root. Reset the whole subtree before every test so capture is
    deterministic regardless of run order.
    """
    import logging as _logging

    for _name in ("headroom", *list(_logging.root.manager.loggerDict)):
        if _name == "headroom" or _name.startswith("headroom."):
            logger = _logging.getLogger(_name)
            logger.disabled = False
            # The benchmark also raises the level to CRITICAL; children
            # inherit it (effective level), so a WARNING would be filtered
            # at the logger before it can propagate to caplog. Reset to
            # NOTSET so the subtree inherits root's level deterministically.
            logger.setLevel(_logging.NOTSET)
            logger.propagate = True
    yield


# =============================================================================
# Sample messages fixtures
# =============================================================================


# Sample messages fixtures
@pytest.fixture
def sample_messages():
    """Basic conversation messages."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you!"},
    ]


@pytest.fixture
def sample_messages_with_tools():
    """Conversation with tool calls and responses."""
    return [
        {"role": "system", "content": "You are a helpful assistant with tools."},
        {"role": "user", "content": "Search for user 12345"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "search_user", "arguments": '{"user_id": "12345"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "content": '{"id": "12345", "name": "Alice", "email": "alice@example.com"}',
        },
        {"role": "assistant", "content": "I found user Alice with ID 12345."},
    ]


@pytest.fixture
def sample_tool_output_large():
    """Large tool output for compression testing (100 items)."""
    return json.dumps(
        [
            {
                "id": i,
                "name": f"Item {i}",
                "score": i * 0.1,
                "status": "active" if i % 2 == 0 else "inactive",
            }
            for i in range(100)
        ]
    )


@pytest.fixture
def sample_tool_output_with_errors():
    """Tool output containing error items."""
    items = [{"id": i, "status": "success"} for i in range(20)]
    items[5] = {"id": 5, "status": "error", "message": "Connection refused"}
    items[15] = {"id": 15, "status": "failed", "exception": "TimeoutError"}
    return json.dumps(items)


@pytest.fixture
def sample_system_prompt_with_date():
    """System prompt containing dynamic date."""
    return "You are a helpful assistant. Current date: 2025-01-06. Help the user with their tasks."


@pytest.fixture
def sample_anthropic_messages():
    """Anthropic-style messages with content blocks."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze this image"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "..."},
                },
            ],
        }
    ]


# Mock client fixtures
@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response."""
    mock = Mock()
    mock.id = "chatcmpl-123"
    mock.model = "gpt-4o"
    mock.usage = Mock()
    mock.usage.prompt_tokens = 100
    mock.usage.completion_tokens = 50
    mock.usage.total_tokens = 150
    mock.choices = [Mock()]
    mock.choices[0].message = Mock()
    mock.choices[0].message.content = "This is a response."
    mock.choices[0].message.role = "assistant"
    mock.choices[0].finish_reason = "stop"
    return mock


@pytest.fixture
def mock_openai_client(mock_openai_response):
    """Mock OpenAI client."""
    client = Mock()
    client.chat = Mock()
    client.chat.completions = Mock()
    client.chat.completions.create = Mock(return_value=mock_openai_response)
    return client


# Storage fixtures
@pytest.fixture
def temp_sqlite_db():
    """Temporary SQLite database path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        yield f.name
    Path(f.name).unlink(missing_ok=True)


@pytest.fixture
def temp_jsonl_file():
    """Temporary JSONL file path."""
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        yield f.name
    Path(f.name).unlink(missing_ok=True)


# Provider fixtures
@pytest.fixture
def openai_provider():
    """OpenAI provider instance."""
    from headroom.providers.openai import OpenAIProvider

    return OpenAIProvider()


@pytest.fixture
def openai_tokenizer():
    """OpenAI token counter for gpt-4o."""
    from headroom.providers.openai import OpenAITokenCounter

    return OpenAITokenCounter("gpt-4o")


# Config fixtures
@pytest.fixture
def default_config():
    """Default HeadroomConfig."""
    from headroom.config import HeadroomConfig

    return HeadroomConfig()


@pytest.fixture
def smart_crusher_config():
    """SmartCrusher config for testing."""
    from headroom.config import SmartCrusherConfig

    return SmartCrusherConfig(
        enabled=True,
        min_items_to_analyze=3,
        min_tokens_to_crush=0,  # Always crush for tests
        max_items_after_crush=10,
    )


# Helper for creating RequestMetrics
@pytest.fixture
def sample_request_metrics():
    """Sample RequestMetrics for storage tests."""
    from headroom.config import RequestMetrics

    return RequestMetrics(
        request_id="test-123",
        timestamp=datetime(2025, 1, 6, 12, 0, 0),
        model="gpt-4o",
        stream=False,
        mode="audit",
        tokens_input_before=1000,
        tokens_input_after=800,
        tokens_output=200,
        block_breakdown={"system": 100, "user": 200, "assistant": 500},
        waste_signals={"json_bloat": 50},
        stable_prefix_hash="abc123",
        cache_alignment_score=85.0,
        cached_tokens=100,
        transforms_applied=["CacheAligner", "SmartCrusher"],
        tool_units_dropped=1,
        turns_dropped=0,
        messages_hash="def456",
    )


@pytest.fixture(autouse=True)
def _isolate_kompress_model_cache():
    """Keep one test's loaded Kompress model out of every later test's ``/readyz``.

    ``KompressCompressor.preload()`` stores the loaded handle in a MODULE-LEVEL
    dict keyed by model id (``kompress_compressor._kompress_cache``). Tests that
    exercise preload patch the *loader* to return a fake model, but the fake is
    still written to that real dict under the real ``HF_MODEL_ID`` -- and
    nothing ever removed it.

    The proxy health endpoint then found it. ``_reconcile_kompress_health``
    asks each pipeline's ContentRouter for an already-instantiated compressor
    and calls ``is_ready()`` / ``ready_backend()``, both of which are reads of
    that same module dict, so a *brand-new* proxy in a later test reported
    ``kompress: {ready: true, backend: "onnx", status: "healthy"}`` when nothing
    had been loaded. Four ``tests/test_proxy_health.py`` cases failed in a full
    run and passed in isolation, which is the signature of exactly this.

    Snapshot/restore rather than an unconditional clear: a test that installs
    its own cache (several ``monkeypatch.setattr(kc, "_kompress_cache", ...)``
    do) must keep it for its own duration.

    Costs nothing for the ~13k tests that never touch ML: the module is only
    consulted through ``sys.modules``, so this never imports it.
    """
    module_name = "headroom.transforms.kompress_compressor"
    before = sys.modules.get(module_name)
    # None when the module has not been imported yet, so anything found at
    # teardown was put there by this test.
    snapshot = dict(getattr(before, "_kompress_cache", {})) if before is not None else None

    yield

    after = sys.modules.get(module_name)
    if after is None:
        return
    cache = getattr(after, "_kompress_cache", None)
    if cache is None:
        return
    cache.clear()
    if snapshot:
        cache.update(snapshot)


@pytest.fixture(autouse=True)
def _detach_leaked_proxy_log_handler():
    """Stop one test's proxy file logger from following the whole session around.

    ``_setup_file_logging`` attaches a named handler to the ``headroom`` logger
    and nothing detaches it, so any test that builds a proxy app leaves it in
    place for every later test. That broke
    ``test_runtime_log_refuses_a_symlinked_path``, which asserts no such handler
    is attached after a refused setup: the handler it found was a LEFTOVER from
    ``tests/gateway/test_compress_turn_seam.py``, not one the refused call
    created, so the test reported a security regression that had not happened.

    The leaked handler also pointed at ``~/.headroom/logs/proxy-8787.log`` --
    the developer's real home directory, not a tmp_path -- so the leak was
    writing outside the test sandbox as well. That part is worth fixing at the
    source; this only stops it leaking forward.

    Detach rather than close-and-keep: a handler attached during a test belongs
    to that test's app, and its file may live in a ``tmp_path`` that is about to
    disappear underneath it.
    """
    yield

    helpers = sys.modules.get("headroom.proxy.helpers")
    handler_name = getattr(helpers, "_PROXY_LOG_HANDLER_NAME", None)
    if handler_name is None:
        return
    logger = logging.getLogger("headroom")
    for handler in list(logger.handlers):
        if getattr(handler, "name", None) == handler_name:
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:  # pragma: no cover - a closed/rotated file is fine
                pass
