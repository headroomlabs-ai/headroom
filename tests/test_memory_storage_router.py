"""Unit tests for the per-project memory storage router (GH #462)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from headroom.memory.backends.local import LocalBackendConfig
from headroom.memory.storage_router import (
    BackendRouter,
    BackendRouterConfig,
    MemoryStorageMode,
    ProjectResolver,
    RequestContext,
    extract_system_prompt,
)

# ---------------------------------------------------------------------------
# Resolver tier-order tests
# ---------------------------------------------------------------------------


def _ctx(
    *,
    headers: dict[str, str] | None = None,
    system_prompt: str = "",
    base_user_id: str = "alice",
    project_root_override: str | None = None,
) -> RequestContext:
    return RequestContext(
        headers=headers or {},
        system_prompt=system_prompt,
        base_user_id=base_user_id,
        project_root_override=project_root_override,
    )


def test_resolver_tier1_explicit_project_id_wins() -> None:
    r = ProjectResolver()
    # An explicit project id beats everything else.
    out = r.resolve(
        _ctx(
            headers={"x-headroom-project-id": "billing-svc"},
            system_prompt="Primary working directory: /Users/foo/code/other\n",
            project_root_override="/also/ignored",
        )
    )
    assert out is not None
    key, display = out
    # The sanitized id stays as a human-readable prefix; a sha256 digest is
    # appended so distinct ids that sanitize alike cannot collide.
    assert key.startswith("billing-svc-")
    assert len(key.split("-")[-1]) == 16
    assert display == "billing-svc"


def test_resolver_tier1_distinct_ids_that_sanitize_alike_dont_collide() -> None:
    r = ProjectResolver()
    # "acme/api" and "acme api" both sanitize to "acme-api"; without the digest
    # they would share one project store (cross-project memory leak).
    k1, _ = r.resolve(_ctx(headers={"x-headroom-project-id": "acme/api"}))  # type: ignore[misc]
    k2, _ = r.resolve(_ctx(headers={"x-headroom-project-id": "acme api"}))  # type: ignore[misc]
    assert k1 != k2
    # Same id resolves to a stable key across calls.
    k1b, _ = r.resolve(_ctx(headers={"x-headroom-project-id": "acme/api"}))  # type: ignore[misc]
    assert k1 == k1b


def test_resolver_tier2_explicit_cwd_header() -> None:
    r = ProjectResolver()
    out = r.resolve(_ctx(headers={"x-headroom-cwd": "/Users/foo/code/project-b"}))
    assert out is not None
    key, display = out
    assert display == "project-b"
    assert key.startswith("project-b-")
    assert len(key.split("-")[-1]) == 16  # sha256 prefix length


def test_resolver_project_label_alone_fails_closed() -> None:
    r = ProjectResolver()
    # X-Headroom-Project is a display/savings label, not a trusted identity.
    assert r.resolve(_ctx(headers={"X-Headroom-Project": "wrapped-project"})) is None


def test_resolver_project_label_does_not_collapse_distinct_cwds() -> None:
    r = ProjectResolver()
    out_a = r.resolve(
        _ctx(
            headers={
                "X-Headroom-Project": "api",
                "X-Headroom-Cwd": "/work/acme/api",
            }
        )
    )
    out_b = r.resolve(
        _ctx(
            headers={
                "X-Headroom-Project": "api",
                "X-Headroom-Cwd": "/work/other/api",
            }
        )
    )
    assert out_a is not None and out_b is not None
    assert out_a[0] != out_b[0]
    assert out_a[1] == out_b[1] == "api"


def test_resolver_tier3_cli_override() -> None:
    r = ProjectResolver()
    out = r.resolve(_ctx(project_root_override="/Users/foo/code/project-c"))
    assert out is not None
    _, display = out
    assert display == "project-c"


def test_resolver_operator_root_preserves_leading_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``project`` and `` project`` stay on different memory stores.

    The operator override is a native path. Stripping it before ``realpath``
    folded a leading space out of a relative root, so both directories shared
    one project key, display name, and database.
    """
    (tmp_path / "project").mkdir()
    (tmp_path / " project").mkdir()
    monkeypatch.chdir(tmp_path)

    r = ProjectResolver()
    plain = r.resolve(_ctx(project_root_override="project"))
    spaced = r.resolve(_ctx(project_root_override=" project"))

    assert plain is not None and spaced is not None
    assert plain[0] != spaced[0]
    assert plain[1] == "project"
    assert spaced[1] == " project"

    router = _make_router(tmp_path, MemoryStorageMode.PROJECT, monkeypatch)
    scope_plain = router.scope_for(_ctx(project_root_override="project"))
    scope_spaced = router.scope_for(_ctx(project_root_override=" project"))
    assert scope_plain.db_path != scope_spaced.db_path


def test_resolver_operator_root_preserves_trailing_space(tmp_path: Path) -> None:
    plain_dir = tmp_path / "project"
    spaced_dir = tmp_path / "project "
    plain_dir.mkdir()
    spaced_dir.mkdir()

    r = ProjectResolver()
    plain = r.resolve(_ctx(project_root_override=str(plain_dir)))
    spaced = r.resolve(_ctx(project_root_override=str(spaced_dir)))

    assert plain is not None and spaced is not None
    assert plain[0] != spaced[0]
    assert plain[1] == "project"
    assert spaced[1] == "project "


def test_resolver_whitespace_only_operator_root_stays_on_tier3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / " ").mkdir()
    monkeypatch.chdir(tmp_path)

    r = ProjectResolver()
    prompt = "Primary working directory: /work/prompt-project\n"
    out = r.resolve(_ctx(project_root_override=" ", system_prompt=prompt))
    prompt_only = r.resolve(_ctx(system_prompt=prompt))

    assert out is not None and prompt_only is not None
    assert out[1] == " "
    assert out[0] != prompt_only[0]


def test_resolver_cwd_header_still_strips_surrounding_whitespace() -> None:
    r = ProjectResolver()
    padded = r.resolve(_ctx(headers={"x-headroom-cwd": " /work/proj "}))
    plain = r.resolve(_ctx(headers={"x-headroom-cwd": "/work/proj"}))

    assert padded is not None and plain is not None
    assert padded == plain
    assert padded[1] == "proj"
    assert (
        ProjectResolver._identity_from_cwd(" /work/proj ", percent_encoded=True)
        == ProjectResolver._identity_from_cwd("/work/proj", percent_encoded=True)
        == plain
    )


def test_resolver_tier4_env_block_primary_working_directory() -> None:
    r = ProjectResolver()
    prompt = (
        "You have been invoked in the following environment:\n"
        " - Primary working directory: /Users/foo/code/headroom\n"
        " - Is a git repo: yes\n"
    )
    out = r.resolve(_ctx(system_prompt=prompt))
    assert out is not None
    _, display = out
    assert display == "headroom"


def test_resolver_tier4_env_block_older_working_directory_format() -> None:
    r = ProjectResolver()
    prompt = "Working directory: /Users/foo/code/legacy-project\n"
    out = r.resolve(_ctx(system_prompt=prompt))
    assert out is not None
    _, display = out
    assert display == "legacy-project"


def test_resolver_tier4_env_block_cwd_format() -> None:
    r = ProjectResolver()
    prompt = "  cwd: /Users/foo/code/cwd-style\n"
    out = r.resolve(_ctx(system_prompt=prompt))
    assert out is not None
    _, display = out
    assert display == "cwd-style"


def test_resolver_tier4_env_block_bulleted_cwd_format() -> None:
    r = ProjectResolver()
    prompt = "- cwd: /Users/foo/code/bulleted-cwd\n"
    out = r.resolve(_ctx(system_prompt=prompt))
    assert out is not None
    _, display = out
    assert display == "bulleted-cwd"


def test_extract_cwd_prefers_primary_working_directory_over_earlier_cwd() -> None:
    prompt = "cwd: /work/old\nPrimary working directory: /work/current\n"

    assert ProjectResolver._extract_cwd_from_system_prompt(prompt) == "/work/current"


def test_extract_cwd_preserves_vertical_tab_inside_path() -> None:
    cwd = "/work/a\vpart"

    assert ProjectResolver._extract_cwd_from_system_prompt(f"cwd: {cwd}\n") == cwd


def test_extract_cwd_supports_crlf_line_endings() -> None:
    prompt = "cwd: /work/current\r\n"

    assert ProjectResolver._extract_cwd_from_system_prompt(prompt) == "/work/current"


def test_resolver_ignores_incidental_cwd_prose() -> None:
    r = ProjectResolver()
    assert (
        r.resolve(_ctx(system_prompt="When describing cwd: use the actual environment path."))
        is None
    )


@pytest.mark.parametrize(
    ("cwd", "prompt"),
    [
        ("/Users/foo/code/pi", "<cwd>\n/Users/foo/code/pi\n</cwd>"),
        ("/work/pi", "Before\n<cwd>/work/pi</cwd>\nAfter"),
        ("/work/acme%2Fapi", "<cwd>\r\n/work/acme%2Fapi\r\n</cwd>"),
        ("/work/cwd:repo", "<cwd>\n/work/cwd:repo\n</cwd>"),
    ],
)
def test_resolver_pi_cwd_uses_the_same_project_as_explicit_header(cwd: str, prompt: str) -> None:
    from urllib.parse import quote

    resolver = ProjectResolver()
    expected = resolver.resolve(_ctx(headers={"x-headroom-cwd": quote(cwd, safe="/")}))
    assert resolver.resolve(_ctx(system_prompt=prompt)) == expected


def test_pi_system_cwd_wins_over_user_cwd_fallback() -> None:
    body = {
        "system": "<cwd>\n/trusted/project\n</cwd>",
        "messages": [{"role": "user", "content": "cwd: /different/project"}],
    }
    resolver = ProjectResolver()
    expected = resolver.resolve(_ctx(headers={"x-headroom-cwd": "/trusted/project"}))
    assert resolver.resolve(_ctx(system_prompt=extract_system_prompt(body))) == expected


@pytest.mark.parametrize(
    "content",
    [
        "<cwd>\n/untrusted/project\n</cwd>",
        "cwd:\n<cwd>/untrusted/project</cwd>",
        "<cwd>\n/untrusted/cwd:\n</cwd>",
    ],
)
def test_pi_cwd_in_ordinary_user_content_does_not_resolve_a_project(content: str) -> None:
    body = {"system": "You are helpful.", "messages": [{"role": "user", "content": content}]}
    assert ProjectResolver().resolve(_ctx(system_prompt=extract_system_prompt(body))) is None


@pytest.mark.parametrize(
    "content",
    [
        "cwd: /legacy/project\n<cwd>/untrusted/project</cwd>",
        "<cwd>/untrusted/project</cwd>\ncwd: /legacy/project",
    ],
)
def test_pi_tags_do_not_override_legacy_user_cwd(content: str) -> None:
    body = {"system": "You are helpful.", "messages": [{"role": "user", "content": content}]}
    resolver = ProjectResolver()
    expected = resolver.resolve(_ctx(headers={"x-headroom-cwd": "/legacy/project"}))
    assert resolver.resolve(_ctx(system_prompt=extract_system_prompt(body))) == expected


@pytest.mark.parametrize("prompt", ["<cwd>/work/pi", "<cwd>\n  \n</cwd>"])
def test_incomplete_or_empty_pi_cwd_does_not_resolve_a_project(prompt: str) -> None:
    assert ProjectResolver().resolve(_ctx(system_prompt=prompt)) is None


def test_resolver_returns_none_when_nothing_resolves() -> None:
    r = ProjectResolver()
    out = r.resolve(_ctx(system_prompt="A generic system prompt with no env block."))
    assert out is None


def test_resolver_unencodable_system_prompt_cwd_does_not_raise() -> None:
    # Issue #4162: a JSON-decoded ``\ud800`` escape leaves an unpaired
    # surrogate in the cwd. It has no UTF-8 form, so it is not a usable
    # identity: resolve to "no project" instead of raising.
    r = ProjectResolver()
    prompt = "Primary working directory: /work/" + chr(0xD800)
    assert r.resolve(_ctx(system_prompt=prompt)) is None


def test_resolver_unencodable_cli_override_falls_through_to_system_prompt() -> None:
    # An unusable cwd in one tier must not block a usable one in a later tier.
    r = ProjectResolver()
    out = r.resolve(
        _ctx(
            project_root_override="/work/" + chr(0xDC80),
            system_prompt="Primary working directory: /Users/foo/code/headroom\n",
        )
    )
    assert out is not None
    _, display = out
    assert display == "headroom"


@pytest.mark.skipif(os.name != "posix", reason="POSIX undecodable byte filenames and symlinks only")
def test_resolver_symlink_to_undecodable_name_does_not_raise(tmp_path: Path) -> None:
    # The cwd itself is plain UTF-8, but realpath follows the symlink to a
    # non-UTF-8 filename and returns it as a ``\udcXX`` surrogate escape.
    # Creating that fixture is a filesystem capability, not product behavior:
    # skip if it is unavailable (e.g. macOS APFS rejects non-UTF-8 names).
    # test_resolver_realpath_returning_surrogate_does_not_raise covers the
    # same path on every platform.
    base = os.fsencode(tmp_path)
    try:
        os.mkdir(base + b"/\xff-target")
        os.symlink(base + b"/\xff-target", base + b"/link")
    except (OSError, UnicodeError) as exc:
        pytest.skip(f"cannot create a non-UTF-8 symlink fixture here: {exc}")
    prompt = f"Primary working directory: {tmp_path}/link\n"
    assert ProjectResolver().resolve(_ctx(system_prompt=prompt)) is None


def test_resolver_realpath_returning_surrogate_does_not_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same case as above on any OS: realpath yields what Linux returns for a
    # symlink to a non-UTF-8 filename.
    monkeypatch.setattr(os.path, "realpath", lambda _p: "/work/\udcff-target")
    prompt = "Primary working directory: /work/link\n"
    assert ProjectResolver().resolve(_ctx(system_prompt=prompt)) is None


def test_resolver_valid_non_ascii_cwd_still_resolves() -> None:
    r = ProjectResolver()
    out = r.resolve(_ctx(system_prompt="Primary working directory: /Users/foo/code/café\n"))
    assert out is not None
    key, display = out
    assert display == "café"
    assert key.startswith("caf")


def test_router_project_mode_unencodable_cwd_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, MemoryStorageMode.PROJECT, monkeypatch)
    _, scope = router.backend_for(
        _ctx(system_prompt="Primary working directory: /work/" + chr(0xD800))
    )
    assert scope.mode is MemoryStorageMode.PROJECT
    assert scope.project_key is None


def test_resolver_same_cwd_yields_stable_key_across_calls() -> None:
    r = ProjectResolver()
    k1, _ = r.resolve(_ctx(headers={"x-headroom-cwd": "/Users/foo/code/x"}))  # type: ignore[misc]
    k2, _ = r.resolve(_ctx(headers={"x-headroom-cwd": "/Users/foo/code/x"}))  # type: ignore[misc]
    assert k1 == k2


def test_resolver_distinct_cwds_yield_distinct_keys() -> None:
    r = ProjectResolver()
    k1, _ = r.resolve(_ctx(headers={"x-headroom-cwd": "/Users/foo/code/a"}))  # type: ignore[misc]
    k2, _ = r.resolve(_ctx(headers={"x-headroom-cwd": "/Users/foo/code/b"}))  # type: ignore[misc]
    assert k1 != k2


def test_resolver_sanitises_unsafe_basename_chars() -> None:
    r = ProjectResolver()
    out = r.resolve(_ctx(headers={"x-headroom-project-id": "../etc/passwd; rm -rf /"}))
    assert out is not None
    key, _ = out
    # Path-separators and shell-metas must be neutralised.
    assert "/" not in key
    assert ";" not in key
    assert " " not in key


def test_extract_system_prompt_anthropic_string() -> None:
    assert extract_system_prompt({"system": "hello"}) == "hello"


def test_extract_system_prompt_anthropic_blocks() -> None:
    body = {"system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
    assert extract_system_prompt(body) == "a\nb"


def test_extract_system_prompt_openai_messages() -> None:
    body = {
        "messages": [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "hi"},
        ]
    }
    assert extract_system_prompt(body) == "you are helpful"


def test_extract_system_prompt_missing_returns_empty() -> None:
    assert extract_system_prompt({"messages": []}) == ""


def test_extract_system_prompt_user_reminder_with_cwd_reaches_resolver() -> None:
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "<system-reminder>\n\n"
                            "The maximum number of terminals is 5.\n\n"
                            "<available_terminal>\n"
                            "- terminal_id: 9\n"
                            "- cwd: S:\\workspace-zhuangxiu\\decorate-offer-api\n"
                            "</available_terminal>\n\n"
                            "</system-reminder>"
                        ),
                    }
                ],
            }
        ]
    }

    prompt = extract_system_prompt(body)
    assert "cwd:" in prompt
    resolved = ProjectResolver().resolve(_ctx(system_prompt=prompt))

    assert resolved is not None
    _, display = resolved
    assert "decorate-offer-api" in display


def test_extract_system_prompt_ordinary_user_text_returns_empty() -> None:
    body = {"messages": [{"role": "user", "content": "Hello, can you help me refactor this?"}]}

    assert extract_system_prompt(body) == ""


def test_extract_system_prompt_system_message_beats_user_cwd_fallback() -> None:
    body = {
        "messages": [
            {"role": "system", "content": "Working directory: /system/project"},
            {"role": "user", "content": "cwd: /user/project\nDo the thing."},
        ]
    }

    prompt = extract_system_prompt(body)
    resolved = ProjectResolver().resolve(_ctx(system_prompt=prompt))

    assert prompt == "Working directory: /system/project"
    assert resolved is not None
    _, display = resolved
    assert display == "project"


def test_extract_system_prompt_ignores_incidental_cwd_prose_for_fallback() -> None:
    body = {
        "system": "When describing cwd: use the actual environment path.",
        "messages": [
            {
                "role": "user",
                "content": "<env>\nPrimary working directory: /work/project-alpha\n</env>",
            }
        ],
    }

    prompt = extract_system_prompt(body)
    resolved = ProjectResolver().resolve(_ctx(system_prompt=prompt))

    assert "Primary working directory: /work/project-alpha" in prompt
    assert resolved is not None
    _, display = resolved
    assert display == "project-alpha"


def test_extract_system_prompt_cwd_in_non_user_message_returns_empty() -> None:
    body = {"messages": [{"role": "assistant", "content": "cwd: /spoof/project"}]}

    assert extract_system_prompt(body) == ""


# ---------------------------------------------------------------------------
# BackendRouter path-layout tests (no real backend I/O — we stub the class).
# ---------------------------------------------------------------------------


class _FakeBackend:
    def __init__(self, cfg: LocalBackendConfig) -> None:
        self.cfg = cfg

    async def _ensure_initialized(self) -> None:
        return


def _make_router(
    tmp_path: Path,
    mode: MemoryStorageMode,
    monkeypatch: pytest.MonkeyPatch,
) -> BackendRouter:
    # Patch out the real LocalBackend constructor so the router test
    # doesn't try to load embedders or open SQLite files.
    monkeypatch.setattr(
        "headroom.memory.storage_router.LocalBackend",
        _FakeBackend,
    )
    cfg = BackendRouterConfig(
        mode=mode,
        root_dir=tmp_path / "memories",
        global_db_path=tmp_path / "memory.db",
        max_open_backends=4,
        backend_config_template=LocalBackendConfig(db_path=str(tmp_path / "memory.db")),
    )
    return BackendRouter(cfg)


def test_router_project_mode_two_cwds_two_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, MemoryStorageMode.PROJECT, monkeypatch)

    ctx_a = _ctx(headers={"x-headroom-cwd": "/code/a"})
    ctx_b = _ctx(headers={"x-headroom-cwd": "/code/b"})

    _, scope_a = router.backend_for(ctx_a)
    _, scope_b = router.backend_for(ctx_b)

    assert scope_a.mode is MemoryStorageMode.PROJECT
    assert scope_b.mode is MemoryStorageMode.PROJECT
    assert scope_a.db_path != scope_b.db_path
    assert scope_a.display_name == "a"
    assert scope_b.display_name == "b"


def test_router_project_mode_unresolved_fails_closed_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default `unresolved_project_fallback='empty'` → fail-closed signal, NOT GLOBAL pool.

    Updated 2026-05-26 from the prior GLOBAL-fallback assertion. The
    silent GLOBAL pooling was the root cause of the TAM-550
    "implémente X" cross-thread instruction misread (a memory from a
    prior unrelated session ended up in the live user turn and got
    treated as a new command). The new default is fail-closed: the
    router still returns a ResolvedScope (so callers don't need to
    handle None), but signals "no project" via
    ``mode=PROJECT & project_key=None``. The memory handler reads
    that sentinel and skips injection entirely.
    """
    router = _make_router(tmp_path, MemoryStorageMode.PROJECT, monkeypatch)

    backend, scope = router.backend_for(_ctx(system_prompt="no env block"))
    # Fail-closed signal: PROJECT mode preserved, project_key is None.
    assert scope.mode is MemoryStorageMode.PROJECT
    assert scope.project_key is None
    assert scope.db_path is None
    assert scope.display_name == "unresolved (no memory)"
    assert backend is None
    assert router.open_backends() == []


def test_router_project_mode_unresolved_global_fallback_when_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy GLOBAL pooling is reachable via opt-in config."""
    monkeypatch.setattr(
        "headroom.memory.storage_router.LocalBackend",
        _FakeBackend,
    )
    cfg = BackendRouterConfig(
        mode=MemoryStorageMode.PROJECT,
        root_dir=tmp_path / "memories",
        global_db_path=tmp_path / "memory.db",
        max_open_backends=4,
        backend_config_template=LocalBackendConfig(db_path=str(tmp_path / "memory.db")),
        unresolved_project_fallback="global",
    )
    router = BackendRouter(cfg)

    _, scope = router.backend_for(_ctx(system_prompt="no env block"))
    assert scope.mode is MemoryStorageMode.GLOBAL
    assert scope.db_path == tmp_path / "memory.db"
    assert scope.display_name == "global (unresolved)"


def test_router_invalid_unresolved_fallback_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown values of `unresolved_project_fallback` fail loud, not silently."""
    monkeypatch.setattr(
        "headroom.memory.storage_router.LocalBackend",
        _FakeBackend,
    )
    cfg = BackendRouterConfig(
        mode=MemoryStorageMode.PROJECT,
        root_dir=tmp_path / "memories",
        global_db_path=tmp_path / "memory.db",
        max_open_backends=4,
        backend_config_template=LocalBackendConfig(db_path=str(tmp_path / "memory.db")),
        unresolved_project_fallback="nonsense_value",
    )
    router = BackendRouter(cfg)

    with pytest.raises(ValueError, match="not a recognised value"):
        router.backend_for(_ctx(system_prompt="no env block"))


def test_router_user_mode_partitions_by_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, MemoryStorageMode.USER, monkeypatch)

    _, scope_a = router.backend_for(_ctx(base_user_id="alice"))
    _, scope_b = router.backend_for(_ctx(base_user_id="bob"))

    assert scope_a.mode is MemoryStorageMode.USER
    assert scope_b.mode is MemoryStorageMode.USER
    assert scope_a.db_path != scope_b.db_path
    assert scope_a.display_name == "alice"
    assert scope_b.display_name == "bob"


def test_router_user_mode_distinct_ids_that_sanitize_alike_dont_collide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "alice/qa" and "alice qa" both sanitize to "alice-qa"; without the digest
    # they would share one users/alice-qa/memory.db — a cross-user leak, the one
    # thing USER mode exists to prevent.
    router = _make_router(tmp_path, MemoryStorageMode.USER, monkeypatch)

    _, scope_a = router.backend_for(_ctx(base_user_id="alice/qa"))
    _, scope_b = router.backend_for(_ctx(base_user_id="alice qa"))

    assert scope_a.db_path != scope_b.db_path


def test_router_global_mode_reuses_legacy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, MemoryStorageMode.GLOBAL, monkeypatch)

    _, scope = router.backend_for(_ctx(headers={"x-headroom-cwd": "/code/anything"}))
    assert scope.mode is MemoryStorageMode.GLOBAL
    # GLOBAL mode hits the legacy DB regardless of cwd signals.
    assert scope.db_path == tmp_path / "memory.db"


def test_router_backend_cache_returns_same_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = _make_router(tmp_path, MemoryStorageMode.PROJECT, monkeypatch)

    ctx = _ctx(headers={"x-headroom-cwd": "/code/sticky"})
    b1, _ = router.backend_for(ctx)
    b2, _ = router.backend_for(ctx)
    assert b1 is b2


def test_router_lru_eviction_drops_oldest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # max_open_backends=4 in _make_router. Opening 5 different projects
    # should evict the first.
    router = _make_router(tmp_path, MemoryStorageMode.PROJECT, monkeypatch)
    for i in range(5):
        router.backend_for(_ctx(headers={"x-headroom-cwd": f"/code/p{i}"}))
    assert len(router.open_backends()) == 4


# ---------------------------------------------------------------------------
# Percent-decoding is a header-boundary concern only (#3597 review round 2)
# ---------------------------------------------------------------------------


def test_resolver_literal_percent_path_distinct_via_cli_override() -> None:
    """A literal ``%2F`` directory must not collapse onto the decoded path.

    Only ``x-headroom-cwd`` is percent-encoded by the wrapper. The CLI
    override carries a literal filesystem path, so decoding it would make
    ``/work/acme%2Fapi`` and ``/work/acme/api`` share one memory store.
    """
    r = ProjectResolver()
    literal = r.resolve(_ctx(project_root_override="/work/acme%2Fapi"))
    decoded = r.resolve(_ctx(project_root_override="/work/acme/api"))

    assert literal is not None and decoded is not None
    assert literal[0] != decoded[0]


def test_resolver_literal_percent_path_distinct_via_system_prompt() -> None:
    """Same guarantee for the ``cwd:`` system-prompt tier."""
    r = ProjectResolver()
    literal = r.resolve(_ctx(system_prompt="Primary working directory: /work/acme%2Fapi"))
    decoded = r.resolve(_ctx(system_prompt="Primary working directory: /work/acme/api"))

    assert literal is not None and decoded is not None
    assert literal[0] != decoded[0]


def test_resolver_literal_percent_space_path_distinct_from_space() -> None:
    """``%20`` in a real directory name stays distinct from a real space."""
    r = ProjectResolver()
    literal = r.resolve(_ctx(project_root_override="/work/my%20proj"))
    spaced = r.resolve(_ctx(project_root_override="/work/my proj"))

    assert literal is not None and spaced is not None
    assert literal[0] != spaced[0]


def test_resolver_encoded_cwd_header_matches_literal_cwd_identity() -> None:
    """The wrapper's encoded header still resolves to the literal cwd identity.

    This is the behaviour the encoding exists for, and it must survive the
    boundary-only decode: ``quote(path)`` in the header and ``path`` from the
    CLI override have to land on the same project key.
    """
    from urllib.parse import quote

    path = "/work/acme/día-api"
    r = ProjectResolver()
    via_header = r.resolve(_ctx(headers={"x-headroom-cwd": quote(path, safe="/:._-~()")}))
    via_override = r.resolve(_ctx(project_root_override=path))

    assert via_header is not None and via_override is not None
    assert via_header[0] == via_override[0]
    assert via_header[1] == via_override[1] == "día-api"


# Claude Code 2.x sends the env block as an isMeta user message (#3595)
# ---------------------------------------------------------------------------


def test_extract_system_prompt_finds_cwd_in_user_msg_despite_system_string() -> None:
    """A non-empty ``system`` must not hide the ``cwd:`` in a user message.

    Claude Code 2.x always sends a system prompt *and* puts its ``<env>``
    block in an ``isMeta`` user message. The old first-match-wins early
    return made that block unreachable, so resolution fell through to the
    fail-closed fallback for every 2.x request.
    """
    body = {
        "system": "You are Claude Code.",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<env>\nPrimary working directory: /work/myproj\n</env>",
                    }
                ],
            },
        ],
    }

    prompt = extract_system_prompt(body)
    resolved = ProjectResolver().resolve(_ctx(system_prompt=prompt))

    assert "You are Claude Code." in prompt
    assert resolved is not None
    assert resolved[1] == "myproj"


def test_extract_system_prompt_finds_cwd_in_user_msg_despite_system_blocks() -> None:
    """Same when ``system`` is a block list rather than a string."""
    body = {
        "system": [{"type": "text", "text": "You are Claude Code."}],
        "messages": [
            {"role": "user", "content": "Primary working directory: /work/other\nhi"},
        ],
    }

    resolved = ProjectResolver().resolve(_ctx(system_prompt=extract_system_prompt(body)))

    assert resolved is not None
    assert resolved[1] == "other"


def test_extract_system_prompt_user_cwd_cannot_override_system_field_cwd() -> None:
    """A user turn must not redirect resolution away from the system cwd.

    User content is client-controlled, so it stays a fallback only. This is
    the top-level-``system`` counterpart of the ``role="system"`` precedence
    already covered above.
    """
    body = {
        "system": "Primary working directory: /system/project",
        "messages": [
            {"role": "user", "content": "Primary working directory: /spoofed/evil"},
        ],
    }

    prompt = extract_system_prompt(body)
    resolved = ProjectResolver().resolve(_ctx(system_prompt=prompt))

    assert "spoofed" not in prompt
    assert resolved is not None
    assert resolved[1] == "project"


def test_git_metadata_reads_are_bounded(tmp_path) -> None:
    """A caller-controlled checkout cannot make the walk read a huge file."""
    from headroom.memory.storage_router import _GIT_METADATA_READ_LIMIT, _read_metadata

    blob = tmp_path / "gitdir"
    blob.write_text("gitdir: " + "x" * (_GIT_METADATA_READ_LIMIT * 4), encoding="utf-8")

    assert len(_read_metadata(blob)) == _GIT_METADATA_READ_LIMIT
