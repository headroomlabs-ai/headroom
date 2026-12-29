"""Client cwd syntax must not change native memory store identities."""

from __future__ import annotations

import json
import ntpath
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from headroom.memory import storage_router
from headroom.memory.storage_router import (
    BackendRouter,
    BackendRouterConfig,
    MemoryStorageMode,
    ProjectResolver,
    RequestContext,
    extract_system_prompt,
)
from headroom.providers.codex.project_context import CodexProjectContextResolver


def _context(**kwargs) -> RequestContext:
    return RequestContext(
        headers=kwargs.pop("headers", {}), system_prompt="", base_user_id="test", **kwargs
    )


@pytest.mark.parametrize("cwd", ["repo", "./repo", "../repo", "C:repo", "\\repo", "%2E%2Frepo"])
def test_relative_client_header_falls_through_to_native_override(tmp_path: Path, cwd: str) -> None:
    resolver = ProjectResolver()
    override = str(tmp_path / "project")
    assert resolver.resolve(
        _context(headers={"x-headroom-cwd": cwd}, project_root_override=override)
    ) == resolver.resolve(_context(project_root_override=override))


@pytest.mark.parametrize(
    "prompt",
    [
        "cwd: ./repo\ncwd: /work/valid",
        "Primary working directory: ./repo\nWorking directory: /work/valid",
        "cwd: ./repo\n<cwd>/work/valid</cwd>",
        "<cwd>./repo</cwd>\n<cwd>/work/valid</cwd>",
    ],
)
def test_relative_prompt_candidate_does_not_mask_absolute_fallback(prompt: str) -> None:
    resolver = ProjectResolver()
    expected = resolver.resolve(_context(headers={"x-headroom-cwd": "/work/valid"}))
    context = RequestContext(headers={}, system_prompt=prompt, base_user_id="test")
    assert resolver.resolve(context) == expected


@pytest.mark.parametrize("fallback", ["line", "block"])
def test_prompt_resolution_skips_a_candidate_with_unencodable_native_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: str
) -> None:
    bad, good = str(tmp_path / "bad-link"), str(tmp_path / "good")
    resolver = ProjectResolver()
    expected = resolver.resolve(_context(project_root_override=good))
    native_realpath = os.path.realpath
    native_path = SimpleNamespace(
        realpath=lambda path: bad + "\udcff" if path == bad else native_realpath(path),
        basename=os.path.basename,
    )
    monkeypatch.setattr(
        storage_router, "os", SimpleNamespace(name=os.name, sep=os.sep, path=native_path)
    )
    tail = f"cwd: {good}" if fallback == "line" else f"<cwd>{good}</cwd>"
    context = RequestContext(headers={}, system_prompt=f"cwd: {bad}\n{tail}", base_user_id="test")
    assert resolver.resolve(context) == expected


@pytest.mark.skipif(os.name != "posix", reason="Foreign Windows paths on a POSIX proxy")
@pytest.mark.parametrize("cwd", [r"C:\Users\client\repo", r"\\server\share\repo"])
def test_foreign_windows_header_is_independent_of_proxy_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cwd: str
) -> None:
    resolver = ProjectResolver()
    first = resolver.resolve(_context(headers={"x-headroom-cwd": cwd}))
    monkeypatch.chdir(tmp_path)
    second = resolver.resolve(_context(headers={"x-headroom-cwd": cwd.replace("\\", "/") + "/"}))
    assert first is not None
    assert first[1] == "repo"
    assert first == second


def test_native_override_relative_absolute_and_symlink_share_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    monkeypatch.chdir(tmp_path)
    roots = ["repo", str(project)]
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(project, target_is_directory=True)
    except OSError:
        pass  # The relative/absolute comparison still runs without symlink privileges.
    else:
        roots.append(str(alias))
    router = BackendRouter(
        BackendRouterConfig(
            mode=MemoryStorageMode.PROJECT,
            root_dir=tmp_path / "memory",
            global_db_path=tmp_path / "global.db",
        )
    )
    scopes = [router.scope_for(_context(project_root_override=root)) for root in roots]
    assert scopes[0].project_key is not None
    assert len({scope.db_path for scope in scopes}) == 1
    assert len({scope.project_key for scope in scopes}) == 1


@pytest.mark.skipif(os.name != "posix", reason="Native POSIX double-slash spelling")
def test_native_double_slash_override_uses_existing_store(tmp_path: Path) -> None:
    resolver = ProjectResolver()
    root = str(tmp_path / "repo")
    assert resolver.resolve(_context(project_root_override="/" + root)) == resolver.resolve(
        _context(project_root_override=root)
    )


def test_windows_native_overrides_keep_relative_absolute_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Use the standard Windows path parser with a fixed native cwd, without
    # changing Python's global os module or pytest's own filesystem semantics.
    native_path = SimpleNamespace(
        isabs=ntpath.isabs,
        realpath=lambda path: ntpath.normpath(ntpath.join(r"C:\work", path)),
        basename=ntpath.basename,
    )
    monkeypatch.setattr(
        storage_router, "os", SimpleNamespace(name="nt", sep="\\", path=native_path)
    )
    router = BackendRouter(
        BackendRouterConfig(
            mode=MemoryStorageMode.PROJECT,
            root_dir=tmp_path / "memory",
            global_db_path=tmp_path / "global.db",
        )
    )
    relative = router.scope_for(_context(project_root_override="repo"))
    absolute = router.scope_for(_context(project_root_override=r"C:\work\repo"))
    assert relative.project_key is not None
    assert absolute.project_key == relative.project_key
    assert absolute.project_key == "repo-1f2a010850eb4d2a"
    assert absolute.db_path == relative.db_path
    assert absolute.display_name == relative.display_name == "repo"


@pytest.mark.parametrize("source", ["header", "prompt"])
def test_posix_client_on_windows_never_resolves_against_proxy_filesystem(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    def unexpected_realpath(path: str) -> str:
        pytest.fail(f"Foreign POSIX cwd must not use Windows realpath: {path}")

    native_path = SimpleNamespace(
        # Windows Python 3.13+ rejects a single leading slash as absolute.
        isabs=lambda path: (
            ntpath.isabs(path) and not (path.startswith("/") and not path.startswith("//"))
        ),
        realpath=unexpected_realpath,
        basename=ntpath.basename,
    )
    monkeypatch.setattr(
        storage_router, "os", SimpleNamespace(name="nt", sep="\\", path=native_path)
    )
    resolver = ProjectResolver()
    if source == "header":
        context = _context(headers={"x-headroom-cwd": "/home/dev/repo"})
    else:
        context = RequestContext(
            headers={}, system_prompt="cwd: /home/dev/repo", base_user_id="test"
        )
    resolved = resolver.resolve(context)
    assert resolved is not None
    assert resolved[1] == "repo"


@pytest.mark.parametrize("relative_header", ["./repo", "C:repo", "%2E%2Frepo"])
@pytest.mark.parametrize("pinned_matches", [False, True])
@pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["LF", "CRLF"])
@pytest.mark.windows_newline
def test_codex_relative_header_uses_exact_turn_metadata_and_checks_pin(
    tmp_path: Path, relative_header: str, pinned_matches: bool, line_ending: str
) -> None:
    state = tmp_path / "codex-state"
    state.mkdir()
    project = tmp_path / "repo"
    project.mkdir()
    rollout = state / "rollout.jsonl"
    # Write the selected wire bytes directly: platform newline translation
    # must not decide which rollout format this resolver regression covers.
    payload = {"type": "turn_context", "payload": {"turn_id": "turn", "cwd": str(project)}}
    raw_rollout = (json.dumps(payload) + line_ending).encode("utf-8")
    rollout.write_bytes(raw_rollout)
    assert rollout.read_bytes() == raw_rollout
    with sqlite3.connect(state / "state_5.sqlite") as connection:
        connection.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT NOT NULL)")
        connection.execute("INSERT INTO threads VALUES (?, ?)", ("thread", str(rollout)))
    pinned = project.resolve() if pinned_matches else (tmp_path / "different").resolve()
    result = CodexProjectContextResolver(sqlite_home=state).resolve(
        headers={"x-headroom-cwd": relative_header},
        body={"client_metadata": {"thread_id": "thread", "turn_id": "turn"}},
        pinned_cwd=pinned,
    )
    if pinned_matches:
        assert result.cwd == project.resolve()
        assert result.project_key is not None
        assert result.source == "codex-client-metadata"
    else:
        assert result.cwd is None
        assert result.project_key is None
        assert result.reason == "project_mismatch"


def test_prompt_extraction_does_not_probe_filesystem_before_operator_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def native_realpath(path: str) -> str:
        calls.append(path)
        assert path == r"C:\work\operator", "Client metadata must not probe a remote filesystem"
        return ntpath.normpath(path)

    monkeypatch.setattr(
        storage_router,
        "os",
        SimpleNamespace(
            name="nt",
            sep="\\",
            path=SimpleNamespace(
                realpath=native_realpath, basename=ntpath.basename, isabs=ntpath.isabs
            ),
        ),
    )
    prompt = extract_system_prompt(
        {
            "system": r"cwd: \\server\share\repo",
            "messages": [{"role": "user", "content": "new turn"}],
        }
    )
    assert calls == []
    resolved = ProjectResolver().resolve(
        RequestContext(
            headers={},
            system_prompt=prompt,
            base_user_id="test",
            project_root_override=r"C:\work\operator",
        )
    )
    assert resolved is not None
    assert resolved[1] == "operator"
    assert calls == [r"C:\work\operator"]


@pytest.mark.parametrize("source", ["header", "prompt"])
def test_unc_client_metadata_is_lexical_on_windows(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    def unexpected_realpath(path: str) -> str:
        pytest.fail(f"Untrusted UNC metadata must not access the filesystem: {path}")

    monkeypatch.setattr(
        storage_router,
        "os",
        SimpleNamespace(
            name="nt",
            sep="\\",
            path=SimpleNamespace(
                realpath=unexpected_realpath, basename=ntpath.basename, isabs=ntpath.isabs
            ),
        ),
    )
    identities = []
    for cwd in (r"\\server\share\repo", "//server/share/repo/"):
        context = (
            _context(headers={"x-headroom-cwd": cwd})
            if source == "header"
            else RequestContext(headers={}, system_prompt=f"cwd: {cwd}", base_user_id="test")
        )
        identities.append(ProjectResolver().resolve(context))
    assert identities[0] is not None
    assert identities[0][1] == "repo"
    assert identities[0] == identities[1]


@pytest.mark.parametrize("source", ["header", "prompt"])
@pytest.mark.parametrize(
    "cwd", [r"\\server\share", r"\\server\share" + "\\", "//server/share", "//server/share/"]
)
def test_windows_share_root_metadata_uses_native_override_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: str, cwd: str
) -> None:
    probes = []

    def native_realpath(path: str) -> str:
        probes.append(path)
        return ntpath.normpath(path)

    native_path = SimpleNamespace(realpath=native_realpath, basename=ntpath.basename)
    monkeypatch.setattr(
        storage_router, "os", SimpleNamespace(name="nt", sep="\\", path=native_path)
    )
    router = BackendRouter(
        BackendRouterConfig(
            mode=MemoryStorageMode.PROJECT,
            root_dir=tmp_path / "memory",
            global_db_path=tmp_path / "global.db",
        )
    )
    expected = router.scope_for(_context(project_root_override=r"\\server\share"))
    assert expected.display_name == "root"
    assert expected.project_key is not None
    assert probes == [r"\\server\share"]
    probes.clear()
    context = (
        _context(headers={"x-headroom-cwd": cwd})
        if source == "header"
        else RequestContext(headers={}, system_prompt=f"cwd: {cwd}", base_user_id="test")
    )
    actual = router.scope_for(context)
    assert actual.project_key == expected.project_key
    assert actual.db_path == expected.db_path
    assert actual.display_name == expected.display_name
    assert probes == []
