"""Regression for #4321: source code that mentions errors is not a log.

``_try_detect_log`` calls content a log once about one line in ten names
``error``, ``warning`` or another level word, and it runs before the source code
check. Code that handles errors passes that bar, so it took the log route, which
keeps the error lines and drops most of the rest, and it lost the byte-exact
protection that file reads get.

Logs that quote source code (test failures, tracebacks, compiler errors) must
stay logs.
"""

from __future__ import annotations

import pytest

from headroom.transforms.content_detector import (
    ContentType,
    _try_detect_code,
    _try_detect_log,
    detect_content_type,
)
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    ContentRouterConfig,
    _read_output_should_be_protected,
)

_PYTHON = '''from json import JSONDecodeError, loads
import logging

logger = logging.getLogger(__name__)


class LoadError(Exception):
    """Raised when a settings file cannot be read."""


def load(path):
    try:
        with open(path) as handle:
            return loads(handle.read())
    except FileNotFoundError as error:
        logger.warning("settings file is missing: %s", error)
        raise LoadError(path) from error
    except JSONDecodeError as error:
        logger.error("settings file is not valid JSON: %s", error)
        raise LoadError(path) from error


def load_or_default(path, default):
    try:
        return load(path)
    except LoadError as error:
        logger.warning("using defaults: %s", error)
        return default
'''

_TYPESCRIPT = """import { readFile } from "node:fs/promises";
import type { Logger } from "./logger";

export interface LoadResult {
  ok: boolean;
  error: string | null;
}

export async function load(path: string, log: Logger): Promise<LoadResult> {
  try {
    const text = await readFile(path, "utf8");
    const value = JSON.parse(text);
    return { ok: Boolean(value), error: null };
  } catch (error) {
    log.error("could not load settings", error);
    return { ok: false, error: String(error) };
  }
}

export function explain(result: LoadResult): string {
  const error = result.error;
  return error === null ? "loaded" : `failed: ${error}`;
}
"""

_PYTEST = (
    "=================================== FAILURES ===================================\n"
    + "".join(
        f"""_________________________________ test_load_{i} __________________________________

    def test_load_{i}():
        from settings import load
>       assert load("{i}.json") == {{}}
E       settings.LoadError: error in {i}.json

tests/test_settings.py:{i}: LoadError
"""
        for i in range(4)
    )
    + "=========================== short test summary info ============================\n"
    + "".join(f"FAILED tests/test_settings.py::test_load_{i}\n" for i in range(4))
)

# The same kind of output cut out of the middle, with no separator rows.
_PYTEST_FRAGMENT = "\n".join(
    f"""    def test_load_{i}():
        from settings import load
>       assert load("{i}.json") == {{}}
E       settings.LoadError: error in {i}.json"""
    for i in range(5)
)

_TRACEBACK = "\n".join(
    """Traceback (most recent call last):
  File "app.py", line 3, in <module>
    from settings import load
ImportError: cannot import name 'load'"""
    for _ in range(4)
)

_TIMESTAMPED = "\n".join(
    f"2026-01-01 12:00:{i:02d} ERROR import of batch {i} failed" for i in range(30)
)

# No timestamps; the progress lines happen to open with a Python keyword.
_BARE_LEVELS = "\n".join(f"ERROR: step {i} failed\nimport batch {i} done" for i in range(15))

_RUSTC = "\n".join(
    f"""error[E0432]: unresolved import `settings::load{i}`
use settings::load{i};
    ^^^^^^^^^^^^^^^^ no `load{i}` in the root"""
    for i in range(6)
)

# ``python -m compileall -q`` on files whose ``def`` line lacks its colon.
_COMPILEALL = "".join(
    f"""*** Error compiling 'pkg/m{i}.py'...
  File "pkg/m{i}.py", line 4
    def load_{i}(path)
                    ^
SyntaxError: expected ':'

"""
    for i in range(6)
)

# An integer-keyed dict entry has the shape of a numbered Rust backtrace frame.
_INTEGER_KEYS = (
    _PYTHON
    + """

ERROR_TYPES: dict[int, str] = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    429: "rate_limit_error",
}
"""
)

_RUST_BACKTRACE = """thread 'main' panicked at src/settings.rs:42:10:
called `Result::unwrap()` on an `Err` value: LoadError("settings.json")
stack backtrace:
   0: rust_begin_unwind
             at /rustc/59807616e/library/std/src/panicking.rs:697:5
   1: core::panicking::panic_fmt
             at /rustc/59807616e/library/core/src/panicking.rs:75:14
   2: core::result::unwrap_failed
             at /rustc/59807616e/library/core/src/result.rs:1704:5
   3: app::settings::load
             at ./src/settings.rs:42:10
   4: app::main
             at ./src/main.rs:7:20
note: Some details are omitted, run with `RUST_BACKTRACE=full` for a verbose backtrace.
"""

# Frames cut out of the middle of a backtrace built without debug info.
_RUST_FRAMES_ONLY = "".join(f"  {i:>2}: app::settings::load_error_{i}\n" for i in range(12))


@pytest.mark.parametrize(
    "code", [_PYTHON, _TYPESCRIPT, _INTEGER_KEYS], ids=["python", "typescript", "integer-keys"]
)
def test_error_heavy_source_is_code(code: str) -> None:
    log = _try_detect_log(code)
    assert log is not None and log.confidence >= 0.5, "sample must look like a log by keywords"

    assert detect_content_type(code).content_type is ContentType.SOURCE_CODE


@pytest.mark.parametrize(
    "log",
    [
        _PYTEST,
        _PYTEST_FRAGMENT,
        _TRACEBACK,
        _TIMESTAMPED,
        _BARE_LEVELS,
        _RUSTC,
        _COMPILEALL,
        _RUST_BACKTRACE,
        _RUST_FRAMES_ONLY,
    ],
    ids=[
        "pytest",
        "pytest-fragment",
        "traceback",
        "timestamped",
        "bare-levels",
        "rustc",
        "compileall",
        "rust-backtrace",
        "rust-frames-only",
    ],
)
def test_logs_that_quote_code_stay_logs(log: str) -> None:
    assert detect_content_type(log).content_type is ContentType.BUILD_OUTPUT


@pytest.mark.parametrize("log", [_PYTEST_FRAGMENT, _BARE_LEVELS, _RUSTC, _COMPILEALL])
def test_log_samples_also_satisfy_the_code_check(log: str) -> None:
    """These samples guard the log shapes only while the code check accepts them."""
    code = _try_detect_code(log)
    assert code is not None and code.confidence >= 0.5


def test_assignment_to_a_level_name_is_not_a_log_line() -> None:
    code = "import enum\n\n\nclass Level(enum.Enum):\n" + "".join(
        f"    {name} = {value}\n" for name, value in [("DEBUG", 10), ("INFO", 20), ("ERROR", 40)]
    )
    code += "\nERROR = Level.ERROR\nWARNING = 30\n\n\ndef is_error(level):\n"
    code += "    return level is ERROR\n\n\ndef is_info(level):\n    return level is Level.INFO\n"
    assert detect_content_type(code).content_type is ContentType.SOURCE_CODE


def test_error_heavy_source_keeps_its_lines_and_read_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The regex detector is the default on Windows and the fallback wherever
    # ONNX Runtime 1.24+ is missing.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    code = "\n".join(_PYTHON.replace("load", f"load_{i}") for i in range(6))

    result = ContentRouter(ContentRouterConfig()).compress(code)

    assert result.strategy_used is not CompressionStrategy.LOG
    assert result.compressed == code
    assert _read_output_should_be_protected(code, command="cat settings.py")
