"""Session analysis via LLM — replaces all regex/heuristic analysis.

Pipeline: Scanner (events) → Digest Builder → LLM → Recommendations

No regex patterns, no static lookback windows, no hardcoded heuristics.
A single LLM call understands the full conversation context and produces
structured recommendations for CLAUDE.md / MEMORY.md.

Supports any LLM provider via LiteLLM: Anthropic, OpenAI, Google, Bedrock,
Ollama, and 100+ others. Auto-detects the best available model from env vars.
Also supports CLI-based backends (claude, gemini, codex, agy) for subscription
users without raw API keys.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
import typing
from dataclasses import replace
from pathlib import Path

from headroom._subprocess import Popen, run
from headroom.binaries import which_outside_cwd
from headroom.offline import pin_litellm_cost_map_local

from .lookups import (
    RepeatedLookup,
    detect_repeated_lookups,
    format_lookups_for_digest,
    measure_orientation,
)
from .loops import (
    LoopPattern,
    apply_loop_weighting,
    creditable_loops,
    detect_loops,
    format_loops_for_digest,
)
from .models import (
    AnalysisResult,
    ProjectInfo,
    Recommendation,
    RecommendationTarget,
    SessionData,
    SessionEvent,
    ToolCall,
)
from .writer import extract_marker_block, join_bodies

logger = logging.getLogger(__name__)

# The user's choice of analysis model when `--model` is not given: any LiteLLM
# model string, or a CLI backend below (optionally `claude-cli:<model>`).
_MODEL_ENV = "HEADROOM_LEARN_MODEL"

# Fallback models by provider, used only when the user chose none (checked in
# order). Keep them on models the provider still serves: a retired default
# fails every run that relies on it.
_MODEL_DEFAULTS: list[tuple[str, str]] = [
    ("ANTHROPIC_API_KEY", "claude-sonnet-5-5"),
    ("OPENAI_API_KEY", "gpt-5.5"),
    ("GEMINI_API_KEY", "gemini/gemini-flash-latest"),
]

_MAX_DIGEST_TOKENS = 80_000  # Budget for the digest (leave room for prompt + output)
# Smallest digest budget worth retrying with after a context overflow. The
# budget halves on each "prompt is too long" failure; below this the digest
# carries too little signal to produce useful recommendations.
_MIN_DIGEST_TOKENS = 10_000

# CLI tools to try when no API key is set (checked in order).
# Each entry: (binary_name, model_identifier, command_prefix). The claude-cli
# command uses stream-json output so the analyzer can detect progress and
# enforce an idle (rather than wall-clock-only) timeout — see _call_cli_llm.
# --include-partial-messages adds incremental "stream_event" ticks during the
# assistant's response; without it claude only emits ~3 events total (system
# init, one assistant message, result) — too sparse to report live progress.
# --tools "" and --strict-mcp-config leave the analysis session with zero tools:
# the digest is the whole input and the answer is one JSON object, but a
# headless `claude -p` is otherwise a full agent (Bash, Edit, Task, every MCP
# server) under the user's own permissions. A model that goes off to read or
# verify things keeps streaming, so the idle cap never fires and the run dies
# at the hard cap with nothing written. Both flags are needed: --tools "" alone
# leaves the MCP servers' tools.
# --settings '{"disableAllHooks":true}' turns off hooks from settings and
# plugins alike. A blocking Stop hook otherwise forces a second turn whose reply
# replaces the analysis as the final result, so learn finds no rules and reports
# "No actionable patterns found" with no error. The user's own settings still
# load (env routing, auth), which --bare would not do: it skips OAuth.
_CLI_BACKENDS: list[tuple[str, str, list[str]]] = [
    (
        "claude",
        "claude-cli",
        [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--tools",
            "",
            "--strict-mcp-config",
            "--settings",
            '{"disableAllHooks":true}',
        ],
    ),
    ("gemini", "gemini-cli", ["gemini", "-p"]),
    ("codex", "codex-cli", ["codex", "exec", "--skip-git-repo-check"]),
    # agy's -p takes the prompt as an argument, so stdin is only read as a
    # stream-json user event; the answer arrives in the final `result` event.
    ("agy", "agy-cli", ["agy", "--input-format", "stream-json", "--output-format", "stream-json"]),
]

# agy has no flag that starts a zero-tool session (--sandbox still writes
# files, --mode plan still reads them), so transcript text could drive its
# tools under the user's permissions. It is never auto-detected and only runs
# when the user sets this env var to "1".
_AGY_UNSAFE_OPT_IN_ENV = "HEADROOM_LEARN_ALLOW_UNSAFE_AGY"

# Claude Code prints this to stderr and exits when an admin-managed (enterprise)
# MCP config is present. Without --strict-mcp-config the admin's MCP servers join
# the analysis session, so claude-cli stops there unless the user sets this env
# var to "1".
_ENTERPRISE_MCP_REFUSAL = (
    "You cannot use --strict-mcp-config when an enterprise MCP config is present"
)
_ENTERPRISE_MCP_OPT_IN_ENV = "HEADROOM_LEARN_ALLOW_UNSAFE_ENTERPRISE_MCP"


class _EnterpriseMcpRefusal(RuntimeError):
    """claude-cli exited with the enterprise MCP refusal on its stderr."""


def _pipe_closed(exc: OSError) -> bool:
    """True when a stdin write failed because the child closed the pipe."""
    return isinstance(exc, BrokenPipeError) or exc.errno == errno.EINVAL


# Set of valid CLI model identifiers, derived from _CLI_BACKENDS.
_CLI_MODEL_IDS: set[str] = {model for _, model, _ in _CLI_BACKENDS}

# How each CLI backend takes a model the user picked (`claude-cli:<model>`): the
# flag, and where it goes in the command (after `codex exec`, so it reaches the
# subcommand).
_CLI_MODEL_FLAG: dict[str, tuple[int, str]] = {
    "claude-cli": (1, "--model"),
    "gemini-cli": (1, "--model"),
    "codex-cli": (2, "--model"),
    "agy-cli": (1, "--model"),
}


def _cli_backend(model: str) -> tuple[str, str] | None:
    """Split ``claude-cli`` / ``claude-cli:<model>`` into (backend, model), else None."""
    backend, _, inner = model.partition(":")
    return (backend, inner.strip()) if backend in _CLI_MODEL_IDS else None


_USER_PROMPT_PREFIX = "Analyze these coding agent sessions and return JSON recommendations:\n\n"  # Shared by _call_cli_llm and _call_llm
_MAX_SNIPPET_LEN = 2000  # Max chars of CLI output (stdout/stderr) in error messages
# Hard wall-clock cap for CLI backends (seconds). Override with
# HEADROOM_LEARN_CLI_TIMEOUT_SECS for slow networks or large digests.
_CLI_TIMEOUT = 300
# Idle cap (seconds) for streaming claude-cli: kill if no output arrives for
# this long. Lets us catch genuine hangs quickly while letting long-but-active
# analyses run to completion. Override with HEADROOM_LEARN_CLI_IDLE_TIMEOUT_SECS.
_CLI_IDLE_TIMEOUT = 60
# Minimum time between progress-echo callbacks during claude-cli streaming —
# the CLI can emit several partial-message events per second, but a wrapper
# UI heartbeat only needs one update every few seconds, not a play-by-play.
_PROGRESS_THROTTLE_SECS = 3.0


def _resolve_cli_command(cmd: list[str]) -> list[str]:
    """Resolve ``cmd[0]`` to an absolute executable outside the cwd.

    A hit that exists only in the current directory (or via a relative PATH
    entry) is refused rather than executed. A bare name is never returned:
    process creation searches the cwd (Windows) and relative PATH entries again.
    """
    found = which_outside_cwd(cmd[0])
    if found is not None:
        return [str(found), *cmd[1:]]
    if shutil.which(cmd[0]) is not None:
        raise RuntimeError(
            f"`{cmd[0]}` resolves only through the current directory or a relative "
            "PATH entry; refusing to run it."
        )
    raise RuntimeError(
        f"`{cmd[0]}` not found in PATH. Install it or use a different backend "
        "with --model <litellm-model-name>."
    )


def _resolve_windows_cli_shim(cmd: list[str]) -> list[str] | None:
    """Resolve an npm-installed CLI shim to its real executable on Windows.

    ``subprocess`` launches via ``CreateProcess`` on Windows, which — unlike a
    shell — does not apply the ``PATHEXT`` extension search. An npm-installed
    CLI's PATH entry is usually a ``.cmd``/``.bat`` shim, so the bare command
    name raises ``FileNotFoundError`` even though ``which`` (which does apply
    ``PATHEXT``) resolves it fine. Re-resolve through the cwd-safe resolver
    and retry with the absolute path.
    """
    if os.name != "nt":
        return None
    resolved = which_outside_cwd(cmd[0])
    if resolved is None:
        return None
    return [str(resolved), *cmd[1:]]


def _resolve_timeout_secs(env_var: str, default: int) -> int:
    """Resolve a positive-integer timeout from *env_var* or fall back to *default*.

    Invalid or non-positive values are logged and ignored so a typo in env
    config can't accidentally disable the timeout.
    """
    raw = os.environ.get(env_var)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r — using default %ds", env_var, raw, default)
        return default
    if value <= 0:
        logger.warning(
            "Invalid %s=%r (must be positive) — using default %ds", env_var, raw, default
        )
        return default
    return value


def _require_agy_opt_in() -> None:
    """Raise unless the user explicitly accepted agy's unsandboxed tool access."""
    if os.environ.get(_AGY_UNSAFE_OPT_IN_ENV) != "1":
        raise ValueError(
            "The agy backend cannot run without tool access, so session text could "
            "make it write files or run shell commands under your permissions. "
            f"Set {_AGY_UNSAFE_OPT_IN_ENV}=1 to accept this risk and use it anyway."
        )


def _detect_default_model() -> str:
    """Pick the best available model based on API keys, env config, or CLI tools.

    Priority order (an explicit ``--model`` is resolved by the caller, first):
      0. HEADROOM_LEARN_MODEL → the model the user chose
      1. API key present → use corresponding LiteLLM model
      2. HEADROOM_LEARN_CLI env var → use specified CLI backend
      3. Auto-detect installed CLI tools (claude > gemini > codex; agy is opt-in only)
      4. Raise RuntimeError with setup instructions
    """
    # 0. The user's own choice
    chosen = os.environ.get(_MODEL_ENV, "").strip()
    if chosen:
        return chosen

    # 1. API key detection (existing behavior)
    for env_var, model in _MODEL_DEFAULTS:
        if os.environ.get(env_var):
            return model

    # 2. Explicit CLI selection via environment variable
    cli_override = os.environ.get("HEADROOM_LEARN_CLI")
    if cli_override:
        for cli_name, model, _cmd in _CLI_BACKENDS:
            if cli_name == cli_override:
                if cli_name == "agy":
                    _require_agy_opt_in()
                logger.info("HEADROOM_LEARN_CLI=%s — using %s CLI backend", cli_override, cli_name)
                return model
        valid = ", ".join(name for name, _, _ in _CLI_BACKENDS)
        raise ValueError(
            f"HEADROOM_LEARN_CLI={cli_override!r} is not a supported CLI. Valid values: {valid}"
        )

    # 3. Auto-detect installed CLI tools
    for cli_name, model, _cmd in _CLI_BACKENDS:
        if cli_name != "agy" and which_outside_cwd(cli_name):
            logger.info("No API key found — auto-detected %s CLI as LLM backend", cli_name)
            return model

    keys = "".join(f"  export {env}=...  → uses {model}\n" for env, model in _MODEL_DEFAULTS)
    raise RuntimeError(
        "No LLM API key found. headroom learn needs one of:\n"
        f"{keys}"
        "Or set HEADROOM_LEARN_CLI to a coding agent CLI (claude, gemini, codex, agy).\n"
        "  agy is never auto-detected and also needs HEADROOM_LEARN_ALLOW_UNSAFE_AGY=1.\n"
        "Or install claude, gemini, or codex for auto-detection.\n"
        "Or choose any model: headroom learn --model <litellm-model-name>, or set "
        f"{_MODEL_ENV} (e.g. claude-opus-5-5, gpt-5.5, bedrock/..., claude-cli:claude-opus-5-5)"
    )


class SessionAnalyzer:
    """Analyzes session data via LLM to produce actionable recommendations.

    Uses LiteLLM for provider-agnostic access to 100+ models.
    Auto-detects the best available model from environment API keys.
    """

    def __init__(self, model: str | None = None):
        self.model = model

    def analyze(
        self,
        project: ProjectInfo,
        sessions: list[SessionData],
        on_progress: typing.Callable[[str], None] | None = None,
    ) -> AnalysisResult:
        """Analyze sessions and produce recommendations via LLM."""
        all_calls = [tc for s in sessions for tc in s.tool_calls]
        failed_calls = [tc for tc in all_calls if tc.is_error]

        result = AnalysisResult(
            project=project,
            total_sessions=len(sessions),
            total_calls=len(all_calls),
            total_failures=len(failed_calls),
        )

        # Detect loops up front: a re-fetch loop has NO failed calls
        # (each truncated command succeeds), so it must be a first-class reason
        # to analyze — otherwise the guard below would skip the most expensive
        # waste pattern whenever a session has no failures and no events.
        loops = detect_loops(sessions)
        # Likewise lookups repeated across sessions: none fails, none loops.
        lookups = detect_repeated_lookups(sessions, _project_roots(project))

        if not failed_calls and not loops and not lookups and not any(s.events for s in sessions):
            return result

        # Resolve model (auto-detect if not specified)
        model = self.model or _detect_default_model()

        # Call LLM for analysis. The digest budget only bounds our side of the
        # prompt: CLI backends (claude -p) load the user's own context on top
        # (CLAUDE.md, MCP tool definitions), so a full-budget digest can still
        # overflow the model's window. On a context-overflow error, rebuild the
        # digest at half the budget and retry.
        budget = _MAX_DIGEST_TOKENS
        while True:
            # Build compact digest of all sessions, leading with detected loops.
            digest = _build_digest(
                project, sessions, loops=loops, lookups=lookups, max_tokens=budget
            )
            try:
                raw = _call_llm(digest, model, on_progress=on_progress)
                result.recommendations = _parse_llm_response(raw)
                # Weight loop guardrails above one-off rules using MEASURED waste.
                apply_loop_weighting(result.recommendations, creditable_loops(loops, digest))
                result.recommendations.sort(key=lambda r: r.estimated_tokens_saved, reverse=True)
            except Exception as e:
                if _is_prompt_too_long(e) and budget > _MIN_DIGEST_TOKENS:
                    budget //= 2
                    logger.info(
                        "Prompt too long for %s; retrying with a %d-token digest budget",
                        model,
                        budget,
                    )
                    continue
                logger.warning("LLM analysis failed: %s", e)
                # Preserve the stats so multi-project runs can continue, but retain
                # the failure so the CLI cannot report an empty result as success.
                result.analysis_error = str(e) or type(e).__name__
            return result


# =============================================================================
# Digest Builder — compact text representation of session events
# =============================================================================


def _build_prior_patterns_section(project: ProjectInfo) -> str:
    """Format the current marker blocks from CLAUDE.md / MEMORY.md for the LLM.

    Returns "" when neither file exists nor contains a marker block. When at
    least one file has a block, returns a header + labeled raw blocks so the
    LLM can treat them as the starting baseline. See the "Prior Learned
    Patterns" rule in _SYSTEM_PROMPT for the contract with the model.
    """
    parts: list[tuple[str, str]] = []  # (label, block)
    candidates = (
        ("CLAUDE.md (CONTEXT_FILE, project-level stable facts)", project.context_file),
        ("MEMORY.md (MEMORY_FILE, session-level evolving preferences)", project.memory_file),
    )
    for label, path in candidates:
        if path is None or not path.exists():
            continue
        block = extract_marker_block(path.read_text(encoding="utf-8", errors="replace"))
        if block:
            parts.append((label, block))

    if not parts:
        return ""

    lines = [
        "=== Prior Learned Patterns ===",
        (
            f"These patterns are currently written to {project.name}'s context "
            f"files. They are your starting baseline — see the 'Prior Learned "
            f"Patterns' rule in the system prompt for how to integrate them."
        ),
        "",
    ]
    for label, block in parts:
        lines.append(f"--- From {label} ---")
        lines.append(block)
        lines.append("")
    return "\n".join(lines)


def _is_prompt_too_long(exc: Exception) -> bool:
    """True when *exc* signals the prompt overflowed the model's context window.

    Matches the known phrasings across backends: claude CLI ("Prompt is too
    long"), Anthropic via LiteLLM ("prompt is too long: N tokens > M maximum"),
    OpenAI ("context_length_exceeded" / "maximum context length"), Gemini
    ("input token count exceeds the maximum"), and the codex CLI ("Input exceeds
    the maximum length of 1048576 characters").
    """
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "prompt is too long",
            "context_length_exceeded",
            "maximum context length",
            "context window",
            "token count exceeds",
            "input exceeds the maximum length",
        )
    )


def _project_roots(project: ProjectInfo) -> tuple[Path, ...]:
    """The project and its worktrees: the roots lookup paths are made relative to."""
    return (project.project_path, *project.worktree_paths)


def _build_digest(
    project: ProjectInfo,
    sessions: list[SessionData],
    loops: list[LoopPattern] | None = None,
    max_tokens: int = _MAX_DIGEST_TOKENS,
    lookups: list[RepeatedLookup] | None = None,
) -> str:
    """Build a token-efficient text digest of all session events.

    The digest includes:
    - Project context
    - Detected loops (highest priority) — repeated patterns + measured waste
    - Lookups repeated across sessions, and the cost of orientation
    - Prior learned patterns (if any) from CLAUDE.md / MEMORY.md
    - Per-session summaries with condensed event streams
    - Error outputs (truncated), success indicators, user messages

    ``loops`` is computed by the caller (``SessionAnalyzer.analyze``) and passed
    in to avoid detecting twice; when omitted it is detected here so callers
    that build a digest directly still surface loops. ``lookups`` likewise.
    """
    if loops is None:
        loops = detect_loops(sessions)
    if lookups is None:
        lookups = detect_repeated_lookups(sessions, _project_roots(project))

    lines: list[str] = []

    # Project header
    lines.append(f"Project: {project.name} ({project.project_path})")
    total_calls = sum(len(s.tool_calls) for s in sessions)
    total_failures = sum(s.failure_count for s in sessions)
    total_tokens_in = sum(s.total_input_tokens for s in sessions)
    total_tokens_out = sum(s.total_output_tokens for s in sessions)
    lines.append(
        f"Total: {len(sessions)} sessions, {total_calls} tool calls, "
        f"{total_failures} failures ({total_failures / total_calls:.1%})"
        if total_calls
        else f"Total: {len(sessions)} sessions, 0 tool calls"
    )
    if total_tokens_in:
        lines.append(f"Tokens used: {total_tokens_in:,} in / {total_tokens_out:,} out")
    lines.append("")

    # Budget tracking — stop adding events when we approach the limit
    # Rough estimate: 4 chars per token
    char_budget = max_tokens * 4
    # Every line costs its length plus the newline joining it, and goes in only
    # if it leaves this room for the truncation markers that can follow it (an
    # events line, a blank, a sessions line), so the digest stays inside
    # char_budget. Only a prior-patterns section that leaves no such room on
    # its own (never cut, see below) can push it past.
    room = char_budget - 100

    # Prior learned patterns (if any) — gives the LLM the current baseline so
    # it can produce complete updated sections instead of condensed deltas.
    # Never cut: a re-emitted section replaces its prior one wholesale, so a
    # partial baseline would drop the missing bullets from the written file.
    prior_section = _build_prior_patterns_section(project)

    # Detected loops first — the most expensive waste pattern, so the LLM sees
    # it before the (budget-truncatable) per-session event stream. The event
    # stream cannot trim a section placed ahead of it, so the loops get their
    # own cap: a quarter of the budget, less whatever the header and prior
    # patterns leave short. Rendered whole, every loop with every index, the
    # section alone outgrew the digest on a machine with years of Codex
    # sessions, which learn scans as one project.
    pre_event_chars = sum(len(ln) + 1 for ln in lines) + len(prior_section) + 2
    loop_section = format_loops_for_digest(
        loops, max_chars=min(char_budget // 4, room - pre_event_chars)
    )
    if loop_section:
        lines.append(loop_section)
    # Repeated lookups next, capped like the loops: an eighth of the budget.
    pre_event_chars = sum(len(ln) + 1 for ln in lines) + len(prior_section) + 2
    lookup_section = format_lookups_for_digest(
        lookups,
        measure_orientation(sessions, _project_roots(project)),
        max_chars=min(char_budget // 8, room - pre_event_chars),
        roots=_project_roots(project),
    )
    if lookup_section:
        lines.append(lookup_section)
    if prior_section:
        lines.append(prior_section)

    chars_used = sum(len(ln) + 1 for ln in lines)
    full = False

    for session in sessions:
        session_header = (
            f"=== Session {session.session_id[:12]} "
            f"({len(session.tool_calls)} calls, {session.failure_count} failures"
        )
        if session.total_input_tokens:
            session_header += f", {session.total_input_tokens:,} input tokens"
        session_header += ") ==="
        if full or chars_used + len(session_header) + 1 > room:
            lines.append(
                f"... (remaining {len(sessions) - sessions.index(session)} sessions truncated)"
            )
            break
        lines.append(session_header)
        chars_used += len(session_header) + 1

        # Use events if available (richer context), fall back to tool_calls
        if session.events:
            for event in session.events:
                event_line = _format_event(event)
                if not event_line:
                    continue
                if chars_used + len(event_line) + 1 > room:
                    lines.append("  ... (remaining events truncated)")
                    full = True
                    break
                lines.append(event_line)
                chars_used += len(event_line) + 1
        else:
            for tc in session.tool_calls:
                tc_line = _format_tool_call(tc)
                if chars_used + len(tc_line) + 1 > room:
                    lines.append("  ... (remaining calls truncated)")
                    full = True
                    break
                lines.append(tc_line)
                chars_used += len(tc_line) + 1

        lines.append("")
        chars_used += 1

    return "\n".join(lines)


def _format_event(event: SessionEvent) -> str | None:
    """Format a single event into a compact digest line."""

    if event.type == "tool_call" and event.tool_call:
        return _format_tool_call(event.tool_call)

    if event.type == "user_message" and event.text.strip():
        text = event.text.strip()[:300]
        return f'  [{event.msg_index}] USER: "{text}"'

    if event.type == "interruption":
        return f"  [{event.msg_index}] INTERRUPTED: {event.text[:150]}"

    if event.type == "agent_summary":
        return (
            f"  [{event.msg_index}] SUBAGENT: {event.agent_tool_count} tool calls, "
            f"{event.agent_tokens:,} tokens, {event.agent_duration_ms / 1000:.1f}s "
            f'— prompt: "{event.agent_prompt[:100]}"'
        )

    return None


_ERROR_PREVIEW_MAX = 200


def _truncate_head_tail(text: str, max_chars: int = _ERROR_PREVIEW_MAX) -> str:
    """Collapse newlines and truncate, keeping both the head and the tail.

    A head-only slice drops the end of a traceback, which is exactly where the
    root cause (``ExceptionType: message``) lives, so the digest would show only
    the preamble and lose the diagnosis (see #2590). Keep both ends instead.
    """
    text = text.replace("\n", " ").strip()
    if len(text) <= max_chars:
        return text
    sep = " … "
    keep = max_chars - len(sep)
    head = keep // 2
    tail = keep - head
    return f"{text[:head].rstrip()}{sep}{text[-tail:].lstrip()}"


def _format_tool_call(tc: ToolCall) -> str:
    """Format a single tool call into a compact digest line."""
    status = "ERROR" if tc.is_error else "OK"
    error_cat = f"({tc.error_category.value})" if tc.is_error else ""

    # Input summary
    input_str = tc.input_summary[:120]

    if tc.is_error:
        # Include truncated error output for failures, keeping the tail so a
        # traceback's root cause survives (#2590).
        output_preview = _truncate_head_tail(tc.output)
        return f"  [{tc.msg_index}] {tc.name}: {input_str} → {status}{error_cat}: {output_preview}"
    else:
        # Just indicate success with size
        size = f"({tc.output_bytes} bytes)" if tc.output_bytes > 0 else ""
        return f"  [{tc.msg_index}] {tc.name}: {input_str} → {status} {size}"


# =============================================================================
# LLM Call — Sonnet 4.6 with structured output
# =============================================================================

_SYSTEM_PROMPT = """\
You are an expert at analyzing coding agent sessions to extract actionable patterns.

You will receive a digest of tool call sessions from a coding agent (Claude Code, Codex, etc.).
Your job is to identify patterns that, if documented, would PREVENT TOKEN WASTE in future sessions.

Focus on (in priority order):
1. **Loops (HIGHEST PRIORITY)** — patterns that REPEATED within a session. If the
   digest has a "Detected Loops" section, every loop there MUST be covered by a
   guardrail rule, because loop waste scales with repetition. This includes re-fetch
   loops: a command whose output was truncated, so the agent re-ran variants of
   it to fetch more. The fix names the command and prescribes getting the full
   output up front (e.g., "read the whole file" / "raise the output limit for X").
2. **Repeated lookups → a repo map** — if the digest has a "Repeated Lookups Across
   Sessions" section, those files, searches and listings were looked up again in
   many separate sessions: each new session rediscovered where things live. Write
   a short map for the costliest ones as one context_file_rules entry with section
   "Repo Map": one bullet per file or directory saying what it owns, with its path
   relative to the project root, plus where its tests live and whether it is too
   large to read whole (this entry may run past 3 bullets). Pointers, not
   contents: never paste code or describe what a function returns.
3. **Environment rules** — what runtime commands work vs fail (e.g., "use uv run python, not python3")
4. **File structure facts** — known large files, correct paths, search scopes
5. **User preferences** — things the user corrected, rejected, or explicitly requested
6. **Failure patterns** — repeated failures that could be prevented with upfront knowledge
7. **Workflow rules** — subagent guidance, command execution preferences
8. **Token waste hotspots** — patterns that waste the most tokens (re-reads, wrong paths, retries)

Rules:
- A loop in the "Detected Loops" section is sufficient evidence on its own — emit
  its guardrail even if it appears only once as a loop, and set its
  estimated_tokens_saved to at least the measured wasted tokens reported there
  (for loops that show the same kind, tool and input, see below).
- Some loops carry a loop_ref (e.g. "L2") because another loop has the same tool
  and a very similar input. Copy the loop_ref of every loop a rule prevents into its
  loop_refs field. Never write a loop_ref in section or content: it means nothing
  outside this digest.
- Loops that show the same kind, tool and input are different calls the digest
  cannot tell apart: other contents for one file, or commands that differ after
  the part shown. Emit one rule about that file or command instead of one each.
  Set its estimated_tokens_saved to the sum of their wasted tokens only if the
  sessions show that this one rule prevents all of them, otherwise to the lowest
  of them.
- Only include patterns with CLEAR evidence from the data (2+ occurrences or explicit user direction)
- Every recommendation must be specific and actionable (not "be careful" but "use X instead of Y")
- Estimate tokens saved per recommendation (how many tokens would be saved per session if this rule existed)
- Separate stable project facts (CONTEXT_FILE) from evolving preferences (MEMORY_FILE)
- CONTEXT_FILE rules go in CLAUDE.md/AGENTS.md — they are project-level, stable facts
- MEMORY_FILE rules go in MEMORY.md — they are session-level, evolving preferences
- Keep recommendations concise — each should be 1-3 lines of markdown
- Do NOT produce tautological rules (e.g., "use python3 not python3")
- Do NOT produce rules about things that only happened once (transient errors)
- Write rules that hold for the next task, not facts about past ones: no session
  ids, dates, branch or ticket names, and no lists of tests that failed in some
  run. Those go stale and mislead the next session.
- Faster, not lazier: a rule names the quicker way to do the same work (the right
  command, path or flag). Never tell the agent to skip, silence or stop
  investigating tests, checks or errors.
- Pointers, not contents: say where a thing lives, with its path relative to the
  project root; do not paste code, file contents or what a function returns.
- One entry per section heading: put everything for a heading in that one entry.

Prior Learned Patterns:
- The input may contain a "Prior Learned Patterns" section showing what is
  already written to the project's CLAUDE.md / MEMORY.md. Treat those as the
  starting baseline for your analysis.
- When you re-emit a section heading that appears in the prior block, your
  output REPLACES that prior section wholesale — so your section must be the
  COMPLETE updated version:
    * Preserve prior bullets that remain accurate (copy them forward)
    * Revise bullets when new evidence refines them (merge, don't duplicate)
    * Drop a prior bullet only when contradicted by clear new evidence
- Sections from prior runs that you do NOT re-emit are preserved automatically
  by the writer, so focus only on sections where you have something to add or
  change. Do NOT re-emit a prior section just to echo it verbatim — that wastes
  output tokens without changing the outcome.
- Do NOT write bullets that reference prior siblings you are about to drop
  (e.g., "X is ALSO large — same rule as Y, Z") unless Y and Z are also present
  in your current output or preserved in the prior block.

Return ONLY valid JSON matching this schema — no other text:
{
  "context_file_rules": [
    {
      "section": "string — section heading (e.g., 'Environment', 'File Paths', 'Commands')",
      "content": "string — markdown content, 1-3 bullet points (a Repo Map may have more)",
      "estimated_tokens_saved": "integer — tokens saved per session if rule existed",
      "evidence_count": "integer — number of occurrences supporting this rule",
      "loop_refs": "array of strings — loop_ref values of the loops this rule prevents, else []"
    }
  ],
  "memory_file_rules": [
    {
      "section": "string — section heading",
      "content": "string — markdown content, 1-3 bullet points",
      "estimated_tokens_saved": "integer",
      "evidence_count": "integer",
      "loop_refs": "array of strings"
    }
  ]
}
"""


def _strip_fenced_json(raw: str) -> dict:
    """Strip optional markdown fences and parse JSON.

    Handles raw JSON and fenced code blocks (e.g. ``​`json ... ``​`), including
    the case where the model prefixes prose before the fence (e.g. "Here is the
    JSON:") despite being told to return JSON only. Between the first opening
    fence and last closing fence is preferred, preserving any triple-backtick
    content inside the JSON payload; a first-``{`` / last-``}`` slice is the
    final fallback.

    Args:
        raw: Raw text output from an LLM, possibly wrapped in markdown fences
            and/or preceded by explanatory prose.

    Returns:
        Parsed JSON as a dictionary.

    Raises:
        json.JSONDecodeError: If no candidate parses as a JSON object.
    """
    text = raw.strip()

    candidates: list[str] = []
    # 1. Fenced block located anywhere (tolerates a prose preamble before it).
    lines = text.split("\n")
    fence_idxs = [i for i, ln in enumerate(lines) if ln.strip().startswith("```")]
    if len(fence_idxs) >= 2:
        candidates.append("\n".join(lines[fence_idxs[0] + 1 : fence_idxs[-1]]))
    elif len(fence_idxs) == 1:
        candidates.append("\n".join(lines[fence_idxs[0] + 1 :]))
    # 2. The whole text as-is (the common raw-JSON case).
    candidates.append(text)
    # 3. First-``{`` .. last-``}`` slice (prose on both sides, no fence).
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    # Nothing parsed as an object: re-raise the natural error on the raw text
    # so callers see a JSONDecodeError, preserving the documented contract.
    # json.loads raises for invalid JSON, but valid JSON that is not an object
    # (e.g. a bare array the model emitted) would otherwise be returned as a
    # non-dict and crash callers that do `.get(...)`, so reject it explicitly.
    result = json.loads(text)
    if not isinstance(result, dict):
        raise json.JSONDecodeError("Expected a JSON object", text, 0)
    return result


def _output_snippet(text: str, limit: int = _MAX_SNIPPET_LEN) -> str:
    """Bounded excerpt of CLI output showing BOTH ends.

    A head-only excerpt cannot diagnose the failure it is attached to. When a
    model's JSON answer does not parse, the head is valid-looking JSON in every
    case: what tells a payload truncated mid-value from one with trailing prose
    after the closing fence is the END of it. Same reasoning as
    :func:`_failure_detail` tailing stdout -- CLI backends put the interesting
    part last -- except a parse failure needs the head too, because that is
    where a wrapper (a fence, a preamble) shows up.

    Returns *text* unchanged when it already fits, so short output -- the common
    case -- reads exactly as before.
    """
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n...[{omitted} chars omitted]...\n{text[-tail:]}"


def _failure_detail(
    stderr: str | None,
    stdout: str | None,
    *,
    result_text: str | None = None,
    prompt: str | None = None,
) -> str:
    """Build the operator-facing reason for a non-zero CLI exit.

    stderr alone is not enough. `claude -p --output-format stream-json` writes
    *nothing* to stderr and reports API failures only in its final ``result``
    event on stdout, so a stderr-only message renders as a bare
    ``failed (exit 1):`` with no reason at all -- the user (and we) cannot tell a
    usage limit from an unreachable proxy from an expired login.

    Both streams are included when both have content, and stdout is tailed rather
    than headed because CLI backends emit the error last (a streaming backend's
    whole event log precedes it).

    A CLI that echoes its stdin prompt to stderr (``codex exec`` prints the whole
    prompt ahead of its own error) would otherwise fill the head-of-stderr cut
    with our system prompt and never reach the reason. The echo is replaced with
    a marker and only the end of what follows it is kept, which also keeps the
    session digest out of the message.

    Args:
        stderr: Captured stderr, if any.
        stdout: Captured stdout, if any.
        result_text: Pre-extracted reason (claude-cli's final ``result`` field),
            used in place of the raw stdout tail when available.
        prompt: The prompt sent on stdin, dropped from stderr when echoed there.

    Returns:
        A non-empty snippet, or ``"(no output captured)"`` when both streams were
        empty, so the message is never a dangling colon.
    """
    parts: list[str] = []
    # Text-mode pipes read the echo back with universal newlines.
    echo = prompt.replace("\r\n", "\n").replace("\r", "\n").strip() if prompt else ""
    if stderr and echo and echo in stderr:
        head, _, after = stderr.strip().partition(echo)
        marker = "[prompt omitted]\n"
        after = after.strip()
        # At least half the cap goes to what follows the echo, so a long
        # banner ahead of it cannot push the CLI's verdict out.
        room = max(_MAX_SNIPPET_LEN - len(head) - len(marker), _MAX_SNIPPET_LEN // 2)
        head = head[: _MAX_SNIPPET_LEN - room - len(marker)] + marker
        if len(after) > room:
            # Keep whole lines where possible: the CLI's verdict is the last one.
            cut = after[len(after) - room :]
            after = cut.partition("\n")[2] or cut
        stderr = head + after
    if stderr and stderr.strip():
        parts.append(stderr.strip()[:_MAX_SNIPPET_LEN])
    tail = result_text if result_text and result_text.strip() else stdout
    if tail and tail.strip():
        parts.append(tail.strip()[-_MAX_SNIPPET_LEN:])
    return "\n".join(parts) if parts else "(no output captured)"


def _call_cli_llm(
    digest: str, model: str, on_progress: typing.Callable[[str], None] | None = None
) -> dict:
    """Call a locally installed CLI tool as the LLM backend.

    Enables keyless usage for subscription-based CLI tools that handle
    their own OAuth authentication. The prompt is passed via stdin to avoid
    OS ``ARG_MAX`` limits and argument-injection risks.

    CLI invocations:
      claude-cli → claude -p --output-format stream-json --verbose
                   --include-partial-messages (idle-timeout)
      gemini-cli → gemini -p (wall-clock timeout)
      codex-cli  → codex exec (wall-clock timeout)
      agy-cli    → agy --input-format stream-json --output-format stream-json
                   (wall-clock timeout)

    The claude-cli path streams JSON events, letting the analyzer kill genuine
    hangs while letting long-but-active analyses run to completion.

    Args:
        digest: Token-efficient session digest to analyze.
        model: CLI model identifier (e.g. ``claude-cli``), optionally with the
            model that CLI should use (``claude-cli:claude-opus-5-5``).
        on_progress: Optional callback invoked with a short progress phrase
            while claude-cli streams (throttled). Ignored for other backends.

    Returns:
        Parsed JSON recommendations from the CLI tool.

    Raises:
        ValueError: If *model* is not a known CLI backend, or is ``agy-cli``
            without the unsafe opt-in.
        RuntimeError: If the CLI is not installed, exits non-zero, or times out,
            or claude-cli meets an enterprise MCP config without its opt-in.
    """
    split = _cli_backend(model)
    if split is None:
        raise ValueError(f"Unknown CLI model: {model}")
    backend, chosen = split
    cmd = next(parts for _name, name, parts in _CLI_BACKENDS if name == backend)
    if chosen:
        at, flag = _CLI_MODEL_FLAG[backend]
        cmd = [*cmd[:at], flag, chosen, *cmd[at:]]
    cmd = _resolve_cli_command(cmd)

    if backend == "agy-cli":
        _require_agy_opt_in()
        logger.warning(
            "agy-cli runs with tool access under your permissions; session text "
            "could trigger file writes or shell commands during analysis"
        )

    prompt = _SYSTEM_PROMPT + "\n\n" + _USER_PROMPT_PREFIX + digest
    hard_cap = _resolve_timeout_secs("HEADROOM_LEARN_CLI_TIMEOUT_SECS", _CLI_TIMEOUT)

    if backend == "claude-cli":
        idle_cap = _resolve_timeout_secs("HEADROOM_LEARN_CLI_IDLE_TIMEOUT_SECS", _CLI_IDLE_TIMEOUT)
        try:
            return _call_claude_cli_streaming(
                cmd, prompt, hard_cap=hard_cap, idle_cap=idle_cap, on_progress=on_progress
            )
        except _EnterpriseMcpRefusal:
            if os.environ.get(_ENTERPRISE_MCP_OPT_IN_ENV) != "1":
                raise RuntimeError(
                    "Claude Code refuses --strict-mcp-config because an admin-managed "
                    "(enterprise) MCP config is present, so the analysis cannot run "
                    "without those MCP servers, and session text could make their "
                    f"tools act under your credentials. Set {_ENTERPRISE_MCP_OPT_IN_ENV}=1 "
                    "to accept this risk and run anyway, or use an API key backend "
                    "with --model <litellm-model-name>."
                ) from None
            logger.warning(
                "claude-cli runs without --strict-mcp-config under an enterprise MCP "
                "config; the admin's MCP servers connect to the analysis session"
            )
            # Safeguard: a CLI deny rule for every MCP tool. Verified with a
            # user-level --mcp-config only; unverified under a managed policy.
            cmd = [part for part in cmd if part != "--strict-mcp-config"]
            cmd += ["--disallowedTools", "mcp__*"]
            return _call_claude_cli_streaming(
                cmd, prompt, hard_cap=hard_cap, idle_cap=idle_cap, on_progress=on_progress
            )

    stdin = prompt
    if backend == "agy-cli":
        stdin = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"

    try:
        result = run(
            cmd,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=hard_cap,
        )
    except FileNotFoundError:
        shim_cmd = _resolve_windows_cli_shim(cmd)
        if shim_cmd is None:
            raise RuntimeError(
                f"`{cmd[0]}` not found in PATH. Install it or use a different backend "
                "with --model <litellm-model-name>."
            ) from None
        cmd = shim_cmd
        try:
            result = run(cmd, input=stdin, capture_output=True, text=True, timeout=hard_cap)
        except FileNotFoundError:
            raise RuntimeError(
                f"`{cmd[0]}` not found in PATH. Install it or use a different backend "
                "with --model <litellm-model-name>."
            ) from None
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"`{' '.join(cmd)}` did not respond within {hard_cap}s. "
            "Check network connectivity, raise HEADROOM_LEARN_CLI_TIMEOUT_SECS, "
            "or try a different backend with --model <litellm-model-name>."
        ) from None

    if result.returncode != 0:
        detail = _failure_detail(result.stderr, result.stdout, prompt=prompt)
        raise RuntimeError(f"`{' '.join(cmd)}` failed (exit {result.returncode}):\n{detail}")

    # Log stderr warnings even on success (auth refreshes, deprecation notices).
    if result.stderr and result.stderr.strip():
        logger.debug("CLI stderr (exit 0): %s", result.stderr[:_MAX_SNIPPET_LEN])

    output = result.stdout
    if backend == "agy-cli":
        output = _agy_result_text(output)

    try:
        return _strip_fenced_json(output)
    except json.JSONDecodeError as exc:
        stdout_snippet = _output_snippet(result.stdout or "")
        raise RuntimeError(
            f"`{' '.join(cmd)}` returned unparseable output. "
            f"Head and tail of the output:\n{stdout_snippet}"
        ) from exc


def _call_claude_cli_streaming(
    cmd: list[str],
    prompt: str,
    *,
    hard_cap: int,
    idle_cap: int,
    on_progress: typing.Callable[[str], None] | None = None,
) -> dict:
    """Run claude-cli with stream-json output and an idle-timeout watchdog.

    Each line of stdout is one JSON event from claude (system/assistant/user/
    result). Any line resets the idle deadline. The process is killed if no
    output arrives for *idle_cap* seconds, or if total elapsed exceeds
    *hard_cap* seconds. The final ``type:"result"`` event carries the assistant
    response, which is then parsed as JSON.

    Threads (rather than ``select``) drain stdout/stderr so the watchdog works
    on Windows too, where ``select`` does not support pipe handles.

    If *on_progress* is given, it is called (throttled to at most once per
    ``_PROGRESS_THROTTLE_SECS``) with a short phrase for non-terminal events,
    so a caller can surface liveness during the otherwise-silent analysis.
    """

    def _popen(cmd: list[str]) -> subprocess.Popen:
        return Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # line-buffered
        )

    try:
        proc = _popen(cmd)
    except FileNotFoundError:
        shim_cmd = _resolve_windows_cli_shim(cmd)
        if shim_cmd is None:
            raise RuntimeError(
                f"`{cmd[0]}` not found in PATH. Install it or use a different backend "
                "with --model <litellm-model-name>."
            ) from None
        cmd = shim_cmd
        try:
            proc = _popen(cmd)
        except FileNotFoundError:
            raise RuntimeError(
                f"`{cmd[0]}` not found in PATH. Install it or use a different backend "
                "with --model <litellm-model-name>."
            ) from None

    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    # A CLI can exit before reading its input (the enterprise MCP refusal does),
    # so the pipe may close mid-write. Like subprocess.communicate(), ignore that
    # (EPIPE, or EINVAL on Windows): its stderr and exit status below decide,
    # and a zero exit without the whole prompt is still a failure.
    input_incomplete = False
    try:
        proc.stdin.write(prompt)
    except OSError as exc:
        if not _pipe_closed(exc):
            raise
        input_incomplete = True
    finally:
        try:
            proc.stdin.close()
        except OSError as exc:
            if not _pipe_closed(exc):
                raise
            input_incomplete = True

    events: queue.Queue[tuple[str, str | None]] = queue.Queue()

    def _pump(stream: typing.IO[str], tag: str) -> None:
        try:
            for line in stream:
                events.put((tag, line))
        except Exception as exc:  # pragma: no cover — defensive
            logger.debug("stream pump (%s) errored: %s", tag, exc)
        finally:
            events.put((tag, None))  # EOF marker

    threading.Thread(target=_pump, args=(proc.stdout, "stdout"), daemon=True).start()
    threading.Thread(target=_pump, args=(proc.stderr, "stderr"), daemon=True).start()

    start = time.monotonic()
    last_activity = start
    last_progress_at = 0.0  # 0 so the first eligible event fires immediately
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    final_result: str | None = None
    eofs = 0

    def _kill(reason: str) -> None:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except (
            subprocess.TimeoutExpired
        ):  # pragma: no cover — defensive, kill normally returns fast
            pass
        logger.debug("claude-cli killed: %s", reason)

    while eofs < 2:
        elapsed = time.monotonic() - start
        if elapsed > hard_cap:
            _kill(f"hard cap {hard_cap}s exceeded")
            raise RuntimeError(
                f"`{' '.join(cmd)}` exceeded the {hard_cap}s hard cap. "
                "Raise HEADROOM_LEARN_CLI_TIMEOUT_SECS for slower networks or "
                "larger digests, or try a different backend with "
                "--model <litellm-model-name>."
            )
        idle_elapsed = time.monotonic() - last_activity
        if idle_elapsed > idle_cap:
            _kill(f"idle cap {idle_cap}s exceeded")
            raise RuntimeError(
                f"`{' '.join(cmd)}` produced no output for {idle_cap}s. "
                "Check network connectivity, raise "
                "HEADROOM_LEARN_CLI_IDLE_TIMEOUT_SECS, or try a different "
                "backend with --model <litellm-model-name>."
            )

        # Block up to 1s waiting for the next event, then re-check deadlines.
        try:
            tag, line = events.get(timeout=1.0)
        except queue.Empty:
            continue

        if line is None:
            eofs += 1
            continue
        last_activity = time.monotonic()
        if tag == "stdout":
            stdout_lines.append(line)
            event = _parse_stream_event(line)
            if event is not None:
                if event.get("type") == "result":
                    # Last result event wins if multiple are emitted.
                    result_text = event.get("result")
                    if isinstance(result_text, str):
                        final_result = result_text
                elif on_progress is not None:
                    now = time.monotonic()
                    detail = _progress_detail(event, now - start)
                    if detail is not None and now - last_progress_at >= _PROGRESS_THROTTLE_SECS:
                        last_progress_at = now
                        try:
                            on_progress(detail)
                        except Exception as exc:  # pragma: no cover — defensive, a UI
                            # callback must never abort a successful analysis.
                            logger.debug("on_progress callback failed: %s", exc)
        else:
            stderr_lines.append(line)

    proc.wait()

    stderr_blob = "".join(stderr_lines)
    if proc.returncode != 0:
        # `final_result` is preferred over the raw stdout tail: claude emits a
        # final `result` event even when the run fails, and its `result` field is
        # the human-readable reason ("API Error: ...", "Not logged in", usage
        # limits).
        detail = _failure_detail(
            stderr_blob, "".join(stdout_lines), result_text=final_result, prompt=prompt
        )
        # stderr only: stdout and the result text can echo session text.
        error = _EnterpriseMcpRefusal if _ENTERPRISE_MCP_REFUSAL in stderr_blob else RuntimeError
        raise error(f"`{' '.join(cmd)}` failed (exit {proc.returncode}):\n{detail}")

    if input_incomplete:
        # Any result it printed was not produced from the digest.
        raise RuntimeError(
            f"`{' '.join(cmd)}` exited 0 but closed its input before reading the whole "
            "analysis prompt, so its output is not an analysis of these sessions."
        )

    if stderr_blob.strip():
        logger.debug("CLI stderr (exit 0): %s", stderr_blob[:_MAX_SNIPPET_LEN])

    if final_result is None:
        stdout_snippet = _output_snippet("".join(stdout_lines))
        raise RuntimeError(
            f"`{' '.join(cmd)}` did not emit a final `result` event. "
            f"Head and tail of stdout:\n{stdout_snippet}"
        )

    try:
        return _strip_fenced_json(final_result)
    except json.JSONDecodeError as exc:
        snippet = _output_snippet(final_result)
        raise RuntimeError(
            f"`{' '.join(cmd)}` returned unparseable output. "
            f"Head and tail of the output:\n{snippet}"
        ) from exc


def _agy_result_text(stdout: str) -> str:
    """Return ``result.response`` from agy stream-json output, or "" if absent."""
    # Split on "\n" only: splitlines() also breaks on U+2028/U+2029, which JSON
    # allows unescaped inside strings, and would cut the result event apart.
    for line in reversed(stdout.split("\n")):
        event = _parse_stream_event(line)
        if event is not None and event.get("event") == "result":
            result = event.get("result")
            response = result.get("response") if isinstance(result, dict) else None
            return response if isinstance(response, str) else ""
    return ""


def _parse_stream_event(line: str) -> dict | None:
    """Parse one line of claude-cli stream-json output, returning None on junk."""
    line = line.strip()
    if not line:
        return None
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _progress_detail(event: dict, elapsed: float) -> str | None:
    """Map a claude-cli stream-json event to a short progress phrase.

    Returns None for event types with nothing progress-worthy to report — the
    terminal "result" event is handled by the caller before reaching here, and
    any other unrecognized type (including future ones) stays silent rather
    than guessed at.
    """
    event_type = event.get("type")
    if event_type == "system":
        # subtype "init" is the session start; anything else (e.g. an
        # API-retry notice) still deserves a heartbeat, just not "started".
        return "session started" if event.get("subtype") == "init" else f"retrying, {elapsed:.0f}s"
    if event_type in ("assistant", "stream_event"):
        return f"assistant responding, {elapsed:.0f}s"
    if event_type == "user":
        return f"tool running, {elapsed:.0f}s"
    return None


# The max_tokens learn always sent before it raised the budget for thinking
# models: what a model whose output limit is unknown still gets.
_UNLISTED_OUTPUT_LIMIT = 4096


def _max_output_tokens(model: str, wanted: int) -> int:
    """``wanted``, within the model's output limit.

    Older models (gpt-4-turbo: 4096) reject a larger ``max_tokens``. A name
    LiteLLM does not list (an Azure deployment, a Bedrock profile) may be one
    of them, so it gets the 4096 every model accepted before. ``provider/name``
    borrows the entry for ``name`` only when that entry is the same provider's:
    ``azure/chat-latest`` is a deployment alias, not OpenAI's ``chat-latest``.
    LiteLLM files some models under a provider subtype (``vertex_ai-language-models``,
    ``bedrock_converse``); those count as the same provider.
    """
    pin_litellm_cost_map_local()
    import litellm

    known = litellm.model_cost.get(model)
    provider, _, bare = model.partition("/")
    if known is None and bare:
        entry = litellm.model_cost.get(bare)
        listed = (entry or {}).get("litellm_provider") or ""
        if listed == provider or listed.startswith((f"{provider}-", f"{provider}_")):
            known = entry
    cap = (known or {}).get("max_output_tokens")
    limit = cap if isinstance(cap, int) and cap > 0 else _UNLISTED_OUTPUT_LIMIT
    return min(wanted, limit)


def _call_llm(
    digest: str, model: str, on_progress: typing.Callable[[str], None] | None = None
) -> dict:
    """Call LLM with the session digest and return parsed JSON.

    Uses LiteLLM for provider-agnostic access. The model string determines
    the provider: "claude-*" → Anthropic, "gpt-*" → OpenAI, "gemini/*" → Google, etc.
    For CLI-based models (ending in "-cli"), delegates to ``_call_cli_llm``.
    """
    from headroom.offline import guard_egress

    if _cli_backend(model) is not None:
        # The provider CLI sends the digest to its own API, so refuse before
        # spawning it rather than letting the subprocess reach the network.
        guard_egress(f"{model} provider CLI for headroom learn session analysis")
        return _call_cli_llm(digest, model, on_progress=on_progress)

    pin_litellm_cost_map_local()
    import litellm

    # Suppress LiteLLM's verbose logging
    litellm.suppress_debug_info = True

    # For Anthropic models, bypass ANTHROPIC_BASE_URL which may point to
    # the user's local headroom proxy
    api_base = None
    if model.startswith("claude"):
        api_base = "https://api.anthropic.com"

    guard_egress(f"{model} API for headroom learn session analysis", api_base)
    try:
        response = litellm.completion(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _USER_PROMPT_PREFIX + digest,
                },
            ],
            # Current models think before answering and count it against this
            # cap, so 4096 could leave the JSON cut off.
            max_tokens=_max_output_tokens(model, 16_000),
            api_base=api_base,
        )
    except litellm.NotFoundError as e:
        raise RuntimeError(
            f"model {model!r} was not found (retired, misspelled, or not on this endpoint?). "
            f"Choose another with --model or {_MODEL_ENV}. Provider said: {e}"
        ) from e

    # Extract text from response
    text = response.choices[0].message.content or ""
    return _strip_fenced_json(text)


# =============================================================================
# Response Parser — LLM JSON → Recommendation list
# =============================================================================


def _parse_llm_response(raw: dict) -> list[Recommendation]:
    """Convert LLM structured output into Recommendation objects."""
    recommendations: list[Recommendation] = []

    # `.get(key, [])` / `.get(key, "")` only fall back when the key is absent;
    # the model controls this JSON, so a present-but-null `*_file_rules` list or
    # a non-string `section`/`content` would crash the iteration / `.strip()`.
    # `_as_str` coerces any non-string (null, number, list, object) to "" so a
    # malformed field is treated like an absent one instead of raising.
    for rule in raw.get("context_file_rules") or []:
        if not isinstance(rule, dict):
            continue
        section = _as_str(rule.get("section")).strip()
        content = _as_str(rule.get("content")).strip()
        if not section or not content:
            continue
        recommendations.append(
            Recommendation(
                target=RecommendationTarget.CONTEXT_FILE,
                section=section,
                content=content,
                confidence=0.9,
                evidence_count=_safe_int(rule.get("evidence_count", 1)),
                estimated_tokens_saved=_safe_int(rule.get("estimated_tokens_saved", 0)),
                loop_refs=_loop_refs(rule.get("loop_refs")),
            )
        )

    for rule in raw.get("memory_file_rules") or []:
        if not isinstance(rule, dict):
            continue
        section = _as_str(rule.get("section")).strip()
        content = _as_str(rule.get("content")).strip()
        if not section or not content:
            continue
        recommendations.append(
            Recommendation(
                target=RecommendationTarget.MEMORY_FILE,
                section=section,
                content=content,
                confidence=0.7,
                evidence_count=_safe_int(rule.get("evidence_count", 1)),
                estimated_tokens_saved=_safe_int(rule.get("estimated_tokens_saved", 0)),
                loop_refs=_loop_refs(rule.get("loop_refs")),
            )
        )

    recommendations = _merge_same_section(recommendations)
    # Sort by estimated token savings
    recommendations.sort(key=lambda r: r.estimated_tokens_saved, reverse=True)

    return recommendations


def _merge_same_section(recommendations: list[Recommendation]) -> list[Recommendation]:
    """One recommendation per target and heading, in first-seen order.

    A merged entry stays at its heading's first index; an entry that could not be
    joined stays at its own index.

    The model sometimes splits a section into two entries with the same
    heading, which wrote that heading twice into the file. Their bodies are
    joined under it (see ``join_bodies``); evidence and savings add up. A body
    that cannot be joined without changing how the other renders stays a
    separate entry. Headings that differ in any way (``Environment``,
    ``environment``) stay separate sections, as the writer matches saved
    headings exactly.
    """
    result: list[Recommendation] = []
    # (target, heading) -> index in `result` of the entry later bodies join.
    first_at: dict[tuple[RecommendationTarget, str], int] = {}
    for rec in recommendations:
        key = (rec.target, rec.section)
        index = first_at.get(key)
        if index is None:
            first_at[key] = len(result)
            result.append(rec)
            continue
        first = result[index]
        saved = first.estimated_tokens_saved + rec.estimated_tokens_saved
        # The writer puts a savings line, which is paragraph text, before the body.
        content = join_bodies(first.content, rec.content, annotated=saved > 0)
        if content is None:
            # Kept in place: the savings sort is stable, so on a tie its position
            # decides which definition of a link label comes first in the file.
            result.append(rec)
            continue
        result[index] = replace(
            first,
            content=content,
            evidence_count=first.evidence_count + rec.evidence_count,
            estimated_tokens_saved=saved,
            loop_refs=first.loop_refs + rec.loop_refs,
        )
    return result


def _as_str(val: object) -> str:
    """Return ``val`` if it is a string, else ``""``.

    Fields like ``section``/``content`` come straight from model-controlled JSON,
    where a number/list/object is as possible as a string. Coercing a non-string
    to empty keeps ``.strip()`` from raising and lets the caller's emptiness check
    drop the malformed rule.
    """
    return val if isinstance(val, str) else ""


def _loop_refs(val: object) -> tuple[str, ...]:
    """The loop references of a rule; anything but a list of strings is none."""
    return tuple(v.strip() for v in val if isinstance(v, str)) if isinstance(val, list) else ()


def _safe_int(val: object) -> int:
    """Safely convert a value to int."""
    if isinstance(val, int):
        return val
    if isinstance(val, (float, str)):
        try:
            return int(val)
        except (ValueError, TypeError):
            return 0
    return 0
