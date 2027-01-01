"""Google Gemini CLI & Antigravity plugin for headroom learn.

Reads session logs from ~/.gemini/tmp/<project_hash>/chats/ (JSON and JSONL),
as well as Google Antigravity CLI and IDE brain transcripts (~/.gemini/antigravity-*/brain/).
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from .._shared import classify_error, is_error_content, normalize_tool_name
from ..base import ConversationScanner, LearnPlugin
from ..models import (
    ErrorCategory,
    ProjectInfo,
    SessionData,
    SessionEvent,
    ToolCall,
)
from ..writer import ContextWriter, GeminiWriter
from ._paths import path_exists

logger = logging.getLogger(__name__)

# Antigravity tool argument names -> the shared schema ToolCall.input_summary reads.
_ANTIGRAVITY_ARG_ALIASES = {
    "CommandLine": "command",
    "Cwd": "cwd",
    "AbsolutePath": "file_path",
    "DirectoryPath": "path",
}

# Workspace declarations in Antigravity user steps. The user's own text sits in
# <USER_REQUEST> (an unclosed one runs to the end) and is never a declaration.
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>[\s\S]*?(?:</USER_REQUEST>|\Z)")
# A mapping is a whole ``path -> name`` line, so prose that mentions a move is not one.
# The path may be wrapped in quotes, backticks or brackets.
_WORKSPACE_MAPPING_RE = re.compile(
    r"^[ \t]*(?:[-*][ \t]+)?([\"'`\[]?(?:[A-Za-z]:[\\/]|/)[^\r\n\t]*?)"
    r"[ \t]*->[ \t]*\S[^\r\n]*\r?$",
    re.MULTILINE,
)
_WORKSPACE_LINE_RE = re.compile(r"^[ \t]*Workspace:[ \t]*([^\r\n]+)", re.MULTILINE)
_PATH_WRAPPERS = {'"': '"', "'": "'", "`": "`", "[": "]"}


def _unwrap_declared_path(raw: str) -> str:
    """Drop one matched outer wrapper pair; a lone ``]`` or backtick is part of the name."""
    raw = raw.strip()
    if len(raw) > 1 and _PATH_WRAPPERS.get(raw[0]) == raw[-1]:
        return raw[1:-1]
    return raw


def _optional_id(part: dict) -> str | None:
    """Return a call/response ID, treating malformed (non-string) IDs as missing."""
    value = part.get("id")
    return value if isinstance(value, str) else None


class GeminiPlugin(LearnPlugin, ConversationScanner):
    """Reads Google Gemini CLI & Antigravity session logs from ~/.gemini/.

    Supports:
    - Gemini CLI sessions in ~/.gemini/tmp/<project>/chats/ (JSON and JSONL).
    - Antigravity CLI & IDE transcripts in ~/.gemini/antigravity-*/brain/.
    """

    def __init__(self, gemini_dir: Path | None = None):
        self.gemini_dir = gemini_dir or Path.home() / ".gemini"
        self.tmp_dir = self.gemini_dir / "tmp"
        self.antigravity_cli_dir = self.gemini_dir / "antigravity-cli"
        self.antigravity_ide_dir = self.gemini_dir / "antigravity-ide"

    # --- LearnPlugin identity ---

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def display_name(self) -> str:
        return "Google Gemini / Antigravity"

    @property
    def description(self) -> str:
        return "Google Gemini CLI & Antigravity (~/.gemini/)"

    def detect(self) -> bool:
        if self.tmp_dir.exists() and (
            any(self.tmp_dir.rglob("session-*.json")) or any(self.tmp_dir.rglob("session-*.jsonl"))
        ):
            return True
        for agy_dir in (self.antigravity_cli_dir, self.antigravity_ide_dir):
            brain_dir = agy_dir / "brain"
            if brain_dir.exists() and any(brain_dir.rglob("transcript.jsonl")):
                return True
        return False

    def create_writer(self) -> ContextWriter:
        return GeminiWriter()

    # --- ConversationScanner interface ---

    def discover_projects(self) -> list[ProjectInfo]:
        """Discover all projects with Gemini or Antigravity session data."""
        discovered: dict[Path, dict] = {}
        unmapped_projects: list[ProjectInfo] = []

        # 1. Legacy Gemini CLI projects (~/.gemini/tmp/<project>/chats/)
        if self.tmp_dir.exists():
            for project_dir in sorted(self.tmp_dir.iterdir()):
                if not project_dir.is_dir():
                    continue

                chats_dir = project_dir / "chats"
                if not chats_dir.exists():
                    continue

                session_files = list(chats_dir.glob("session-*.json")) + list(
                    chats_dir.glob("session-*.jsonl")
                )
                if not session_files:
                    continue

                project_path = self._detect_project_path(session_files[0])
                if project_path:
                    entry = discovered.setdefault(
                        project_path,
                        {
                            "name": project_path.name,
                            "project_path": project_path,
                            "data_paths": [],
                        },
                    )
                    if chats_dir not in entry["data_paths"]:
                        entry["data_paths"].append(chats_dir)
                else:
                    unmapped_projects.append(
                        ProjectInfo(
                            name=project_dir.name,
                            project_path=Path.cwd(),
                            data_path=chats_dir,
                            context_file=None,
                            memory_file=None,
                        )
                    )

        # 2. Antigravity CLI and IDE projects (~/.gemini/antigravity-*/brain/)
        unmapped_transcripts: list[Path] = []
        for agy_dir in (self.antigravity_cli_dir, self.antigravity_ide_dir):
            brain_dir = agy_dir / "brain"
            if not brain_dir.exists():
                continue

            transcripts = sorted(brain_dir.rglob("transcript.jsonl"))
            if not transcripts:
                continue

            for tf in transcripts:
                detected_path = self._detect_antigravity_project_path(tf)
                if detected_path:
                    entry = discovered.setdefault(
                        detected_path,
                        {
                            "name": detected_path.name,
                            "project_path": detected_path,
                            "data_paths": [],
                        },
                    )
                    entry["antigravity"] = True
                    # Record the transcript itself so scan_project() need not
                    # re-detect every transcript in brain/ for each project.
                    entry["data_paths"].append(tf)
                else:
                    unmapped_transcripts.append(tf)

        projects: list[ProjectInfo] = []
        for proj_path, info in discovered.items():
            context_file = None
            if path_exists(proj_path):
                candidate_gemini = proj_path / "GEMINI.md"
                candidate_agents = proj_path / "AGENTS.md"
                if path_exists(candidate_gemini):
                    context_file = candidate_gemini
                elif info.get("antigravity") and path_exists(candidate_agents):
                    # Only Antigravity falls back to AGENTS.md; a Gemini CLI
                    # project keeps GEMINI.md as its default context file.
                    context_file = candidate_agents

            data_paths = info["data_paths"]
            projects.append(
                ProjectInfo(
                    name=info["name"],
                    project_path=proj_path,
                    data_path=data_paths[0] if data_paths else proj_path,
                    context_file=context_file,
                    memory_file=None,
                    extra_data_paths=data_paths[1:],
                )
            )

        projects.extend(unmapped_projects)

        # Conversations with no detectable workspace learn into the global
        # ~/.gemini/GEMINI.md instead of being guessed into some project.
        if unmapped_transcripts:
            global_context = self.gemini_dir / "GEMINI.md"
            projects.append(
                ProjectInfo(
                    name="antigravity (no workspace)",
                    project_path=self.gemini_dir,
                    data_path=unmapped_transcripts[0],
                    context_file=global_context if path_exists(global_context) else None,
                    memory_file=None,
                    extra_data_paths=unmapped_transcripts[1:],
                )
            )
        return projects

    def scan_project(
        self, project: ProjectInfo, max_workers: int = 1, include_subagents: bool = True
    ) -> list[SessionData]:
        """Scan all session files for a project (Gemini CLI and/or Antigravity)."""
        paths = [project.data_path, *project.extra_data_paths]
        scan_items: list[tuple[Path, Callable[[Path], SessionData | None]]] = []
        seen_files: set[Path] = set()

        for p in paths:
            if not p.exists():
                continue

            # 1. Gemini CLI sessions
            if p.is_file() and p.name.startswith("session-") and p.suffix in (".json", ".jsonl"):
                if p not in seen_files:
                    seen_files.add(p)
                    scan_items.append((p, self._scan_session))
            elif p.is_dir() and (
                p.name == "chats" or any(p.glob("session-*.json")) or any(p.glob("session-*.jsonl"))
            ):
                gemini_files = sorted(p.glob("session-*.json")) + sorted(p.glob("session-*.jsonl"))
                for gf in gemini_files:
                    if gf not in seen_files:
                        seen_files.add(gf)
                        scan_items.append((gf, self._scan_session))

            # 2. Antigravity transcripts. Discovery lists each transcript under
            # the one project it maps to, so a listed file is taken as is.
            if p.is_file() and p.name == "transcript.jsonl":
                if p not in seen_files:
                    seen_files.add(p)
                    scan_items.append((p, self._scan_antigravity_transcript))
            elif p.is_dir():
                transcripts = sorted(p.rglob("transcript.jsonl"))
                for tf in transcripts:
                    if tf not in seen_files:
                        if self._detect_antigravity_project_path(tf) == project.project_path:
                            seen_files.add(tf)
                            scan_items.append((tf, self._scan_antigravity_transcript))

        if not scan_items:
            return []

        def _run_scanner(
            item: tuple[Path, Callable[[Path], SessionData | None]],
        ) -> SessionData | None:
            fpath, fn = item
            return fn(fpath)

        if max_workers <= 1 or len(scan_items) <= 1:
            return [s for item in scan_items if (s := _run_scanner(item)) and s.tool_calls]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        sessions: list[SessionData] = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_run_scanner, item): item for item in scan_items}
            for future in as_completed(futures):
                session = future.result()
                if session and session.tool_calls:
                    sessions.append(session)
        return sessions

    @staticmethod
    def _detect_antigravity_project_path(transcript_path: Path) -> Path | None:
        """Extract the workspace an Antigravity transcript belongs to.

        A workspace declared in a user step (a whole ``path -> name`` line,
        as in an ``Active workspaces:`` block, else a ``Workspace:`` line) wins;
        otherwise the most frequent command ``Cwd`` does. Text the user typed
        is never a declaration. Search and listing targets are not workspaces,
        and tool output is never parsed for paths: it routinely echoes
        unrelated ``Workspace:`` or ``path ->`` text (git output, file bodies).
        Directories inside Antigravity's own data dir (per-conversation
        scratch folders) are never a project.
        """
        brain_dir = next((p for p in transcript_path.parents if p.name == "brain"), None)
        app_dir = brain_dir.parent if brain_dir else None

        def is_workspace(p: Path) -> bool:
            # A relative path would resolve against the directory learn runs in.
            if not p.is_absolute() or (app_dir is not None and p.is_relative_to(app_dir)):
                return False
            return path_exists(p) and p.is_dir()

        cwd_counts: Counter[Path] = Counter()
        try:
            with open(transcript_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        step = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if not isinstance(step, dict):
                        continue

                    content = step.get("content")
                    if isinstance(content, str) and (
                        step.get("type") == "USER_INPUT"
                        or step.get("source") in ("USER_EXPLICIT", "USER_SYSTEM")
                    ):
                        text = _USER_REQUEST_RE.sub("", content)
                        mappings = _WORKSPACE_MAPPING_RE.findall(text)
                        declared = _WORKSPACE_LINE_RE.search(text)
                        for raw in [*mappings, *([declared.group(1)] if declared else [])]:
                            p = Path(_unwrap_declared_path(raw))
                            if is_workspace(p):
                                return p

                    tool_calls = step.get("tool_calls")
                    if isinstance(tool_calls, list):
                        for tc in tool_calls:
                            if not isinstance(tc, dict):
                                continue
                            args = tc.get("args")
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except json.JSONDecodeError:
                                    args = {}
                            if isinstance(args, dict):
                                cwd = args.get("Cwd")
                                if isinstance(cwd, str) and cwd.strip():
                                    cwd_counts[Path(cwd.strip().strip("\"'"))] += 1
        except (OSError, UnicodeDecodeError):
            pass

        return next((cwd for cwd, _ in cwd_counts.most_common() if is_workspace(cwd)), None)

    @staticmethod
    def _extract_antigravity_identity(transcript_path: Path) -> str:
        """Derive a stable session identity from the conversation and source."""
        parts = transcript_path.parts
        source = ""
        conv_id = ""

        if "brain" in parts:
            b_idx = parts.index("brain")
            if b_idx > 0:
                source = parts[b_idx - 1]
            if b_idx + 1 < len(parts):
                conv_id = parts[b_idx + 1]

        if not conv_id:
            cur = transcript_path.parent
            if cur.name == "logs":
                cur = cur.parent
            if cur.name == ".system_generated":
                cur = cur.parent
            conv_id = cur.name if cur.name else transcript_path.stem

        if source and conv_id:
            return f"{source}_{conv_id}"
        return conv_id or transcript_path.stem

    def _scan_antigravity_transcript(self, transcript_path: Path) -> SessionData | None:
        """Parse an Antigravity transcript.jsonl file into SessionData."""
        tool_calls: list[ToolCall] = []
        events: list[SessionEvent] = []
        session_id = self._extract_antigravity_identity(transcript_path)
        session_timestamp: datetime | None = None

        steps: list = []
        try:
            with open(transcript_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        steps.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except (OSError, UnicodeDecodeError) as e:
            logger.debug("Failed to read Antigravity transcript %s: %s", transcript_path, e)
            return None

        if not steps:
            return None

        msg_idx = 0
        pending_tool_calls: list[ToolCall] = []

        for step in steps:
            if not isinstance(step, dict):
                continue

            step_type = step.get("type", "")
            source = step.get("source", "")
            content = step.get("content", "")
            created_at = step.get("created_at")

            if session_timestamp is None and isinstance(created_at, str):
                try:
                    session_timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                except ValueError:
                    pass

            # User input
            if step_type == "USER_INPUT" or source in ("USER_EXPLICIT", "USER_SYSTEM"):
                if isinstance(content, str) and content.strip():
                    m = re.search(r"<USER_REQUEST>\s*([\s\S]*?)\s*</USER_REQUEST>", content)
                    user_text = m.group(1).strip() if m else content.strip()
                    events.append(
                        SessionEvent(
                            type="user_message",
                            msg_index=msg_idx,
                            text=user_text,
                            timestamp=created_at,
                        )
                    )
                    msg_idx += 1

            # Model tool calls
            elif step.get("tool_calls"):
                # Each planner step's results follow it directly, so calls
                # still pending here were interrupted and never got a result.
                pending_tool_calls.clear()
                tcs = step.get("tool_calls")
                if isinstance(tcs, list):
                    for tc_item in tcs:
                        if not isinstance(tc_item, dict):
                            continue
                        raw_name = str(tc_item.get("name", "unknown"))
                        tool_name = normalize_tool_name(raw_name)
                        call_id = str(tc_item.get("id") or f"ag_{session_id}_{len(tool_calls)}")
                        raw_args = tc_item.get("args") or {}
                        if isinstance(raw_args, str):
                            try:
                                raw_args = json.loads(raw_args)
                            except json.JSONDecodeError:
                                raw_args = {"raw": raw_args}
                        elif not isinstance(raw_args, dict):
                            raw_args = {}
                        if isinstance(raw_args, dict):
                            for agy_key, shared_key in _ANTIGRAVITY_ARG_ALIASES.items():
                                if agy_key in raw_args:
                                    raw_args.setdefault(shared_key, raw_args[agy_key])

                        tc = ToolCall(
                            name=tool_name,
                            tool_call_id=call_id,
                            input_data=raw_args,
                            output="",
                            is_error=False,
                            error_category=ErrorCategory.UNKNOWN,
                            msg_index=msg_idx,
                        )
                        pending_tool_calls.append(tc)
                        tool_calls.append(tc)
                        events.append(
                            SessionEvent(
                                type="tool_call",
                                msg_index=msg_idx,
                                timestamp=created_at,
                                tool_call=tc,
                            )
                        )
                        msg_idx += 1

            # Output / error matching. Only model-sourced execution steps carry
            # tool output; planner commentary, system notices and API errors
            # must not consume a pending call.
            elif pending_tool_calls and source == "MODEL" and step_type != "PLANNER_RESPONSE":
                status = step.get("status", "")
                is_err = status == "ERROR"
                tc = pending_tool_calls.pop(0)
                if isinstance(content, str):
                    tc.output = content
                    tc.output_bytes = len(content.encode("utf-8", errors="replace"))
                    # Only shell output can carry a failure the status does not
                    # report; file contents may legitimately contain error text.
                    if tc.name.lower() in ("bash", "shell") and is_error_content(content):
                        is_err = True
                if is_err:
                    tc.is_error = True
                    tc.error_category = classify_error(tc.output or "")

        return SessionData(
            session_id=session_id,
            tool_calls=tool_calls,
            events=events,
            timestamp=session_timestamp,
        )

    def _scan_session(self, session_path: Path) -> SessionData | None:
        """Parse a single Gemini session file (JSON or JSONL)."""
        if session_path.suffix == ".jsonl":
            return self._scan_jsonl_session(session_path)
        return self._scan_json_session(session_path)

    def _scan_json_session(self, json_path: Path) -> SessionData | None:
        """Parse a Gemini JSON session file."""
        try:
            with open(json_path, encoding="utf-8", errors="replace") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.debug("Failed to read Gemini session %s: %s", json_path, e)
            return None

        session_id = json_path.stem

        if isinstance(data, list):
            messages = data
        elif isinstance(data, dict):
            messages = data.get("messages", data.get("history", data.get("contents", []))) or []
            session_id = str(data.get("id", data.get("session_id", session_id)))
        else:
            return None

        return self._parse_messages(session_id, messages)

    def _scan_jsonl_session(self, jsonl_path: Path) -> SessionData | None:
        """Parse a Gemini JSONL session file."""
        session_id = jsonl_path.stem
        messages: list[dict] = []

        try:
            with open(jsonl_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    entry_type = entry.get("type", "")

                    if entry_type == "session_metadata":
                        session_id = entry.get("id", entry.get("session_id", session_id))
                        continue

                    role = entry.get("role", "")
                    if not role:
                        if entry_type in ("user", "gemini", "model"):
                            role = "model" if entry_type == "gemini" else entry_type
                        else:
                            continue

                    parts = entry.get("parts", [])
                    if parts:
                        messages.append({"role": role, "parts": parts})

        except (OSError, UnicodeDecodeError) as e:
            logger.debug("Failed to read Gemini session %s: %s", jsonl_path, e)
            return None

        return self._parse_messages(session_id, messages)

    def _parse_messages(self, session_id: str, messages: list) -> SessionData | None:
        """Parse Gemini API format messages into normalized SessionData."""
        # name -> pending calls as (provider id, normalized name, args, msg index, ordinal)
        tool_calls_pending: dict[str, list[tuple[str | None, str, dict, int, int]]] = {}
        # name -> msg index of the latest model turn that called it
        last_call_msg: dict[str, int] = {}
        # (msg index, name) -> calls seen so far, to keep same-turn call ids distinct
        call_ordinals: dict[tuple[int, str], int] = {}
        tool_calls: list[ToolCall] = []
        events: list[SessionEvent] = []
        msg_index = 0
        total_input_tokens = 0
        total_output_tokens = 0

        for msg in messages:
            if not isinstance(msg, dict):
                continue

            msg_index += 1
            role = msg.get("role", "")
            parts = msg.get("parts", [])

            usage = msg.get("usageMetadata", msg.get("usage", {}))
            if isinstance(usage, dict):
                # Gemini's promptTokenCount is the FULL input token count and
                # cachedContentTokenCount is the cached SUBSET of it, so adding
                # both double-counts the cached input. Likewise totalTokenCount
                # == promptTokenCount + candidatesTokenCount, so
                # (totalTokenCount - promptTokenCount) is just candidatesTokenCount
                # again — adding it on top double-counts the output. Count the
                # prompt as input and the candidates as output, once each.
                total_input_tokens += usage.get("promptTokenCount", 0)
                total_output_tokens += usage.get("candidatesTokenCount", 0)

            if not isinstance(parts, list):
                continue

            # Calls answered by ID somewhere in this message are reserved for that
            # exact match, so an earlier ID-less response can't take them by FIFO.
            reserved_ids = {
                (part["functionResponse"].get("name", ""), _optional_id(part["functionResponse"]))
                for part in parts
                if isinstance(part, dict)
                and isinstance(part.get("functionResponse"), dict)
                and _optional_id(part["functionResponse"]) is not None
            }

            for part in parts:
                if not isinstance(part, dict):
                    continue

                if role == "user" and "text" in part:
                    text = part["text"]
                    if isinstance(text, str) and text.strip():
                        events.append(
                            SessionEvent(
                                type="user_message",
                                msg_index=msg_index,
                                text=text[:500],
                            )
                        )

                if "functionCall" in part:
                    fc = part["functionCall"]
                    if isinstance(fc, dict):
                        name = fc.get("name", "")
                        args = fc.get("args", {})
                        if not isinstance(args, dict):
                            args = {}
                        normalized_name = normalize_tool_name(name)
                        if name:
                            ordinal = call_ordinals.get((msg_index, name), 0)
                            call_ordinals[(msg_index, name)] = ordinal + 1
                            last_call_msg[name] = msg_index
                            tool_calls_pending.setdefault(name, []).append(
                                (_optional_id(fc), normalized_name, args, msg_index, ordinal)
                            )

                if "functionResponse" in part:
                    fr = part["functionResponse"]
                    if isinstance(fr, dict):
                        name = fr.get("name", "")
                        response = fr.get("response", {})

                        if isinstance(response, dict):
                            result_content = response.get("output", response.get("result", ""))
                            if not isinstance(result_content, str):
                                result_content = json.dumps(response)
                        elif isinstance(response, str):
                            result_content = response
                        else:
                            result_content = str(response)

                        pending = tool_calls_pending.get(name, [])
                        response_id = _optional_id(fr)
                        # Prefer an exact ID match; use FIFO only when either side lacks an ID.
                        match_idx = next(
                            (
                                i
                                for i, (call_id, *_) in enumerate(pending)
                                if response_id is not None and call_id == response_id
                            ),
                            None,
                        )
                        if match_idx is None:
                            # FIFO only within the latest turn that called this tool, so an
                            # unanswered call from an earlier turn can't take a later result.
                            match_idx = next(
                                (
                                    i
                                    for i, (call_id, _, _, idx, _) in enumerate(pending)
                                    if idx == last_call_msg.get(name)
                                    and (response_id is None or call_id is None)
                                    and (call_id is None or (name, call_id) not in reserved_ids)
                                ),
                                None,
                            )
                        ordinal = 0
                        if match_idx is not None:
                            _, normalized_name, args, call_idx, ordinal = pending.pop(match_idx)
                        else:
                            normalized_name = normalize_tool_name(name)
                            args = {}
                            call_idx = msg_index

                        call_id = f"{session_id}_{call_idx}_{name}"
                        if ordinal:
                            # Same-name calls in one turn need distinct ids, or loop
                            # detection drops them as replays.
                            call_id = f"{call_id}_{ordinal}"
                        is_err = is_error_content(result_content)
                        error_cat = (
                            classify_error(result_content) if is_err else ErrorCategory.UNKNOWN
                        )

                        tc = ToolCall(
                            name=normalized_name,
                            tool_call_id=call_id,
                            input_data=args,
                            output=result_content,
                            is_error=is_err,
                            error_category=error_cat,
                            msg_index=msg_index,
                            output_bytes=len(result_content.encode("utf-8")),
                        )
                        tool_calls.append(tc)
                        events.append(
                            SessionEvent(
                                type="tool_call",
                                msg_index=msg_index,
                                tool_call=tc,
                            )
                        )

        events.sort(key=lambda e: e.msg_index)

        return SessionData(
            session_id=session_id,
            tool_calls=tool_calls,
            events=events,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
        )

    def _detect_project_path(self, session_path: Path) -> Path | None:
        """Try to detect the project path from a session file (JSON or JSONL)."""
        # A `.jsonl` session is a stream of one JSON object per line, so
        # `json.load` on the whole file raises JSONDecodeError on the second
        # line and detection silently fell back to cwd — writing the learned
        # insights to the wrong project and missing its GEMINI.md. Read JSONL
        # line-by-line like the sibling `_scan_jsonl_session` (and the Claude
        # plugin's `_project_path_from_session_cwd`) do.
        if session_path.suffix == ".jsonl":
            return self._detect_project_path_jsonl(session_path)

        try:
            with open(session_path, encoding="utf-8", errors="replace") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

        if isinstance(data, dict):
            return self._project_path_from_entry(data)

        return None

    def _detect_project_path_jsonl(self, session_path: Path) -> Path | None:
        try:
            with open(session_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(entry, dict):
                        continue
                    found = self._project_path_from_entry(entry)
                    if found is not None:
                        return found
        except (OSError, UnicodeDecodeError):
            return None
        return None

    @staticmethod
    def _project_path_from_entry(entry: dict) -> Path | None:
        project_path = entry.get("projectPath", entry.get("project_path", ""))
        if project_path and path_exists(Path(project_path)):
            return Path(project_path)
        cwd = entry.get("cwd", entry.get("workingDirectory", ""))
        if cwd and path_exists(Path(cwd)):
            return Path(cwd)
        return None


# Module-level instance for auto-discovery by the plugin registry
plugin = GeminiPlugin()
