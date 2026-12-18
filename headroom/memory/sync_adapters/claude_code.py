"""Claude Code memory sync adapter.

Reads/writes Claude Code's native memory format:
    ~/.claude/projects/<sanitized-path>/memory/
        MEMORY.md          — index file (first 200 lines always in context)
        user_role.md       — individual memory files with YAML frontmatter
        project_codename.md
        ...

Each .md file has:
    ---
    name: <title>
    description: <one-line summary>
    type: <user|project|reference|feedback>
    headroom_id: <uuid>          (added by sync for cross-reference)
    source_agent: <agent name>   (added by sync for lineage)
    ---
    <body content>
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any

from headroom.learn._shared import claude_config_dir
from headroom.memory.sync import AgentMemory, AgentMemoryAdapter

_JSON_FRONTMATTER_MARKER = "# headroom-frontmatter: json-v1"

# Records which working directory Headroom last synced a Claude project folder for.
PROJECT_IDENTITY_FILE = ".headroom-project"

logger = logging.getLogger("headroom.memory.sync")


def _sanitize_for_filename(text: str) -> str:
    """Convert text to a safe filename slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower().strip())
    slug = slug.strip("_")[:50]
    return slug or "memory"


def encode_claude_project_path(project_path: Path | str) -> str:
    """Encode a project path the way Claude Code names project directories.

    Claude Code replaces every character that is not an ASCII letter or digit
    with ``-``, so ``C:\\Users\\me\\repo`` becomes ``C--Users-me-repo`` and
    ``/home/me/my_app.v2`` becomes ``-home-me-my-app-v2``.
    """
    return re.sub(r"[^a-zA-Z0-9]", "-", str(project_path))


def _normalize_project_path(path: Path | str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(os.path.expanduser(str(path)))))


def _list_files(directory: Path, suffix: str) -> list[Path]:
    """Files in ``directory`` whose name ends in ``suffix`` in any letter case; none if it
    does not exist.

    The case-insensitive match covers every file a ``glob`` could return on any platform
    (Windows matches ``Release.MD`` for ``*.md``), so the ownership evidence is never
    narrower than what the reader imports. Unlike ``Path.glob``, a directory that exists
    but cannot be listed raises ``OSError``: its contents, and so its owner, are unknown.
    """
    suffix = suffix.lower()
    try:
        with os.scandir(directory) as entries:
            return sorted(Path(e.path) for e in entries if e.name.lower().endswith(suffix))
    except FileNotFoundError:
        return []


def _session_project_paths(project_dir: Path) -> tuple[set[str], list[Path]]:
    """Working directory each Claude Code session in the folder started in, and the
    session files that could not be read (their owner is unknown). Raises ``OSError``
    when the folder cannot be listed."""
    paths: set[str] = set()
    unreadable: list[Path] = []
    for jsonl_path in _list_files(project_dir, ".jsonl"):
        try:
            with open(jsonl_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if '"cwd"' not in line:
                        continue
                    try:
                        cwd = json.loads(line).get("cwd")
                    except (json.JSONDecodeError, AttributeError):
                        continue
                    if isinstance(cwd, str) and cwd:
                        paths.add(cwd)
                        break
        except FileNotFoundError:
            continue
        except OSError:
            unreadable.append(jsonl_path)
    return paths, unreadable


# Lines only Headroom writes into MEMORY.md, each on a line of its own: the start of the block
# the memory writer manages (headroom.memory.writers.base) and the heading of the index this
# adapter keeps (_update_memory_md_index).
_WRITER_BLOCK_START = "<!-- headroom:memory:start -->"
_ADAPTER_INDEX_HEADING = "## Headroom Shared Memory"


def _markdown_lines_outside_code(text: str) -> list[str]:
    """Stripped lines of Markdown ``text`` that are not inside a fenced (``` or ~~~) or an
    indented code block, so a note that quotes Headroom's markers as an example is not taken
    for Headroom's own output."""
    out: list[str] = []
    fence: str | None = None
    in_indented = False
    previous_blank = True
    for line in text.splitlines():
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        code_indent = indent >= 4 or line.startswith("\t")
        if fence is not None:
            if indent < 4 and stripped.startswith(fence) and not stripped[len(fence) :].strip():
                fence = None
            continue
        if in_indented:
            if not stripped or code_indent:
                continue
            in_indented = False
        if indent < 4 and stripped[:3] in ("```", "~~~"):
            marker = stripped[0]
            fence = stripped[: len(stripped) - len(stripped.lstrip(marker))]
            previous_blank = False
            continue
        if stripped and code_indent and previous_blank:
            in_indented = True
            continue
        out.append(stripped)
        previous_blank = not stripped
    return out


def _is_headroom_export(path: Path, text: str) -> bool:
    """Whether a memory file was written by Headroom: a note synced by this adapter (it
    carries a ``headroom_id``), a writer topic file (``headroom_<category>.md`` whose
    frontmatter the writer generated), or a ``MEMORY.md`` holding the writer's block or this
    adapter's index on lines of their own. A Claude note that merely mentions these strings,
    or is named like a topic, is not."""
    fields, _ = _parse_frontmatter(text)
    if fields.get("headroom_id"):
        return True
    name = path.name.lower()
    if name == "memory.md":
        lines = set(_markdown_lines_outside_code(text))
        return _WRITER_BLOCK_START in lines or _ADAPTER_INDEX_HEADING in lines
    if name.startswith("headroom_") and name.endswith(".md"):
        category = path.name[len("headroom_") : -len(".md")]
        return fields.get("name") == f"headroom-{category}" and fields.get(
            "description", ""
        ).startswith("Headroom-learned ")
    return False


def claude_project_conflict(project_path: Path | str, memory_dir: Path) -> str | None:
    """Why ``memory_dir`` may belong to another project, or None when it is safe to use.

    Claude Code folds every non-alphanumeric character to ``-``, so sibling
    checkouts such as ``my-app`` and ``my_app`` share one project folder. The
    folder's owners are the directories its sessions started in plus the
    project Headroom recorded there. Any owner that is neither this project
    nor a directory inside it makes the mapping shared or ambiguous. A folder
    that already holds memory files but records no owner (written before
    ownership was recorded) is ambiguous too; an empty folder is free to claim.
    """
    mine = _normalize_project_path(project_path)
    try:
        owners, unreadable = _session_project_paths(memory_dir.parent)
        memory_files = _list_files(memory_dir, ".md")
    except OSError as exc:
        return f"cannot list {exc.filename or memory_dir.parent}, so the folder's owner is unknown"
    if unreadable:
        return f"cannot read Claude session {unreadable[0]}, so the folder's owner is unknown"
    marker = memory_dir / PROJECT_IDENTITY_FILE
    try:
        raw: bytes | None = marker.read_bytes()
    except FileNotFoundError:
        raw = None
    except OSError as exc:
        return f"cannot read the owner record {marker} ({exc.strerror or exc})"
    if raw is None:
        # Files an earlier Headroom exported say nothing about the project they were exported
        # for, and a session naming this project does not show they came from it: the sibling
        # that exported them may never have opened Claude.
        for note in memory_files:
            try:
                text = note.read_text(encoding="utf-8", errors="replace")
            except FileNotFoundError:
                continue
            except OSError as exc:
                return (
                    f"cannot read {note} ({exc.strerror or exc}), so the folder's owner is unknown"
                )
            if _is_headroom_export(note, text):
                return (
                    f"{memory_dir} holds notes exported by an earlier Headroom but records no owning "
                    f"project; if they belong to {project_path}, write that path and a newline to {marker}"
                )
    else:
        # The record is only ever published whole (see acquire_claude_project) and ends with a
        # newline; anything else was not written by it. Only that newline is dropped: a path may
        # end in spaces.
        try:
            recorded = raw.decode("utf-8")
        except UnicodeDecodeError:
            recorded = ""
        if not recorded.endswith("\n") or recorded == "\n":
            return f"{marker} is not a complete owner record; delete it to let a project claim the folder"
        owners.add(recorded[:-1])
    others = sorted(
        o
        for o in owners
        if (n := _normalize_project_path(o)) != mine and not n.startswith(mine + os.sep)
    )
    if others:
        return f"{memory_dir.parent} is also used by {', '.join(others)}"
    if not owners and memory_files:
        return f"{memory_dir} holds memory files but records no owning project"
    return None


def acquire_claude_project(project_path: Path | str, memory_dir: Path) -> str | None:
    """Claim ``memory_dir`` for ``project_path`` before writing; the conflict if it is not ours.

    The owner record is written whole to a private file and published with
    ``os.link``, which fails when the record already exists: of two checkouts
    claiming an empty folder at once only one wins, and an interrupted claim
    leaves no partial record behind. The check runs again after the attempt,
    so the loser sees the winner's record and must not write. Every automatic
    write needs that durable record: on a volume without hard links nothing
    can be published, so the folder is skipped.
    """
    conflict = claude_project_conflict(project_path, memory_dir)
    if conflict:
        return conflict
    memory_dir.mkdir(parents=True, exist_ok=True)
    marker = memory_dir / PROJECT_IDENTITY_FILE
    if not marker.exists():
        record = (str(Path(os.path.abspath(os.path.expanduser(str(project_path))))) + "\n").encode()
        tmp = memory_dir / f"{PROJECT_IDENTITY_FILE}.{os.getpid()}.{uuid.uuid4().hex}"
        try:
            tmp.write_bytes(record)
            try:
                os.link(tmp, marker)
            except FileExistsError:
                pass
            except OSError as exc:
                return f"cannot record ownership of {memory_dir} on this volume ({exc.strerror or exc})"
        finally:
            tmp.unlink(missing_ok=True)
    return claude_project_conflict(project_path, memory_dir)


def _parse_frontmatter(content: str) -> tuple[dict[str, str], str]:
    """Parse YAML frontmatter from a markdown file.

    Returns (frontmatter_dict, body).
    """
    # Delimiters occupy their own lines. A name/description can legitimately
    # contain "---"; treating that substring as the end corrupts the body and
    # its content hash on the next import.
    match = re.match(
        r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|\Z)", content, re.DOTALL | re.MULTILINE
    )
    if match is None:
        return {}, content

    fm_text = match.group(1).strip()
    body = content[match.end() :].strip()
    encoded_strings = _JSON_FRONTMATTER_MARKER in (line.strip() for line in fm_text.split("\n"))

    fm: dict[str, str] = {}
    for line in fm_text.split("\n"):
        if line.strip() == _JSON_FRONTMATTER_MARKER:
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            value = value.strip()
            # Only marked exports encode escapes. Older files may contain
            # literal quoted paths such as "C:\temp\notes".
            if encoded_strings and value.startswith('"'):
                try:
                    decoded = json.loads(value)
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(decoded, str):
                        fm[key.strip()] = decoded
                        continue
            fm[key.strip()] = value.strip().strip('"').strip("'")

    return fm, body


def _build_frontmatter(fields: dict[str, Any]) -> str:
    """Build YAML frontmatter block."""
    lines = ["---", _JSON_FRONTMATTER_MARKER]
    for key, value in fields.items():
        if value:
            value = str(value)
            # Keep ordinary identifiers byte-stable. Everything else is a JSON
            # string literal (also valid YAML), so ': ', comments, dates and
            # booleans cannot change a native agent's interpretation.
            plain_identifier = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", value)
            if not plain_identifier or value.lower() in {
                "null",
                "true",
                "false",
                "yes",
                "no",
                "on",
                "off",
                "y",
                "n",
            }:
                value = json.dumps(value, ensure_ascii=False)
                # Escape characters forbidden or normalized by YAML readers.
                value = "".join(
                    f"\\u{ord(char):04x}"
                    if 0x7F <= ord(char) <= 0x9F
                    or 0xD800 <= ord(char) <= 0xDFFF
                    or char in "\u2028\u2029\ufffe\uffff"
                    else char
                    for char in value
                )
            lines.append(f"{key}: {value}")
    lines.append("---")
    return "\n".join(lines)


class ClaudeCodeAdapter(AgentMemoryAdapter):
    """Sync adapter for Claude Code's native memory files."""

    agent_name = "claude"

    def __init__(self, memory_dir: Path | str, project_path: Path | str | None = None) -> None:
        """``project_path``: the project this folder is synced for. When given,
        reads and writes are skipped if the folder also belongs to another
        project (see ``claude_project_conflict``)."""
        self._memory_dir = Path(memory_dir)
        self._project_path = project_path
        # Set when a write was skipped because the folder could not be claimed; reported once
        # by fingerprint() so the sync that skipped is not recorded as up to date.
        self._claim_failed: str | None = None

    def _conflict(self) -> str | None:
        if self._project_path is None:
            return None
        conflict = claude_project_conflict(self._project_path, self._memory_dir)
        if conflict:
            logger.warning("Skipping Claude memory sync: %s", conflict)
        return conflict

    async def read_memories(self) -> list[AgentMemory]:
        """Read all .md memory files (except MEMORY.md index)."""
        if not self._memory_dir.exists() or self._conflict():
            return []

        memories: list[AgentMemory] = []
        for md_file in sorted(self._memory_dir.glob("*.md")):
            if md_file.name == "MEMORY.md":
                continue  # Index file, not a memory

            try:
                content = md_file.read_text(encoding="utf-8")
            except OSError:
                continue

            fm, body = _parse_frontmatter(content)
            if not body.strip():
                continue

            memories.append(
                AgentMemory(
                    content=body.strip(),
                    category=fm.get("type", ""),
                    source_file=md_file.name,
                    metadata={
                        "name": fm.get("name", ""),
                        "description": fm.get("description", ""),
                        "headroom_id": fm.get("headroom_id", ""),
                        "source_agent": fm.get("source_agent", "claude"),
                    },
                )
            )

        # Another checkout may have claimed the folder while it was being read.
        if self._conflict():
            return []
        return memories

    async def write_memories(self, memories: list[dict[str, Any]]) -> int:
        """Write memories as individual .md files with frontmatter.

        Also updates MEMORY.md index.
        """
        if not memories:
            return 0
        if self._project_path is not None:
            conflict = acquire_claude_project(self._project_path, self._memory_dir)
            if conflict:
                self._claim_failed = conflict
                logger.warning("Skipping Claude memory sync: %s", conflict)
                return 0

        self._memory_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        new_index_entries: list[str] = []

        for mem in memories:
            content = mem["content"]
            category = mem.get("category", "project")
            headroom_id = mem.get("headroom_id", "")
            source_agent = mem.get("source_agent", "unknown")
            content_hash = mem.get("content_hash", "")

            # Generate filename from content. The slug is derived from the first
            # line only, so two distinct memories that share a first line map to
            # the same file — without the collision guard below the second would
            # silently overwrite the first (data loss), and because the loser
            # never lands on disk the next sync re-exports it, ping-ponging
            # forever.
            first_line = content.split("\n")[0][:60].strip()
            slug = _sanitize_for_filename(first_line)
            filename = f"headroom_{slug}.md"

            # Skip if file already exists with same content
            target = self._memory_dir / filename
            if target.exists():
                existing_fm, existing_body = _parse_frontmatter(target.read_text(encoding="utf-8"))
                existing_hash = hashlib.sha256(existing_body.strip().encode()).hexdigest()[:16]
                if existing_hash == content_hash:
                    continue
                # Same slug, different content. If the file on disk belongs to a
                # *different* memory (distinct headroom_id), disambiguate with a
                # content-hash suffix so we don't clobber it. A matching id is an
                # update of the same memory, so the plain slug is rewritten as
                # before (keeps existing filenames stable — no migration churn).
                existing_id = existing_fm.get("headroom_id", "")
                if headroom_id and existing_id and existing_id != headroom_id:
                    suffix = (content_hash or hashlib.sha256(content.encode()).hexdigest()[:16])[:8]
                    filename = f"headroom_{slug}_{suffix}.md"
                    target = self._memory_dir / filename
                    if target.exists():
                        _, dis_body = _parse_frontmatter(target.read_text(encoding="utf-8"))
                        dis_hash = hashlib.sha256(dis_body.strip().encode()).hexdigest()[:16]
                        if dis_hash == content_hash:
                            continue

            # Build description (first 100 chars)
            description = content.replace("\n", " ")[:100]

            # Write file
            fm = _build_frontmatter(
                {
                    "name": first_line[:60],
                    "description": description,
                    "type": category or "project",
                    "headroom_id": headroom_id,
                    "source_agent": source_agent,
                }
            )
            target.write_text(f"{fm}\n\n{content}\n", encoding="utf-8", newline="\n")
            written += 1

            # Track for MEMORY.md index
            new_index_entries.append(f"- [{first_line[:60]}]({filename}) — {description[:80]}")

        # Update MEMORY.md index
        if new_index_entries:
            self._update_memory_md_index(new_index_entries)

        return written

    def _update_memory_md_index(self, new_entries: list[str]) -> None:
        """Append new entries to MEMORY.md under a Headroom section."""
        memory_md = self._memory_dir / "MEMORY.md"

        section_marker = _ADAPTER_INDEX_HEADING
        new_section = f"\n{section_marker}\n" + "\n".join(new_entries) + "\n"

        if memory_md.exists():
            content = memory_md.read_text(encoding="utf-8")
            if section_marker in content:
                # Append to existing section (before next ## or end)
                idx = content.index(section_marker)
                # Find end of section (next ## or end of file)
                next_section = content.find("\n## ", idx + len(section_marker))
                if next_section == -1:
                    # Append at end
                    content = content.rstrip() + "\n" + "\n".join(new_entries) + "\n"
                else:
                    # Insert before next section
                    content = (
                        content[:next_section].rstrip()
                        + "\n"
                        + "\n".join(new_entries)
                        + "\n"
                        + content[next_section:]
                    )
            else:
                content = content.rstrip() + "\n" + new_section
        else:
            content = "# Memory\n" + new_section

        memory_md.write_text(content, encoding="utf-8", newline="\n")

    def fingerprint(self) -> str:
        """Hash of all .md filenames + contents for change detection.

        A folder skipped for ownership has its own fingerprint, so a sync that
        skipped it is not taken as up to date once ownership is resolved.
        """
        if self._project_path is not None:
            conflict = claude_project_conflict(self._project_path, self._memory_dir)
            if self._claim_failed:
                # A claim that failed this sync is reported once, whether or not a conflict is
                # still visible (a refused link leaves none): the state saved after that sync
                # then differs from the next sync's fingerprint, and the next sync runs.
                conflict = conflict or self._claim_failed
                self._claim_failed = None
            if conflict:
                return "skipped-" + hashlib.sha256(conflict.encode()).hexdigest()[:16]
        if not self._memory_dir.exists():
            return "empty"

        hasher = hashlib.sha256()
        found = False
        for md_file in sorted(self._memory_dir.glob("*.md")):
            try:
                hasher.update(md_file.name.encode())
                hasher.update(b"\0")
                hasher.update(md_file.read_bytes())
                hasher.update(b"\0")
                found = True
            except OSError:
                continue

        if not found:
            return "empty"
        return hasher.hexdigest()[:16]


def get_claude_memory_dir(project_path: Path | None = None) -> Path:
    """Get the Claude Code memory directory for a project.

    Claude Code stores per-project memory at:
        ~/.claude/projects/-<sanitized-path>/memory/
    (under ``$CLAUDE_CONFIG_DIR`` instead of ``~/.claude`` when that is set).
    """
    project = project_path or Path.cwd()
    sanitized = encode_claude_project_path(project)
    return claude_config_dir() / "projects" / sanitized / "memory"
