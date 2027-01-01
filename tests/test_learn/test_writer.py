"""Tests for recommendation writer — marker-based file updates."""

import random
import subprocess
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from headroom import fsutil
from headroom.learn.models import ProjectInfo, Recommendation, RecommendationTarget
from headroom.learn.writer import (
    _MARKER_END,
    _MARKER_START,
    ClaudeCodeWriter,
    CodexWriter,
    GeminiWriter,
    GrokWriter,
    _after_paragraph,
    _close_open_fence,
    _find_managed_block,
    _HiddenBlockError,
    _merge_into_file,
    _parse_prior_recommendations,
    _read_text_tolerant,
    _strip_marker_block,
    extract_marker_block,
)


def _project(tmp_path: Path) -> ProjectInfo:
    proj_dir = tmp_path / "myproject"
    proj_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    memory_dir = data_dir / "memory"
    memory_dir.mkdir()
    return ProjectInfo(
        name="myproject",
        project_path=proj_dir,
        data_path=data_dir,
    )


def _rec(
    target: RecommendationTarget, section: str, content: str, saved: int = 0
) -> Recommendation:
    return Recommendation(
        target=target,
        section=section,
        content=content,
        confidence=0.8,
        evidence_count=5,
        estimated_tokens_saved=saved,
    )


# Balanced fenced blocks, as lines. A numbered opener other than "1." is a list item only
# when no paragraph is open, so the generator swaps it for "1." after prose.
_FENCED_BLOCKS = [
    ["```sh", "uv run x", "```"],
    ["~~~", "uv run x", "~~~"],
    ["````md", "```", "x", "````"],
    ["- ```sh", "  uv run x", "  ```"],
    ["- ```sh", "\tuv run x", "  ```"],
    ["* ~~~", "  uv run x", "  ~~~"],
    ["1. ```sh", "   uv run x", "   ```"],
    ["2. ```sh", "   uv run x", "   ```"],
    ["-", "  ```sh", "  uv run x", "  ```"],  # an empty item holds the fence
    ["-", "  - first", "  ```sh", "  uv run x", "  ```"],
]
# An unclosed fence and the line that closes it.
_OPEN_FENCES = [
    (["```sh", "uv run x"], "```"),
    (["~~~", "uv run x"], "~~~"),
    (["- ```sh", "  uv run x"], "  ```"),
    (["1. ```sh", "   uv run x"], "   ```"),
    (["2. ```sh", "   uv run x"], "   ```"),
    (["-", "  ```sh", "  uv run x"], "  ```"),
    (["-", "  - first", "  ```sh", "  uv run x"], "  ```"),
]


def _markdown_body(rng: random.Random, saved: bool, unclosed: bool) -> tuple[str, str]:
    """Build a small Markdown body from a grammar; return it and the closer it needs.

    The grammar only puts a fence where CommonMark reads it as one (``_open_fence_at_end``
    checks every body against a CommonMark parser where one is installed), so a balanced
    body has no open fence and an unclosed one has exactly one, at its end. ``saved`` says a
    paragraph (the savings line) precedes it. A fence indented 1-3 columns is at the top
    level when it is indented less than the content of the open list item, if there is one.
    """
    lines: list[str] = []
    para = saved  # a paragraph is open: a numbered item other than "1." would be prose
    in_list = False
    item_pad = 0  # content indent of the list item the next line may still belong to

    def open_item(first: str) -> str:
        return "1." + first[2:] if para and first.startswith("2.") else first

    def indented_fence() -> tuple[str, str]:
        indent = " " * rng.randint(1, min(3, item_pad - 1) if item_pad else 3)
        return indent + rng.choice(["```sh", "~~~"]), indent

    for _ in range(rng.randint(1, 7)):
        kind = rng.choice(
            ["prose", "inline", "bullet", "ordered", "lazy", "setext", "atx", "fence", "blank"]
            + ["indented"] * 2
        )
        blank = lines[-1:] == [""]
        if kind in ("prose", "inline"):
            lines.append("Plain text." if kind == "prose" else "```Use `uv` for deps.```")
            lazy = in_list and not blank  # continues the paragraph of the last list item
            para, in_list = not lazy, lazy
            item_pad = item_pad if lazy else 0
        elif kind in ("bullet", "ordered"):
            number = "1" if para else rng.choice("12")
            lines.append("- first" if kind == "bullet" else f"{number}. first")
            if rng.random() < 0.5:
                lines.append("   continuation")
            para, in_list, item_pad = False, True, 2 if kind == "bullet" else 3
        elif kind == "lazy" and in_list and not blank:
            lines.append("lazy text")
        elif kind == "setext":
            lines += ["", "Heading", rng.choice(["=======", "-------"])]
            para, in_list, item_pad = False, False, 0
        elif kind == "atx":
            lines.append("## Title")
            para, in_list, item_pad = False, False, 0
        elif kind == "fence":
            choice = rng.choice(_FENCED_BLOCKS)
            lines += [open_item(choice[0]), *choice[1:]]
            para = False
            in_list = False  # after a fence the next line is no lazy continuation
            item_pad = {"-": 2, "*": 2, "1": 3, "2": 3}.get(choice[0][0], 0)
        elif kind == "indented":
            opener, indent = indented_fence()
            lines += [opener, "uv run x", indent + opener.lstrip()[0] * 3]  # unindented content
            para, in_list, item_pad = False, False, 0
        elif kind == "blank":
            lines.append("")
            para = False

    closing = ""
    if unclosed:
        if rng.random() < 0.4:
            opener, indent = indented_fence()
            tail, closing = [opener, "uv run x"], indent + opener.lstrip()[0] * 3
        else:
            tail, closing = rng.choice(_OPEN_FENCES)
        lines += [open_item(tail[0]), *tail[1:]]
    return "\n".join(lines), closing


def _open_fence_at_end(body: str, saved: bool) -> bool:
    """Whether CommonMark leaves *body* inside a code fence at its end.

    The oracle drops the last line and compares the fence's content, instead of counting
    content lines as the writer does: a closing line is no content, so dropping it keeps
    the content, while dropping a content line changes it.
    """
    lines = (("*~7 tokens/session saved*\n" if saved else "") + body).rstrip().split("\n")
    parse = MarkdownIt("commonmark").parse
    fences = [t for t in parse("\n".join(lines) + "\n") if t.type == "fence"]
    if not fences or fences[-1].map[1] < len(lines):
        return False
    first = fences[-1].map[0]
    if first == len(lines) - 1:
        return True  # the opener is the last line
    shorter = [t for t in parse("\n".join(lines[:-1]) + "\n") if t.type == "fence"]
    return all(t.map[0] != first or t.content != fences[-1].content for t in shorter)


def _assert_heading_outside_code(text: str, heading: str, label: object) -> None:
    """CommonMark reads the line *heading* of *text* as a heading, not as code or HTML."""
    line = text.split("\n").index(heading)
    starts = {t.map[0] for t in MarkdownIt("commonmark").parse(text) if t.type == "heading_open"}
    assert line in starts, label


def _assert_recommendations_stay_outside_code(
    applied: list[str], closed: str, label: object
) -> None:
    """After every apply the body reads as *closed* and the next section is a real heading."""
    for text in applied:
        assert f"\n{closed}\n\n### Second\n" in text, label
        _assert_heading_outside_code(text, "### Second", label)


def _apply_thrice(context_file: Path, recommendations: list[Recommendation]) -> list[str]:
    """Apply the recommendations to the file three times; return the file after each apply."""
    applied = []
    for _ in range(3):
        context_file.write_text(_merge_into_file(context_file, recommendations))
        applied.append(context_file.read_text())
    return applied


def _assert_reapply_is_idempotent(applied: list[str], label: object) -> None:
    """The invariant: one managed block, and the file stops changing after the first apply."""
    assert applied[2].count(_MARKER_START) == 1, label
    assert applied[2].count(_MARKER_END) == 1, label
    assert applied[1] == applied[2], label


_HAND_PREFIX = "# Team notes\n\nKeep this text.\n"
_HAND_SUFFIX = "## Team instructions\n\nNever delete this section.\n"


def _apply_between_hand_written_text(
    context_file: Path, recommendations: list[Recommendation]
) -> list[str]:
    """Apply three times; the block sits between two hand-written texts after the first.

    Returns the file after each apply. The safety property for ANY body, ambiguous ones
    included: both hand-written texts survive every apply byte for byte.
    """
    context_file.write_text(_HAND_PREFIX)
    applied = [_merge_into_file(context_file, recommendations)]
    context_file.write_text(f"{applied[0].rstrip()}\n\n{_HAND_SUFFIX}")
    for _ in range(2):
        context_file.write_text(_merge_into_file(context_file, recommendations))
        applied.append(context_file.read_text())
    return applied


def _assert_hand_written_text_survives(applied: list[str], label: object) -> None:
    for text in applied:
        assert text.startswith(_HAND_PREFIX), label
    for text in applied[1:]:
        assert text.count(_HAND_SUFFIX) == 1, label


# Lines for the arbitrary-soup property: every construct the fence tracker reads or skips.
_SOUP = [
    *["Plain text.", "", "", "- Use uv", "- Use uv", "* item", "+ item", "1. first", "2. second"],
    *["10) tenth", "  continuation", "   continuation", "    four-space text", "\tuv run x"],
    *["- ```sh", "* ~~~", "1. ```sh", "2. ```sh", "  - nested", "    - deeper", "  - ```sh"],
    *["```sh", "```", "~~~", "````md", "````", " ```sh", " ```", "  ```sh", "  ```", "   ```sh"],
    *["   ```", "    ```sh", "\t```sh", " ~~~", "  ~~~", "   ~~~", "uv run x", "uv run x"],
    *["  uv run x", "   uv run x", "> quote", "> ```sh", "> code", "Heading", "=======", "-------"],
    *["## Title", "```Use `uv` for deps.```", "`code`", "***", "- ", "1.", "<div>", "    ```"],
    *["-   wide item", "  -", "-", "  1.", "   +"],
]


def _soup_body(rng: random.Random) -> str:
    return "\n".join(rng.choice(_SOUP) for _ in range(rng.randint(1, 9)))


class TestClaudeCodeWriter:
    def test_dry_run_does_not_write(self, tmp_path):
        proj = _project(tmp_path)
        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        result = writer.write(recs, proj, dry_run=True)

        assert result.dry_run is True
        assert len(result.files_written) == 1
        # File should NOT exist (dry run)
        claude_local = proj.project_path / "CLAUDE.local.md"
        assert not claude_local.exists()
        # Default target is the personal CLAUDE.local.md, never the shared CLAUDE.md
        assert result.files_written[0].name == "CLAUDE.local.md"

    def test_apply_writes_claude_local_md(self, tmp_path):
        proj = _project(tmp_path)
        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use `uv run python`")]

        result = writer.write(recs, proj, dry_run=False)

        assert result.dry_run is False
        # Learnings go to the personal, gitignored CLAUDE.local.md by default...
        claude_local = proj.project_path / "CLAUDE.local.md"
        assert claude_local.exists()
        content = claude_local.read_text()
        assert "uv run python" in content
        assert _MARKER_START in content
        assert _MARKER_END in content
        # ...and never touch the team-shared CLAUDE.md.
        assert not (proj.project_path / "CLAUDE.md").exists()

    def test_apply_writes_memory_md(self, tmp_path):
        proj = _project(tmp_path)
        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.MEMORY_FILE, "Retry Prevention", "- Don't retry globs")]

        writer.write(recs, proj, dry_run=False)

        memory_md = proj.data_path / "memory" / "MEMORY.md"
        assert memory_md.exists()
        assert "Don't retry globs" in memory_md.read_text()

    def test_hand_written_claude_md_left_untouched(self, tmp_path):
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        original = "# My Project\n\nExisting instructions here.\n"
        claude_md.write_text(original)

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        writer.write(recs, proj, dry_run=False)

        # A hand-written CLAUDE.md with no headroom block is left exactly as-is.
        assert claude_md.read_text() == original
        # Learnings land in the personal CLAUDE.local.md instead.
        local_content = (proj.project_path / "CLAUDE.local.md").read_text()
        assert "Use uv" in local_content

    def _write_parsed(
        self,
        proj,
        saved: str,
        rules: list[tuple[str, str] | dict],
        before: str = "",
        after: str = "",
    ) -> str:
        from headroom.learn.analyzer import _parse_llm_response

        local = proj.project_path / "CLAUDE.local.md"
        local.write_text(
            f"{before}{_MARKER_START}\n## Headroom Learned Patterns\n\n{saved}{_MARKER_END}\n{after}"
        )
        recs = _parse_llm_response(
            {
                "context_file_rules": [
                    r if isinstance(r, dict) else {"section": r[0], "content": r[1]} for r in rules
                ]
            }
        )
        ClaudeCodeWriter().write(recs, proj, dry_run=False)
        return local.read_text()

    def test_case_variant_headings_leave_a_saved_section_alone(self, tmp_path):
        """The model may never have seen the saved section: only an exact heading replaces it."""
        content = self._write_parsed(
            _project(tmp_path),
            "### Environment\n- OLD\n\n",
            [("environment", "- NEW1"), ("ENVIRONMENT", "- NEW2")],
        )

        assert "- OLD" in content and "- NEW1" in content and "- NEW2" in content

    def test_an_exact_heading_replaces_only_its_own_saved_section(self, tmp_path):
        content = self._write_parsed(
            _project(tmp_path),
            "### Environment\n- OLD0\n\n### ENVIRONMENT\n- OLD1\n\n",
            [("environment", "- NEW1"), ("Environment", "- NEW2"), ("Environment", "- NEW3")],
        )

        assert "OLD0" not in content and "- OLD1" in content
        assert content.count("### Environment\n") == 1
        assert "- NEW2" in content and "- NEW3" in content and "- NEW1" in content

    @pytest.mark.parametrize(
        ("first", "headings"),
        [
            ("<div>CI notes</div>", 1),  # an HTML block that a blank line ends
            ("```sh\nmake test", 1),  # an unclosed fence: closed before the next body
            ("<pre>\nCI notes", 2),  # raw HTML no blank line ends: kept apart
        ],
    )
    def test_bodies_merged_under_one_heading_render_independently(self, tmp_path, first, headings):
        content = self._write_parsed(
            _project(tmp_path), "", [("Testing", first), ("Testing", "- Run smoke tests")]
        )

        assert content.count("### Testing\n") == headings
        assert "<li>Run smoke tests</li>" in MarkdownIt("commonmark").render(content)

    def test_savings_line_keeps_a_merged_numbered_item_and_its_fence(self, tmp_path):
        """A savings line added by the merge must not turn a ``2.`` item into paragraph text."""
        content = self._write_parsed(
            _project(tmp_path),
            "",
            [
                ("Testing", "2. ```sh\n   make test\n   ```"),
                {
                    "section": "Testing",
                    "content": "- Validate the template",
                    "estimated_tokens_saved": 100,
                },
            ],
        )

        html = MarkdownIt("commonmark").render(content)
        assert content.count("### Testing\n") == 1
        assert '<ol start="2">' in html
        assert '<code class="language-sh">make test\n</code>' in html
        assert "<li>Validate the template</li>" in html

    def test_list_separator_leaves_the_files_own_link_references_alone(self, tmp_path):
        """The line keeping two merged lists apart must not define a reference label."""
        content = self._write_parsed(
            _project(tmp_path),
            "",
            [("Recovery", "2. Restart the worker"), ("Recovery", "7. Verify replication")],
            before="Use [the runbook][//] for recovery.\n\n",
            after="\n[//]: docs/recovery.md\n",
        )

        html = MarkdownIt("commonmark").render(content)
        assert content.count("### Recovery\n") == 1
        assert '<a href="docs/recovery.md">the runbook</a>' in html
        assert '<ol start="2">' in html and '<ol start="7">' in html

    def test_a_link_defined_by_the_other_rule_keeps_both_links_resolved(self, tmp_path):
        """A rule that defines a link reference is never merged; its link still resolves."""
        content = self._write_parsed(
            _project(tmp_path),
            "",
            [
                ("Recovery", "Use [the runbook] for worker recovery."),
                (
                    "Recovery",
                    "Verify replication after recovery.\n\n[the runbook]: docs/recovery.md",
                ),
            ],
        )

        assert content.count("### Recovery\n") == 2
        html = MarkdownIt("commonmark").render(content)
        assert '<a href="docs/recovery.md">the runbook</a>' in html

    def test_a_rejected_rule_keeps_its_place_when_another_merge_succeeds(self, tmp_path):
        """Savings ties keep first-seen order, so a rule left unmerged must stay where it was."""

        def rule(section: str, content: str, tokens: int) -> dict:
            return {"section": section, "content": content, "estimated_tokens_saved": tokens}

        content = self._write_parsed(
            _project(tmp_path),
            "",
            [
                rule("Recovery", "Review [runbook] before restoring", 30),
                rule("Recovery", "Verify replication\n\n[runbook]: docs/recovery.md", 50),
                rule("Deployment", "Deploy using [runbook]\n\n[runbook]: docs/deploy.md", 50),
                rule("Recovery", "Check backups", 30),
            ],
        )

        html = MarkdownIt("commonmark").render(content)
        assert '<a href="docs/recovery.md">runbook</a> before restoring' in html
        assert 'Deploy using <a href="docs/recovery.md">runbook</a>' in html
        assert "docs/deploy.md" not in html

    def test_raw_html_left_open_never_hides_a_later_heading(self, tmp_path):
        """A later body's closing tag can end an earlier body's open ``<pre>`` with the
        end marker visible; the heading between them must still be a heading."""

        def rule(section: str, content: str, tokens: int) -> dict:
            return {"section": section, "content": content, "estimated_tokens_saved": tokens}

        proj = _project(tmp_path)
        self._write_parsed(
            proj,
            "",
            [
                rule("Recovery", "Use [runbook]\n\n[runbook]: docs/recovery.md", 100),
                rule("Recovery", "Raw notes\n\n<pre>\nleft open", 50),
                rule("Deployment", "Example:\n\n<pre>\nmake deploy\n</pre>", 50),
            ],
        )
        local = proj.project_path / "CLAUDE.local.md"
        sections = [r.section for r in _parse_prior_recommendations(local.read_text())]
        assert sections == ["Recovery", "Recovery", "Deployment"]

        from headroom.learn.analyzer import _parse_llm_response

        recs = _parse_llm_response(
            {"context_file_rules": [{"section": "Recovery", "content": "- New"}]}
        )
        ClaudeCodeWriter().write(recs, proj, dry_run=False)
        assert "make deploy" in local.read_text()

    def test_html_repair_keeps_a_literal_heading_inside_the_rule(self, tmp_path):
        """A literal "### Deployment" line inside Recovery's open <pre> stays Recovery's
        text: updating Deployment must not take Recovery's example with it."""
        proj = _project(tmp_path)
        local = proj.project_path / "CLAUDE.local.md"
        legacy = "Keep the legacy procedure for comparison."
        recovery = f"Old notes:\n\n<pre>\n### Deployment\n{legacy}"
        self._write_parsed(
            proj,
            "",
            [
                {"section": "Recovery", "content": recovery, "estimated_tokens_saved": 50},
                {
                    "section": "Deployment",
                    "content": "Example:\n\n<pre>\nmake deploy\n</pre>",
                    "estimated_tokens_saved": 50,
                },
            ],
        )
        prior = _parse_prior_recommendations(local.read_text())
        assert [r.section for r in prior] == ["Recovery", "Deployment"]

        from headroom.learn.analyzer import _parse_llm_response

        recs = _parse_llm_response(
            {"context_file_rules": [{"section": "Deployment", "content": "- Use make ship"}]}
        )
        ClaudeCodeWriter().write(recs, proj, dry_run=False)
        text = local.read_text()
        assert legacy in text
        prior = _parse_prior_recommendations(text)
        assert [r.section for r in prior] == ["Deployment", "Recovery"]
        assert legacy in prior[1].content
        html = MarkdownIt("commonmark").render(text)
        assert "<h3>Deployment</h3>" in html
        assert "<h3>Recovery</h3>" in html

    def test_a_saved_definition_only_rule_still_defines_its_link(self, tmp_path):
        """The savings line is paragraph text; a definition below it must not join it."""
        content = self._write_parsed(
            _project(tmp_path),
            "",
            [
                ("Guides", "Read [guide] first."),
                {
                    "section": "Guides",
                    "content": "[guide]: docs/guide.md",
                    "estimated_tokens_saved": 40,
                },
            ],
        )

        html = MarkdownIt("commonmark").render(content)
        assert '<a href="docs/guide.md">guide</a>' in html
        assert "[guide]:" not in html

    def test_a_merge_does_not_redirect_another_sections_link(self, tmp_path):
        """Merged savings reorder sections; the first definition of a label must not change."""

        def rule(section: str, content: str, tokens: int) -> dict:
            return {"section": section, "content": content, "estimated_tokens_saved": tokens}

        content = self._write_parsed(
            _project(tmp_path),
            "",
            [
                rule("Deployment", "Deploy using [runbook]\n\n[runbook]: docs/deploy.md", 100),
                rule("Recovery", "Review [runbook] before restoring", 60),
                rule("Recovery", "Verify replication\n\n[runbook]: docs/recovery.md", 60),
            ],
        )

        html = MarkdownIt("commonmark").render(content)
        assert 'Deploy using <a href="docs/deploy.md">runbook</a>' in html

    def test_an_escaped_comment_does_not_split_a_merged_heading(self, tmp_path):
        """The writer escapes comment delimiters, so an open comment hides nothing."""
        content = self._write_parsed(
            _project(tmp_path),
            "",
            [("Templates", "<!-- Add a note here"), ("Templates", "- Validate the template")],
        )

        assert content.count("### Templates\n") == 1
        assert "<li>Validate the template</li>" in MarkdownIt("commonmark").render(content)

    @pytest.mark.parametrize("saved", [0, 100])
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("2. Restart the worker", "7. Verify the replication state"),
            ("1. Stop the worker", "1. Start the worker"),
            ("1. Stop the worker", "2. Start the worker"),
            ("1) Stop the worker", "2) Start the worker"),
            ("1. Stop the worker\nand drain it", "2. Start the worker"),  # lazy continuation
            ("- Use uv", "- No network"),
            ("- Use uv", "* No network"),
            ("- Use uv\nfor everything", "- No network"),
            ("- Use uv\n\n  in every repo", "  No network"),  # would join the item
            ("```sh\nmake test", "1. Run smoke tests"),
            ("Setup\n-----", "- Use uv"),
            ("    make test", "    make lint"),  # indented code
            ("| a |\n|---|\n| 1 |", "| b |\n|---|\n| 2 |"),
            ("<!-- note", "- Use uv"),
            ("<div>CI</div>", "3. Run smoke tests"),
            ("See [the guide]", "[the guide]: docs/guide.md"),  # definitions are global
            ("[the guide]: docs/guide.md", "See [the guide]"),
            ("<pre>\nCI notes", "- Use uv"),  # kept apart
        ],
    )
    def test_merged_bodies_render_as_under_two_headings(self, tmp_path, first, second, saved):
        """Merging two rules under one heading renders each body as two headings did.

        Two rules for one section used to be written under a heading each, in one
        document, so a link reference definition reaches the other body either way.
        """

        def html(rules: list[dict], name: str) -> str:
            (tmp_path / name).mkdir()
            out = MarkdownIt("commonmark").render(
                self._write_parsed(_project(tmp_path / name), "", rules)
            )
            # headings aside, only the empty separator block may differ: it shows nothing
            for hidden in ("<h3>Recovery</h3>\n", "<h3>Recovery 2</h3>\n", "<div></div>\n"):
                out = out.replace(hidden, "")
            return out

        def rule(section: str, content: str, tokens: int) -> dict:
            return {"section": section, "content": content, "estimated_tokens_saved": tokens}

        merged = html([rule("Recovery", first, saved), rule("Recovery", second, 0)], "merged")
        apart = html([rule("Recovery", first, saved), rule("Recovery 2", second, 0)], "apart")
        # the second body adds no savings, so the merged savings line is the first one's
        assert merged == apart

    def test_carries_forward_prior_sections_not_resurfaced(self, tmp_path):
        """Re-running learn must not drop prior sections that the new run didn't re-surface."""
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.local.md"
        prior_block = (
            f"# My Project\n\n{_MARKER_START}\n"
            "## Headroom Learned Patterns\n"
            "*Auto-generated by `headroom learn` on 2026-01-01 — do not edit manually*\n\n"
            "### Large Files\n"
            "*~15,000 tokens/session saved*\n"
            "- src/App.tsx is huge\n\n"
            "### Build Commands\n"
            "- cargo check from src-tauri/\n\n"
            f"{_MARKER_END}\n"
        )
        claude_md.write_text(prior_block)

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        writer.write(recs, proj, dry_run=False)

        content = claude_md.read_text()
        assert "My Project" in content
        # New section present
        assert "Use uv" in content
        # Prior sections preserved (neither heading re-surfaced by the new run)
        assert "### Large Files" in content
        assert "src/App.tsx is huge" in content
        assert "### Build Commands" in content
        assert "cargo check from src-tauri/" in content
        # Tokens annotation round-tripped
        assert "*~15,000 tokens/session saved*" in content
        # Still exactly one marker pair
        assert content.count(_MARKER_START) == 1
        assert content.count(_MARKER_END) == 1

    def test_new_run_overrides_same_named_prior_section(self, tmp_path):
        """When a section appears in both prior and new, the new run wins."""
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.local.md"
        prior_block = (
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n"
            "*Auto-generated by `headroom learn` on 2026-01-01 — do not edit manually*\n\n"
            "### Environment\n"
            "- old stale environment note\n\n"
            f"{_MARKER_END}\n"
        )
        claude_md.write_text(prior_block)

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- fresh environment note")]
        writer.write(recs, proj, dry_run=False)

        content = claude_md.read_text()
        assert "fresh environment note" in content
        assert "old stale environment note" not in content
        # Only one Environment section in the final block
        assert content.count("### Environment") == 1

    def test_opt_in_same_section_merge_preserves_prior_pattern_items(self, tmp_path):
        context_file = tmp_path / "AGENTS.md"
        context_file.write_text(
            "<!-- headroom:learn:start -->\n"
            "## Headroom Learned Patterns\n\n"
            "### Learned: preference\n"
            "- Keep the established queue <!-- headroom:pattern-id:queue -->\n"
            "- Keep local reviews\n\n"
            "<!-- headroom:learn:end -->\n"
        )
        recommendation = _rec(
            RecommendationTarget.CONTEXT_FILE,
            "Learned: preference",
            "- Use the updated queue <!-- headroom:pattern-id:queue -->\n"
            "- Keep local reviews <!-- headroom:pattern-id:reviews -->",
        )
        recommendation.preserve_prior_items = True

        final = _merge_into_file(context_file, [recommendation])

        assert "Use the updated queue" in final
        assert "Keep the established queue" not in final
        assert final.count("Keep local reviews") == 1

    def test_active_ids_keep_unbatched_items_and_drop_expired_ones(self, tmp_path):
        """The removal invariant: preservation is bounded by the active id set.

        ``ripgrep`` is active but was left out of this batch (ranking/top-N),
        so it must survive. ``vendored`` is no longer active, so it must be
        deleted rather than pinned into the file forever.
        """
        context_file = tmp_path / "AGENTS.md"
        context_file.write_text(
            "<!-- headroom:learn:start -->\n"
            "## Headroom Learned Patterns\n\n"
            "### Learned: preference\n"
            "- Keep local reviews <!-- headroom:pattern-id:reviews -->\n"
            "- Prefer ripgrep over grep <!-- headroom:pattern-id:ripgrep -->\n"
            "- Build against the vendored SDK <!-- headroom:pattern-id:vendored -->\n\n"
            "<!-- headroom:learn:end -->\n"
        )
        recommendation = _rec(
            RecommendationTarget.CONTEXT_FILE,
            "Learned: preference",
            "- Keep local reviews <!-- headroom:pattern-id:reviews -->",
        )
        recommendation.preserve_prior_items = True
        recommendation.active_item_ids = frozenset({"reviews", "ripgrep"})

        final = _merge_into_file(context_file, [recommendation])

        assert final.count("Keep local reviews") == 1
        assert "Prefer ripgrep over grep" in final
        assert "Build against the vendored SDK" not in final
        assert "headroom:pattern-id:vendored" not in final

    def test_active_ids_drop_untagged_legacy_items(self, tmp_path):
        """Untagged prior items pre-date id tagging and are not a lifecycle signal.

        The still-active one comes back with an id from the current run and
        collapses into a single bullet; the one the learner dropped goes away.
        """
        context_file = tmp_path / "AGENTS.md"
        context_file.write_text(
            "<!-- headroom:learn:start -->\n"
            "## Headroom Learned Patterns\n\n"
            "### Learned: preference\n"
            "- Keep local reviews\n"
            "- Build against the vendored SDK\n\n"
            "<!-- headroom:learn:end -->\n"
        )
        recommendation = _rec(
            RecommendationTarget.CONTEXT_FILE,
            "Learned: preference",
            "- Keep local reviews <!-- headroom:pattern-id:reviews -->",
        )
        recommendation.preserve_prior_items = True
        recommendation.active_item_ids = frozenset({"reviews"})

        final = _merge_into_file(context_file, [recommendation])

        assert final.count("Keep local reviews") == 1
        assert "headroom:pattern-id:reviews" in final
        assert "Build against the vendored SDK" not in final

    def test_without_active_ids_prior_items_are_unioned(self, tmp_path):
        """No lifecycle signal — every producer that predates it keeps the union."""
        context_file = tmp_path / "AGENTS.md"
        context_file.write_text(
            "<!-- headroom:learn:start -->\n"
            "## Headroom Learned Patterns\n\n"
            "### Learned: preference\n"
            "- Keep local reviews <!-- headroom:pattern-id:reviews -->\n"
            "- Build against the vendored SDK <!-- headroom:pattern-id:vendored -->\n"
            "- Untagged leftover\n\n"
            "<!-- headroom:learn:end -->\n"
        )
        recommendation = _rec(
            RecommendationTarget.CONTEXT_FILE,
            "Learned: preference",
            "- Keep local reviews <!-- headroom:pattern-id:reviews -->",
        )
        recommendation.preserve_prior_items = True
        assert recommendation.active_item_ids is None

        final = _merge_into_file(context_file, [recommendation])

        assert final.count("Keep local reviews") == 1
        assert "Build against the vendored SDK" in final
        assert "Untagged leftover" in final

    def test_replacing_existing_block_handles_literal_backslash_escapes(self, tmp_path):
        """LLM text with backslash escapes must not be interpreted as a regex replacement."""
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        claude_md.write_text(
            f"# Existing\n\n{_MARKER_START}\n"
            "## Headroom Learned Patterns\n\n"
            "### Windows Paths\n"
            "- stale\n\n"
            f"{_MARKER_END}\n"
        )

        full_content = _merge_into_file(
            claude_md,
            [
                _rec(
                    RecommendationTarget.CONTEXT_FILE,
                    "Windows Paths",
                    r"- Keep the literal \u sequence and C:\Users\john.doe\repo path",
                )
            ],
        )

        assert r"\u sequence" in full_content
        assert r"C:\Users\john.doe\repo" in full_content
        assert "stale" not in full_content

    def test_merge_keeps_prose_that_quotes_the_start_marker_above_the_block(self, tmp_path):
        """Prose quoting the start marker above the block must survive the rewrite."""
        context_file = tmp_path / "CLAUDE.local.md"
        prose = f"The block below starts with {_MARKER_START} and is managed."
        context_file.write_text(
            f"{prose}\n"
            "- Hand-written rule: never force-push\n\n"
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n\n"
            "### Environment\n"
            "- old bullet\n\n"
            f"{_MARKER_END}\n"
        )
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        final = _merge_into_file(context_file, [recommendation])

        assert "- Hand-written rule: never force-push" in final
        assert prose in final
        assert "- Use uv" in final
        assert final.count(_MARKER_START) == 2
        assert final.count(_MARKER_END) == 1

    def test_merge_leaves_the_file_unchanged_when_the_end_marker_is_missing(self, tmp_path):
        """A start marker with no end marker may be an older block: neither guess nor append."""
        context_file = tmp_path / "CLAUDE.local.md"
        original = f"{_MARKER_START}\n- Hand-written rule: never force-push\n"
        context_file.write_text(original)
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        with pytest.raises(_HiddenBlockError, match="unchanged"):
            _merge_into_file(context_file, [recommendation])
        assert context_file.read_text() == original

    def test_merge_keeps_prose_quoting_both_markers_after_the_block(self, tmp_path):
        """Marker quotes in prose below the block are hand-written text, not a second block."""
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text(
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n\n"
            "### Environment\n"
            "- old bullet\n\n"
            f"{_MARKER_END}\n\n"
            f"Example: {_MARKER_START}\n"
            "- Hand-written rule: never force-push\n"
            f"{_MARKER_END}\n"
        )
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        final = _merge_into_file(context_file, [recommendation])

        assert "- Hand-written rule: never force-push" in final
        assert final.startswith(f"{_MARKER_START}\n## Headroom Learned Patterns")
        block = final[: final.index(_MARKER_END)]
        assert "- Use uv" in block
        assert "- old bullet" in block
        assert final.count(f"Example: {_MARKER_START}") == 1

    def test_prior_sections_come_from_the_block_not_from_quoting_prose(self, tmp_path):
        """Headings in prose that quotes the start marker must not become generated sections."""
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text(
            f"Example: {_MARKER_START}\n"
            "### Manual policy\n"
            "- Hand-written rule: never force-push\n\n"
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n\n"
            "### Environment\n"
            "- old bullet\n\n"
            f"{_MARKER_END}\n"
        )
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        final = _merge_into_file(context_file, [recommendation])

        assert final.count("### Manual policy") == 1
        block = final[final.index(f"\n{_MARKER_START}\n") :]
        assert "### Manual policy" not in block
        assert "### Environment" in block
        assert "- Use uv" in block

    def test_merge_leaves_a_fenced_example_of_the_block_untouched(self, tmp_path):
        """Markers inside a fenced Markdown example are not the managed block."""
        context_file = tmp_path / "CLAUDE.local.md"
        example = f"```markdown\n{_MARKER_START}\nEXAMPLE_SENTINEL\n{_MARKER_END}\n```\n"
        context_file.write_text(
            "How the managed block looks:\n\n" + example + "\n"
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n\n"
            "### Environment\n"
            "- old bullet\n\n"
            f"{_MARKER_END}\n"
        )
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        final = _merge_into_file(context_file, [recommendation])

        assert example in final
        real_block = final[final.index(example) + len(example) :]
        assert "- Use uv" in real_block
        assert "- old bullet" in real_block
        assert "- Use uv" not in final[: final.index(example) + len(example)]

    def test_fenced_code_inside_the_block_does_not_hide_its_end_marker(self, tmp_path):
        """A closed code fence in a recommendation body keeps the block recognisable."""
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text(
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n\n"
            "### Build\n"
            "```bash\nmake test\n```\n\n"
            f"{_MARKER_END}\n"
        )
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        final = _merge_into_file(context_file, [recommendation])

        assert final.count(_MARKER_START) == 1
        assert final.count(_MARKER_END) == 1
        assert "- Use uv" in final

    @pytest.mark.parametrize(
        ("body", "closing"),
        [
            ("- use uv\n```sh\nuv run x", "```"),
            ("- use uv\n~~~\nuv run x", "~~~"),
            ("- use uv\n````md\n```\nnested", "````"),
        ],
    )
    def test_unclosed_fence_in_a_body_does_not_duplicate_the_block(self, tmp_path, body, closing):
        """An unclosed fence is closed before the end marker, so a re-apply replaces the block."""
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text("# mine\n")
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Env", body)

        for _ in range(3):
            context_file.write_text(_merge_into_file(context_file, [recommendation]))

        final = context_file.read_text()
        assert final.count(_MARKER_START) == 1
        assert final.count(_MARKER_END) == 1
        assert f"{closing}\n\n{_MARKER_END}" in final

    def test_unclosed_fence_does_not_swallow_the_next_recommendation(self, tmp_path):
        """The closing fence ends each body, so a later section stays outside the code block."""
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", "```sh\nuv run x"),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        final = _merge_into_file(context_file, recommendations)

        assert "```sh\nuv run x\n```\n\n### Second\n- plain bullet" in final

    @pytest.mark.parametrize(
        "body",
        [
            "- ```sh\n  uv run x\n  ```",
            "1. ```sh\n   uv run x\n   ```",
            "* ~~~\n  uv run x\n  ~~~",
        ],
    )
    def test_closed_fence_on_a_list_item_gets_no_extra_fence(self, tmp_path, body):
        """A fence opened on a list item's first line is closed by its indented closer."""
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        final = _merge_into_file(context_file, recommendations)

        assert f"{body}\n\n### Second\n- plain bullet" in final

    def test_unclosed_fence_on_a_list_item_is_closed_at_the_item_indent(self, tmp_path):
        """An unclosed list-item fence is closed by an indented fence, not a top-level one."""
        context_file = tmp_path / "CLAUDE.local.md"
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Env", "- ```sh\n  uv run x")

        for _ in range(3):
            context_file.write_text(_merge_into_file(context_file, [recommendation]))

        final = context_file.read_text()
        assert final.count(_MARKER_START) == 1
        assert "- ```sh\n  uv run x\n  ```\n\n" + _MARKER_END in final

    @pytest.mark.parametrize(
        "body",
        [
            # inline code on a bullet is not an opener: its info string would hold a backtick
            "- ```Use `uv` for deps.```\n  ```\n  uv sync\n  ```",
            "```Use `uv` for deps.```\n```\nuv sync\n```",
            # a tab counts to the next 4-column stop, so the code line stays in the item
            "- ````\n  ```\n\tcode\n  ````",
            "- ```sh\n\tuv run x\n  ```",
        ],
    )
    def test_balanced_body_gets_no_extra_fence_and_stays_findable(self, tmp_path, body):
        """Inline code and tab indentation neither add a fence nor hide the managed block."""
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        final = _merge_into_file(context_file, recommendations)
        assert f"{body}\n\n### Second\n- plain bullet" in final

        context_file.write_text(f"# mine\n\n{body}\n")
        for _ in range(3):
            context_file.write_text(_merge_into_file(context_file, recommendations))
        assert context_file.read_text().count(_MARKER_START) == 1

    def test_numbered_prose_does_not_open_a_fence_that_hides_an_example(self, tmp_path):
        """'2.' continues a paragraph, so the indented fence after it is the real opener."""
        context_file = tmp_path / "CLAUDE.local.md"
        example = f"```\n{_MARKER_START}\nEXAMPLE_SENTINEL\n{_MARKER_END}\n```\n"
        context_file.write_text(
            "Resume at step two:\n2. ```sh\n   " + example + "\n"
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n\n"
            "### Environment\n"
            "- old bullet\n\n"
            f"{_MARKER_END}\n"
        )
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        for _ in range(3):
            context_file.write_text(_merge_into_file(context_file, [recommendation]))

        final = context_file.read_text()
        assert "EXAMPLE_SENTINEL" in final
        assert final.count(_MARKER_START) == 2  # the example's, plus exactly one real block
        assert final.index("- Use uv") > final.index("EXAMPLE_SENTINEL")

    @pytest.mark.parametrize(
        ("text", "after_paragraph", "closed"),
        [
            ("2. ```sh\n   uv run x", False, True),  # a list item opens the fence ...
            ("2. ```sh\n   uv run x", True, False),  # ... unless it continues a paragraph
            ("1. ```sh\n   uv run x", True, True),  # 1. can interrupt a paragraph
            ("- ```sh\n  uv run x", True, True),  # so can a bullet
            ("```sh\nuv run x", True, True),  # and a top-level fence
        ],
    )
    def test_numbered_item_interrupts_a_paragraph_only_at_one(self, text, after_paragraph, closed):
        """The fence is closed only where Markdown reads it as open."""
        assert (_close_open_fence(text, after_paragraph) != text) is closed

    @pytest.mark.parametrize(
        "body",
        [
            # a continuation line is part of the item, so "2." is its sibling, not prose
            "1. first\n   continuation\n2. ```sh\n   uv run x\n   ```",
            # a setext underline ends the paragraph
            "Heading\n=======\n2. ```sh\n   uv run x\n   ```",
            "Heading\n-------\n2. ```sh\n   uv run x\n   ```",
            "- first\nlazy text\n2. ```sh\n   uv run x\n   ```",
        ],
    )
    @pytest.mark.parametrize("saved", [0, 7])
    def test_balanced_ordered_list_fence_body_is_unchanged(self, tmp_path, body, saved):
        """No stray fence line lands before the next recommendation (exact body, not counts)."""
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        final = _merge_into_file(context_file, recommendations)
        assert f"\n{body}\n\n### Second\n- plain bullet" in final

        applied = []
        for _ in range(3):
            context_file.write_text(_merge_into_file(context_file, recommendations))
            applied.append(context_file.read_text())
        assert applied[0] == applied[1] == applied[2]
        assert f"\n{body}\n\n### Second\n- plain bullet" in applied[2]

    @pytest.mark.parametrize(
        ("body", "closing"),
        [
            ("1. first\n   continuation\n2. ```sh\n   uv run x", "   ```"),
            ("Heading\n=======\n2. ```sh\n   uv run x", "   ```"),
        ],
    )
    def test_unclosed_ordered_list_fence_is_closed_once(self, body, closing):
        assert _close_open_fence(body) == f"{body}\n{closing}"
        assert _close_open_fence(f"{body}\n{closing}") == f"{body}\n{closing}"

    @pytest.mark.parametrize(
        ("text", "closing"),
        [
            ("text\n2. ```sh\n   uv run x", None),  # prose: not a list item, so no fence at all
            ("1. a\n   ```sh\n   x\n    ```", None),  # a closer may sit one column deeper
            ("- a\n  - ```sh\n    x", "    ```"),  # a nested item: closed at its content indent
            ("> ```sh\n> x", "> ```"),  # a blockquote keeps its prefix
            ("- > ```sh\n  > x", "  > ```"),
            ("text\n-", None),  # a setext underline, not an empty list item
            ("Heading\n-\n  ```sh\n  x\n  ```", None),
            ("Heading\n-\n  ```sh\n  x", "  ```"),  # after the heading the fence is top level
        ],
    )
    def test_a_fence_is_closed_only_where_commonmark_leaves_it_open(self, text, closing):
        """Nested lists and blockquotes are read by the parser, not guessed at."""
        expected = text if closing is None else f"{text}\n{closing}"
        assert _close_open_fence(text) == expected
        assert _close_open_fence(expected) == expected
        assert _open_fence_at_end(text, False) is (closing is not None)

    @pytest.mark.parametrize("saved", [0, 7])
    def test_generated_balanced_bodies_are_never_changed(self, tmp_path, saved):
        """Differential property: a balanced body is kept byte for byte, and stable on re-apply."""
        for seed in range(400):
            body, _ = _markdown_body(random.Random(seed), saved > 0, unclosed=False)
            assert not _open_fence_at_end(body, saved > 0), (seed, body)
            assert _close_open_fence(body, saved > 0) == body, (seed, body)
            if seed % 4:
                continue
            context_file = tmp_path / f"{saved}-{seed}.md"
            recommendations = [
                _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
                _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
            ]
            applied = _apply_thrice(context_file, recommendations)
            assert f"\n{body}\n\n### Second\n- plain bullet" in applied[0], (seed, body)
            assert applied[0] == applied[1] == applied[2], (seed, body)
            _assert_reapply_is_idempotent(applied, (seed, body))

    @pytest.mark.parametrize("saved", [0, 7])
    def test_generated_unclosed_bodies_are_closed_exactly_once(self, tmp_path, saved):
        for seed in range(400):
            body, closing = _markdown_body(random.Random(seed), saved > 0, unclosed=True)
            closed = f"{body}\n{closing}"
            assert _open_fence_at_end(body, saved > 0), (seed, body)
            assert _close_open_fence(body, _after_paragraph(body, saved > 0)) == closed, (
                seed,
                body,
            )
            assert _close_open_fence(closed, saved > 0) == closed, (seed, body)
            if seed % 4:
                continue
            context_file = tmp_path / f"{saved}-{seed}.md"
            recommendations = [
                _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
                _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
            ]
            applied = _apply_thrice(context_file, recommendations)
            assert f"\n{closed}\n\n### Second\n- plain bullet" in applied[0], (seed, body)
            assert applied[0] == applied[1] == applied[2], (seed, body)
            _assert_reapply_is_idempotent(applied, (seed, body))

    @pytest.mark.parametrize(
        ("body", "closing"),
        [
            # the exact case from review: a top-level fence indented 1 column after a bullet
            ("- Use uv\n ```sh\nuv run x", " ```"),
            ("- Use uv\n ~~~\nuv run x", " ~~~"),
            ("1. Use uv\n  ```sh\nuv run x", "  ```"),
            ("- Use uv\n\n ```sh\nuv run x", " ```"),
            ("- Use uv\n  continuation\n ```sh\nuv run x", " ```"),
        ],
    )
    @pytest.mark.parametrize("saved", [0, 7])
    def test_fence_indented_less_than_the_list_item_is_top_level(
        self, tmp_path, body, closing, saved
    ):
        """It sits outside the list, so the unindented command is inside it and gets closed."""
        closed = f"{body}\n{closing}"
        assert _close_open_fence(body, _after_paragraph(body, saved > 0)) == closed
        assert _close_open_fence(closed, saved > 0) == closed
        assert _open_fence_at_end(body, saved > 0)
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text("# mine\n")
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        applied = _apply_thrice(context_file, recommendations)

        assert f"\n{closed}\n\n### Second\n- plain bullet" in applied[0]
        _assert_reapply_is_idempotent(applied, body)

    @pytest.mark.parametrize(
        "body",
        [
            "- Use uv\n ```sh\nuv run x\n ```",
            "- Use uv\n ```sh\n uv run x\n ```",
            "1. Use uv\n  ~~~\nuv run x\n  ~~~",
            # in the item: indented at its content, so a fence inside the list
            "- Use uv\n  ```sh\n  uv run x\n  ```",
            "- Use uv\n  - nested\n  ```sh\n  uv run x\n  ```",
        ],
    )
    def test_balanced_fence_after_a_list_item_gets_no_extra_fence(self, tmp_path, body):
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        applied = _apply_thrice(context_file, recommendations)

        assert f"\n{body}\n\n### Second\n- plain bullet" in applied[0]
        _assert_reapply_is_idempotent(applied, body)

    @pytest.mark.parametrize(
        ("body", "closing"),
        [
            # the list item's fence ends at the dedent; the blockquote's runs to the end
            ("=======\n* item\n   ```sh\n> ```sh", "> ```"),
            ("- ```sh\n  ```\n  ```sh\n  ~~~\n- Use uv", None),
            # the dedented " ~~~" leaves the list and opens the fence that runs to the end
            ("    ```sh\n   uv run x\n* item\n  ```sh\n ~~~\n  - ```sh\n+ item\n ```sh", " ~~~"),
            ("- Use uv\n    - deeper\n=======\n  continuation\n  ~~~\nuv run x\n ```sh", " ```"),
            # the second block's own fence line closes the first block's open fence
            ("   uv run x\n> quote\nuv run x\n2. ```sh\n   ```\n  - nested", None),
        ],
    )
    @pytest.mark.parametrize("saved", [0, 7])
    def test_nested_bodies_follow_commonmark_and_keep_user_text(
        self, tmp_path, body, closing, saved
    ):
        """Bodies the hand-written tracker could only leave open: the parser reads them.

        The fence that runs to the end is closed, the next recommendation stays a heading,
        hand-written text before and after our block is kept byte for byte, and re-applying
        keeps one block.
        """
        closed = body if closing is None else f"{body}\n{closing}"
        assert _close_open_fence(body, _after_paragraph(body, saved > 0)) == closed
        assert _open_fence_at_end(body, saved > 0) is (closing is not None)
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        applied = _apply_between_hand_written_text(context_file, recommendations)

        _assert_hand_written_text_survives(applied, body)
        _assert_recommendations_stay_outside_code(applied, closed, body)
        _assert_reapply_is_idempotent(applied, body)

    @pytest.mark.parametrize(
        ("body", "saved", "closing"),
        [
            # in an empty item the fence ends with the item at the unindented paragraph
            ("-\n  - Item\n  ```sh\n  uv run x\n\nOutside paragraph", 0, None),
            ("-\n  - Item\n  ```sh\n  uv run x\n  ```\n\nOutside paragraph", 0, None),
            ("1.\n   - Item\n   ```sh\n   uv run x\n\nOutside paragraph", 0, None),
            ("+\n  ```sh\n  uv run x\n\nOutside paragraph", 0, None),
            # right below the savings line a bare "-" would be a setext underline and a bare
            # "1." or "+" paragraph text, so the writer leaves a blank line after it and the
            # empty item still holds the fence
            ("-\n  - Item\n  ```sh\n  uv run x\n\nOutside paragraph", 7, None),
            ("-\n  - Item\n  ```sh\n  uv run x\n  ```\n\nOutside paragraph", 7, None),
            ("1.\n   - Item\n   ```sh\n   uv run x\n\nOutside paragraph", 7, None),
            ("+\n  ```sh\n  uv run x\n\nOutside paragraph", 7, None),
        ],
    )
    def test_an_empty_list_item_gets_no_stray_fence(self, tmp_path, body, saved, closing):
        """A bare marker is an item whose content indent is its width plus one.

        The fence sits in that item, and the unindented paragraph ends both. Read as a
        nested item alone, the tracker missed the dedent and added an opener that turned the
        next recommendation into code.
        """
        closed = body if closing is None else f"{body}\n{closing}"
        assert _close_open_fence(body, _after_paragraph(body, saved > 0)) == closed
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
        ]

        applied = _apply_between_hand_written_text(context_file, recommendations)

        _assert_recommendations_stay_outside_code(applied, closed, body)
        _assert_hand_written_text_survives(applied, body)

    @pytest.mark.parametrize(
        ("body", "closing"),
        [
            # review: the empty item ends at the blank line, so the fence is top level
            ("-\n\n  ```sh\npwd", "  ```"),
            ("-\n\n  ```sh\npwd\n  ```", None),
            ("1.\n\n   ```sh\npwd", "   ```"),
            # review: "Note" is a top-level paragraph, so "2. ```sh" continues it as prose
            ("*\n\n  Note\n2. ```sh", None),
            ("*\n\n  Note\n2. ```sh\n   pwd", None),
        ],
    )
    @pytest.mark.parametrize("saved", [0, 7])
    def test_an_empty_item_does_not_hold_content_after_a_blank_line(
        self, tmp_path, body, closing, saved
    ):
        """An empty item cannot start with a blank line, so what follows is outside the list."""
        closed = body if closing is None else f"{body}\n{closing}"
        assert _close_open_fence(body, _after_paragraph(body, saved > 0)) == closed
        assert _open_fence_at_end(body, saved > 0) is (closing is not None)
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- Use uv"),
        ]

        applied = _apply_between_hand_written_text(context_file, recommendations)

        _assert_hand_written_text_survives(applied, body)
        _assert_recommendations_stay_outside_code(applied, closed, body)
        _assert_reapply_is_idempotent(applied, body)

    @pytest.mark.parametrize(
        ("body", "closing"),
        [
            # review: a bare marker cannot interrupt a paragraph, so the fence is top level
            ("Run the following:\n+\n   ```sh\npwd", "   ```"),
            ("Run the following:\n*\n  ~~~\npwd", "  ~~~"),
            ("Run the following:\n1.\n   ```sh\npwd", "   ```"),
            ("Run the following:\n+\n   ```sh\npwd\n   ```", None),
        ],
    )
    @pytest.mark.parametrize("saved", [0, 7])
    def test_a_bare_marker_after_prose_does_not_block_fence_repair(
        self, tmp_path, body, closing, saved
    ):
        closed = body if closing is None else f"{body}\n{closing}"
        assert _close_open_fence(body, _after_paragraph(body, saved > 0)) == closed
        assert _open_fence_at_end(body, saved > 0) is (closing is not None)
        context_file = tmp_path / "CLAUDE.local.md"
        recommendations = [
            _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
            _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- Use uv"),
        ]

        applied = _apply_between_hand_written_text(context_file, recommendations)

        _assert_hand_written_text_survives(applied, body)
        _assert_recommendations_stay_outside_code(applied, closed, body)
        _assert_reapply_is_idempotent(applied, body)

    def test_fences_in_a_list_after_an_empty_item_do_not_expose_a_fenced_example(self, tmp_path):
        """Review: the example's markers stay code, and only the real block is replaced."""
        hand_written = (
            "# Notes\n\n1.\n2. ```sh\n   pwd\n   ```\n\n    ```text\n    /work\n   ```\n\n"
            f"```\n{_MARKER_START}\nEXAMPLE_SENTINEL\n{_MARKER_END}\n```\n\n"
        )
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text(
            f"{hand_written}{_MARKER_START}\n## Headroom Learned Patterns\n\n"
            f"### Tooling\n- old bullet\n\n{_MARKER_END}\n"
        )
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        applied = _apply_thrice(context_file, [recommendation])

        for text in applied:
            assert text.startswith(hand_written)
            span = _find_managed_block(text)
            assert span is not None and span[0] == len(hand_written)
            assert "- Use uv" in text[len(hand_written) :]
            assert "- old bullet" not in text
        _assert_reapply_is_idempotent([t[len(hand_written) :] for t in applied], "example")

    @pytest.mark.parametrize(
        ("body", "closing"),
        [
            ("-\n  ```sh\n  uv run x", "  ```"),
            ("-\n  - Item\n  ```sh\n  uv run x", "  ```"),
            ("1.\n   ```sh\n   uv run x", "   ```"),
        ],
    )
    def test_an_unclosed_fence_in_an_empty_list_item_is_closed_at_the_item_indent(
        self, body, closing
    ):
        assert _close_open_fence(body) == f"{body}\n{closing}"
        assert _close_open_fence(f"{body}\n{closing}") == f"{body}\n{closing}"

    def test_a_block_that_lost_its_end_marker_never_takes_hand_written_text(self, tmp_path):
        """A closed Markdown example of the markers later in the file is not its end.

        Without a visible end marker the block is not found, and the file is left
        exactly as it was: no guessed end, no second block appended.
        """
        example = (
            f"```markdown\n{_MARKER_START}\n## Headroom Learned Patterns\n\n"
            f"### Example\n- EXAMPLE_SENTINEL\n\n{_MARKER_END}\n```\n"
        )
        broken = f"{_MARKER_START}\n## Headroom Learned Patterns\n\n### Old\n- Old advice\n\n"
        team = "## Team instructions\n\nNever delete this section.\n\n"
        context_file = tmp_path / "CLAUDE.local.md"
        original = f"# mine\n\n{broken}{team}How the block looks:\n\n{example}"
        context_file.write_text(original)
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        for _ in range(3):
            with pytest.raises(_HiddenBlockError):
                _merge_into_file(context_file, [recommendation])
        assert context_file.read_text() == original

    def test_a_fenced_example_with_a_heading_is_not_carried_forward_as_advice(self, tmp_path):
        """Nothing is recovered from a block whose end marker a fence hides.

        The fence runs to the end of the file, so an appended block would be hidden in it
        too: the file is left unchanged instead of growing one invisible copy per apply.
        """
        context_file = tmp_path / "CLAUDE.local.md"
        original = (
            f"{_MARKER_START}\n## Headroom Learned Patterns\n\n### Old\n- Item\n> Note\n"
            f"  ```md\n### Example\n- Sample advice\n\n{_MARKER_END}\n"
        )
        context_file.write_text(original)
        recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")

        for _ in range(3):
            with pytest.raises(_HiddenBlockError):
                _merge_into_file(context_file, [recommendation])
        assert context_file.read_text() == original  # one "### Example", no new section

    @pytest.mark.parametrize(
        "body",
        [
            "Example:\n\n```md\n### Inside\n- Sample advice",  # unclosed: the writer closes it
            "Example:\n\n```md\n### Inside\n- Sample advice\n```",
        ],
    )
    def test_a_heading_inside_a_fenced_example_is_carried_forward_as_body(self, tmp_path, body):
        """Carry-forward splits only at top-level headings, never at a heading line in code."""
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text(
            _merge_into_file(
                context_file,
                [
                    _rec(RecommendationTarget.CONTEXT_FILE, "Example", body),
                    _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
                ],
            )
        )
        closed = _close_open_fence(body)
        assert closed.endswith("\n```")

        unrelated = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")
        for _ in range(2):
            context_file.write_text(_merge_into_file(context_file, [unrelated]))
            text = context_file.read_text()

            assert f"\n### Example\n{closed}\n\n### Second\n" in text
            assert text.count("### Inside") == 1
            assert [r.section for r in _parse_prior_recommendations(text)] == [
                "Tooling",
                "Example",
                "Second",
            ]
            _assert_heading_outside_code(text, "### Second", body)
            assert text.count(_MARKER_START) == 1
            assert text.count(_MARKER_END) == 1

    @pytest.mark.parametrize("saved", [0, 7])
    def test_arbitrary_line_soup_never_touches_user_text(self, tmp_path, saved):
        """Safety and the invariant for ANY body.

        The soup mixes indented and nested fences, tabs, blockquotes, setext, inline code and
        empty items. At most a closing fence line is appended, a body CommonMark reads as
        balanced is kept byte for byte, the next recommendation stays a heading, hand-written
        text before and after the block is kept byte for byte, and re-applying keeps exactly
        one block and stops changing.
        """
        context_file = tmp_path / "CLAUDE.local.md"
        for seed in range(200):
            body = _soup_body(random.Random(seed))
            after = _after_paragraph(body, saved > 0)  # no blank line below the savings line
            closed = _close_open_fence(body, after)
            assert _close_open_fence(closed, after) == closed, (seed, body)
            assert closed == body or closed.startswith(f"{body}\n"), (seed, body)
            assert closed == body or closed.count("\n") == body.count("\n") + 1, (seed, body)
            assert closed == body or _open_fence_at_end(body, after), (seed, body)
            recommendations = [
                _rec(RecommendationTarget.CONTEXT_FILE, "First", body, saved),
                _rec(RecommendationTarget.CONTEXT_FILE, "Second", "- plain bullet"),
            ]
            applied = _apply_between_hand_written_text(context_file, recommendations)
            _assert_hand_written_text_survives(applied, (seed, body))
            _assert_recommendations_stay_outside_code(applied, closed, (seed, body))
            _assert_reapply_is_idempotent(applied, (seed, body))
            context_file.write_text("# mine\n")
            _assert_reapply_is_idempotent(
                _apply_thrice(context_file, recommendations), (seed, body)
            )

    def test_memory_md_carry_forward(self, tmp_path):
        """Carry-forward also works for MEMORY.md."""
        proj = _project(tmp_path)
        memory_md = proj.data_path / "memory" / "MEMORY.md"
        memory_md.write_text(
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n"
            "*Auto-generated by `headroom learn` on 2026-01-01 — do not edit manually*\n\n"
            "### User Workflow Preferences\n"
            "- User rejects sleep-based polling\n\n"
            f"{_MARKER_END}\n"
        )

        writer = ClaudeCodeWriter()
        recs = [
            _rec(RecommendationTarget.MEMORY_FILE, "Related Codebases", "- web app at ~/Code/web")
        ]
        writer.write(recs, proj, dry_run=False)

        content = memory_md.read_text()
        assert "User rejects sleep-based polling" in content
        assert "web app at ~/Code/web" in content

    def test_section_without_tokens_annotation_round_trips(self, tmp_path):
        """Prior sections emitted without a tokens annotation must still carry forward cleanly."""
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.local.md"
        claude_md.write_text(
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n"
            "*Auto-generated by `headroom learn` on 2026-01-01 — do not edit manually*\n\n"
            "### Misc\n"
            "- one-liner pattern\n\n"
            f"{_MARKER_END}\n"
        )

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Other", "- new one")]
        writer.write(recs, proj, dry_run=False)

        content = claude_md.read_text()
        assert "### Misc" in content
        assert "one-liner pattern" in content
        # No spurious tokens annotation injected for a prior that didn't have one
        misc_idx = content.index("### Misc")
        after_misc = content[misc_idx : misc_idx + 200]
        assert "tokens/session saved" not in after_misc

    def test_appends_to_existing_memory_md(self, tmp_path):
        proj = _project(tmp_path)
        memory_md = proj.data_path / "memory" / "MEMORY.md"
        memory_md.write_text("# Existing Memory\n\nSome facts.\n")

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.MEMORY_FILE, "Retry Prevention", "- New pattern")]
        writer.write(recs, proj, dry_run=False)

        content = memory_md.read_text()
        assert "Existing Memory" in content
        assert "Some facts" in content
        assert "New pattern" in content


def _legacy_block(section: str, body: str) -> str:
    return (
        f"# My Project\n\nExisting instructions.\n\n{_MARKER_START}\n"
        "## Headroom Learned Patterns\n"
        "*Auto-generated by `headroom learn` on 2026-01-01 — do not edit manually*\n\n"
        f"### {section}\n{body}\n\n"
        f"{_MARKER_END}\n"
    )


class TestContextTargetOverride:
    """--target / set_context_target controls where CONTEXT_FILE recs are written."""

    def test_target_override_relative_path(self, tmp_path):
        proj = _project(tmp_path)
        writer = ClaudeCodeWriter()
        writer.set_context_target("CLAUDE.md")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        writer.write(recs, proj, dry_run=False)

        # Explicit target opts back into the team-shared CLAUDE.md.
        assert (proj.project_path / "CLAUDE.md").exists()
        assert "Use uv" in (proj.project_path / "CLAUDE.md").read_text()
        assert not (proj.project_path / "CLAUDE.local.md").exists()

    def test_target_override_via_constructor(self, tmp_path):
        proj = _project(tmp_path)
        writer = ClaudeCodeWriter(context_target="docs/LEARNINGS.md")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        writer.write(recs, proj, dry_run=False)

        target = proj.project_path / "docs" / "LEARNINGS.md"
        assert target.exists()
        assert "Use uv" in target.read_text()

    def test_target_absolute_path(self, tmp_path):
        proj = _project(tmp_path)
        abs_target = tmp_path / "elsewhere" / "NOTES.md"
        writer = ClaudeCodeWriter(context_target=str(abs_target))
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        writer.write(recs, proj, dry_run=False)

        assert abs_target.exists()
        assert "Use uv" in abs_target.read_text()


class TestLegacyClaudeMdMigration:
    """A stale headroom block in the shared CLAUDE.md migrates to CLAUDE.local.md."""

    def test_migrates_block_and_strips_legacy(self, tmp_path):
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        claude_md.write_text(_legacy_block("Build Commands", "- cargo check from src-tauri/"))

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        result = writer.write(recs, proj, dry_run=False)

        # Hand-written content stays in CLAUDE.md; the headroom block is gone.
        legacy = claude_md.read_text()
        assert "Existing instructions." in legacy
        assert _MARKER_START not in legacy
        assert "Build Commands" not in legacy

        # CLAUDE.local.md now owns the migrated section AND the new one.
        local = (proj.project_path / "CLAUDE.local.md").read_text()
        assert "### Build Commands" in local
        assert "cargo check from src-tauri/" in local
        assert "### Environment" in local
        assert "Use uv" in local
        assert local.count(_MARKER_START) == 1

        # The migration is surfaced to the user.
        assert any("CLAUDE.md" in w for w in result.warnings)

    def test_block_only_claude_md_is_removed(self, tmp_path):
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        # CLAUDE.md holds nothing but the Headroom block (no hand-written content).
        claude_md.write_text(
            f"{_MARKER_START}\n## Headroom Learned Patterns\n\n"
            "### Build Commands\n- cargo check\n\n"
            f"{_MARKER_END}\n"
        )

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        result = writer.write(recs, proj, dry_run=False)

        # The empty husk is deleted rather than left behind as an empty file.
        assert not claude_md.exists()
        local = (proj.project_path / "CLAUDE.local.md").read_text()
        assert "### Build Commands" in local
        assert "### Environment" in local
        assert any("Removed" in w for w in result.warnings)

    def test_dry_run_block_only_claude_md_not_removed(self, tmp_path):
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        original = (
            f"{_MARKER_START}\n## Headroom Learned Patterns\n\n"
            "### Build Commands\n- cargo check\n\n"
            f"{_MARKER_END}\n"
        )
        claude_md.write_text(original)

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        result = writer.write(recs, proj, dry_run=True)

        # Dry run leaves the file on disk but still previews the removal.
        assert claude_md.read_text() == original
        assert any("Removed" in w for w in result.warnings)

    def test_dry_run_migration_writes_nothing(self, tmp_path):
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        original = _legacy_block("Build Commands", "- cargo check")
        claude_md.write_text(original)

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        result = writer.write(recs, proj, dry_run=True)

        # Nothing written on disk, but the warning still fires for the preview.
        assert claude_md.read_text() == original
        assert not (proj.project_path / "CLAUDE.local.md").exists()
        assert any("CLAUDE.md" in w for w in result.warnings)

    def test_no_migration_when_local_already_owns_block(self, tmp_path):
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        legacy = _legacy_block("Build Commands", "- cargo check")
        claude_md.write_text(legacy)
        local_md = proj.project_path / "CLAUDE.local.md"
        local_md.write_text(
            f"{_MARKER_START}\n## Headroom Learned Patterns\n\n"
            "### Environment\n- prior local note\n\n"
            f"{_MARKER_END}\n"
        )

        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- fresh note")]
        result = writer.write(recs, proj, dry_run=False)

        # CLAUDE.md is left untouched (local is already the source of truth).
        assert claude_md.read_text() == legacy
        assert not result.warnings
        local = local_md.read_text()
        assert "fresh note" in local
        assert "prior local note" not in local

    def test_target_override_skips_migration(self, tmp_path):
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        legacy = _legacy_block("Build Commands", "- cargo check")
        claude_md.write_text(legacy)

        writer = ClaudeCodeWriter()
        writer.set_context_target("CLAUDE.md")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        result = writer.write(recs, proj, dry_run=False)

        # Explicit CLAUDE.md target merges in place, no migration warning.
        assert not result.warnings
        content = claude_md.read_text()
        assert "### Environment" in content
        assert "### Build Commands" in content


_HTML_EXAMPLES = {
    "textarea": (
        f"<textarea>\n```md\n{_MARKER_START}\nDo not force-push.\n{_MARKER_END}\n```\n</textarea>\n"
    ),
    "pre": f"<pre>\n{_MARKER_START}\nDo not force-push.\n{_MARKER_END}\n</pre>\n",
    "div": f"<div>\n{_MARKER_START}\nDo not force-push.\n{_MARKER_END}\n</div>\n",
}


def _real_block(section: str, body: str) -> str:
    return (
        f"{_MARKER_START}\n## Headroom Learned Patterns\n\n### {section}\n{body}\n\n{_MARKER_END}\n"
    )


@pytest.mark.parametrize("kind", sorted(_HTML_EXAMPLES))
class TestHandwrittenHtmlExamples:
    """Marker lines inside a longer HTML block are hand-written content, never a boundary."""

    def test_an_example_alone_is_not_a_block(self, kind):
        assert _find_managed_block(f"# Guide\n\n{_HTML_EXAMPLES[kind]}") is None

    def test_apply_leaves_a_file_with_only_the_example_unchanged(self, tmp_path, kind):
        """With marker lines but no block, whether they hide an older block is not knowable."""
        example = _HTML_EXAMPLES[kind]
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text(f"# Guide\n\n{example}", encoding="utf-8", newline="\n")

        with pytest.raises(_HiddenBlockError, match="unchanged"):
            _merge_into_file(
                context_file, [_rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")]
            )
        assert context_file.read_text(encoding="utf-8") == f"# Guide\n\n{example}"

    def test_apply_replaces_only_the_real_block(self, tmp_path, kind):
        example = _HTML_EXAMPLES[kind]
        before = f"# Guide\n\n{example}\n"
        context_file = tmp_path / "CLAUDE.local.md"
        context_file.write_text(
            before + _real_block("Environment", "- old bullet") + "\nTail.\n",
            encoding="utf-8",
            newline="\n",
        )

        final = _merge_into_file(
            context_file, [_rec(RecommendationTarget.CONTEXT_FILE, "Tooling", "- Use uv")]
        )

        assert final.startswith(before)
        assert final.endswith("\nTail.\n")
        assert "- Use uv" in final
        assert final.count("## Headroom Learned Patterns") == 1  # replaced, not appended
        assert final.count("Do not force-push.") == 1

    def test_migration_leaves_the_example_in_claude_md(self, tmp_path, kind):
        example = _HTML_EXAMPLES[kind]
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        claude_md.write_text(
            f"# My Project\n\n{example}\n" + _real_block("Build Commands", "- cargo check"),
            encoding="utf-8",
            newline="\n",
        )

        ClaudeCodeWriter().write(
            [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")],
            proj,
            dry_run=False,
        )

        legacy = claude_md.read_text(encoding="utf-8")
        assert example in legacy
        assert "Build Commands" not in legacy
        local = (proj.project_path / "CLAUDE.local.md").read_text(encoding="utf-8")
        assert "### Build Commands" in local
        assert local.count("Do not force-push.") == 0

    def test_example_only_claude_md_is_not_migrated(self, tmp_path, kind):
        example = _HTML_EXAMPLES[kind]
        proj = _project(tmp_path)
        claude_md = proj.project_path / "CLAUDE.md"
        text = f"# My Project\n\n{example}"
        claude_md.write_text(text, encoding="utf-8", newline="\n")

        result = ClaudeCodeWriter().write(
            [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")],
            proj,
            dry_run=False,
        )

        assert claude_md.read_text(encoding="utf-8") == text
        assert not result.warnings

    def test_strip_keeps_the_example(self, kind):
        example = _HTML_EXAMPLES[kind]
        text = f"# Guide\n\n{example}\n" + _real_block("Environment", "- old bullet")
        assert _strip_marker_block(text) == f"# Guide\n\n{example.rstrip()}\n"


@pytest.mark.parametrize("body", ["<pre>\nnever closed", "<textarea>\nx", "<script>\nx"])
def test_a_body_ending_in_unterminated_raw_html_keeps_one_block(tmp_path, body):
    """The end marker must stay findable, or every apply appends another block."""
    context_file = tmp_path / "CLAUDE.local.md"
    recommendation = _rec(RecommendationTarget.CONTEXT_FILE, "Tooling", body)
    for _ in range(3):
        context_file.write_text(
            _merge_into_file(context_file, [recommendation]), encoding="utf-8", newline="\n"
        )
    assert context_file.read_text(encoding="utf-8").count(_MARKER_START) == 1


def test_a_block_with_text_directly_around_its_markers_is_still_found():
    """Earlier versions wrote the block with no blank line before the start marker."""
    text = f"Intro line\n{_real_block('Environment', '- bullet')}"
    span = _find_managed_block(text)
    assert span is not None
    assert text[span[0] : span[1]].startswith(_MARKER_START)
    assert text[span[0] : span[1]].endswith(_MARKER_END)


def _apply(path: Path, recommendations: list[Recommendation]) -> str:
    text = _merge_into_file(path, recommendations)
    path.write_text(text, encoding="utf-8", newline="\n")
    return text


_AMBIGUOUS_FILES = {
    # an older block whose own <pre> hides its end marker: neither duplicated nor guessed
    "legacy_pre": _legacy_block("Output", "<pre>\nSample output") + "\nTail notes.\n",
    # two end marker lines after the start: which one ends the block is not knowable
    "two_ends": _legacy_block("Output", "<pre>\nSample output") + f"\nExample:\n{_MARKER_END}\n",
    # the user's own unclosed <pre> before the block hides its start marker
    "hidden_start": f"# Notes\n\n<pre>\nmy log\n\n{_real_block('Environment', '- bullet')}",
    # an unmatched start, a hand-written rule, then a closed example quoting the end marker
    "start_then_closed_example": (
        f"# Notes\n\n{_MARKER_START}\n- Never force-push\n\n<pre>\n{_MARKER_END}\n</pre>\n"
    ),
    # a legacy Output body opens <pre>, which hides the later Testing heading and the end
    "hidden_later_heading": (
        f"# My Project\n\n{_MARKER_START}\n## Headroom Learned Patterns\n\n"
        f"### Output\n<pre>\nSample output\n\n### Testing\n- Run make test\n\n{_MARKER_END}\n"
    ),
}


@pytest.mark.parametrize("kind", sorted(_AMBIGUOUS_FILES))
def test_a_block_that_cannot_be_found_whole_leaves_the_file_unchanged(tmp_path, kind):
    """No guessed span is replaced and no second block is appended, on any apply."""
    proj = _project(tmp_path)
    context_file = proj.project_path / "CLAUDE.local.md"
    context_file.write_text(_AMBIGUOUS_FILES[kind], encoding="utf-8", newline="\n")
    before = context_file.read_bytes()

    for _ in range(2):
        result = ClaudeCodeWriter().write(
            [_rec(RecommendationTarget.CONTEXT_FILE, "Output", "- Use less")],
            proj,
            dry_run=False,
        )

        assert context_file.read_bytes() == before
        assert context_file not in result.content_by_file
        assert any(str(context_file) in w and "unchanged" in w for w in result.warnings)


def test_migration_keeps_claude_md_when_the_target_hides_the_block(tmp_path):
    proj = _project(tmp_path)
    claude_md = proj.project_path / "CLAUDE.md"
    legacy = _legacy_block("Build Commands", "- cargo check")
    claude_md.write_text(legacy, encoding="utf-8", newline="\n")
    local = proj.project_path / "CLAUDE.local.md"
    local.write_text("# Notes\n\n<pre>\nmy log\n", encoding="utf-8", newline="\n")

    result = ClaudeCodeWriter().write(
        [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")],
        proj,
        dry_run=False,
    )

    assert claude_md.read_text(encoding="utf-8") == legacy
    assert local.read_text(encoding="utf-8") == "# Notes\n\n<pre>\nmy log\n"
    assert any("unchanged" in w for w in result.warnings)


def _shared_testing_block(proj: ProjectInfo) -> tuple[Path, str]:
    claude_md = proj.project_path / "CLAUDE.md"
    legacy = _legacy_block("Testing", "- Run make test")
    claude_md.write_text(legacy, encoding="utf-8", newline="\n")
    return claude_md, legacy


def test_migration_writes_nothing_when_the_combined_block_would_be_hidden(tmp_path, monkeypatch):
    """CLAUDE.md is cleaned only after the target took old and new learnings together."""
    import headroom.learn.writer as writer_module

    real_build = writer_module._build_section

    def build_hidden_with_output(recommendations: list[Recommendation]) -> str:
        # stands in for a new body the repair cannot fix: it hides the end marker
        section = real_build(recommendations)
        if any(r.section == "Output" for r in recommendations):
            section = section.replace(f"\n{_MARKER_END}", f"\n<pre>\n{_MARKER_END}")
        return section

    monkeypatch.setattr(writer_module, "_build_section", build_hidden_with_output)
    proj = _project(tmp_path)
    claude_md, legacy = _shared_testing_block(proj)
    local = proj.project_path / "CLAUDE.local.md"

    for dry_run in (True, False):
        result = ClaudeCodeWriter().write(
            [_rec(RecommendationTarget.CONTEXT_FILE, "Output", "- Use less")],
            proj,
            dry_run=dry_run,
        )

        assert claude_md.read_text(encoding="utf-8") == legacy
        assert not local.exists()
        assert result.content_by_file == {}
        assert any(str(local) in w and "unchanged" in w for w in result.warnings)


def test_migration_with_an_html_body_that_hides_a_fence_keeps_every_learning(tmp_path):
    """Devin's case: <pre> and an unclosed fence in a new body; Testing must not be lost."""
    proj = _project(tmp_path)
    claude_md, _ = _shared_testing_block(proj)
    output = _rec(RecommendationTarget.CONTEXT_FILE, "Output", "<pre>\n```sh\nmake test")

    ClaudeCodeWriter().write([output], proj, dry_run=False)

    local = (proj.project_path / "CLAUDE.local.md").read_text(encoding="utf-8")
    assert "### Testing\n- Run make test\n" in local
    assert "### Output\n" in local
    assert "Testing" not in claude_md.read_text(encoding="utf-8")


def test_html_repair_closes_the_block_inside_its_own_body(tmp_path):
    """The open <pre> is closed at the end of its body; the fence it held stays text and
    the next heading stays out."""
    context_file = tmp_path / "CLAUDE.local.md"
    recommendations = [
        _rec(RecommendationTarget.CONTEXT_FILE, "Output", "<pre>\n```sh\nmake test"),
        _rec(RecommendationTarget.CONTEXT_FILE, "Testing", "- Run make test"),
    ]
    md = MarkdownIt("commonmark")

    for _ in range(3):
        text = _apply(context_file, recommendations)
        assert text.count(_MARKER_START) == 1
        assert text.count(_MARKER_END) == 1
        assert _find_managed_block(text) == (0, len(text) - 1)
        assert "### Output\n<pre>\n```sh\nmake test\n</pre>\n" in text
        headings = [t.content for t in md.parse(text) if t.type == "inline" and t.level == 1]
        assert "Testing" in headings
        prior = _parse_prior_recommendations(text)
        assert [r.section for r in prior] == ["Output", "Testing"]


def test_html_repair_escapes_an_opener_an_html_reader_could_not_close(tmp_path):
    """An unfinished attribute quote would swallow an appended </pre> and every later
    rule in an HTML preview, so that opener is escaped instead."""
    context_file = tmp_path / "CLAUDE.local.md"
    recommendations = [
        _rec(RecommendationTarget.CONTEXT_FILE, "Output", '<pre class="sample\nSample output'),
        _rec(RecommendationTarget.CONTEXT_FILE, "Testing", "- Run make test"),
    ]

    for _ in range(3):
        text = _apply(context_file, recommendations)
        assert '### Output\n&lt;pre class="sample\nSample output\n' in text
        assert "</pre>" not in text
        assert [r.section for r in _parse_prior_recommendations(text)] == ["Output", "Testing"]


def test_an_escaped_html_opener_keeps_literal_headings_in_its_rule(tmp_path):
    """Escaping an opener that cannot be closed must not turn a literal "### " line it
    held into a separate rule, or updating that heading deletes this rule's text."""
    context_file = tmp_path / "CLAUDE.local.md"
    legacy = "Keep the legacy procedure for comparison."
    _apply(
        context_file,
        [
            _rec(
                RecommendationTarget.CONTEXT_FILE,
                "Recovery",
                f'<pre class="sample\n### Deployment\n{legacy}',
            ),
            _rec(RecommendationTarget.CONTEXT_FILE, "Deployment", "<pre>\nmake deploy\n</pre>"),
        ],
    )
    for _ in range(2):
        text = _apply(
            context_file, [_rec(RecommendationTarget.CONTEXT_FILE, "Deployment", "- make ship")]
        )
        prior = _parse_prior_recommendations(text)
        assert [r.section for r in prior] == ["Deployment", "Recovery"]
        assert legacy in prior[1].content
        assert "\\### Deployment" in prior[1].content


def test_a_multiline_title_becomes_one_heading_line(tmp_path):
    """A title split across lines cannot leave a continuation that opens raw HTML."""
    context_file = tmp_path / "CLAUDE.local.md"
    recommendations = [
        _rec(RecommendationTarget.CONTEXT_FILE, "Output\n<pre>", "- Use less"),
        _rec(RecommendationTarget.CONTEXT_FILE, "Testing", "- Run make test"),
    ]

    for _ in range(3):
        text = _apply(context_file, recommendations)
        assert text.count(_MARKER_START) == 1
        assert _find_managed_block(text) == (0, len(text) - 1)
        assert "### Output <pre>\n- Use less\n" in text
        prior = _parse_prior_recommendations(text)
        assert [r.section for r in prior] == ["Output <pre>", "Testing"]


def test_titles_that_differ_only_in_inner_spaces_stay_separate(tmp_path):
    """Joining line breaks must not merge titles whose code spans differ in spacing."""
    context_file = tmp_path / "CLAUDE.local.md"
    _apply(context_file, [_rec(RecommendationTarget.CONTEXT_FILE, "`grep  -n`", "- Two spaces")])
    text = _apply(
        context_file, [_rec(RecommendationTarget.CONTEXT_FILE, "`grep -n`", "- One space")]
    )

    assert "### `grep  -n`\n- Two spaces\n" in text
    assert "### `grep -n`\n- One space\n" in text
    assert [r.section for r in _parse_prior_recommendations(text)] == ["`grep -n`", "`grep  -n`"]


@pytest.mark.parametrize(
    "command", ["- Run `sort < input.txt`", "```sh\nsort < input.txt\n```"], ids=["inline", "fence"]
)
def test_html_repair_leaves_carried_commands_alone(tmp_path, command):
    """A carried-forward "<" in code must stay literal: the repair touches no other rule."""
    context_file = tmp_path / "CLAUDE.local.md"
    _apply(context_file, [_rec(RecommendationTarget.CONTEXT_FILE, "Commands", command)])
    output = _rec(RecommendationTarget.CONTEXT_FILE, "Output", "<pre>\nSample output")

    for _ in range(3):
        text = _apply(context_file, [output])
        assert f"### Commands\n{command}\n" in text
        assert "&lt;" not in text
        assert "### Output\n<pre>\nSample output\n</pre>\n" in text
        assert text.count(_MARKER_START) == 1
        assert _find_managed_block(text) == (0, len(text) - 1)


class TestHomeDirectoryContext:
    """The home directory keeps writing to ~/.claude/CLAUDE.md (personal global memory)."""

    def test_home_dir_writes_global_claude_md(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

        proj = ProjectInfo(
            name="home",
            project_path=fake_home,
            data_path=tmp_path / "data",
        )
        writer = ClaudeCodeWriter()
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        writer.write(recs, proj, dry_run=False)

        global_md = fake_home / ".claude" / "CLAUDE.md"
        assert global_md.exists()
        assert "Use uv" in global_md.read_text()
        assert not (fake_home / "CLAUDE.local.md").exists()


class TestParsePriorRecommendations:
    """Direct coverage for _parse_prior_recommendations edge cases."""

    def test_no_marker_block_returns_empty(self):
        """A file without any marker block yields no prior recommendations."""
        assert _parse_prior_recommendations("# Project\n\nJust a regular README.\n") == []

    def test_empty_marker_block_yields_no_recs(self):
        """A marker block with nothing between the markers yields no recs."""
        content = f"prefix\n{_MARKER_START}\n{_MARKER_END}\nsuffix\n"
        assert _parse_prior_recommendations(content) == []

    def test_marker_block_with_empty_heading_is_skipped(self):
        """A stray `### ` (empty heading) inside the block is skipped, not raised."""
        # Leading `### ` with no heading text, followed by a real section.
        content = (
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n"
            "### \n"
            "some orphan content\n"
            "\n"
            "### Real Section\n"
            "- real bullet\n"
            "\n"
            f"{_MARKER_END}\n"
        )
        recs = _parse_prior_recommendations(content)
        # Only the real section is parsed; the empty-heading entry is dropped.
        assert len(recs) == 1
        assert recs[0].section == "Real Section"
        assert "real bullet" in recs[0].content


class TestExtractMarkerBlock:
    """Direct coverage for extract_marker_block."""

    def test_returns_raw_block_when_present(self):
        """Marker block is returned verbatim with delimiters, for LLM prompts."""
        content = (
            "# Project README\n\n"
            "Some text.\n\n"
            f"{_MARKER_START}\n"
            "## Headroom Learned Patterns\n"
            "### Environment\n"
            "- Use uv run python\n"
            f"{_MARKER_END}\n"
            "Trailing text.\n"
        )
        block = extract_marker_block(content)
        assert block is not None
        assert block.startswith(_MARKER_START)
        assert block.endswith(_MARKER_END)
        assert "### Environment" in block
        assert "Use uv run python" in block
        assert "Trailing text." not in block

    def test_returns_none_when_absent(self):
        """File without any marker delimiters yields None."""
        assert extract_marker_block("# Project\n\nJust a regular README.\n") is None

    def test_returns_none_when_only_start_marker(self):
        """Partial/malformed block (start only) yields None — writer expects both delimiters."""
        content = f"prefix\n{_MARKER_START}\n### Something\n- content\n"
        assert extract_marker_block(content) is None

    def test_returns_empty_block_when_markers_are_adjacent(self):
        """A block with nothing between the markers is still returned (caller's choice what to do)."""
        content = f"prefix\n{_MARKER_START}\n{_MARKER_END}\nsuffix\n"
        block = extract_marker_block(content)
        assert block is not None
        assert block == f"{_MARKER_START}\n{_MARKER_END}"


class TestEncodingResilience:
    """Regression tests for #1202 — ``learn --apply`` must not crash merging into
    an existing context file that carries a stray non-UTF-8 byte (e.g. a legacy
    cp1252 em-dash ``0x97``)."""

    def test_read_text_tolerant_preserves_valid_utf8(self, tmp_path):
        path = tmp_path / "AGENTS.md"
        path.write_text("Use em-dashes — and arrows →.", encoding="utf-8")
        assert _read_text_tolerant(path) == "Use em-dashes — and arrows →."

    def test_read_text_tolerant_survives_stray_legacy_byte(self, tmp_path):
        # Predominantly valid UTF-8 (genuine em-dash E2 80 94) plus one stray
        # cp1252 em-dash byte (0x97) that strict UTF-8 cannot decode.
        path = tmp_path / "AGENTS.md"
        path.write_bytes("real em-dash — here\n".encode() + b"legacy \x97 byte\n")

        # The old strict read aborts the whole --apply on that single byte.
        with pytest.raises(UnicodeDecodeError):
            path.read_text(encoding="utf-8")

        text = _read_text_tolerant(path)
        # Valid UTF-8 content is preserved (no cp1252 "â€" mojibake) and the
        # stray byte is replaced rather than fatal.
        assert "real em-dash — here" in text
        assert "\x97" not in text
        assert "â€" not in text

    def test_merge_into_file_applies_over_file_with_stray_byte(self, tmp_path):
        path = tmp_path / "AGENTS.md"
        path.write_bytes("# Notes — existing\n".encode() + b"stray \x97 byte\n")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        merged = _merge_into_file(path, recs)

        assert "Use uv" in merged
        assert "Notes — existing" in merged

    def test_read_text_tolerant_normalizes_crlf_and_cr(self, tmp_path):
        path = tmp_path / "AGENTS.md"
        path.write_bytes(b"line1\r\nline2\rline3\n")
        text = _read_text_tolerant(path)
        assert text == "line1\nline2\nline3\n"

    def test_apply_does_not_accumulate_carriage_returns_on_crlf_file(self, tmp_path):
        proj = _project(tmp_path)
        writer = ClaudeCodeWriter()
        memory_md = proj.data_path / "memory" / "MEMORY.md"
        # Simulate existing Windows CRLF file
        memory_md.write_bytes(b"# Memory Index\r\n\r\n- bullet 1\r\n")

        recs = [_rec(RecommendationTarget.MEMORY_FILE, "Errors", "- rule 1")]
        writer.write(recs, proj, dry_run=False)
        writer.write(recs, proj, dry_run=False)

        raw = memory_md.read_bytes()
        assert b"\r\r" not in raw
        assert raw.count(b"\r") == raw.count(b"\r\n")


def _git(proj: ProjectInfo, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run git against the test repo, under the isolated config below."""
    return subprocess.run(["git", *args], cwd=proj.project_path, check=check, capture_output=True)


def _git_project(tmp_path: Path) -> ProjectInfo:
    """A project whose directory is a real git repo."""
    proj = _project(tmp_path)
    _git(proj, "init", "-q")
    return proj


def _exclude(proj: ProjectInfo) -> Path:
    return proj.project_path / ".git" / "info" / "exclude"


def _exclude_entries(proj: ProjectInfo) -> list[str]:
    """The repo-local exclude rules this PR is responsible for, one per line."""
    path = _exclude(proj)
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _is_ignored(proj: ProjectInfo, name: str) -> bool:
    return _git(proj, "check-ignore", "-q", "--", name, check=False).returncode == 0


class TestClaudeLocalMdStaysOutOfGit:
    """CLAUDE.local.md is only personal if git actually ignores it (#1070)."""

    @pytest.fixture(autouse=True)
    def _isolated_git_config(self, monkeypatch, tmp_path):
        """Decide these tests on the repository alone, on every machine.

        ``git check-ignore`` consults ``core.excludesFile`` from the developer's
        global and system config, and the writer shells out to it too (it skips
        adding a rule when one already covers the file). So a contributor whose
        global ignore lists CLAUDE.md or CLAUDE.local.md saw this suite fail
        while the writer was behaving correctly. Patching the environment rather
        than a helper covers the writer's own subprocess as well as ours.
        """
        absent = tmp_path / "absent-gitconfig"
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(absent))
        monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(absent))
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def test_apply_adds_exclude_entry(self, tmp_path):
        proj = _git_project(tmp_path)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        result = ClaudeCodeWriter().write(recs, proj, dry_run=False)

        assert "CLAUDE.local.md" in _exclude(proj).read_text()
        # The point is the effect, not the file contents.
        assert _is_ignored(proj, "CLAUDE.local.md")
        assert result.warnings == []

    def test_second_run_does_not_duplicate_the_entry(self, tmp_path):
        proj = _git_project(tmp_path)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        writer = ClaudeCodeWriter()

        writer.write(recs, proj, dry_run=False)
        writer.write(recs, proj, dry_run=False)

        assert _exclude(proj).read_text().count("CLAUDE.local.md") == 1

    def test_existing_gitignore_rule_is_left_alone(self, tmp_path):
        proj = _git_project(tmp_path)
        (proj.project_path / ".gitignore").write_text("CLAUDE.local.md\n")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        ClaudeCodeWriter().write(recs, proj, dry_run=False)

        assert not _exclude(proj).exists() or "CLAUDE.local.md" not in _exclude(proj).read_text()

    def test_tracked_file_warns_instead_of_excluding(self, tmp_path):
        proj = _git_project(tmp_path)
        local = proj.project_path / "CLAUDE.local.md"
        local.write_text("# prior\n")
        _git(proj, "add", "CLAUDE.local.md")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        result = ClaudeCodeWriter().write(recs, proj, dry_run=False)

        # An ignore rule does nothing for a tracked file, so say so rather than
        # staging a deletion in the user's repo on their behalf.
        assert len(result.warnings) == 1
        assert "git rm --cached CLAUDE.local.md" in result.warnings[0]
        assert not _exclude(proj).exists() or "CLAUDE.local.md" not in _exclude(proj).read_text()

    def test_dry_run_does_not_touch_exclude(self, tmp_path):
        proj = _git_project(tmp_path)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        ClaudeCodeWriter().write(recs, proj, dry_run=True)

        assert not _exclude(proj).exists() or "CLAUDE.local.md" not in _exclude(proj).read_text()

    def test_explicit_shared_target_is_never_excluded(self, tmp_path):
        proj = _git_project(tmp_path)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        ClaudeCodeWriter(context_target="CLAUDE.md").write(recs, proj, dry_run=False)

        # --target CLAUDE.md is a deliberate opt-in to the team-shared file, so
        # the writer must not add a rule for it. Assert the side effect this PR
        # actually owns - the repo's own exclude file - as well as the effect.
        assert "CLAUDE.md" not in _exclude_entries(proj)
        assert not _is_ignored(proj, "CLAUDE.md")

    def test_outside_a_git_repo_is_a_no_op(self, tmp_path):
        proj = _project(tmp_path)  # no git init
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        result = ClaudeCodeWriter().write(recs, proj, dry_run=False)

        assert (proj.project_path / "CLAUDE.local.md").exists()
        assert result.warnings == []


@pytest.mark.windows_newline
class TestNewlineContract:
    """Regression guard for #3594 / #3698 — every learn-writer write pins LF.

    This asserts the *call*, not the artifact, on purpose. The writers route
    through :func:`fsutil.write_text`, which writes with ``newline=""`` so
    ``\n`` is never translated to ``\\r\\n`` on Windows. Spying on the route
    fails the moment a writer bypasses it, on any platform — which is the
    property #3698 asked for.
    """

    def test_every_learn_writer_write_pins_lf(self, tmp_path, monkeypatch):
        proj = _project(tmp_path)
        context_rec = _rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")
        memory_rec = _rec(RecommendationTarget.MEMORY_FILE, "Errors", "- rule 1")

        # Seed a legacy CLAUDE.md that carries a headroom block *and*
        # hand-written prose, so ClaudeCodeWriter's migration branch (which
        # rewrites the cleaned CLAUDE.md) is exercised alongside the rest.
        (proj.project_path / "CLAUDE.md").write_text(
            _legacy_block("Build Commands", "- cargo check"), encoding="utf-8"
        )

        calls: list[Path] = []
        original = fsutil.write_text

        def spy(path, data, **kwargs):
            calls.append(Path(path))
            return original(path, data, **kwargs)

        monkeypatch.setattr(fsutil, "write_text", spy)

        ClaudeCodeWriter().write([context_rec, memory_rec], proj, dry_run=False)
        CodexWriter().write([context_rec, memory_rec], proj, dry_run=False)
        GeminiWriter().write([context_rec], proj, dry_run=False)
        GrokWriter().write([context_rec], proj, dry_run=False)

        assert calls, "no writes captured — this test no longer drives the writers"
        # All seven write sites in headroom/learn/writer.py are reached above and
        # go through fsutil.write_text (which pins newline=""); if a writer grows
        # a new target, this set fails loudly rather than letting an unguarded
        # write site slip in.
        assert {path.name for path in calls} == {
            "CLAUDE.local.md",  # ClaudeCodeWriter context target
            "CLAUDE.md",  # legacy-migration rewrite
            "MEMORY.md",  # ClaudeCodeWriter memory target
            "AGENTS.md",  # CodexWriter context target
            "instructions.md",  # CodexWriter memory target
            "GEMINI.md",  # GeminiWriter
            "GROK.md",  # GrokWriter
        }


@pytest.mark.parametrize("trusted", [True, False])
def test_git_probe_never_starts_a_git_shipped_by_the_checkout(monkeypatch, tmp_path, trusted):
    from headroom.learn import writer
    from tests._checkout_path import enter_checkout_subdir

    git = enter_checkout_subdir(monkeypatch, tmp_path, "git", trusted=trusted)
    started: list[str] = []
    monkeypatch.setattr(writer, "run", lambda argv, **kwargs: started.append(argv[0]))

    writer._git(tmp_path, "status")

    assert started == ([str(git)] if trusted else [])


def _symlink_or_skip(target: Path, link: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlink fixture here: {exc}")


class TestProjectSymlinkSafety:
    """Repository-committed symlinks must not redirect learn writes outside the project."""

    def test_claude_writer_refuses_symlinked_context_file(self, tmp_path):
        proj = _project(tmp_path)
        outside = tmp_path / "outside.md"
        outside.write_text("keep\n")
        _symlink_or_skip(outside, proj.project_path / "CLAUDE.local.md")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        with pytest.raises(OSError, match="symlink"):
            ClaudeCodeWriter().write(recs, proj, dry_run=False)

        assert outside.read_text() == "keep\n"

    def test_claude_writer_skips_symlinked_legacy_claude_md(self, tmp_path):
        proj = _project(tmp_path)
        outside = tmp_path / "outside.md"
        outside.write_text(_legacy_block("Build Commands", "- cargo check"))
        outside_before = outside.read_text()
        _symlink_or_skip(outside, proj.project_path / "CLAUDE.md")
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        result = ClaudeCodeWriter().write(recs, proj, dry_run=False)

        assert outside.read_text() == outside_before
        local = proj.project_path / "CLAUDE.local.md"
        assert "Use uv" in local.read_text()
        assert "Build Commands" not in local.read_text()
        assert not result.warnings

    @pytest.mark.parametrize(
        ("writer_cls", "filename"),
        [
            (CodexWriter, "AGENTS.md"),
            (GeminiWriter, "GEMINI.md"),
            (GrokWriter, "GROK.md"),
        ],
    )
    def test_context_writers_refuse_symlinked_target(self, tmp_path, writer_cls, filename):
        proj = _project(tmp_path)
        outside = tmp_path / "outside.md"
        outside.write_text("keep\n")
        _symlink_or_skip(outside, proj.project_path / filename)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        with pytest.raises(OSError, match="symlink"):
            writer_cls().write(recs, proj, dry_run=False)

        assert outside.read_text() == "keep\n"

    def test_writer_refuses_symlinked_parent_directory(self, tmp_path):
        proj = _project(tmp_path)
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        _symlink_or_skip(outside_dir, proj.project_path / "docs", target_is_directory=True)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        with pytest.raises(OSError, match="symlink"):
            ClaudeCodeWriter(context_target="docs/LEARNINGS.md").write(recs, proj, dry_run=False)

        assert list(outside_dir.iterdir()) == []

    @pytest.mark.parametrize("writer_cls", [ClaudeCodeWriter, GeminiWriter])
    def test_writer_refuses_relative_target_escaping_project(self, tmp_path, writer_cls):
        proj = _project(tmp_path)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]

        with pytest.raises(OSError, match="outside"):
            writer_cls(context_target="../outside/NOTES.md").write(recs, proj, dry_run=False)

        assert not (tmp_path / "outside" / "NOTES.md").exists()

    def test_git_exclude_symlink_is_not_followed(self, tmp_path):
        proj = _git_project(tmp_path)
        outside = tmp_path / "outside-exclude"
        outside.write_text("keep-exclude\n")
        exclude = proj.project_path / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        if exclude.exists() or exclude.is_symlink():
            exclude.unlink()
        _symlink_or_skip(outside, exclude)
        recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
        ClaudeCodeWriter().write(recs, proj, dry_run=False)

        assert outside.read_text() == "keep-exclude\n"
        assert (proj.project_path / "CLAUDE.local.md").exists()


def test_home_dotfile_claude_md_symlink_is_followed(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    (fake_home / ".claude").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    real = tmp_path / "dotfiles-global-CLAUDE.md"
    real.write_text("# Global memory\n")
    global_md = fake_home / ".claude" / "CLAUDE.md"
    _symlink_or_skip(real, global_md)

    proj = ProjectInfo(name="home", project_path=fake_home, data_path=tmp_path / "data")
    recs = [_rec(RecommendationTarget.CONTEXT_FILE, "Environment", "- Use uv")]
    ClaudeCodeWriter().write(recs, proj, dry_run=False)

    assert global_md.is_symlink()
    assert "Use uv" in real.read_text()
