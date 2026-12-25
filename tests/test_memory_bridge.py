"""Tests for the Memory Bridge (markdown <-> Headroom bidirectional sync).

Parser tests are pure functions (no backend needed).
Bridge tests use a temp LocalBackend with a temporary database.

Run with: pytest tests/test_memory_bridge.py -v
"""

from __future__ import annotations

import functools
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from headroom.memory.bridge_config import BridgeConfig, MarkdownFormat
from headroom.memory.bridge_parsers import (
    ParsedSection,
    detect_format,
    extract_entities_from_text,
    extract_relationships_from_section,
    parse_chatgpt_facts,
    parse_claude_code_memory,
    parse_generic_markdown,
    parse_markdown,
)
from tests._skip_helpers import external_model_skip_reason

# Sample content for testing
CLAUDE_CODE_MEMORY = """\
# Project Memory

## Project Overview
- **Headroom**: Context optimization layer for LLM applications
- **Repos**: OSS at ~/claude-projects/headroom

## Key Architecture
- 186 Python files, 34 packages, 100K+ lines
- 6 compression algorithms: SmartCrusher, CacheAligner, ContentRouter

## Competitors
- Direct: Compresr (YC W26), Token Company
- Gateways: Portkey, Helicone, LiteLLM
"""

CHATGPT_FACTS = """\
User prefers Python over JavaScript
User works at Netflix
User likes dark mode
- User has a cat named Luna
"""

GENERIC_MARKDOWN = """\
# Notes

## Architecture
The system uses FastAPI for the proxy layer.
- SQLite for storage
- HNSW for vector search

## TODO
- Add caching layer
- Improve error handling
"""


def skip_offline_model_failures(func):
    """Skip bridge integration tests when the local embedder cannot start offline."""

    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as exc:
            reason = external_model_skip_reason(exc)
            if reason is not None:
                pytest.skip(reason)
            raise

    return wrapper


def decorate_async_test_methods(cls):
    """Wrap every async test method on a class with the offline-model skip helper."""
    for name, value in vars(cls).items():
        if name.startswith("test_"):
            setattr(cls, name, skip_offline_model_failures(value))
    return cls


def skip_if_offline_bridge_import_failed(stats) -> None:
    """Skip bridge assertions when every section failed only because the model cache is offline."""
    if (
        os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        and stats.sections_imported == 0
        and stats.sections_failed > 0
    ):
        pytest.skip("Skipped because required Hugging Face model files are unavailable offline")


# =============================================================================
# Parser Tests (pure functions, no backend)
# =============================================================================


class TestClaudeCodeParser:
    def test_parse_sections(self):
        parsed = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        # H1 + 3 H2 sections
        assert len(parsed.sections) >= 3
        assert parsed.format == "claude_code"

    def test_heading_levels(self):
        parsed = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        headings = {s.heading: s.heading_level for s in parsed.sections if s.heading}
        assert headings.get("Project Overview") == 2
        assert headings.get("Key Architecture") == 2
        assert headings.get("Competitors") == 2

    def test_bullets_become_facts(self):
        parsed = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        overview = next(s for s in parsed.sections if s.heading == "Project Overview")
        assert len(overview.facts) == 2
        assert any("Headroom" in f for f in overview.facts)
        assert any("Repos" in f for f in overview.facts)

    def test_bold_text_extracted_as_entities(self):
        parsed = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        overview = next(s for s in parsed.sections if s.heading == "Project Overview")
        assert "Headroom" in overview.entities
        assert "Repos" in overview.entities

    def test_content_hash_computed(self):
        parsed = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        for section in parsed.sections:
            if section.content:
                assert section.content_hash
                assert len(section.content_hash) == 64  # SHA-256

    def test_content_hash_deterministic(self):
        parsed1 = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        parsed2 = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        for s1, s2 in zip(parsed1.sections, parsed2.sections):
            assert s1.content_hash == s2.content_hash

    def test_file_hash_computed(self):
        parsed = parse_claude_code_memory(CLAUDE_CODE_MEMORY)
        assert parsed.file_hash
        assert len(parsed.file_hash) == 64

    @pytest.mark.parametrize(
        "fence",
        ["```", "~~~", "````"],
        ids=["backticks", "tildes", "four_backticks"],
    )
    def test_ignores_headings_and_bullets_inside_fenced_code_blocks(self, fence):
        inner_fence = "\n```yaml\n## nested\n- nested_item\n```" if fence == "````" else ""
        content = (
            "# Project Memory\n\n"
            "## Deploy\n"
            f"{fence}bash\n"
            "# Restart service\n"
            "systemctl restart headroom\n"
            "- not a bullet\n"
            f"{inner_fence}\n"
            f"{fence}\n"
            "- Check logs after restart\n"
        )
        parsed = parse_claude_code_memory(content)
        headings = [s.heading for s in parsed.sections if s.heading]
        assert headings == ["Project Memory", "Deploy"]
        deploy = parsed.sections[1]
        assert "# Restart service" in deploy.content
        assert deploy.facts == ["Check logs after restart"]


class TestChatGPTParser:
    def test_parse_flat_facts(self):
        parsed = parse_chatgpt_facts(CHATGPT_FACTS)
        assert parsed.format == "chatgpt"
        assert len(parsed.sections) == 1
        assert len(parsed.sections[0].facts) == 4

    def test_bullet_prefix_stripped(self):
        parsed = parse_chatgpt_facts(CHATGPT_FACTS)
        facts = parsed.sections[0].facts
        assert "User has a cat named Luna" in facts

    def test_empty_lines_skipped(self):
        content = "Fact 1\n\n\nFact 2\n\n"
        parsed = parse_chatgpt_facts(content)
        assert len(parsed.sections[0].facts) == 2

    def test_empty_content(self):
        parsed = parse_chatgpt_facts("")
        assert len(parsed.sections) == 0


class TestGenericParser:
    def test_parse_multi_level_headers(self):
        parsed = parse_generic_markdown(GENERIC_MARKDOWN)
        assert parsed.format == "generic"
        headings = [s.heading for s in parsed.sections if s.heading]
        assert "Architecture" in headings
        assert "TODO" in headings

    def test_non_bullet_lines_are_facts(self):
        parsed = parse_generic_markdown(GENERIC_MARKDOWN)
        arch = next(s for s in parsed.sections if s.heading == "Architecture")
        # "The system uses FastAPI..." and bullets should all be facts
        assert len(arch.facts) >= 3

    def test_ignores_headings_and_fence_lines_inside_fenced_code_blocks(self):
        content = (
            "# Notes\n\n"
            "## Deploy\n"
            "Run the deploy script:\n"
            "```bash\n"
            "# Restart service\n"
            "systemctl restart headroom\n"
            "```\n"
            "- Verify health endpoint\n"
        )
        parsed = parse_generic_markdown(content)
        headings = [s.heading for s in parsed.sections if s.heading]
        assert headings == ["Notes", "Deploy"]
        deploy = parsed.sections[1]
        assert "# Restart service" in deploy.content
        assert deploy.facts == [
            "Run the deploy script:",
            "```bash\n# Restart service\nsystemctl restart headroom\n```",
            "Verify health endpoint",
        ]

    def test_detect_format_keeps_short_fenced_notes_in_generic_mode(self):
        content = "Quick script:\n```bash\n# comment inside fence\necho ok\n```\nDone.\n"
        assert detect_format(content) == "generic"

    def test_recognizes_indented_and_empty_atx_headings_without_dropping_hash_facts(self):
        content = (
            "## Operations\nOverview\n  ### Deploy\nRestart app\n###\n#123 tracks deployment\n"
        )
        parsed = parse_generic_markdown(content)
        assert [s.heading for s in parsed.sections if s.heading] == ["Operations", "Deploy"]
        assert parsed.sections[0].facts == ["Overview"]
        assert parsed.sections[1].facts == ["Restart app"]
        assert parsed.sections[2].heading == ""
        assert parsed.sections[2].heading_level == 3
        assert parsed.sections[2].facts == ["#123 tracks deployment"]

    def test_preserves_pre_block_with_hash_lines_and_fence_delimiters(self):
        content = "## Deployment\n<pre>\n  ###\n```bash\n</pre>\n## Next\n- Done\n"
        parsed = parse_generic_markdown(content)
        assert [s.heading for s in parsed.sections] == ["Deployment", "Next"]
        assert parsed.sections[0].content == "<pre>\n  ###\n```bash\n</pre>"
        assert parsed.sections[0].facts == ["<pre>\n  ###\n```bash\n</pre>"]
        assert parsed.sections[1].facts == ["Done"]

    def test_keeps_list_contained_headings_and_dedented_siblings_in_enclosing_section(self):
        content = "## Deployment\n- Primary\n  ### Details\n  - Restart the app\n- Secondary\n"
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Deployment"]
        assert claude_parsed.sections[0].facts == ["Primary", "Restart the app", "Secondary"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Deployment"]
        assert "Secondary" in generic_parsed.sections[0].facts

    def test_detect_format_treats_empty_heading_note_as_generic(self):
        content = "##\nShort note\n"
        assert detect_format(content) == "generic"
        parsed = parse_markdown(content)
        assert parsed.format == "generic"
        assert parsed.sections[0].facts == ["Short note"]

    def test_dedenting_out_of_list_pre_block_restores_following_headings(self):
        content = "## Deployment\n- Example\n  <pre>\n  sample\n## Next\n- Done\n"
        parsed = parse_generic_markdown(content)
        assert [s.heading for s in parsed.sections] == ["Deployment", "Next"]
        assert parsed.sections[1].facts == ["Done"]

    def test_thematic_break_does_not_hide_following_indented_heading(self):
        content = "## First\n* * *\n  ## Second\n- Kept\n"
        parsed = parse_generic_markdown(content)
        assert [s.heading for s in parsed.sections] == ["First", "Second"]
        assert parsed.sections[1].facts == ["Kept"]

    def test_dedented_fence_following_unclosed_list_fence_stays_separate_fact(self):
        content = "- Item\n  ```bash\n  echo 1\n```python\nprint(2)\n```\n"
        parsed = parse_generic_markdown(content)
        assert parsed.sections[0].facts == [
            "Item",
            "  ```bash\n  echo 1",
            "```python\nprint(2)\n```",
        ]

    def test_tab_indented_lines_stay_inside_space_indented_list_pre_and_fence(self):
        content = "- Example\n  <pre>\n\t- sample output\n  </pre>\n"
        claude_parsed = parse_claude_code_memory(content)
        assert claude_parsed.sections[0].facts == ["Example"]

        generic_parsed = parse_generic_markdown(content)
        assert generic_parsed.sections[0].facts == [
            "Example",
            "  <pre>\n\t- sample output\n  </pre>",
        ]

        fenced_content = "- Example\n  ```bash\n\t- inner bullet\n  ```\n"
        fenced_claude = parse_claude_code_memory(fenced_content)
        assert fenced_claude.sections[0].facts == ["Example"]

        fenced_generic = parse_generic_markdown(fenced_content)
        assert fenced_generic.sections[0].facts == [
            "Example",
            "  ```bash\n\t- inner bullet\n  ```",
        ]

    def test_mixed_indent_fence_closer_keeps_following_list_facts(self):
        content = "- Example\n\t```bash\n\t- inside code\n  \t```\n  - Remember this\n"
        claude_parsed = parse_claude_code_memory(content)
        assert claude_parsed.sections[0].facts == ["Example", "Remember this"]

        generic_parsed = parse_generic_markdown(content)
        assert generic_parsed.sections[0].facts == [
            "Example",
            "\t```bash\n\t- inside code\n  \t```",
            "Remember this",
        ]

    def test_empty_and_overpadded_tab_list_markers_keep_nested_headings_in_section(self):
        empty_tab_item = "# Notes\n-\t\n  ## Nested\n  - Keep this\n"
        parsed_empty = parse_claude_code_memory(empty_tab_item)
        assert [s.heading for s in parsed_empty.sections] == ["Notes"]
        assert parsed_empty.sections[0].facts == ["Keep this"]

        overpadded_tab_item = "# Notes\n-\t\tExample\n   ## Nested\n   - Keep this\n"
        parsed_overpadded = parse_claude_code_memory(overpadded_tab_item)
        assert [s.heading for s in parsed_overpadded.sections] == ["Notes"]
        assert parsed_overpadded.sections[0].facts == ["Keep this"]

    def test_dedented_bare_fence_closes_list_and_opens_new_fence_in_both_modes(self):
        content = (
            "## Notes\n"
            "- Example\n"
            "  ```\n"
            "  code\n"
            "```\n"
            "## Inside code\n"
            "- not a fact\n"
            "```\n"
            "## Next\n"
            "- Done\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes", "Next"]
        assert claude_parsed.sections[0].facts == ["Example"]
        assert claude_parsed.sections[1].facts == ["Done"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes", "Next"]
        assert generic_parsed.sections[0].facts == [
            "Example",
            "  ```\n  code",
            "```\n## Inside code\n- not a fact\n```",
        ]
        assert generic_parsed.sections[1].facts == ["Done"]

    def test_list_marker_opening_fence_keeps_inner_bullets_out_of_facts_in_both_modes(self):
        content = "## Notes\n- ```\n  - not a fact\n  ```\n## Next\n- Done\n"
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes", "Next"]
        assert claude_parsed.sections[0].facts == []
        assert claude_parsed.sections[1].facts == ["Done"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes", "Next"]
        assert generic_parsed.sections[0].facts == ["- ```\n  - not a fact\n  ```"]
        assert generic_parsed.sections[1].facts == ["Done"]

    def test_non_one_ordered_marker_only_opens_fence_when_not_interrupting_paragraph(self):
        paragraph_cont = (
            "## Notes\n"
            "- Keep first\n\n"
            "The next step requires a shell.\n"
            "2. ```sh\n"
            "   - Keep second\n"
        )
        assert parse_claude_code_memory(paragraph_cont).sections[0].facts == [
            "Keep first",
            "Keep second",
        ]
        assert parse_generic_markdown(paragraph_cont).sections[0].facts == [
            "Keep first",
            "The next step requires a shell.",
            "2. ```sh",
            "Keep second",
        ]

        ordered_after_blank = (
            "## Notes\n"
            "- Keep first\n\n"
            "The next step requires a shell.\n\n"
            "2. ```sh\n"
            "   - not a fact\n"
            "   ```\n"
            "- Keep second\n"
        )
        assert parse_claude_code_memory(ordered_after_blank).sections[0].facts == [
            "Keep first",
            "Keep second",
        ]
        assert parse_generic_markdown(ordered_after_blank).sections[0].facts == [
            "Keep first",
            "The next step requires a shell.",
            "2. ```sh\n   - not a fact\n   ```",
            "Keep second",
        ]

    def test_nested_list_marker_opening_fence_keeps_inner_bullets_out_of_facts_in_both_modes(self):
        content = "## Notes\n- Outer\n  - ```\n    - example only\n    ```\n    - Keep this\n"
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Outer", "Keep this"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "Outer",
            "  - ```\n    - example only\n    ```",
            "Keep this",
        ]

    def test_nested_list_marker_with_tab_expands_from_document_column(self):
        content = "## Notes\n- Outer\n  -\t```\n    - example only\n    ```\n    - Keep this\n"
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Outer", "Keep this"]
        assert (
            claude_parsed.sections[0].facts
            == parse_claude_code_memory(content.expandtabs(4)).sections[0].facts
        )

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "Outer",
            "  -\t```\n    - example only\n    ```",
            "Keep this",
        ]

    def test_wrapped_ordered_list_lazy_continuation_opens_fence_in_both_modes(self):
        content = (
            "## Notes\n"
            "1. Setup instructions\n"
            "continued on the next line\n"
            "2. ```sh\n"
            "   - code example\n"
            "   ```\n"
            "- Keep this\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Keep this"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "1. Setup instructions",
            "continued on the next line",
            "2. ```sh\n   - code example\n   ```",
            "Keep this",
        ]

    def test_lazy_continuation_preserves_list_level_for_indented_heading(self):
        content = (
            "## Notes\n"
            "- Outer\n"
            "continued on the next line\n"
            "  ## Nested\n"
            "  - Keep this\n"
            "- Secondary\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Outer", "Keep this", "Secondary"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "Outer",
            "continued on the next line",
            "## Nested",
            "Keep this",
            "Secondary",
        ]

    def test_lazy_continuation_preserves_outer_list_for_nested_fenced_sibling(self):
        content = (
            "## Notes\n"
            "- Outer\n"
            "\n"
            "  1. Setup instructions\n"
            "continued on the next line\n"
            "  2. ```sh\n"
            "     - code example\n"
            "     ```\n"
            "- Keep this\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Outer", "Keep this"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "Outer",
            "1. Setup instructions",
            "continued on the next line",
            "  2. ```sh\n     - code example\n     ```",
            "Keep this",
        ]

    def test_dedented_blockquote_closes_list_before_indented_top_level_fence(self):
        content = (
            "## Notes\n"
            "- Setup\n"
            "> Example output:\n"
            "\n"
            "  ```text\n"
            "- example output\n"
            "```\n"
            "## Follow-up\n"
            "- Keep this\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes", "Follow-up"]
        assert claude_parsed.sections[0].facts == ["Setup"]
        assert claude_parsed.sections[1].facts == ["Keep this"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes", "Follow-up"]
        assert generic_parsed.sections[0].facts == [
            "Setup",
            "> Example output:",
            "  ```text\n- example output\n```",
        ]
        assert generic_parsed.sections[1].facts == ["Keep this"]

    def test_quoted_heading_does_not_start_paragraph_before_fenced_ordered_item(self):
        content = (
            "## Notes\n"
            "1. Setup\n"
            "> ## Example\n"
            "2. Check output\n"
            "    ```text\n"
            "    - sample output\n"
            "    ```\n"
            "- Keep this\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Keep this"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "1. Setup",
            "> ## Example",
            "2. Check output",
            "    ```text\n    - sample output\n    ```",
            "Keep this",
        ]

    def test_quoted_prose_preserves_lazy_continuation(self):
        content = "## Notes\n> Quoted context\n2. ```sh\n   - inside quote prose\n   ```\n"
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["inside quote prose"]

    def test_quoted_thematic_break_does_not_start_paragraph_before_fenced_ordered_item(self):
        content = (
            "## Notes\n"
            "1. Setup\n"
            "> ***\n"
            "2. Check output\n"
            "    ```text\n"
            "    - sample output\n"
            "    ```\n"
            "- Keep this\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Keep this"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "1. Setup",
            "> ***",
            "2. Check output",
            "    ```text\n    - sample output\n    ```",
            "Keep this",
        ]

    def test_heading_inside_quoted_list_does_not_start_paragraph_before_fenced_ordered_item(self):
        content = (
            "## Notes\n"
            "1. Setup\n"
            "> - # Heading\n"
            "2. Check output\n"
            "    ~~~text\n"
            "    - sample output\n"
            "    ~~~\n"
            "- Keep this\n"
        )
        claude_parsed = parse_claude_code_memory(content)
        assert [s.heading for s in claude_parsed.sections] == ["Notes"]
        assert claude_parsed.sections[0].facts == ["Keep this"]

        generic_parsed = parse_generic_markdown(content)
        assert [s.heading for s in generic_parsed.sections] == ["Notes"]
        assert generic_parsed.sections[0].facts == [
            "1. Setup",
            "> - # Heading",
            "2. Check output",
            "    ~~~text\n    - sample output\n    ~~~",
            "Keep this",
        ]


class TestFormatDetection:
    def test_detect_claude_code(self):
        assert detect_format(CLAUDE_CODE_MEMORY) == "claude_code"

    def test_detect_chatgpt(self):
        assert detect_format(CHATGPT_FACTS) == "chatgpt"

    def test_detect_generic(self):
        content = "Some long paragraph without headers or bullet points that goes on and on describing things in great detail.\nAnother very long line that describes more things in this generic format."
        assert detect_format(content) in ("generic", "chatgpt")

    def test_empty_content(self):
        assert detect_format("") == "generic"

    def test_ignores_fenced_code_when_detecting_claude_code(self):
        content = (
            "```markdown\n"
            "## Heading Inside Code\n"
            "- bullet inside code\n"
            "```\n"
            "This is a long prose explanation that continues for more than one hundred and twenty characters to avoid looking like ChatGPT facts."
        )
        assert detect_format(content) == "generic"

    def test_preserves_leading_indentation_on_first_line(self):
        content = "    ```\n## Notes\n- Keep this\n"
        assert detect_format(content) == "claude_code"
        parsed = parse_markdown(content)
        assert parsed.format == "claude_code"
        assert [(s.heading, s.facts) for s in parsed.sections] == [
            ("", []),
            ("Notes", ["Keep this"]),
        ]


class TestAutoParser:
    def test_auto_parses_claude_code(self):
        parsed = parse_markdown(CLAUDE_CODE_MEMORY)
        assert parsed.format == "claude_code"

    def test_auto_parses_chatgpt(self):
        parsed = parse_markdown(CHATGPT_FACTS)
        assert parsed.format == "chatgpt"

    def test_force_format(self):
        parsed = parse_markdown(CLAUDE_CODE_MEMORY, format="generic")
        assert parsed.format == "generic"

    def test_auto_parses_short_fenced_note_with_hash_prefixed_fact(self):
        content = "#123 tracks deployment\n```bash\n# comment\necho ok\n```\n"
        parsed = parse_markdown(content)
        assert parsed.format == "generic"
        assert len(parsed.sections) == 1
        assert parsed.sections[0].facts == [
            "#123 tracks deployment",
            "```bash\n# comment\necho ok\n```",
        ]


class TestEntityExtraction:
    def test_bold_text(self):
        entities = extract_entities_from_text("I use **Python** and **FastAPI**")
        assert "Python" in entities
        assert "FastAPI" in entities

    def test_camel_case(self):
        entities = extract_entities_from_text("Using SmartCrusher and CacheAligner")
        assert "SmartCrusher" in entities
        assert "CacheAligner" in entities

    def test_no_false_positives_on_stop_words(self):
        entities = extract_entities_from_text("The system is very important and useful")
        # "The" and other stop words should not appear
        assert "The" not in entities

    def test_all_caps(self):
        entities = extract_entities_from_text("Using HNSW and SQLite")
        assert "HNSW" in entities


class TestRelationshipExtraction:
    def test_bold_colon_pattern(self):
        section = ParsedSection(
            heading="Test",
            heading_level=2,
            content="- **Headroom**: Context optimization layer",
            facts=["**Headroom**: Context optimization layer"],
        )
        rels = extract_relationships_from_section(section)
        assert len(rels) >= 1
        assert rels[0]["source"] == "Headroom"
        assert rels[0]["relationship"] == "is"

    def test_verb_patterns(self):
        section = ParsedSection(
            heading="Test",
            heading_level=2,
            content="Headroom uses SQLite for storage",
            facts=["Headroom uses SQLite for storage"],
        )
        rels = extract_relationships_from_section(section)
        uses_rels = [r for r in rels if r["relationship"] == "uses"]
        assert len(uses_rels) >= 1

    def test_verb_patterns_still_match_with_long_words(self):
        """Words up to the bound keep matching normally."""
        section = ParsedSection(
            heading="Test",
            heading_level=2,
            content="Aaa64 uses Bbb64",
            facts=[],
        )
        rels = extract_relationships_from_section(section)
        uses_rels = [r for r in rels if r["relationship"] == "uses"]
        assert uses_rels and uses_rels[0]["source"] == "Aaa64"
        assert uses_rels[0]["destination"] == "Bbb64"

    def test_long_token_is_linear_not_quadratic(self):
        """A single long token must not stall relationship extraction (#4370).

        Before the word-boundary anchor, the four verb patterns each
        backtracked O(n^2) over a long word run (an 8k-char token took
        seconds). The anchor keeps the scan linear.
        """
        import time

        long_token = "a" * 20000
        section = ParsedSection(
            heading="Test",
            heading_level=2,
            content=f"{long_token}\nHeadroom uses SQLite for storage",
            facts=[],
        )
        start = time.monotonic()
        rels = extract_relationships_from_section(section)
        elapsed = time.monotonic() - start
        assert elapsed < 2.0, f"extraction took {elapsed:.1f}s on one long token"
        uses_rels = [r for r in rels if r["relationship"] == "uses"]
        assert any(
            "Headroom" in r["source"] and r["destination"].split()[0] == "SQLite" for r in uses_rels
        )

    def test_long_names_bind_whole(self):
        """A name longer than 64 characters binds whole, not as a 64-char slice."""
        long_src = "A" * 70
        long_dst = "B" * 72
        section = ParsedSection(
            heading="Test",
            heading_level=2,
            content=f"{long_src} uses {long_dst}",
            facts=[],
        )
        rels = extract_relationships_from_section(section)
        uses_rels = [r for r in rels if r["relationship"] == "uses"]
        assert uses_rels and uses_rels[0]["source"] == long_src
        assert uses_rels[0]["destination"] == long_dst


# =============================================================================
# Bridge Tests (require backend)
# =============================================================================


@pytest.fixture
def tmp_dir(tmp_path):
    """Provide a temporary directory for test files."""
    return tmp_path


@pytest.fixture
def user_id():
    """Unique user ID for test isolation."""
    return f"test_bridge_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def bridge_config(tmp_dir):
    """Create a BridgeConfig with test paths."""
    return BridgeConfig(
        user_id="test_user",
        sync_state_path=tmp_dir / "bridge_state.json",
        dedup_similarity_threshold=0.95,
    )


@pytest.fixture
async def backend(tmp_dir):
    """Create a LocalBackend with temp database."""
    from headroom.memory.backends.local import LocalBackend, LocalBackendConfig

    config = LocalBackendConfig(db_path=str(tmp_dir / "test_memory.db"))
    backend = LocalBackend(config)
    await backend._ensure_initialized()
    yield backend
    await backend.close()


@pytest.fixture
def bridge(bridge_config, backend):
    """Create a MemoryBridge."""
    from headroom.memory.bridge import MemoryBridge

    return MemoryBridge(bridge_config, backend)


@decorate_async_test_methods
class TestMemoryBridgeImport:
    @pytest.mark.asyncio
    async def test_import_claude_code_memory(self, bridge, tmp_dir, backend):
        """Import a MEMORY.md file and verify memories are stored."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(CLAUDE_CODE_MEMORY, encoding="utf-8")

        stats = await bridge.import_from_markdown(paths=[md_path], user_id="test_user")
        skip_if_offline_bridge_import_failed(stats)

        assert stats.files_processed == 1
        assert stats.sections_imported > 0
        assert stats.total_facts > 0

        # Verify memories exist in backend
        memories = await backend.get_user_memories("test_user", limit=100)
        assert len(memories) > 0

    @pytest.mark.asyncio
    async def test_import_skips_unchanged_file(self, bridge, tmp_dir):
        """Second import of same file should skip (hash unchanged)."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(CLAUDE_CODE_MEMORY, encoding="utf-8")

        stats1 = await bridge.import_from_markdown(paths=[md_path], user_id="test_user")
        skip_if_offline_bridge_import_failed(stats1)
        assert stats1.sections_imported > 0

        stats2 = await bridge.import_from_markdown(paths=[md_path], user_id="test_user")
        assert stats2.files_skipped_unchanged == 1
        assert stats2.sections_imported == 0

    @pytest.mark.asyncio
    async def test_import_detects_changes(self, bridge, tmp_dir):
        """Modified file should re-import changed sections."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(CLAUDE_CODE_MEMORY, encoding="utf-8")

        await bridge.import_from_markdown(paths=[md_path], user_id="test_user")

        # Modify file
        modified = CLAUDE_CODE_MEMORY + "\n## New Section\n- Brand new fact\n"
        md_path.write_text(modified, encoding="utf-8")

        stats = await bridge.import_from_markdown(paths=[md_path], user_id="test_user")
        skip_if_offline_bridge_import_failed(stats)
        assert stats.files_processed == 1
        assert stats.sections_imported >= 1  # At least the new section

    @pytest.mark.asyncio
    async def test_import_force(self, bridge, tmp_dir):
        """Force import should re-import even if unchanged."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(CLAUDE_CODE_MEMORY, encoding="utf-8")

        await bridge.import_from_markdown(paths=[md_path], user_id="test_user")

        stats = await bridge.import_from_markdown(paths=[md_path], user_id="test_user", force=True)
        # Force should process the file, though sections may be deduped by semantic search
        assert stats.files_processed == 1

    @pytest.mark.asyncio
    async def test_import_chatgpt_facts(self, bridge, tmp_dir, backend):
        """Import ChatGPT-style facts."""
        md_path = tmp_dir / "chatgpt.txt"
        md_path.write_text(CHATGPT_FACTS, encoding="utf-8")

        bridge._config.md_format = MarkdownFormat.CHATGPT
        stats = await bridge.import_from_markdown(paths=[md_path], user_id="test_user")
        skip_if_offline_bridge_import_failed(stats)
        assert stats.sections_imported > 0

    @pytest.mark.asyncio
    async def test_import_missing_file(self, bridge, tmp_dir):
        """Missing file should be skipped gracefully."""
        from pathlib import Path

        stats = await bridge.import_from_markdown(
            paths=[Path(tmp_dir / "nonexistent.md")], user_id="test_user"
        )
        assert stats.files_processed == 0

    @pytest.mark.asyncio
    async def test_metadata_preserved(self, bridge, tmp_dir, backend):
        """Imported memories should have bridge metadata."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(CLAUDE_CODE_MEMORY, encoding="utf-8")

        await bridge.import_from_markdown(paths=[md_path], user_id="test_user")

        memories = await backend.get_user_memories("test_user", limit=100)
        for memory in memories:
            metadata = memory.metadata or {}
            assert metadata.get("source") == "memory_bridge"
            assert "source_file" in metadata


@decorate_async_test_methods
class TestMemoryBridgeExport:
    @pytest.mark.asyncio
    async def test_export_claude_code_style(self, bridge, tmp_dir, backend):
        """Export memories as Claude Code style markdown."""
        # Add some memories
        await backend.save_memory(
            content="Headroom is a context optimization layer",
            user_id="test_user",
            importance=0.8,
            metadata={"section_heading": "Overview"},
        )
        await backend.save_memory(
            content="Uses SQLite for storage",
            user_id="test_user",
            importance=0.7,
            metadata={"section_heading": "Architecture"},
        )

        export_path = tmp_dir / "export.md"
        markdown = await bridge.export_to_markdown(
            path=export_path,
            user_id="test_user",
            format=MarkdownFormat.CLAUDE_CODE,
        )

        assert "# Memory" in markdown
        assert "## Overview" in markdown
        assert "## Architecture" in markdown
        assert "Headroom" in markdown
        assert export_path.exists()

    @pytest.mark.asyncio
    async def test_export_chatgpt_style(self, bridge, backend):
        """Export as flat facts."""
        await backend.save_memory(
            content="User prefers Python",
            user_id="test_user",
            importance=0.7,
        )

        markdown = await bridge.export_to_markdown(
            user_id="test_user",
            format=MarkdownFormat.CHATGPT,
        )

        assert "User prefers Python" in markdown
        # Should NOT have headers
        assert "## " not in markdown

    @pytest.mark.asyncio
    async def test_export_empty(self, bridge):
        """Export with no memories should produce placeholder."""
        markdown = await bridge.export_to_markdown(user_id="nonexistent_user")
        assert "No memories" in markdown


@decorate_async_test_methods
class TestMemoryBridgeSync:
    @pytest.mark.asyncio
    async def test_sync_imports_and_exports(self, bridge, tmp_dir, backend):
        """Full sync: import from file, add organic memory, sync exports it."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text("## Facts\n- User likes Python\n", encoding="utf-8")
        bridge._config.md_paths = [md_path]

        # First sync: imports from file
        stats = await bridge.sync(user_id="test_user")
        skip_if_offline_bridge_import_failed(stats.import_stats)
        assert stats.import_stats.sections_imported > 0

        # Add an organic memory (not from bridge)
        await backend.save_memory(
            content="User also likes Rust",
            user_id="test_user",
            importance=0.7,
            metadata={},  # No source tag = organic
        )

        # Second sync: should export the organic memory
        stats2 = await bridge.sync(user_id="test_user")
        assert stats2.memories_exported >= 1

        # Verify the file now contains the new memory
        updated_content = md_path.read_text(encoding="utf-8")
        assert "Rust" in updated_content

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("markdown", "topic", "expected"),
        [
            pytest.param(
                "## Facts\n- a\n```sh\n# Description\necho hi\n```\n",
                "Facts",
                b"## Facts\n- a\n```sh\n# Description\necho hi\n```\n- new\n",
                id="F1-fence-hash-line-6008077252",
            ),
            pytest.param(
                "## Facts\n- one\u2028two\n",
                "Facts",
                "## Facts\n- one\u2028two\n- new\n".encode(),
                id="F2-u2028-6008077252",
            ),
            pytest.param(
                "## Facts\n- a\n\n<!--\nMaintenance notes\n## Hidden\n-->\n",
                "Facts",
                b"## Facts\n- a\n\n<!--\nMaintenance notes\n## Hidden\n-->\n- new\n",
                id="F3-html-comment-6027567395",
            ),
            pytest.param(
                "## Facts\n- a\n\n<pre>\nSample notes\n## Example\n</pre>\n",
                "Facts",
                b"## Facts\n- a\n\n<pre>\nSample notes\n## Example\n</pre>\n- new\n",
                id="F4-pre-6028319242",
            ),
            pytest.param(
                "## Facts\n- a\n\n<div>\n## Example\n</div>\n\n## Updates\n- b\n",
                "Facts",
                b"## Facts\n- a\n\n<div>\n## Example\n</div>\n\n## Updates\n- b\n- new\n",
                id="F5-div-blank-line-6028809147",
            ),
            pytest.param(
                "## Facts\n- a\n\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n",
                "Facts",
                b"## Facts\n- a\n\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n- new\n",
                id="F6-span-6030452224",
            ),
            pytest.param(
                "## Facts\n- a\n\n  <span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n",
                "Facts",
                b"## Facts\n- a\n\n  <span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n- new\n",
                id="F7-indented-span-6031791335",
            ),
            pytest.param(
                "## Facts\n- a\n\nBackground\n==========\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n",
                "Facts",
                b"## Facts\n- a\n\nBackground\n==========\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n- new\n",
                id="F8-setext-span-6032654557",
            ),
            pytest.param(
                "## Facts\n- a\n\n[ref]:\n  /url\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n",
                "Facts",
                b"## Facts\n- a\n\n[ref]:\n  /url\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n- new\n",
                id="F9-multiline-link-ref-6033361292",
            ),
            pytest.param(
                "## Facts\n- a\n\n##\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n",
                "Facts",
                b"## Facts\n- a\n\n##\n<span>\nExample text\n## Example\n</span>\n\nNotes resume here.\n- new\n",
                id="F10-empty-heading-span-7148484411",
            ),
            pytest.param(
                "# General\n- To check the version:\n  ```sh\n  version\n    ```\n",
                "General",
                b"# General\n- To check the version:\n  ```sh\n  version\n    ```\n\n## General\n- new\n",
                id="F11-list-item-fence-6049668617",
            ),
            pytest.param(
                "## General\n- original item\n  <pre>\n  sample text\n",
                "General",
                b"## General\n- original item\n  <pre>\n  sample text\n- new\n",
                id="F12-list-item-pre-7150259492",
            ),
            pytest.param(
                "## General\n- existing\n\n- - -\n\n  ```text\n## Example output\n  ```\n",
                "General",
                b"## General\n- existing\n\n- - -\n\n  ```text\n## Example output\n  ```\n- new\n",
                id="F13-thematic-break-indented-fence-7150363442",
            ),
            pytest.param(
                "## General\nRead this first:\n> Existing note\n---\n- existing\n",
                "General",
                b"## General\nRead this first:\n> Existing note\n---\n- existing\n- new\n",
                id="F14-quote-then-setext-like-break-7150363442",
            ),
        ],
    )
    async def test_sync_appends_export_without_editing_existing_markdown(
        self, bridge, tmp_dir, backend, markdown, topic, expected
    ):
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(markdown, encoding="utf-8", newline="\n")
        bridge._config.md_paths = [md_path]
        initial = await bridge.sync(user_id="test_user")
        skip_if_offline_bridge_import_failed(initial.import_stats)

        await backend.save_memory(content="new", user_id="test_user", metadata={"topic": topic})
        await bridge.sync(user_id="test_user")

        assert md_path.read_bytes() == expected

    @pytest.mark.asyncio
    async def test_source_tag_prevents_reexport(self, bridge, tmp_dir, backend):
        """Memories imported via bridge should not be re-exported."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text("## Facts\n- Imported fact\n", encoding="utf-8")
        bridge._config.md_paths = [md_path]

        # Import
        await bridge.sync(user_id="test_user")

        # Sync again - nothing should be exported (all memories have source tag)
        stats = await bridge.sync(user_id="test_user")
        assert stats.memories_exported == 0

    @pytest.mark.asyncio
    async def test_sync_exports_organic_memory_when_markdown_changes(
        self, bridge, tmp_dir, backend
    ):
        """Importing edits must not replace the export's previous watermark."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text("## Facts\n- User likes Python\n", encoding="utf-8", newline="\n")
        bridge._config.md_paths = [md_path]
        initial = await bridge.sync(user_id="test_user")
        skip_if_offline_bridge_import_failed(initial.import_stats)

        organic = await backend.save_memory(
            content="Release label is cobalt-47", user_id="test_user", metadata={}
        )
        created_at = organic.created_at.replace(tzinfo=timezone.utc)
        bridge._sync_state["last_sync"] = (created_at - timedelta(minutes=1)).isoformat()
        bridge._save_sync_state()
        md_path.write_text(
            "## Facts\n- User likes Python\n\n## Updates\n- Project uses SQLite\n",
            encoding="utf-8",
            newline="\n",
        )

        with patch("headroom.memory.bridge.datetime", wraps=datetime) as clock:
            clock.now.return_value = created_at + timedelta(minutes=1)
            stats = await bridge.sync(user_id="test_user")

        assert stats.import_stats.sections_imported > 0
        assert stats.memories_exported == 1
        content = md_path.read_text(encoding="utf-8")
        assert content.count("Release label is cobalt-47") == 1
        assert content.count("Project uses SQLite") == 1
        expected = (
            b"## Facts\n- User likes Python\n\n## Updates\n- Project uses SQLite\n\n"
            b"## General\n- Release label is cobalt-47\n"
        )
        assert md_path.read_bytes() == expected

        # A restarted bridge reloads the saved cutoff and file hash, so nothing replays.
        from headroom.memory.bridge import MemoryBridge

        restarted = MemoryBridge(bridge._config, backend)
        repeat = await restarted.sync(user_id="test_user")

        assert repeat.import_stats.files_skipped_unchanged == 1
        assert repeat.import_stats.sections_imported == 0
        assert repeat.memories_exported == 0
        assert md_path.read_bytes() == expected

    @pytest.mark.asyncio
    async def test_first_sync_exports_existing_organic_memory(self, bridge, tmp_dir, backend):
        """An initial import must not hide memories saved before the first sync."""
        organic = await backend.save_memory(
            content="Guitar lessons are scheduled for Thursday", user_id="test_user", metadata={}
        )
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text("## Facts\n- User likes Python\n", encoding="utf-8", newline="\n")
        bridge._config.md_paths = [md_path]
        assert bridge._sync_state.get("last_sync") is None

        with patch("headroom.memory.bridge.datetime", wraps=datetime) as clock:
            clock.now.return_value = organic.created_at.replace(tzinfo=timezone.utc) + timedelta(
                minutes=1
            )
            stats = await bridge.sync(user_id="test_user")

        assert stats.import_stats.sections_imported > 0
        assert stats.memories_exported == 1
        content = md_path.read_text(encoding="utf-8")
        assert content.count("Guitar lessons are scheduled for Thursday") == 1
        assert content.count("User likes Python") == 1

    @pytest.mark.asyncio
    async def test_sync_still_excludes_organic_memory_before_watermark(
        self, bridge, tmp_dir, backend
    ):
        organic = await backend.save_memory(
            content="Deployment region is eu-west-2", user_id="test_user", metadata={}
        )
        created_at = organic.created_at.replace(tzinfo=timezone.utc)
        bridge._sync_state["last_sync"] = (created_at + timedelta(minutes=1)).isoformat()
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text("## Facts\n- User likes Python\n", encoding="utf-8", newline="\n")
        bridge._config.md_paths = [md_path]

        with patch("headroom.memory.bridge.datetime", wraps=datetime) as clock:
            clock.now.return_value = created_at + timedelta(minutes=2)
            stats = await bridge.sync(user_id="test_user")

        assert stats.import_stats.sections_imported > 0
        assert stats.memories_exported == 0
        assert "Deployment region" not in md_path.read_text(encoding="utf-8")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("watermark", [None, "not-a-timestamp"])
    async def test_sync_keeps_watermark_fallback_for_unchanged_file(
        self, bridge, tmp_dir, backend, watermark
    ):
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text("## Facts\n- User likes Python\n", encoding="utf-8", newline="\n")
        bridge._config.md_paths = [md_path]
        initial = await bridge.sync(user_id="test_user")
        skip_if_offline_bridge_import_failed(initial.import_stats)
        await backend.save_memory(
            content="Release label is cobalt-47", user_id="test_user", metadata={}
        )
        bridge._sync_state["last_sync"] = watermark

        stats = await bridge.sync(user_id="test_user")

        assert stats.import_stats.files_skipped_unchanged == 1
        assert stats.memories_exported == 1
        assert md_path.read_text(encoding="utf-8").count("Release label is cobalt-47") == 1

    @pytest.mark.asyncio
    async def test_first_sync_without_import_exports_existing_memory(
        self, bridge, tmp_dir, backend
    ):
        await backend.save_memory(
            content="Release label is cobalt-47", user_id="test_user", metadata={}
        )
        md_path = tmp_dir / "MEMORY.md"
        bridge._config.md_paths = [md_path]
        assert not md_path.exists()

        stats = await bridge.sync(user_id="test_user")

        assert stats.import_stats.sections_imported == 0
        assert stats.memories_exported == 1
        assert "Release label is cobalt-47" in md_path.read_text(encoding="utf-8")


@decorate_async_test_methods
class TestSyncStatePersistence:
    @pytest.mark.asyncio
    async def test_state_saved_and_loaded(self, tmp_dir, backend):
        """Sync state should persist across bridge instances."""
        from headroom.memory.bridge import MemoryBridge

        state_path = tmp_dir / "state.json"
        config = BridgeConfig(
            user_id="test_user",
            sync_state_path=state_path,
        )

        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(CLAUDE_CODE_MEMORY, encoding="utf-8")

        # First bridge instance: import
        bridge1 = MemoryBridge(config, backend)
        await bridge1.import_from_markdown(paths=[md_path], user_id="test_user")

        # Verify state file exists
        assert state_path.exists()
        state = json.loads(state_path.read_text())
        assert "files" in state
        assert str(md_path) in state["files"]

        # Second bridge instance: should detect unchanged file
        bridge2 = MemoryBridge(config, backend)
        stats = await bridge2.import_from_markdown(paths=[md_path], user_id="test_user")
        assert stats.files_skipped_unchanged == 1


@decorate_async_test_methods
class TestRoundTrip:
    @pytest.mark.asyncio
    async def test_import_export_preserves_facts(self, bridge, tmp_dir, backend):
        """Import a MEMORY.md, export it, verify all facts are present."""
        md_path = tmp_dir / "MEMORY.md"
        md_path.write_text(CLAUDE_CODE_MEMORY, encoding="utf-8")

        # Import
        await bridge.import_from_markdown(paths=[md_path], user_id="test_user")

        # Export
        export_path = tmp_dir / "exported.md"
        markdown = await bridge.export_to_markdown(
            path=export_path,
            user_id="test_user",
            format=MarkdownFormat.CLAUDE_CODE,
        )

        # Key facts should survive the round trip
        assert "Headroom" in markdown
        assert "compression" in markdown.lower() or "SmartCrusher" in markdown
        assert "Compresr" in markdown or "Portkey" in markdown
