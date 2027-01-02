"""Structured-config compressor for YAML/TOML/INI tool output.

Config files (k8s manifests, CI pipelines, pyproject/Cargo manifests, INI
files) are high-frequency agent payloads with heavy structural repetition,
but they have no native compressor — magika tags them SOURCE_CODE and they
fall through to the lossy prose path. This module compresses them in two
lossless-first tiers:

- Tier 1 (reversible, allowed in no-CCR lossless mode): format-agnostic
  text-level compaction via `lossless_compaction` — identical-line runs and
  repeated multi-line stanzas collapse behind exact-inverse markers, with the
  round-trip self-verified before the result is adopted.
- Tier 2 (CCR-recoverable, default mode only): whole-line comments and blank
  lines are elided behind a summary line carrying a ``Retrieve original:
  hash=…`` marker; the full original is persisted to the CompressionStore
  first, so nothing is lost.
- Tier 3 (CCR-recoverable, default mode only): TOML files with an
  ``[[array-of-tables]]`` are parsed with the stdlib ``tomllib`` reference
  parser and bridged to SmartCrusher's lossless ``csv-schema`` renderer,
  which folds the repeated per-record keys into a single schema. Only TOML
  is bridged — its stdlib parser makes the records ground-truth; YAML/INI
  need non-stdlib or bespoke parsing and stay out of scope. Recovery again
  rides a stored-original + ``Retrieve original: hash=…`` marker.

No new compression algorithm and no new CCR plumbing live here — Tier 1 rides
`compact_lossless`, Tier 2/Tier 3 ride the production `CompressionStore`, and
Tier 3's fold rides `SmartCrusher`.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, cast

from .content_detector import ContentType, detect_content_type
from .lossless_compaction import compact_lossless

logger = logging.getLogger(__name__)

# Whole-line comment prefixes per flavor. INI values can span indented
# continuation lines, so INI only elides column-0 comment lines and keeps
# blanks (configparser keeps blank lines inside multi-line values).
_COMMENT_RES = {
    "yaml": re.compile(r"^\s*#"),
    "toml": re.compile(r"^\s*#"),
    "ini": re.compile(r"^[#;]"),
}

# Strict YAML block-scalar header: must be a mapping value (`key: |`) or
# sequence item (`- |`), optionally carrying anchors (`&name`) and/or tags
# (`!Sub`, `!!str`) in either order, with NO `#` comment before the indicator.
# A mapping key may be quoted (and then contain `#`), or plain, where `#` is
# only a comment when preceded by whitespace (`a#b` is one plain scalar).
_YAML_KEY = (
    r"(?:\"(?:[^\"\\\r\n]|\\.)*\"[ \t]*"
    r"|'(?:[^'\r\n]|'')*'[ \t]*"
    r"|[^#\s\[\{\"'](?:[^#\r\n]|(?<![ \t])#)*?)"
)
_YAML_STRICT_BLOCK_HEADER_RE = re.compile(
    r"^[ \t]*(?:-[ \t]+|" + _YAML_KEY + r":[ \t]+)"
    r"(?:(?:&[^\s\[\]\{\},]+|![^\s]+)[ \t]+)*"
    r"[|>][1-9+-]*[ \t]*(?:#[^\r\n]*)?\r?$"
)
# Compact sequence-mapping block header (`- run: &script |`), where the
# mapping key (not a `!tag` or `&anchor`) starts after `- ` and sets the
# indentation baseline rather than the `-` column.
_YAML_COMPACT_SEQ_MAP_BLOCK_RE = re.compile(
    r"^[ \t]*-[ \t]+(?![!&*])" + _YAML_KEY + r":[ \t]+"
    r"(?:(?:&[^\s\[\]\{\},]+|![^\s]+)[ \t]+)*"
    r"[|>][1-9+-]*[ \t]*(?:#[^\r\n]*)?\r?$"
)
# Standalone block-scalar indicator on its own line (`    |` after `  key:`).
# Its baseline indentation belongs to the preceding mapping node, so we bail
# out conservatively rather than guessing.
_YAML_STANDALONE_BLOCK_RE = re.compile(r"^[ \t]*[|>][1-9+-]*[ \t]*(?:#[^\r\n]*)?\r?$")
# A quoted scalar that stays open at the end of its line: its continuation
# lines are string data even when they start with '#'. A quoted scalar can
# only begin at the start of a line or right after whitespace or one of the
# indicators `[ { , : ?` (flow style allows `"k" :"v"` and `?"k"` with no
# space), so every quote in such a position is tried as an opener on its own.
# Quotes are never paired left to right: an apostrophe earlier on the line
# cannot consume a real opener and hide it. A closing quote that itself
# follows one of those characters (`", "`, `"Note:"`) reads as a possible
# opener: a false "unsafe" that only costs the elision.
_YAML_OPEN_QUOTE_RE = re.compile(
    r"""(?:^|[\s\[{,:?])(?:"(?:[^"\\\n]|\\.)*\\?|'(?:[^'\n]|'')*)$""",
    re.MULTILINE,
)
_TOML_MULTILINE_RE = re.compile(r'"""|\'\'\'')


# Length of a CompressionStore hash (SHA-256 truncated to 24 hex chars).
_CCR_HASH_LEN = 24


def _elision_marker(elided: int, ccr_hash: str) -> str:
    return f"[{elided} comment/blank lines elided. Retrieve original: hash={ccr_hash}]"


def _load_toml(content: str) -> dict[str, Any] | None:
    """Parse TOML with the stdlib parser (or the tomli backport); None on error."""
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 only
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ModuleNotFoundError:
            return None
    try:
        return cast("dict[str, Any]", tomllib.loads(content))
    except (tomllib.TOMLDecodeError, ValueError):
        return None


def _json_default(value: Any) -> str:
    """Render TOML date/time values as ISO strings; bail on anything else."""
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    raise TypeError(f"unserializable config value: {type(value).__name__}")


@dataclass
class ConfigCompressorConfig:
    """Configuration for structured-config compression."""

    # Emit the CCR-marked comment/blank elision tier. The router wires this
    # to its ccr_inject_marker setting; lossless mode turns it off.
    enable_ccr: bool = True
    # Bridge TOML array-of-tables to SmartCrusher csv-schema (Tier 3). Rides
    # CCR for recovery, so it only runs when enable_ccr is also on.
    enable_schema_fold: bool = True
    # Only adopt a result that is strictly smaller than the original.
    min_savings_chars: int = 1
    # A cut behind a retrieval marker must remove at least this much; lossless
    # folding has no such floor. The router uses ``MIN_RECOVERABLE_CUT_CHARS``.
    min_dropped_chars: int = 0


@dataclass
class ConfigCompressionResult:
    """Result of structured-config compression."""

    compressed: str
    original: str
    was_modified: bool
    flavor: str  # "yaml" | "toml" | "ini" | "unknown"
    lines_elided: int = 0
    ccr_hash: str | None = None
    strategy: str = "config"

    @property
    def compression_ratio(self) -> float:
        if not self.original:
            return 0.0
        return len(self.compressed) / len(self.original)


class ConfigCompressor:
    """Compresses YAML/TOML/INI text via reversible + CCR-recoverable tiers.

    Public surface mirrors the other content-type compressors so the router
    and tests treat it uniformly.
    """

    def __init__(self, config: ConfigCompressorConfig | None = None) -> None:
        self.config = config or ConfigCompressorConfig()

    def compress(
        self,
        content: str,
        context: str = "",
        bias: float = 1.0,
    ) -> ConfigCompressionResult:
        detection = detect_content_type(content)
        if detection.content_type is not ContentType.STRUCTURED_CONFIG:
            return ConfigCompressionResult(
                compressed=content,
                original=content,
                was_modified=False,
                flavor="unknown",
            )
        flavor = detection.metadata.get("flavor", "yaml")

        # Tier 3: schema fold (TOML array-of-tables → csv-schema). Computed
        # first so it can compete with the text tiers; it wins on lockfiles
        # and override-lists where repeated keys dominate.
        schema_fold: tuple[str, str] | None = None
        if self.config.enable_ccr and self.config.enable_schema_fold:
            schema_fold = self._schema_fold(content, flavor, context, bias)

        working = content
        lines_elided = 0
        ccr_hash: str | None = None

        # Tier 2: comment/blank elision behind a CCR marker. Persist first —
        # the elided lines are only droppable because the original is stored.
        if self.config.enable_ccr and self._elision_safe(content, flavor):
            stripped, elided = self._strip_comment_lines(content, flavor)
            # The marker goes on its own line, so the YAML a reader sees is the
            # stripped text plus that separator. Verify equivalence on exactly
            # that prefix: a separator after a final block scalar changes it.
            displayed = stripped + ("" if stripped.endswith("\n") else "\n")
            # Only write to CCR store if elision beats the separator and marker
            # it adds and (for YAML) preserves the parsed document value when
            # PyYAML can parse it.
            projected = len(displayed) + len(_elision_marker(elided, "0" * _CCR_HASH_LEN))
            if (
                elided > 0
                and len(content) - projected
                >= max(self.config.min_savings_chars, self.config.min_dropped_chars)
                and (flavor != "yaml" or self._yaml_values_equal(content, displayed))
            ):
                ccr_hash = self._store_original(content, stripped)
                if ccr_hash is not None:
                    working = displayed + _elision_marker(elided, ccr_hash)
                    lines_elided = elided

        # Tier 1: reversible run/stanza folding; self-verified round-trip.
        compressed = compact_lossless(working, "config")

        # Prefer the schema fold when it beats the text tiers.
        if schema_fold is not None and len(schema_fold[0]) < len(compressed):
            return ConfigCompressionResult(
                compressed=schema_fold[0],
                original=content,
                was_modified=True,
                flavor=flavor,
                ccr_hash=schema_fold[1],
                strategy="config_schema_fold",
            )

        savings = len(content) - len(compressed)
        if savings < self.config.min_savings_chars:
            return ConfigCompressionResult(
                compressed=content,
                original=content,
                was_modified=False,
                flavor=flavor,
            )

        return ConfigCompressionResult(
            compressed=compressed,
            original=content,
            was_modified=True,
            flavor=flavor,
            lines_elided=lines_elided,
            ccr_hash=ccr_hash,
        )

    def _schema_fold(
        self, content: str, flavor: str, context: str, bias: float
    ) -> tuple[str, str] | None:
        """Fold a TOML array-of-tables into SmartCrusher csv-schema.

        Returns ``(folded_text_with_marker, ccr_hash)`` when the fold is a
        strictly-smaller, faithful representation whose original is safely
        stored for CCR retrieval; otherwise ``None`` so the caller keeps the
        text tiers. Only TOML is bridged: ``tomllib`` is the reference parser,
        so the extracted records are ground-truth and the csv-schema renderer
        is itself lossless — the model reads a faithful, reformatted view.
        """
        if flavor != "toml" or "[[" not in content:
            return None
        data = _load_toml(content)
        if data is None:
            return None
        try:
            json_str = json.dumps(data, ensure_ascii=False, default=_json_default)
        except TypeError:
            return None  # a value we can't represent faithfully → don't fold

        from .smart_crusher import SmartCrusher

        crusher = SmartCrusher(with_compaction=True, compaction_format="csv-schema")
        result = crusher.crush(json_str, context, bias)
        # `passthrough` means SmartCrusher only re-canonicalized the JSON and
        # applied no schema fold, so there is nothing worth adopting.
        if not result.was_modified or result.strategy == "passthrough":
            return None

        ccr_hash = self._store_original(content, result.compressed)
        if ccr_hash is None:
            return None  # can't recover the original → never emit a lossy form
        marker = f"[config folded to schema. Retrieve original: hash={ccr_hash}]"
        folded = result.compressed + "\n" + marker
        if len(content) - len(folded) < max(
            self.config.min_savings_chars, self.config.min_dropped_chars
        ):
            return None
        return folded, ccr_hash

    @staticmethod
    def _scan_yaml(content: str) -> tuple[bool, str, int]:
        """Single shared YAML scanner for both safety checks and comment elision.

        Returns ``(safe_to_elide, stripped_text, elided_count)``.
        """
        had_trailing = content.endswith("\n")
        lines = (content[:-1] if had_trailing else content).split("\n")
        kept: list[str] = []
        outer: list[str] = []
        elided = 0
        block_indent: int | None = None
        comment_re = _COMMENT_RES["yaml"]

        for line in lines:
            if block_indent is not None:
                if not line.strip():
                    kept.append(line)
                    continue
                indent = len(line) - len(line.lstrip(" \t"))
                if indent > block_indent:
                    kept.append(line)
                    continue
                block_indent = None

            if comment_re.match(line) or not line.strip():
                elided += 1
                continue

            if _YAML_STANDALONE_BLOCK_RE.match(line):
                return False, content, 0

            kept.append(line)
            outer.append(line)
            if _YAML_STRICT_BLOCK_HEADER_RE.match(line):
                # For a compact sequence-mapping header (`- run: |`), the
                # mapping key's column is the indentation baseline (not the `-`),
                # while a direct tagged sequence scalar (`- !<tag:...> |`) keeps
                # the `-` column as its baseline.
                stripped_left = line.lstrip(" \t")
                base_indent = len(line) - len(stripped_left)
                if _YAML_COMPACT_SEQ_MAP_BLOCK_RE.match(line):
                    after_dash = stripped_left[1:]
                    dash_ws = len(after_dash) - len(after_dash.lstrip(" \t"))
                    block_indent = base_indent + 1 + dash_ws
                else:
                    block_indent = base_indent

        # If the file ends inside a block scalar without a trailing newline,
        # appending the CCR marker's separating '\n' would alter a clip/keep
        # scalar's value. Decline elision in that case.
        if block_indent is not None and not had_trailing:
            return False, content, 0

        if _YAML_OPEN_QUOTE_RE.search("\n".join(outer)):
            return False, content, 0

        stripped = "\n".join(kept) + ("\n" if had_trailing else "")
        return True, stripped, elided

    @staticmethod
    def _yaml_values_equal(original: str, stripped: str) -> bool:
        """Verify O(n) YAML event-stream equivalence using ``yaml.parse``.

        Comparing parser events instead of ``safe_load`` avoids expanding YAML
        aliases (preventing exponential CPU / ``RecursionError`` on cyclic or
        shared aliases) and supports custom tags like CloudFormation's ``!Sub``
        without constructing arbitrary Python objects. Declines elision if
        parsing fails.
        """
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            return True
        try:
            loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
            orig_events = [
                (
                    type(ev).__name__,
                    getattr(ev, "value", None),
                    getattr(ev, "tag", None),
                    getattr(ev, "anchor", None),
                )
                for ev in yaml.parse(original, Loader=loader)
            ]
            new_events = [
                (
                    type(ev).__name__,
                    getattr(ev, "value", None),
                    getattr(ev, "tag", None),
                    getattr(ev, "anchor", None),
                )
                for ev in yaml.parse(stripped, Loader=loader)
            ]
        except (yaml.YAMLError, ValueError):
            # ValueError covers what PyYAML raises outside YAMLError: the pure
            # loader's out-of-range escapes (`"\U00110000"`) and the C loader's
            # UnicodeEncodeError on lone surrogates.
            return False
        return orig_events == new_events

    @staticmethod
    def _elision_safe(content: str, flavor: str) -> bool:
        """False when a '#' line could be data (open multi-line quotes, standalone
        YAML block indicators, unterminated trailing block scalars, or TOML triple-quotes).
        """
        if flavor == "yaml":
            safe, _, _ = ConfigCompressor._scan_yaml(content)
            return safe
        if flavor == "toml":
            return not _TOML_MULTILINE_RE.search(content)
        return True

    @staticmethod
    def _strip_comment_lines(content: str, flavor: str) -> tuple[str, int]:
        """Drop whole-line comments (and, outside INI, blank lines).

        For YAML, delegates to :meth:`_scan_yaml` so safety checks and comment
        elision share the exact same block-scalar state machine.
        """
        if flavor == "yaml":
            _, stripped, elided = ConfigCompressor._scan_yaml(content)
            return stripped, elided

        comment_re = _COMMENT_RES.get(flavor, _COMMENT_RES["yaml"])
        keep_blanks = flavor == "ini"
        had_trailing = content.endswith("\n")
        lines = (content[:-1] if had_trailing else content).split("\n")
        kept: list[str] = []
        elided = 0
        for line in lines:
            if comment_re.match(line) or (not keep_blanks and not line.strip()):
                elided += 1
            else:
                kept.append(line)
        return "\n".join(kept) + ("\n" if had_trailing else ""), elided

    @staticmethod
    def _store_original(original: str, compressed: str) -> str | None:
        """Persist the original to the CompressionStore; returns its hash."""
        try:
            from ..cache.compression_store import get_compression_store
        except ImportError as e:  # pragma: no cover - store ships with headroom
            logger.warning("CCR store import failed; config elision skipped: %s", e)
            return None
        try:
            store: Any = get_compression_store()
            stored = store.store(original, compressed, compression_strategy="config")
            return str(stored) if stored else None
        except Exception as e:
            logger.warning("CCR store write failed; config elision skipped: %s", e)
            return None


__all__ = [
    "ConfigCompressor",
    "ConfigCompressorConfig",
    "ConfigCompressionResult",
]
