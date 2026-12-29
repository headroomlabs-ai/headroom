"""Kompress-lite: deterministic, rule-based noise removal for tool output.

Kompress (the ML compressor) is off in gateways, ZDR and stateless mode. In
stateless mode a fresh process must recompute earlier turns byte-identically,
so whatever compresses text there must be a pure function of its input. These
rules are: each one drops a whole line or rewrites a phrase, chosen by regular
expressions read from YAML files, applied in a fixed order.

Rule files live in ``headroom/lite/rules/*.yaml`` (one per domain: pip, pytest,
git, ...). Operators add their own with ``HEADROOM_LITE_RULES`` (paths to files
or directories, separated by ``os.pathsep``). ``headroom lite check`` runs every
rule's examples; ``headroom lite run FILE`` shows what the rules do to a file.

A rule file::

    domain: pip
    scope: ['^(Collecting|Requirement already satisfied) ']  # optional; any must match the text
    rules:
      - id: pip.already-satisfied
        drop: '^Requirement already satisfied: '      # drop every line this matches
        examples:
          - in: "Requirement already satisfied: six\\nSuccessfully installed foo-1.0\\n"
            out: "Successfully installed foo-1.0\\n"

Rule keys: ``id`` (unique), exactly one of ``drop`` (line regex) or ``rewrite``
(regex, with ``to``); optional ``with_indented`` (a drop also removes the more-indented lines right after the
match), ``keep_first`` (a drop keeps the first line of each wording, digits
ignored, and drops the repeats), ``allow_error`` (a drop may remove a line that names an error),
``note`` (one line put in place of each run of dropped lines; ``{n}`` is the
count) and ``examples`` (each ``in`` must become exactly ``out``).

Safety: a line that names an error (``Error``, ``FAILED``, ``Traceback``, ...)
is never dropped unless the rule says ``allow_error``. The ruleset's digest
(:func:`ruleset_version`) is part of the router's cache namespace, so changing
a rule is a versioned change and never serves output made under the old rules.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]  # PyYAML ships no stubs

from ..exceptions import ConfigurationError

logger = logging.getLogger(__name__)

BUILTIN_DIR = Path(__file__).with_name("rules")
# Bump when the engine's behaviour changes for the same rules (it is part of the digest).
ENGINE_REVISION = "3"
ENV_ENABLE = "HEADROOM_LITE"
ENV_RULES = "HEADROOM_LITE_RULES"

# A line naming an error is kept even when a rule matches it.
_ERROR_GUARD = re.compile(
    r"\b(error|errors|failed|failure|fail|fatal|panic|exception|traceback|denied|refused|"
    r"cannot|could not|couldn't|unable|not found|segmentation fault|aborted|killed)\b",
    re.IGNORECASE,
)


_DIGITS = re.compile(r"\d+")


@dataclass(frozen=True)
class Rule:
    id: str
    domain: str
    kind: str  # "drop" | "rewrite"
    pattern: re.Pattern[str]
    to: str = ""
    with_indented: bool = False
    allow_error: bool = False
    keep_first: bool = False
    note: str = ""
    examples: tuple[tuple[str, str], ...] = ()

    def canonical(self) -> list[Any]:
        """What decides this rule's output: the digest input (examples excluded)."""
        return [
            self.id,
            self.kind,
            self.pattern.pattern,
            self.pattern.flags,
            self.to,
            self.with_indented,
            self.allow_error,
            self.keep_first,
            self.note,
        ]


@dataclass(frozen=True)
class RuleFile:
    domain: str
    source: str
    scope: tuple[re.Pattern[str], ...]
    rules: tuple[Rule, ...]

    def applies_to(self, text: str) -> bool:
        return not self.scope or any(p.search(text) for p in self.scope)


def _compile(source: str, rule_id: str, pattern: str, flags: int = 0) -> re.Pattern[str]:
    try:
        return re.compile(pattern, flags)
    except re.error as exc:
        raise ConfigurationError(
            f"Kompress-lite rule {rule_id!r} in {source} has a bad regex: {exc}. "
            "Fix the pattern and run `headroom lite check`.",
            details={"pattern": pattern},
        ) from exc


def _flag(raw: dict[str, Any], name: str, rule_id: str, source: str) -> bool:
    value = raw.get(name, False)
    if not isinstance(value, bool):
        raise ConfigurationError(
            f"Kompress-lite rule {rule_id!r} in {source} has {name}: {value!r}; "
            "use an unquoted true or false.",
        )
    return value


def _parse_rule(raw: Any, domain: str, source: str) -> Rule:
    if not isinstance(raw, dict):
        raise ConfigurationError(
            f"Kompress-lite rule file {source} has a rule that is not a mapping: {raw!r}."
        )
    rule_id = raw.get("id")
    if not isinstance(rule_id, str) or not rule_id:
        raise ConfigurationError(
            f"A Kompress-lite rule in {source} has id {rule_id!r}; it needs a non-empty string id."
        )
    actions = [k for k in ("drop", "rewrite") if k in raw]
    if len(actions) != 1:
        raise ConfigurationError(
            f"Kompress-lite rule {rule_id!r} in {source} needs exactly one of "
            f"drop or rewrite; it has {actions or 'none'}."
        )
    kind = actions[0]
    if kind == "rewrite" and "to" not in raw:
        raise ConfigurationError(f"Kompress-lite rule {rule_id!r} in {source} needs `to`.")
    for key in (kind, "to") if kind == "rewrite" else (kind,):
        if not isinstance(raw[key], str):
            raise ConfigurationError(
                f"Kompress-lite rule {rule_id!r} in {source} has {key}: {raw[key]!r}; "
                "it must be a string. Fix it and run `headroom lite check`."
            )
    pattern = _compile(source, rule_id, raw[kind])
    if kind == "rewrite":
        try:
            pattern.sub(raw["to"], "")  # re checks the template's group references here
        except (re.error, IndexError) as exc:  # IndexError: unknown \g<name> reference
            raise ConfigurationError(
                f"Kompress-lite rule {rule_id!r} in {source} has a bad `to`: {exc}. "
                "Fix it and run `headroom lite check`.",
            ) from exc
    raw_examples = raw.get("examples", [])  # default only when absent; false/0/{} are errors
    if not isinstance(raw_examples, list) or not all(isinstance(ex, dict) for ex in raw_examples):
        raise ConfigurationError(
            f"Kompress-lite rule {rule_id!r} in {source} has bad `examples`: it must be a list "
            "of mappings with `in` and `out`. Fix it and run `headroom lite check`."
        )
    examples = tuple((str(ex.get("in", "")), str(ex.get("out", ""))) for ex in raw_examples)
    return Rule(
        id=rule_id,
        domain=domain,
        kind=kind,
        pattern=pattern,
        to=raw["to"] if kind == "rewrite" else "",  # a drop never reads `to`
        with_indented=_flag(raw, "with_indented", rule_id, source),
        allow_error=_flag(raw, "allow_error", rule_id, source),
        keep_first=_flag(raw, "keep_first", rule_id, source),
        note=str(raw.get("note", "")),
        examples=examples,
    )


def load_file(path: Path) -> RuleFile:
    """Parse one rule file; raises ConfigurationError naming the file on any problem."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Cannot read Kompress-lite rule file {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        raise ConfigurationError(
            f"Kompress-lite rule file {path} must be a mapping with a `rules` list."
        )
    domain = data.get("domain", path.stem)
    if not isinstance(domain, str) or not domain:
        raise ConfigurationError(
            f"Kompress-lite rule file {path} has domain: {domain!r}; use a non-empty string."
        )
    raw_scope = data.get("scope", [])
    if not isinstance(raw_scope, list) or not all(isinstance(s, str) for s in raw_scope):
        raise ConfigurationError(
            f"Kompress-lite rule file {path} has scope: {raw_scope!r}; "
            "it must be a list of regex strings."
        )
    scope = tuple(_compile(str(path), f"{domain}.scope", s, re.MULTILINE) for s in raw_scope)
    rules = tuple(_parse_rule(r, domain, str(path)) for r in data["rules"])
    return RuleFile(domain=domain, source=str(path), scope=scope, rules=rules)


def _expand(paths: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        path = Path(p).expanduser()
        if path.is_dir():
            out.extend(sorted(path.glob("*.yaml")) + sorted(path.glob("*.yml")))
        elif path.is_file():
            out.append(path)
        else:
            raise ConfigurationError(
                f"Kompress-lite rule path {path} does not exist; fix {ENV_RULES}.",
            )
    return out


@dataclass(frozen=True)
class RuleSet:
    files: tuple[RuleFile, ...]

    @property
    def version(self) -> str:
        """Digest of everything that decides output; part of the cache namespace."""
        body = [ENGINE_REVISION] + [
            [f.domain, [p.pattern for p in f.scope], [r.canonical() for r in f.rules]]
            for f in self.files
        ]
        return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()[:12]

    def apply(self, text: str) -> str:
        return compress(text, self)


def load(extra: Iterable[str] = ()) -> RuleSet:
    """Built-in rule files (sorted by name), then each extra path in the order given."""
    paths = sorted(BUILTIN_DIR.glob("*.yaml")) + _expand(extra)
    files = tuple(load_file(p) for p in paths)
    seen: dict[str, str] = {}
    for f in files:
        for r in f.rules:
            if r.id in seen:
                raise ConfigurationError(
                    f"Kompress-lite rule id {r.id!r} is in both {seen[r.id]} and {f.source}; "
                    "rule ids must be unique."
                )
            seen[r.id] = f.source
    return RuleSet(files=files)


@lru_cache(maxsize=4)
def _from_env(rules: str) -> RuleSet:
    return load([p for p in rules.split(os.pathsep) if p])


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "").strip().lower() in {"1", "true", "yes", "on"}


def default_ruleset() -> RuleSet:
    """The rule set the environment selects (cached per setting)."""
    return _from_env(os.environ.get(ENV_RULES, ""))


def ruleset_version() -> str:
    """Empty when Kompress-lite is off, else the active rule set's digest."""
    return default_ruleset().version if enabled() else ""


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _apply_drop(lines: list[str], rule: Rule) -> list[str]:
    out: list[str] = []
    i, run = 0, 0
    seen: set[str] = set()  # keep_first: shapes (digits masked) already kept

    def flush() -> None:
        nonlocal run
        if run and rule.note:
            out.append(rule.note.replace("{n}", str(run)))
        run = 0

    while i < len(lines):
        line = lines[i]
        body = line[:-1] if line.endswith("\r") else line
        if rule.pattern.search(body) and (rule.allow_error or not _ERROR_GUARD.search(body)):
            if rule.keep_first:
                shape = _DIGITS.sub("#", body)
                if shape not in seen:
                    seen.add(shape)
                    flush()
                    out.append(line)
                    i += 1
                    continue
            run += 1
            i += 1
            if rule.with_indented:
                base = _indent(body)
                while (
                    i < len(lines)
                    and lines[i].strip()
                    and _indent(lines[i]) > base
                    and (rule.allow_error or not _ERROR_GUARD.search(lines[i]))
                ):
                    i += 1
            continue
        flush()
        out.append(line)
        i += 1
    flush()
    return out


def _apply_rewrite(lines: list[str], rule: Rule) -> list[str]:
    out = []
    for line in lines:
        cr = line.endswith("\r")
        body = line[:-1] if cr else line
        new = rule.pattern.sub(rule.to, body)
        # Judged on the line the rewrite produces: a non-empty template such
        # as '\1' can still expand to nothing when its group did not match.
        # A blank separator whose spaces a rule merely collapsed stays; an
        # explicit empty replacement still deletes it.
        if new != body and not new.strip() and (body.strip() or not rule.to):
            if rule.allow_error or not _ERROR_GUARD.search(body):
                continue  # a rewrite that empties a line removes it, like a drop
            new = body  # an error line survives, as it would a drop rule
        out.append(new + ("\r" if cr else ""))
    return out


def compress(text: str, rules: RuleSet | None = None) -> str:
    """Apply every active rule, file by file, rule by rule. Pure: same input, same bytes."""
    rules = rules or default_ruleset()
    trailing = text.endswith("\n")
    lines = text.split("\n")
    if trailing:
        lines.pop()
    for f in rules.files:
        if not f.applies_to(text):
            continue
        for rule in f.rules:
            lines = (_apply_drop if rule.kind == "drop" else _apply_rewrite)(lines, rule)
    if not any(line.strip() for line in lines):
        return text  # never turn a tool's output into nothing (or only blank lines)
    out = "\n".join(lines)
    return out + "\n" if trailing else out


def check(rules: RuleSet) -> list[str]:
    """Check every rule's examples; returns the problems found.

    An example's ``out`` is what its rule alone makes of ``in``. Through the whole
    set, ``in`` must also be in its file's scope and still be changed, so an
    example the proxy would never touch fails here.
    """
    problems = []
    for f in rules.files:
        for rule in f.rules:
            if not rule.examples:
                problems.append(f"{rule.id} ({f.source}): no examples")
            solo = RuleSet(files=(RuleFile(f.domain, f.source, (), (rule,)),))
            for n, (src, want) in enumerate(rule.examples, 1):
                if src == want:
                    problems.append(f"{rule.id} example {n}: in == out, so it tests nothing")
                got = compress(src, solo)
                if got != want:
                    problems.append(f"{rule.id} example {n}: want {want!r}, got {got!r}")
                if compress(got, solo) != got:
                    problems.append(f"{rule.id} example {n}: not idempotent")
                if not f.applies_to(src):
                    problems.append(f"{rule.id} example {n}: `in` is outside the file's scope")
                elif compress(src, rules) == src:
                    problems.append(
                        f"{rule.id} example {n}: the whole rule set leaves it unchanged"
                    )
    return problems
