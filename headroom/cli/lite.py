"""`headroom lite`: check and try Kompress-lite rule files."""

import os
import sys

import click

from .main import main


@main.group()
def lite() -> None:
    """Kompress-lite: deterministic noise rules used when Kompress is off (HEADROOM_LITE=1)."""


@lite.command("check")
@click.argument("files", nargs=-1, type=click.Path(exists=True, dir_okay=True))
def check_cmd(files: tuple[str, ...]) -> None:
    """Run every rule's examples (built-in rules plus FILES, or HEADROOM_LITE_RULES)."""
    from headroom import lite as engine

    extra = list(files) or [p for p in os.environ.get(engine.ENV_RULES, "").split(os.pathsep) if p]
    rules = engine.load(extra)
    problems = engine.check(rules)
    n = sum(len(f.rules) for f in rules.files)
    for p in problems:
        click.echo(f"FAIL {p}")
    click.echo(
        f"{n} rules in {len(rules.files)} files, ruleset {rules.version}: {len(problems)} problems"
    )
    if problems:
        raise SystemExit(1)


@lite.command("run")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, allow_dash=True))
@click.option(
    "--rules",
    "extra",
    multiple=True,
    type=click.Path(exists=True),
    help="Extra rule file or directory.",
)
def run_cmd(path: str, extra: tuple[str, ...]) -> None:
    """Print PATH (or - for stdin) after the rules; a summary goes to stderr."""
    from headroom import lite as engine

    text = (
        sys.stdin.read() if path == "-" else open(path, encoding="utf-8", errors="replace").read()
    )
    rules = engine.load(list(extra))
    out = engine.compress(text, rules)
    click.echo(out, nl=False)
    click.echo(f"[lite {rules.version}] {len(text)} -> {len(out)} chars", err=True)
