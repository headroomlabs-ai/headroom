"""Name a long string once, then use the short name for its other copies.

Tool output repeats long paths, ids and phrases inside lines, where the
whole-line folds cannot reach them::

    §1 = /srv/app/services/billing
         759 §1/wire.py
         575 §1/cost.py

Exact: :func:`spell_out` gives the input back, and :func:`name_repeats` returns
its input unchanged when it does not. Pure, so a replayed turn gets the same bytes.
"""

from __future__ import annotations

from collections import Counter

_MARK = "§"
_SEED = 16  # shortest repeat worth looking for, in characters
_MAX_NAMES = 12
_MIN_GAIN = 40  # characters one name must save after paying for its definition
_MAX_CHARS = 400_000


def _word(char: str) -> bool:
    return char.isalnum() or char == "_"


def _swap(text: str, old: str, new: str) -> tuple[str, int]:
    """Replace ``old`` where it is not part of a longer word; return the count too."""
    parts = text.split(old)
    out = [parts[0]]
    swaps = 0
    for before, after in zip(parts, parts[1:]):
        whole = not (before and _word(before[-1]) and _word(old[0])) and not (
            after and _word(after[0])
        )
        swaps += whole
        out += (new if whole else old, after)
    return "".join(out), swaps


def _repeats(text: str) -> Counter[str]:
    """Strings that occur again inside some line, longest match first."""
    first: dict[str, int] = {}
    found: Counter[str] = Counter()
    i, size = 0, len(text)
    while i + _SEED <= size:
        if i and _word(text[i - 1]) and _word(text[i]):
            i += 1
            continue
        seed = text[i : i + _SEED]
        if "\n" in seed:
            i += seed.index("\n") + 1
            continue
        earlier = first.setdefault(seed, i)
        if earlier == i:
            i += 1
            continue
        end = _SEED
        while (
            i + end < size
            and earlier + end < i
            and text[i + end] != "\n"
            and text[earlier + end] == text[i + end]
        ):
            end += 1
        match = text[i : i + end].rstrip()
        # Stop at a word's end, and offer the directory of a path as well.
        while match and i + len(match) < size and _word(match[-1]) and _word(text[i + len(match)]):
            match = match[:-1]
        # A count or timestamp in front of a path is not part of its name.
        path = match.rpartition(" ")[2]
        for candidate in {
            part.strip().rstrip("/") for part in (match, path, path.rpartition("/")[0])
        }:
            if len(candidate) >= _SEED:
                found[candidate] += 1
        i += end
    return found


def spell_out(text: str) -> str:
    """Exact inverse of :func:`name_repeats`."""
    lines = text.split("\n")
    names: list[str] = []
    while len(names) < len(lines) and lines[len(names)].startswith(f"{_MARK}{len(names) + 1} = "):
        names.append(lines[len(names)].split(" = ", 1)[1])
    body = "\n".join(lines[len(names) :])
    for number in range(len(names), 0, -1):
        body = body.replace(f"{_MARK}{number}", names[number - 1])
    return body


def name_repeats(text: str) -> str:
    """``text`` with its long repeats named, or ``text`` itself when that gains nothing."""
    if _MARK in text or not 400 <= len(text) <= _MAX_CHARS:
        return text
    body = text
    names: list[str] = []
    ranked = sorted(_repeats(text).items(), key=lambda kv: (-kv[1] * len(kv[0]), kv[0]))
    for candidate, _ in ranked[:60]:
        short = f"{_MARK}{len(names) + 1}"
        swapped, copies = _swap(body, candidate, short)
        gain = copies * (len(candidate) - len(short)) - len(f"{short} = {candidate}\n")
        if copies < 3 or gain < _MIN_GAIN:
            continue
        body = swapped
        names.append(candidate)
        if len(names) == _MAX_NAMES:
            break
    out = "\n".join([*(f"{_MARK}{n} = {name}" for n, name in enumerate(names, 1)), body])
    return out if names and len(out) <= 0.95 * len(text) and spell_out(out) == text else text
