"""Kompress: ModernBERT token compressor for structured tool outputs.

Auto-downloads the model from HuggingFace (chopratejas/kompress-v2-base)
on first use.

Requires the [ml] extra: pip install headroom-ai[ml]

Usage:
    >>> from headroom.transforms.kompress_compressor import KompressCompressor
    >>> compressor = KompressCompressor()
    >>> result = compressor.compress(long_tool_output)
    >>> print(result.compressed)
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import itertools
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from ..config import TransformResult
from ..log_safety import describe_exception, safe_id
from ..offline import OFFLINE_ENV, OfflineEgressBlocked
from ..onnx_runtime import (
    ONNX_CPU_ARENA_ENV,
    _resolve_revision,
    create_cpu_session_options,
    hf_entry_known_absent,
    hf_from_pretrained_local_first,
    hf_hub_download_local_first,
    shrink_cpu_arena_after_each_run,
    trim_process_heap,
)
from ..tokenizer import Tokenizer
from .base import Transform

logger = logging.getLogger(__name__)

# Default HuggingFace model ID
HF_MODEL_ID = "chopratejas/kompress-v2-base"

# Tokens matching this pattern are always kept regardless of model score.
# Numbers, ALLCAPS identifiers, dotted paths, unix paths, file extensions,
# CLI flags, and CamelCase names carry semantic meaning that agents cannot
# reconstruct from context — dropping them degrades reasoning correctness.
# Disable with HEADROOM_KOMPRESS_MUST_KEEP=0.
_FIELD_PREFIX = r"[a-zA-Z_][a-zA-Z0-9_]*="
_FIELD = rf"{_FIELD_PREFIX}[^=\s]+"
_WINDOWS_FIELD_PATH = re.compile(
    r"(?i)^[\[(]?(?:\w+_)?(?:path|file|dir|directory|folder)=[^/\\]*\\|=(?:[a-z]:|\.\.?|\\\\[^\\]+\\[^\\]+)\\"
)
_LETTERS = re.compile(r"[^\W0-9]+")
_DIMENSION_UNITS = {"x", "by", "in", "ft", "yd", "mm", "cm", "m"}
_DIMENSION_WORDS = _DIMENSION_UNITS | {"w", "h", "d", "l"}
_TRAILING = "]).,;:!?"
_STRING_PREFIXES = {"r", "u", "b", "f", "br", "rb", "fr", "rf"}
_FIELD_CONTINUATION = re.compile(rf"{_FIELD_PREFIX}[^=\s]\S*")
_FIELD_RE = re.compile(
    # A group may span words. For a word with an opening bracket, a closing
    # delimiter alone counts as a value only inside a complete wrapper.
    rf"^(?:{_FIELD}|(?:\[{_FIELD}\]|\({_FIELD}\))[.,;:!?]*"
    rf"|[\[(]{_FIELD_PREFIX}[^=\s\])][^=\s]*"
    # A quoted value may contain equals signs.
    rf"|[\[(]?{_FIELD_PREFIX}(?:[^=\s\"'\])][^=\s\"']*)?[\"']\S*)$"
)
_KOMPRESS_MUST_KEEP_RE = re.compile(
    r"\b0x[0-9A-Fa-f]+\b"  # hex addresses/IDs: 0x7fff2038
    # Require a digit in bare hex IDs so ordinary words such as "defaced" can drop.
    r"|\b(?=[0-9a-fA-F]{7,64}\b)[a-fA-F]*[0-9][0-9a-fA-F]*\b"
    r"|\b_?[a-z][a-z0-9]*_[a-z0-9_]+\b"  # snake_case names
    rf"|{_FIELD_RE.pattern}"
    r"|(?<![\w.])\d+(?:\.\d+)?(?![\w.])"  # standalone numbers: 42, 3.14
    r"|[A-Z_]{2,}"  # ALLCAPS: SIGILL, HTTP, EOF, ERROR
    r"|[a-z_][a-z0-9_]*\.[a-z0-9_]+"  # dotted.paths: libsystem_kernel.dylib
    r"|/[a-z0-9/._-]{2,}"  # unix paths: /usr/lib/python3.so
    r"|\.[a-z]{2,4}\b"  # extensions: .py .so .json
    r"|--?[a-z][\w-]*"  # flags: --verbose, -n
    r"|\b[A-Z][a-z]+[A-Z]\w*"  # CamelCase: EXC_BAD_INSTRUCTION, IndexError
    # Directive words. Every other class above protects a token the model could
    # not RECONSTRUCT; these protect tokens whose loss INVERTS the surrounding
    # sentence. Compressed prompts carry instructions as often as they carry
    # tool output, and "do not guess at model names" without its "not" is not a
    # degraded instruction, it is the opposite instruction. Measured over 40
    # real skill bodies with THIS pattern: negation retention rose
    # 73.5% -> 91.9% and modal retention 65.5% -> 96.8%, for 0.2 percentage
    # points of compression (ratio 0.716 -> 0.718) -- these are short, common
    # words, so the model was already keeping most of them and pinning the rest
    # costs almost nothing.
    r"|(?i:\b(?:not|never|none|cannot|can't|don't|doesn't|didn't|won't|shouldn't"
    r"|mustn't|isn't|aren't|avoid|refuse|prohibited|forbidden|disallow|unless"
    r"|except|without|must|should|shall|required|always|only|mandatory)\b)"
    # Boolean connectives, for the same reason as the directive words above:
    # they decide WHICH predicates have to hold, so dropping one does not
    # weaken the statement, it changes the condition. Negation was pinned but
    # conjunction was not, so one line could lose its `or` and keep its `not`
    # (issue #3545: 12 of 40 `or` lost from a repeated Python return line,
    # while the same word survived 48/48 in prose). The surviving text is the
    # dangerous part -- `a == b not c.startswith(d)` still reads as code, and
    # nothing marks it as altered. Uppercase `AND`/`OR` were already held by
    # the ALLCAPS class; only the lowercase forms leaked.
    r"|(?i:\b(?:and|or|nor|xor)\b)"
)
_KOMPRESS_MUST_KEEP_ENV = "HEADROOM_KOMPRESS_MUST_KEEP"
KOMPRESS_BACKEND_ENV = "HEADROOM_KOMPRESS_BACKEND"
KOMPRESS_ONNX_FILENAME_ENV = "HEADROOM_KOMPRESS_ONNX_FILENAME"


# Tokens the model reads per chunk; the tokenizer truncates each chunk here.
_KOMPRESS_MAX_TOKENS = 512


def _row_token_counts(word_id_rows: list[list[int | None]]) -> list[int]:
    """Real tokens per row of a padded batch, from the word ids alone.

    Padding and special tokens both map to no word, so a row's trailing run
    of ``None`` is its padding plus the special tokens every row ends with.
    The longest row has no padding, so its run is the shortest. Read from
    the word ids rather than ``attention_mask`` so the count does not depend
    on the tensor type (numpy for ONNX, torch for CUDA and MPS).
    """
    trailing = []
    for row in word_id_rows:
        n = 0
        while n < len(row) and row[-1 - n] is None:
            n += 1
        trailing.append(n)
    specials = min(trailing, default=0)
    return [len(row) - (n - specials) for row, n in zip(word_id_rows, trailing)]


def _words_seen_whole(word_ids: list[int | None], n_tokens: int, n_words: int) -> int:
    """Count the leading words of a chunk the model saw in full.

    ``word_ids`` maps each token to its word. Truncation can stop inside a
    word, so once the chunk was cut (words are missing, or the token cap was
    hit) the last word present may be a prefix and is not counted.
    """
    seen = [wid for wid in word_ids if wid is not None]
    if not seen:
        return 0
    last = max(seen)
    cut = last + 1 < n_words or n_tokens >= _KOMPRESS_MAX_TOKENS
    return last if cut else last + 1


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _brackets_balance(value: str, suffix_start: int) -> bool:
    """Whether brackets pair up outside double quotes, ignoring trailing group closers."""
    expected: list[str] = []
    quote_end = -1
    for index, char in enumerate(value):
        if index <= quote_end:
            continue
        if char == '"':
            quote_end = value.find(char, index + 1)
        elif char in "[(":
            expected.append("]" if char == "[" else ")")
        elif char in "])":
            if expected and expected[-1] == char:
                expected.pop()
            elif index < suffix_start:
                return False
    return not expected


def _are_inch_marks(value: str, index: int, end: int) -> bool:
    """Whether two double quotes belong to one measurement, such as 6"x(8")."""
    if value[index - 1] not in "0123456789" or value[end - 1] not in "0123456789":
        return False
    start = index
    while start and (
        _is_word_char(value[start - 1])
        or (start > 1 and value[start - 1] in ".,:/+-" and value[start - 2] in "0123456789")
    ):
        start -= 1
    # The first number must stand alone, unlike v2.0"x(3".
    return all(
        word.lower() in _DIMENSION_UNITS for word in _LETTERS.findall(value, start, index)
    ) and all(word.lower() in _DIMENSION_WORDS for word in _LETTERS.findall(value, index, end))


def _opens_quote(value: str, index: int, balanced: bool) -> bool:
    if not _is_word_char(value[index - 1 : index]):
        return True
    # An unpaired quote after a word is an apostrophe or a unit (O'Brien, 6'2").
    end = value.find(value[index], index + 1)
    if end == -1:
        return False
    if value[index] == '"':
        return not _are_inch_marks(value, index, end)
    # Two single quotes after words are apostrophes when the brackets already pair up
    # (O'Connor/report[Q1's].txt), and a literal otherwise (r'abc[').
    return not (balanced and _is_word_char(value[index + 1]) and _is_word_char(value[end - 1]))


def _may_span_words(value: str, index: int) -> bool:
    """Whether an unpaired quote after a word may open a value with spaces, as in r"a b"."""
    if value[index] == '"':
        return value[index - 1] not in "0123456789"
    return value[:index].lower() in _STRING_PREFIXES


def _starts_value(word: str, index: int) -> bool:
    """Whether a quote opens a value of its own instead of closing an earlier one."""
    previous = word[index - 1 : index]
    if previous not in ("", "=", "[", "("):
        return False
    if word[index + 1 : index + 2].strip(_TRAILING):
        return True
    # A quoted delimiter is a value (pattern="]"), unless the next quote opens
    # another field (message="set a=",b="c").
    end = word.find(word[index], index + 1)
    return previous == "=" and end != -1 and word[end - 1] != "="


def _find_quote_end(
    words: list[str],
    start: int,
    offset: int,
    quote: str,
    line_ids: list[int] | None,
    windows_path: bool,
    searched: dict[str, int],
) -> tuple[int, int] | None:
    """Find the closing quote on the same line, as a word index and an offset in that word.

    ``searched`` holds, per quote, the word before which no closing quote exists,
    so repeated unpaired quotes do not scan the line again.
    """
    fallback = None
    last = start + 1 if start < searched.get(quote, 0) else len(words)
    for i in range(start, last):
        if line_ids is not None and line_ids[i] != line_ids[start]:
            last = i
            break
        word = words[i]
        index = offset if i == start else 0
        while index < len(word):
            char = word[index]
            following = word[index + 1 : index + 2]
            if char == "\\":
                # A Windows directory may end in a backslash before its quote.
                if windows_path and following == quote and not word[index + 2 :].strip(_TRAILING):
                    return i, index + 1
                index += 2
                continue
            if char == quote:
                previous = word[index - 1 : index]
                if i != start and _starts_value(word, index):
                    # This quote opens another value, so the first one is unpaired.
                    searched[quote] = i
                    return fallback
                if quote == '"' or not (_is_word_char(previous) and _is_word_char(following)):
                    return i, index
                # An apostrophe closes the value only when nothing else does.
                if i == start and fallback is None:
                    fallback = (i, index)
            index += 1
    searched[quote] = max(last, searched.get(quote, 0))
    return fallback


def _scan_field_value(
    words: list[str],
    word_index: int,
    value: str,
    line_ids: list[int] | None,
    closers: list[tuple[str, bool]],
    searched: dict[str, int],
) -> int:
    """Track the groups a field value opens and closes. Return the last word it reaches."""
    windows_path = _WINDOWS_FIELD_PATH.search(words[word_index]) is not None
    index = 0
    offset = len(words[word_index]) - len(value)
    suffix_start = len(value.rstrip(_TRAILING))
    balanced = _brackets_balance(value, suffix_start)
    while index < len(value):
        char = value[index]
        if char == "\\" and not windows_path:
            index += 1
        elif char in "\"'":
            opens = _opens_quote(value, index, balanced)
            if opens or _may_span_words(value, index):
                end = _find_quote_end(
                    words, word_index, offset + index + 1, char, line_ids, windows_path, searched
                )
                if end is None:
                    if opens:
                        break
                elif end[0] == word_index:
                    index = end[1] - offset
                else:
                    # Continue after the closing quote in a later word.
                    word_index, offset = end[0], end[1] + 1
                    value = words[word_index][offset:]
                    windows_path = False
                    suffix_start = len(value.rstrip(_TRAILING))
                    balanced = _brackets_balance(value, suffix_start)
                    index = 0
                    continue
        elif char in "[(":
            closers.append(("]" if char == "[" else ")", False))
        elif char in "])":
            if index >= suffix_start:
                _close_field_group(closers, char, attached=True)
            elif closers and char == closers[-1][0]:
                closers.pop()
            if not closers:
                break
        index += 1
    return word_index


def _close_field_group(
    closers: list[tuple[str, bool]], end: str, *, attached: bool = False
) -> bool:
    # A lone delimiter value may have closed its group. Prefer a literal
    # value unless a later delimiter needs to close an outer group.
    for i in range(len(closers) - 1, -1, -1):
        expected, may_be_closed = closers[i]
        if end == expected:
            # Across an ambiguous inner group, a suffix may belong to a
            # filename. Let later standalone delimiters settle both groups.
            if attached and i + 1 < len(closers):
                closers[i] = (expected, True)
            else:
                del closers[i:]
            return True
        if not may_be_closed:
            break
    return False


def _add_kompress_must_keep_words(
    kept_ids: set[int],
    chunk_words: list[str],
    chunk_start: int,
    line_ids: list[int] | None = None,
) -> None:
    """Add semantically fragile words that should never be model-dropped."""
    if os.environ.get(_KOMPRESS_MUST_KEEP_ENV, "1") == "0":
        return
    closers: list[tuple[str, bool]] = []
    searched: dict[str, int] = {}
    next_word = 0
    for i, word in enumerate(chunk_words):
        # A quoted value may already have covered this word.
        if i < next_word:
            continue
        if line_ids is not None and i and line_ids[i] != line_ids[i - 1]:
            closers.clear()
        token = word.rstrip(".,;:!?")
        if (
            closers
            and token
            and all(char in "])" and _close_field_group(closers, char) for char in token)
        ):
            kept_ids.add(i + chunk_start)
            continue
        if _KOMPRESS_MUST_KEEP_RE.search(word):
            kept_ids.add(i + chunk_start)
        grouped = bool(closers) or word.startswith(("[", "("))
        if not grouped and '"' not in word and "'" not in word:
            continue
        # A retained URL can contain more equals signs in its query.
        if not _FIELD_RE.fullmatch(word) and not (
            closers and i + chunk_start in kept_ids and _FIELD_CONTINUATION.fullmatch(word)
        ):
            closers.clear()
            continue
        if word.startswith(("[", "(")):
            closers.append(("]" if word[0] == "[" else ")", False))
        value = word.partition("=")[2]
        if closers and value == closers[-1][0]:
            closers[-1] = (value, True)
            continue
        if value.startswith(("]", ")")):
            value = value[1:]
        last = _scan_field_value(chunk_words, i, value, line_ids, closers, searched)
        if last > i:
            # Keep a quoted value whole, including its spaces and closing quote.
            kept_ids.update(range(i + chunk_start, last + chunk_start + 1))
            next_word = last + 1
        if not grouped:
            closers.clear()


# ── Diversity-aware sentence selection (MMR + centroid scoring) ──────
#
# When compressing with a target_ratio, the default top-k selection picks
# individual words by score. This can retain redundant information: three
# sentences saying similar things all survive because each has decent scores.
#
# Diversity-aware selection groups words into sentences, computes a centroid
# embedding (mean of sentence feature vectors), ranks sentences by cosine
# similarity to the centroid (relevance), and applies Maximal Marginal
# Relevance (MMR) to penalize redundancy:
#
#   score = λ * relevance - (1-λ) * max_similarity_to_selected
#
# λ controls the diversity-vs-relevance tradeoff. Higher λ (toward 1.0)
# favors relevance; lower λ favors diversity. Default 0.7. Override with
# HEADROOM_DIVERSITY_LAMBDA env var.


def _get_diversity_lambda() -> float:
    """Read the MMR lambda parameter from HEADROOM_DIVERSITY_LAMBDA.

    Returns a value in [0.0, 1.0]. Default 0.7 (favors relevance over
    diversity). Values outside [0, 1] are clamped.
    """
    raw = os.environ.get(DIVERSITY_LAMBDA_ENV, "0.7").strip()
    if not raw:
        return 0.7
    try:
        lam = float(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default 0.7",
            DIVERSITY_LAMBDA_ENV,
            raw,
        )
        return 0.7
    return max(0.0, min(1.0, lam))


def _group_words_into_sentences(words: list[str]) -> list[list[int]]:
    """Group word indices into sentences based on sentence-ending punctuation.

    A sentence boundary is detected when a word ends with '.', '!', or '?'.
    Words between boundaries form a sentence. Returns a list of lists, where
    each inner list contains the word indices belonging to one sentence.
    """
    sentences: list[list[int]] = []
    current: list[int] = []
    for i, word in enumerate(words):
        current.append(i)
        if word and word[-1] in ".!?":
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def _cosine_similarity_vec(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity between two sparse vectors (word -> score).

    Both vectors use the same key space (lowercased words). Returns 0.0 for
    empty vectors or zero-norm vectors.
    """
    if not a or not b:
        return 0.0
    dot = 0.0
    for k, v in b.items():
        if k in a:
            dot += a[k] * v
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _diversity_select_words(
    word_scores: dict[int, float],
    words: list[str],
    chunk_start: int,
    target_ratio: float,
    lam: float | None = None,
) -> set[int]:
    """Select words using centroid-based scoring + MMR diversity penalty.

    Replaces simple top-k selection with diversity-aware sentence selection:

    1. Words are grouped into sentences by punctuation boundaries.
    2. Each sentence gets a sparse feature vector (word -> importance score).
    3. The centroid (mean) of all sentence vectors is computed.
    4. Relevance = cosine similarity of each sentence to the centroid.
    5. MMR selects sentences iteratively, balancing relevance and diversity:
       score = λ * relevance - (1-λ) * max_similarity_to_selected

    Args:
        word_scores: ``{local_word_index: model_score}`` from the model.
        words: Word list for this chunk.
        chunk_start: Offset of this chunk in the full word list (for index
            mapping). The returned indices are *local* to the chunk.
        target_ratio: Target keep ratio (0.0–1.0).
        lam: MMR λ parameter. ``None`` reads from env (default 0.7).

    Returns:
        Set of word indices (local to chunk) to keep.
    """
    if lam is None:
        lam = _get_diversity_lambda()

    # Group words into sentences
    sentences = _group_words_into_sentences(words)
    n_sents = len(sentences)

    if n_sents <= 1:
        # Only one sentence — no diversity to enforce; use simple top-k
        sorted_wids = sorted(word_scores, key=lambda w: word_scores[w], reverse=True)
        num_keep = max(1, int(len(sorted_wids) * target_ratio))
        return set(sorted_wids[:num_keep])

    # Build sentence feature vectors (lowercased word -> importance score)
    sent_vectors: list[dict[str, float]] = []
    sent_importance: list[float] = []

    for sent_indices in sentences:
        vec: dict[str, float] = {}
        scores_list: list[float] = []
        for wi in sent_indices:
            score = word_scores.get(wi, 0.0)
            word = words[wi].lower() if wi < len(words) else ""
            if word:
                vec[word] = max(vec.get(word, 0.0), score)
                scores_list.append(score)
        sent_vectors.append(vec)
        sent_importance.append(sum(scores_list) / len(scores_list) if scores_list else 0.0)

    # Compute centroid: mean of all sentence vectors
    vocab: set[str] = set()
    for vec in sent_vectors:
        vocab.update(vec.keys())

    centroid: dict[str, float] = {}
    for word in vocab:
        values = [v.get(word, 0.0) for v in sent_vectors]
        centroid[word] = sum(values) / len(values)

    # Relevance: cosine similarity to centroid
    relevance = [_cosine_similarity_vec(vec, centroid) for vec in sent_vectors]

    # MMR iterative selection
    target_keep_words = max(1, int(len(words) * target_ratio))
    selected_sents: list[int] = []
    remaining = list(range(n_sents))
    kept_indices: set[int] = set()
    kept_word_count = 0

    while remaining and kept_word_count < target_keep_words:
        best_score = -float("inf")
        best_idx = remaining[0]

        for i in remaining:
            # Max cosine similarity to any already-selected sentence
            max_sim = 0.0
            if selected_sents:
                for sel_i in selected_sents:
                    sim = _cosine_similarity_vec(sent_vectors[i], sent_vectors[sel_i])
                    if sim > max_sim:
                        max_sim = sim

            # MMR score
            mmr_score = lam * relevance[i] - (1.0 - lam) * max_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i

        selected_sents.append(best_idx)
        remaining.remove(best_idx)
        for wi in sentences[best_idx]:
            kept_indices.add(wi)
        kept_word_count += len(sentences[best_idx])

    logger.debug(
        "Diversity select: %d sentences, %d selected, %d/%d words kept, "
        "lambda=%.2f, avg_relevance=%.3f",
        n_sents,
        len(selected_sents),
        len(kept_indices),
        len(words),
        lam,
        sum(relevance) / len(relevance) if relevance else 0.0,
    )

    return kept_indices


# ── End diversity-aware selection ─────────────────────────────────────
def _add_truncated_words(
    kept_ids: set[int],
    word_ids: list[int | None],
    chunk_words: list[str],
    chunk_start: int,
    token_count: int,
) -> None:
    """Keep the words the tokenizer's token cut took away.

    Chunks are cut by words (``chunk_words``) but tokenized with
    ``truncation=True, max_length=512``. Words past token 512 get no
    ``word_id``, so they are never scored and never make ``kept_ids`` -- they
    are dropped silently, regardless of importance, and the loss is
    positional: whatever sits at the end of the chunk disappears (#4309).

    The cut can also land inside a word. Its visible prefix counts as
    covered, so the model scores part of a word and may drop the whole of
    it, taking the unseen suffix with it. The last covered word is kept as
    well whenever the chunk reached the token limit.
    """
    covered = max((wid for wid in word_ids if wid is not None), default=-1) + 1
    first_dropped = covered
    if token_count >= _KOMPRESS_MAX_TOKENS and covered > 0:
        first_dropped = covered - 1
    for local_idx in range(first_dropped, len(chunk_words)):
        kept_ids.add(local_idx + chunk_start)


def _real_token_count(attention_row: Any) -> int:
    """Number of real (non-padding) tokens in an attention-mask row."""
    return sum(1 for mask in attention_row if mask)


_TABULAR_ROW_SPLIT_RE = re.compile(r"\s{2,}")


def _words_by_line(content: str) -> tuple[list[str], list[int]]:
    """Split into words like content.split(), plus each word's source line index.

    Reconstruction must never join words that came from different source lines
    onto one line -- doing so can glue unrelated facts together (#3099).
    """
    words: list[str] = []
    line_ids: list[int] = []
    for line_idx, line in enumerate(content.split("\n")):
        for word in line.split():
            words.append(word)
            line_ids.append(line_idx)
    return words, line_ids


def _join_kept_words_by_line(words: list[str], line_ids: list[int], kept_ids: set[int]) -> str:
    """Rejoin kept words, starting a new line wherever they crossed a line boundary."""
    parts: list[str] = []
    prev_line: int | None = None
    for i in sorted(kept_ids):
        if prev_line is not None:
            parts.append("\n" if line_ids[i] != prev_line else " ")
        parts.append(words[i])
        prev_line = line_ids[i]
    return "".join(parts)


def _fully_protected(
    content: str, words: list[str], line_ids: list[int], protected: set[int], original: str | None
) -> bool:
    """Skip scoring only when keeping every word reproduces the exact source."""
    if original is not None and original != content:
        return False
    if os.environ.get(_KOMPRESS_MUST_KEEP_ENV, "1") == "0":
        return False
    for word, line in zip(words, line_ids, strict=True):
        # Avoid scanning long opaque strings with the protection regex twice.
        if line not in protected and (len(word) > 256 or not _KOMPRESS_MUST_KEEP_RE.search(word)):
            return False
    # Even an all-kept block can shrink via whitespace normalization.
    return _join_kept_words_by_line(words, line_ids, set(range(len(words)))) == content


def _tabular_protected_line_ids(content: str) -> set[int]:
    """Flag lines in a run of >=3 consecutive lines with a consistent fixed-width
    column count (ls -l, ps, etc.), so compression keeps each such row whole
    instead of dropping individual fields inconsistently row to row (#3099).
    Shares the must-keep toggle: HEADROOM_KOMPRESS_MUST_KEEP=0 disables this too.
    """
    if os.environ.get(_KOMPRESS_MUST_KEEP_ENV, "1") == "0":
        return set()
    cols_per_line = [
        len(_TABULAR_ROW_SPLIT_RE.split(line.strip())) if line.strip() else 0
        for line in content.split("\n")
    ]
    protected: set[int] = set()
    for cols, group in itertools.groupby(enumerate(cols_per_line), key=lambda p: p[1]):
        indices = [idx for idx, _ in group]
        if cols >= 3 and len(indices) >= 3:
            protected.update(indices)
    return protected


# ONNX artifacts are resolved against the model repo in this order, falling
# through on download miss OR session-load failure:
#
# - kompress-int8-wo.onnx: weight-only int8 (MatMulNBits), 261MB. Evaluated on
#   the labeled dataset_v2 test split (n=500): f1=0.9130 vs fp32's 0.9128,
#   must_keep_recall 0.9765 vs 0.9770, keep_rate 0.8097 vs 0.8100, 99.6%
#   keep-decision agreement — fp32-equivalent at 2.2x less memory. Uses the
#   com.microsoft MatMulNBits contrib op; older onnxruntime builds without the
#   8-bit kernel fail at session load and fall through to fp32.
# - kompress-fp32.onnx: lossless reference, 601MB.
# - kompress-int8.onnx: v1-era dynamic int8 (kept for custom domain repos).
#
# An operator can pin an exact file via HEADROOM_KOMPRESS_ONNX_FILENAME.
_DEFAULT_ONNX_FILENAMES = (
    "onnx/kompress-int8-wo.onnx",
    "onnx/kompress-fp32.onnx",
    "onnx/kompress-int8.onnx",
)
KOMPRESS_ONNX_INTRA_THREADS_ENV = "HEADROOM_KOMPRESS_ONNX_INTRA_THREADS"
KOMPRESS_ONNX_INTER_THREADS_ENV = "HEADROOM_KOMPRESS_ONNX_INTER_THREADS"
KOMPRESS_COREML_CACHE_DIR_ENV = "HEADROOM_KOMPRESS_COREML_CACHE_DIR"
KOMPRESS_MAX_CONCURRENT_ENV = "HEADROOM_KOMPRESS_MAX_CONCURRENT"
# Consecutive inference failures before Kompress latches to passthrough for the
# rest of the process. 3 rides out a transient error while still catching a model
# that is broken for this install on the first few requests rather than the 200th.
# ponytail: fixed count, not a rate window — a broken artifact fails every call,
# so there is nothing a window would tell us that three strikes doesn't.
_INFERENCE_FAILURE_LATCH = 3
KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_ENV = "HEADROOM_KOMPRESS_EXECUTION_TIMEOUT_MS"
KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_DEFAULT = 3000
KOMPRESS_BATCH_SIZE_ENV = "HEADROOM_KOMPRESS_BATCH_SIZE"
KOMPRESS_ACQUIRE_TIMEOUT_ENV = "HEADROOM_KOMPRESS_ACQUIRE_TIMEOUT_SECONDS"
KOMPRESS_TIME_BUDGET_ENV = "HEADROOM_KOMPRESS_TIME_BUDGET_SECONDS"
KOMPRESS_CANARY_THRESHOLD_ENV = "HEADROOM_KOMPRESS_CANARY_SECONDS"
KOMPRESS_REQUEST_DEADLINE_ENV = "HEADROOM_COMPRESSION_DEADLINE_MS"

# Both defaults sit well under the proxy's 30s compression-stage timeout so a
# slow model gives up (passthrough) before the request is abandoned. A thread
# abandoned by asyncio.wait_for cannot be killed; before these bounds existed,
# one pathologically slow inference would hold the execution semaphore forever
# and wedge every subsequent compression in the process.
_DEFAULT_ACQUIRE_TIMEOUT_SECONDS = 5.0
_DEFAULT_TIME_BUDGET_SECONDS = 20.0
_DEFAULT_CANARY_THRESHOLD_SECONDS = 5.0
DIVERSITY_LAMBDA_ENV = "HEADROOM_DIVERSITY_LAMBDA"

KompressBackend = Literal["auto", "onnx", "onnx_cpu", "onnx_coreml", "pytorch", "pytorch_mps"]

# HuggingFace local-lookup errors that mean "asset not in cache" rather than a
# genuine failure. Caught when loading cache-only so startup can defer instead.
try:
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    _NOT_CACHED_ERRORS: tuple[type[BaseException], ...] = (
        LocalEntryNotFoundError,
        EntryNotFoundError,
        OSError,
    )
except Exception:  # pragma: no cover - huggingface_hub always present with [ml]
    _NOT_CACHED_ERRORS = (OSError,)


class KompressModelNotCached(RuntimeError):
    """Raised when a cache-only load is requested but the model is not cached.

    Used by startup eager-preload (``allow_download=False``) so the caller can
    defer the download to first use instead of blocking the proxy startup path
    on a network fetch.
    """


class KompressModelBusy(KompressModelNotCached):
    """Raised when another thread is loading the model and does not finish in time.

    A subclass so every existing ``except KompressModelNotCached`` (compression
    passthrough, next-backend fallback, deferred preload) already treats it as
    "no ML compression available right now", which is exactly what it means.
    """


def _hf_artifact(model_id: str, filename: str, *, allow_network: bool) -> str:
    """``hf_hub_download_local_first`` with the air-gap refusal translated.

    ``OfflineEgressBlocked`` is a ``BaseException`` so that no ``except
    Exception:`` can silently degrade an air-gap refusal into "that feature
    stopped working". At THIS boundary that degradation is the correct
    behaviour and is written down rather than inherited: a model download is
    not data leaving the box, every caller below already handles
    "the model is not available locally", and failing a user's request because
    an optional compressor could not fetch public weights would punish the
    request for a decision the operator made about the host.

    So the refusal is logged with the switch named and re-raised as
    :class:`KompressModelNotCached`, which is exactly what it means: under
    ``HEADROOM_OFFLINE`` the only artifacts that will ever be available are the
    cached ones. The original refusal is chained, so it is still in the
    traceback.
    """
    try:
        return hf_hub_download_local_first(model_id, filename, allow_network=allow_network)
    except OfflineEgressBlocked as blocked:
        logger.warning(
            "Kompress: %r for %s is not cached and %s forbids fetching it (%s). "
            "Compression falls back to the non-ML path.",
            filename,
            model_id,
            OFFLINE_ENV,
            blocked,
        )
        raise KompressModelNotCached(model_id) from blocked


def _hf_pretrained(
    loader: Any, name: str, *, purpose: str, allow_download: bool, **kwargs: Any
) -> Any:
    """``hf_from_pretrained_local_first`` with Kompress's two translations.

    The ``from_pretrained`` counterpart of :func:`_hf_artifact`: cache first,
    ``guard_egress`` before any remote attempt, and both "not cached while
    downloads are disallowed" and "not cached while ``HEADROOM_OFFLINE`` is set"
    surface as :class:`KompressModelNotCached` — the error every Kompress caller
    already treats as "use the non-ML path". A genuine remote failure while
    downloads are allowed propagates unchanged.
    """
    try:
        return hf_from_pretrained_local_first(
            loader, name, purpose=purpose, allow_network=allow_download, **kwargs
        )
    except OfflineEgressBlocked as blocked:
        logger.warning(
            "Kompress: the %s (%s) is not cached and %s forbids fetching it (%s). "
            "Compression falls back to the non-ML path.",
            purpose,
            name,
            OFFLINE_ENV,
            blocked,
        )
        raise KompressModelNotCached(name) from blocked
    except _NOT_CACHED_ERRORS as exc:
        if allow_download:
            raise
        raise KompressModelNotCached(name) from exc


# Model cache: model_id -> (model, tokenizer, backend)
# Supports multiple models loaded simultaneously.
_kompress_cache: dict[str, tuple[Any, Any, str]] = {}
_kompress_lock = threading.Lock()

# How long a caller may wait for the loader before giving up and passing through.
# A load is CPU- and I/O-bound work held under ``_kompress_lock`` -- session
# build, ``from transformers import AutoTokenizer`` (which pulls torch through
# dlopen), tokenizer load. Measured on a degraded filesystem that import alone
# took 156.9s wall for 2.8s CPU, and every other kompress caller queues on this
# lock for the duration. An unbounded ``with`` there turns a slow disk into a
# frozen request (#4967), so the wait is capped and the caller falls back to the
# non-ML path -- the same shape as the tiktoken load budget (#956).
KOMPRESS_LOAD_LOCK_TIMEOUT_ENV = "HEADROOM_KOMPRESS_LOAD_LOCK_TIMEOUT_SECONDS"
_DEFAULT_LOAD_LOCK_TIMEOUT_SECONDS = 10.0


def _load_lock_budget_seconds() -> float:
    raw = os.environ.get(KOMPRESS_LOAD_LOCK_TIMEOUT_ENV, "").strip()
    if not raw:
        return _DEFAULT_LOAD_LOCK_TIMEOUT_SECONDS
    try:
        secs = float(raw)
    except ValueError:
        return _DEFAULT_LOAD_LOCK_TIMEOUT_SECONDS
    if not math.isfinite(secs) or secs < 0:
        return _DEFAULT_LOAD_LOCK_TIMEOUT_SECONDS
    return secs


@contextlib.contextmanager
def _kompress_load_lock(model_id: str, deadline: float | None = None) -> Iterator[None]:
    """``_kompress_lock`` with a bounded wait; cached result wins after it.

    On timeout the caller gets :class:`KompressModelBusy` instead of blocking for
    as long as the loader takes. If the wait *succeeds*, the loader is done and
    the body's cache check picks up its entry -- so a bounded wait still returns
    a usable model rather than a needless passthrough.

    ``deadline`` (a ``time.monotonic()`` value) carries the budget already spent
    elsewhere -- the first-time import, or an earlier backend the dispatcher
    tried. Otherwise each contention point would get its own full budget and a
    caller could wait twice over.
    """
    budget = _load_lock_budget_seconds()
    if deadline is not None:
        budget = max(deadline - time.monotonic(), 0.0)
    acquired = (
        _kompress_lock.acquire(timeout=budget)
        if budget > 0
        else _kompress_lock.acquire(blocking=False)
    )
    if not acquired:
        _report_load_busy(model_id, budget, stage="lock")
        raise KompressModelBusy(model_id)
    try:
        yield
    finally:
        _kompress_lock.release()


def _report_load_busy(model_id: str, budget: float, *, stage: str) -> None:
    logger.warning(
        "event=kompress_load_lock_timeout model=%s stage=%s budget_seconds=%.1f detail=another "
        "thread is loading the model; compression falls back to the non-ML path "
        "(%s to tune)",
        safe_id(model_id),
        stage,
        budget,
        KOMPRESS_LOAD_LOCK_TIMEOUT_ENV,
    )


# One in-flight import per module stack, so a stalled import is not re-entered by
# every caller that times out behind it.
_inflight_imports: dict[str, tuple[threading.Thread, dict[str, Any]]] = {}
_inflight_imports_guard = threading.Lock()


def _modules_initialised(names: tuple[str, ...]) -> bool:
    """True when every module is imported *and* has finished initialising.

    Presence in ``sys.modules`` is not readiness -- importlib publishes the
    module before running ``exec_module`` -- so the window that matters is
    importlib's own ``spec._initializing`` flag.
    """
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            return False
        if getattr(getattr(module, "__spec__", None), "_initializing", False):
            return False
    return True


def _attribute_available(module_name: str, attribute: str) -> bool:
    """True when ``module_name.attribute`` is already in the module's dict.

    ``transformers`` is a lazy module: ``AutoTokenizer`` is served by a module
    ``__getattr__`` that imports a submodule on first touch. Asking for the
    attribute would perform that import in the caller, so only a present entry
    counts as "nothing left to import".
    """
    module = sys.modules.get(module_name)
    if module is None:
        return False
    return attribute in getattr(module, "__dict__", {})


def _tokenizer_ready() -> bool:
    """``_load_auto_tokenizer`` has nothing left to import."""
    return _modules_initialised(("transformers",)) and _attribute_available(
        "transformers", "AutoTokenizer"
    )


def _ml_stack_ready() -> bool:
    """``_load_ml_stack`` has nothing left to import."""
    return _modules_initialised(("torch",)) and _tokenizer_ready()


def _import_bounded(
    model_id: str,
    deadline: float,
    key: str,
    loader: Callable[[], Any],
    ready: Callable[[], bool] | None = None,
) -> Any:
    """Run (or join) ``loader``, but not for longer than the remaining budget.

    ``import transformers`` pulls torch in through ``dlopen``; importlib
    serialises a module's first import behind a per-module lock, so a caller that
    merely *imports* can wait just as long as one waiting on our model lock.
    Running it here means a busy-import caller reaches its timeout instead of
    inheriting someone else's minute-scale page-in.

    ``sys.modules`` is not a readiness check: importlib publishes the module
    *before* running ``exec_module``, so ``"transformers" in sys.modules`` is
    already true for the whole window this is meant to cover. Every path goes
    through here instead.

    Only the *in-flight* worker is shared, never a finished one's value: the
    result is whatever ``sys.modules`` held while it ran, and a module swapped in
    for one load and restored afterwards must not be handed to the next. Once
    the import has completed, a re-run is a ``sys.modules`` lookup.
    """
    if ready is not None and ready():
        # Nothing left to import: hand it over inline. Spawning the worker here
        # would race the caller's non-blocking join -- an instantaneous import
        # that has not started yet looks alive -- and report contention on a free
        # stack before model construction. Evaluating readiness now also honours
        # a module swapped in since the last load.
        return loader()
    with _inflight_imports_guard:
        entry = _inflight_imports.get(key)
        if entry is None or not entry[0].is_alive():
            box: dict[str, Any] = {}

            def _run(box: dict[str, Any] = box) -> None:
                try:
                    box["value"] = loader()
                except OfflineEgressBlocked as exc:
                    # A refusal is a BaseException on purpose; keep it out of the
                    # broad handler below so nothing here can look like a swallow.
                    box["error"] = exc
                    raise
                except BaseException as exc:  # relayed to the caller's thread below
                    box["error"] = exc

            worker = threading.Thread(target=_run, name="kompress-import", daemon=True)
            entry = (worker, box)
            _inflight_imports[key] = entry
            worker.start()

    worker, box = entry
    worker.join(max(deadline - time.monotonic(), 0.0))
    if worker.is_alive():
        # The import keeps running on its own; the next caller joins this thread
        # instead of paying for the import again.
        _report_load_busy(model_id, 0.0, stage="import")
        raise KompressModelBusy(model_id)
    # Only drop our own worker: a concurrent caller may already have replaced a
    # dead entry with a fresh one, and removing that would lose the import other
    # callers are about to join.
    with _inflight_imports_guard:
        if _inflight_imports.get(key, (None, {}))[0] is worker:
            _inflight_imports.pop(key, None)
    error = box.get("error")
    if error is not None:
        raise error
    return box["value"]


def wait_for_inflight_imports(timeout: float | None = None) -> bool:
    """Block until background import workers finish; ``True`` when none remain.

    For callers that must not give up when the budget expires -- the startup
    warm-up, which otherwise records ``not_cached`` and leaves the model
    unloaded until a request pays for the load.
    """
    with _inflight_imports_guard:
        workers = [entry[0] for entry in _inflight_imports.values() if entry[0].is_alive()]
    for worker in workers:
        worker.join(timeout)
        if worker.is_alive():
            return False
    return True


def _load_ml_stack() -> tuple[Any, Any]:
    """``(torch, transformers.AutoTokenizer)`` for a first-touch load."""
    import torch
    from transformers import AutoTokenizer

    return torch, AutoTokenizer


def _load_auto_tokenizer() -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer


def _import_ml_stack(model_id: str, deadline: float) -> tuple[Any, Any]:
    stack: tuple[Any, Any] = _import_bounded(
        model_id, deadline, "torch+transformers", _load_ml_stack, _ml_stack_ready
    )
    return stack


def _import_auto_tokenizer(model_id: str, deadline: float) -> Any:
    """``transformers.AutoTokenizer``, bounded whatever the import is doing."""
    return _import_bounded(
        model_id, deadline, "transformers", _load_auto_tokenizer, _tokenizer_ready
    )


_execution_semaphores: dict[str, threading.BoundedSemaphore] = {}
_execution_semaphores_lock = threading.Lock()
_execution_metrics_lock = threading.Lock()
_execution_skip_counters: dict[str, int] = {
    "timeout": 0,
}
_execution_wait_seconds_total: dict[str, float] = {
    "timeout": 0.0,
}


def _execution_wait_budget_seconds() -> float:
    raw = os.environ.get(KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_ENV)
    if raw is None:
        return KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_DEFAULT / 1000.0
    try:
        parsed = int(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using %dms",
            KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_ENV,
            raw,
            KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_DEFAULT,
        )
        return KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_DEFAULT / 1000.0
    if parsed < 0:
        logger.warning(
            "Negative %s=%r; disabling timeout and using fail-open.",
            KOMPRESS_EXECUTION_SEMAPHORE_WAIT_MS_ENV,
            raw,
        )
        return 0.0
    return parsed / 1000.0


def _request_deadline_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get(KOMPRESS_REQUEST_DEADLINE_ENV, "20000")) / 1000.0)
    except ValueError:
        return 20.0


def _acquire_execution_slot(
    backend: str,
    device_type: str,
    *,
    timeout_seconds: float | None,
) -> tuple[threading.BoundedSemaphore | None, float]:
    semaphore = _execution_semaphore(backend, device_type)
    start = time.perf_counter()
    if timeout_seconds is None:
        semaphore.acquire()
        wait_ms = (time.perf_counter() - start) * 1000.0
        return semaphore, wait_ms

    acquired = semaphore.acquire(blocking=False)
    if not acquired and timeout_seconds > 0:
        acquired = semaphore.acquire(timeout=timeout_seconds)
    elif not acquired and timeout_seconds == 0:
        acquired = False

    wait_ms = (time.perf_counter() - start) * 1000.0
    if not acquired:
        with _execution_metrics_lock:
            _execution_skip_counters["timeout"] += 1
            _execution_wait_seconds_total["timeout"] += wait_ms / 1000.0
        return None, wait_ms

    return semaphore, wait_ms


def get_kompress_execution_stats() -> dict[str, int | float]:
    """Return execution-acquire observability counters."""
    with _execution_metrics_lock:
        return {
            "execution_acquire_timeout_ms": int(_execution_wait_budget_seconds() * 1000),
            "execution_timeout_skips_total": _execution_skip_counters["timeout"],
            "execution_wait_seconds_total": _execution_wait_seconds_total["timeout"],
        }


def _selected_backend() -> KompressBackend:
    raw = os.environ.get(KOMPRESS_BACKEND_ENV, "auto").strip().lower().replace("-", "_")
    aliases = {
        "": "auto",
        "cpu": "onnx_cpu",
        "coreml": "onnx_coreml",
        "mps": "pytorch_mps",
        "torch": "pytorch",
        "torch_mps": "pytorch_mps",
        "onnx": "onnx",
        "onnx_cpu": "onnx_cpu",
        "onnx_coreml": "onnx_coreml",
        "pytorch": "pytorch",
        "pytorch_mps": "pytorch_mps",
        "auto": "auto",
    }
    backend = aliases.get(raw)
    if backend is None:
        logger.warning(
            "%s has unrecognized value %r; falling back to 'auto'. Valid values: %s",
            KOMPRESS_BACKEND_ENV,
            os.environ.get(KOMPRESS_BACKEND_ENV, ""),
            ", ".join(sorted(set(aliases.values()))),
        )
        return "auto"
    return backend  # type: ignore[return-value]


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s must be an integer, got %r; ignoring", name, raw)
        return None
    if value <= 0:
        logger.warning("%s must be positive, got %r; ignoring", name, raw)
        return None
    return value


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s must be a number, got %r; ignoring", name, raw)
        return None


def _acquire_timeout_seconds() -> float | None:
    """Max seconds to wait for the execution semaphore. <=0 disables the bound."""
    raw = _env_float(KOMPRESS_ACQUIRE_TIMEOUT_ENV)
    if raw is None:
        return _DEFAULT_ACQUIRE_TIMEOUT_SECONDS
    return raw if raw > 0 else None


def _time_budget_seconds() -> float | None:
    """Wall-clock budget for one compress/compress_batch call. <=0 disables."""
    raw = _env_float(KOMPRESS_TIME_BUDGET_ENV)
    if raw is None:
        return _DEFAULT_TIME_BUDGET_SECONDS
    return raw if raw > 0 else None


def _capped_time_budget(cap: float | None) -> float | None:
    """The per-call budget, lowered to *cap* when the caller has less to give.

    The router passes what is left of its request-scoped ML budget, so a call
    -- including the first one of a request, which has no measured cost to be
    refused on -- stops at a chunk boundary when that budget runs out instead
    of running to its own, larger, per-call budget.
    """
    budget = _time_budget_seconds()
    if cap is None:
        return budget
    cap = max(0.0, cap)
    return cap if budget is None else min(budget, cap)


def _canary_threshold_seconds() -> float | None:
    """Startup canary threshold; inference slower than this disables Kompress.

    <=0 disables the canary entirely.
    """
    raw = _env_float(KOMPRESS_CANARY_THRESHOLD_ENV)
    if raw is None:
        return _DEFAULT_CANARY_THRESHOLD_SECONDS
    return raw if raw > 0 else None


_CANARY_SENTENCE = (
    "Headroom probes model latency at startup so a degraded runtime is "
    "detected before live traffic depends on it."
)


def _canary_words(target_words: int = 120) -> list[str]:
    """Deterministic probe input sized like a small real compression chunk."""
    words = _CANARY_SENTENCE.split()
    reps = (target_words // len(words)) + 1
    return (words * reps)[:target_words]


# First give-up is a WARNING with remediation hints; repeats drop to DEBUG so a
# persistently slow machine doesn't emit one warning per compressible message.
_giveup_warned = False


def _log_giveup(reason: str, *, backend: str, device_type: str, n_words: int) -> None:
    global _giveup_warned
    level = logging.DEBUG if _giveup_warned else logging.WARNING
    _giveup_warned = True
    logger.log(
        level,
        "Kompress giving up (%s) backend=%s device=%s words=%d — content passes "
        "through uncompressed. If this persists, ML inference on this machine is "
        "too slow for inline compression; tune %s / %s or disable Kompress.",
        reason,
        backend,
        device_type,
        n_words,
        KOMPRESS_TIME_BUDGET_ENV,
        KOMPRESS_ACQUIRE_TIMEOUT_ENV,
    )


def _onnx_session_options(ort: Any) -> Any:
    return create_cpu_session_options(
        ort,
        intra_op_num_threads=_env_int(KOMPRESS_ONNX_INTRA_THREADS_ENV),
        inter_op_num_threads=_env_int(KOMPRESS_ONNX_INTER_THREADS_ENV),
    )


def _model_device_type(model: Any, backend: str) -> str:
    if backend.startswith("onnx"):
        return backend
    if hasattr(model, "parameters"):
        try:
            return str(next(model.parameters()).device.type)
        except Exception:
            return "unknown"
    return "unknown"


def _default_max_concurrent(backend: str, device_type: str) -> int:
    # MPS/CUDA execution is usually serialized under the hood; letting many
    # Codex unit workers call the same model concurrently mostly adds queueing,
    # memory pressure, and timeout leaks. CPU defaults to 1 as well because ONNX
    # already owns its intra/inter-op threads.
    if backend.startswith("onnx"):
        return 1
    if backend == "pytorch" and device_type in {"cuda", "mps", "cpu"}:
        return 1
    return 1


def _execution_limit(backend: str, device_type: str) -> int:
    return _env_int(KOMPRESS_MAX_CONCURRENT_ENV) or _default_max_concurrent(backend, device_type)


def _execution_semaphore(backend: str, device_type: str) -> threading.BoundedSemaphore:
    limit = _execution_limit(backend, device_type)
    key = f"{backend}:{device_type}:{limit}"
    with _execution_semaphores_lock:
        semaphore = _execution_semaphores.get(key)
        if semaphore is None:
            semaphore = threading.BoundedSemaphore(limit)
            _execution_semaphores[key] = semaphore
        return semaphore


def _batch_size() -> int:
    return _env_int(KOMPRESS_BATCH_SIZE_ENV) or 32


def _bucket_count(value: int) -> str:
    """Return a coarse, privacy-preserving size bucket."""
    if value <= 0:
        return "0"
    lower = 1 << (value.bit_length() - 1)
    upper = lower << 1
    return f"{lower}-{upper}"


def _kompress_content_signature(content: str) -> Any:
    """Create a first-class TOIN signature for Kompress/plain-text content.

    This intentionally keys on shape, not values. Retrieval pressure should
    teach TOIN about this class of compressed content without storing the
    content or treating it as an anonymous fallback.
    """
    from ..telemetry.models import ToolSignature

    words = content.split()
    line_count = content.count("\n") + 1 if content else 0
    nonempty_lines = [line for line in content.splitlines() if line.strip()]
    avg_line_chars = (
        sum(len(line) for line in nonempty_lines) // len(nonempty_lines) if nonempty_lines else 0
    )
    has_paths = "/" in content or "\\" in content
    has_assignment_like_tokens = any("=" in word for word in words[:200])
    has_brackets = any(ch in content for ch in "{}[]()")
    has_error_terms = any(
        term in content.lower() for term in ("error", "exception", "traceback", "failed", "fatal")
    )
    shape = "|".join(
        (
            "kompress-text",
            f"chars:{_bucket_count(len(content))}",
            f"words:{_bucket_count(len(words))}",
            f"lines:{_bucket_count(line_count)}",
            f"avg_line:{_bucket_count(avg_line_chars)}",
            f"paths:{int(has_paths)}",
            f"assign:{int(has_assignment_like_tokens)}",
            f"brackets:{int(has_brackets)}",
            f"errors:{int(has_error_terms)}",
        )
    )
    structure_hash = hashlib.sha256(shape.encode()).hexdigest()[:24]
    return ToolSignature(
        structure_hash=structure_hash,
        field_count=0,
        has_nested_objects=False,
        has_arrays=False,
        max_depth=0,
        string_field_count=1,
        has_error_like_field=has_error_terms,
        has_message_like_field=True,
    )


@lru_cache(maxsize=1)
def _is_onnx_available() -> bool:
    """Check if ONNX Runtime is available (lightweight, no torch needed)."""
    try:
        import onnxruntime  # noqa: F401
        import transformers  # noqa: F401

        return True
    except (ImportError, OSError):
        # OSError: the package is installed but its native library will not
        # load. See _is_pytorch_available for the full case.
        return False


@lru_cache(maxsize=1)
def _is_pytorch_available() -> bool:
    """Check if full PyTorch stack is available (requires [ml] extra)."""
    try:
        import safetensors  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except (ImportError, OSError):
        # An installed-but-unloadable native dependency raises OSError, not
        # ImportError: on Windows without the MSVC redistributable, importing
        # torch fails with WinError 126 loading c10.dll. Catching only
        # ImportError let that escape a probe whose contract is to return a
        # bool, and callers guard the call with `except ImportError` too, so it
        # propagated into the request path instead of degrading to "no
        # kompress".
        return False


def _probe_within(model_id: str, deadline: float, key: str, probe: Callable[[], bool]) -> bool:
    """Run a *complete* backend availability probe inside the shared budget.

    ``_is_onnx_available``/``_is_pytorch_available`` each import their own native
    dependency (``onnxruntime``, ``safetensors``/``torch``) and then
    ``transformers``, which pulls torch in through ``dlopen``. Bounding only the
    ``transformers`` import left the first import in each probe unbounded: with
    ``transformers`` already loaded the probe walked straight past a paused
    ``onnxruntime.exec_module``/``safetensors.exec_module`` and waited it out, so
    the caller's 20 ms budget produced a block at 150 ms and a result only after
    release.

    The whole probe therefore runs on the import worker, and the caller joins it
    under the same deadline as the loader. A budget-starved probe raises
    :class:`KompressModelBusy` instead of answering, so contention never
    masquerades as "no ML stack installed"; the worker keeps running and the
    ``lru_cache`` on the probe is filled by it, never by the caller's timeout.
    """
    # A verdict already in the probe's own cache costs one dict lookup, so answer
    # it inline: spawning a worker for it would report contention on a zero wait
    # budget while the answer was available all along.
    cache_info = getattr(probe, "cache_info", None)
    if cache_info is not None and cache_info().currsize:
        return bool(probe())
    return bool(_import_bounded(model_id, deadline, key, probe))


def is_kompress_available() -> bool:
    """Check if Kompress can run — ONNX (lightweight) or PyTorch (full)."""
    return _is_onnx_available() or _is_pytorch_available()


# ── Model Architecture (must match training) ──────────────────────────
# torch/transformers are imported lazily — only when actually needed.
# This allows `from kompress_compressor import is_kompress_available`
# to work without torch installed.


def _get_model_class() -> type:
    """Return the HeadroomCompressorModel class, importing torch on demand."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class HeadroomCompressorModel(nn.Module):
        """Dual-head ModernBERT: token classification + span importance CNN."""

        def __init__(
            self,
            model_name: str = "answerdotai/ModernBERT-base",
            *,
            revision: str | None = None,
            allow_download: bool = True,
        ):
            super().__init__()
            # Same pin as the tokenizer: the fine-tuned heads were trained on
            # this encoder snapshot. Unknown repos resolve to None (floating).
            # Cache first, air-gap guard before any download (see _hf_pretrained).
            self.encoder = _hf_pretrained(
                AutoModel.from_pretrained,
                model_name,
                purpose="Kompress PyTorch encoder",
                allow_download=allow_download,
                attn_implementation="eager",
                revision=_resolve_revision(model_name, revision),
            )
            hidden_size = self.encoder.config.hidden_size  # 768

            # Head 1: Token keep/discard
            self.token_dropout = nn.Dropout(0.1)
            self.token_head = nn.Linear(hidden_size, 2)

            # Head 2: Span importance (1D CNN)
            self.span_conv = nn.Sequential(
                nn.Conv1d(hidden_size, 256, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(256, 1, kernel_size=3, padding=1),
                nn.Sigmoid(),
            )

        def get_keep_mask(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> torch.Tensor:
            """Get per-token keep/discard decision. True = keep."""
            with torch.no_grad():
                hidden = self.encoder(input_ids, attention_mask=attention_mask).last_hidden_state

                # Token head: binary classifier — argmax decides keep/discard
                token_logits = self.token_head(hidden)  # [B, L, 2]
                token_keep = (
                    token_logits[:, :, 1] > token_logits[:, :, 0]
                )  # True if class 1 > class 0

                # Span head: boost tokens in important spans
                # If a token is borderline but its span is important, keep it
                span_scores = self.span_conv(hidden.transpose(1, 2)).squeeze(1)
                span_boost = span_scores > 0.5  # span says this region matters

                # Keep if: token head says keep, OR token is borderline and span says keep
                token_probs = torch.softmax(token_logits, dim=-1)[:, :, 1]
                borderline = (token_probs > 0.3) & (token_probs <= 0.5)
                keep = token_keep | (borderline & span_boost)

                return keep  # type: ignore[no-any-return]

        def get_scores(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            """Get per-token importance scores (for ranking when target_ratio is set)."""
            with torch.no_grad():
                hidden = self.encoder(input_ids, attention_mask=attention_mask).last_hidden_state
                token_probs = torch.softmax(self.token_head(hidden), dim=-1)[:, :, 1]
                span_scores = self.span_conv(hidden.transpose(1, 2)).squeeze(1)
                return token_probs * (0.5 + 0.5 * span_scores)  # type: ignore[no-any-return]

    return HeadroomCompressorModel


# ── Model Loading ─────────────────────────────────────────────────────


class _OnnxModel:
    """Thin wrapper so ONNX session has the same interface as PyTorch model."""

    def __init__(self, session: Any):
        self._session = session

    def get_scores(self, input_ids: Any, attention_mask: Any) -> Any:
        """Return [batch, seq] scores via ONNX Runtime."""
        import numpy as np

        scores = self._session.run(
            ["final_scores"],
            {
                "input_ids": np.asarray(input_ids, dtype=np.int64),
                "attention_mask": np.asarray(attention_mask, dtype=np.int64),
            },
        )
        return scores[0]  # [batch, seq] numpy array

    def get_keep_mask(self, input_ids: Any, attention_mask: Any) -> Any:
        """Return [batch, seq] boolean mask (score > 0.5)."""
        import numpy as np

        scores = self.get_scores(input_ids, attention_mask)
        return (np.array(scores) > 0.5).tolist()


def _onnx_filename_candidates() -> tuple[str, ...]:
    """ONNX repo paths to try, honoring an optional exact-file override."""
    override = os.environ.get(KOMPRESS_ONNX_FILENAME_ENV, "").strip()
    if override:
        # Put the override first but keep the defaults as a safety net.
        return (override, *(f for f in _DEFAULT_ONNX_FILENAMES if f != override))
    return _DEFAULT_ONNX_FILENAMES


def _smoke_run(session: Any) -> None:
    """Run one tiny forward pass so a broken artifact fails HERE, not per request.

    Some ONNX Runtime builds accept a session and then reject it at execution.
    The int8 weight-only artifact carries ``MatMulNBits`` with ``bits=8``; ORT's
    CPU kernel only handles 8-bit through the prepacked MLAS path, so a build or
    ISA without an 8-bit ``SQNBitGemm`` kernel falls into ``ComputeBUnpacked``,
    which hard-asserts ``nbits_ == 4``. That raises on ``session.run()`` — after
    construction succeeded — so a load-only check never sees it and the fp32
    fallback below is unreachable. Observed in the wild as 207 consecutive
    per-request failures over three days with ML compression silently dead.

    Two tokens through the real graph, so it costs milliseconds rather than the
    seconds the timed canary takes (kernel dispatch is what fails, not compute).
    """
    import numpy as np

    session.run(
        ["final_scores"],
        {
            "input_ids": np.zeros((1, 2), dtype=np.int64),
            "attention_mask": np.ones((1, 2), dtype=np.int64),
        },
    )


#: Per-stage load cost: stage name -> (wall-clock ms, loading-thread CPU ms).
StageTimings = dict[str, tuple[float, float]]


@contextlib.contextmanager
def _timed_stage(stage_ms: StageTimings | None, stage: str) -> Iterator[None]:
    """Add the block's wall-clock and thread-CPU milliseconds to ``stage_ms[stage]``.

    Accumulates rather than overwrites, so a stage that runs once per ONNX
    candidate reports the cost of every attempt, failed ones included. Records
    on exceptions too. A no-op when ``stage_ms`` is ``None``.

    CPU is this thread's only (``time.thread_time``): work on onnxruntime's own
    worker threads is not counted, and wall far above CPU means the thread was
    waiting (disk, the GIL, a lock) rather than working.
    """
    if stage_ms is None:
        yield
        return
    wall_started = time.perf_counter()
    cpu_started = time.thread_time()
    try:
        yield
    finally:
        wall_ms = (time.perf_counter() - wall_started) * 1000.0
        cpu_ms = (time.thread_time() - cpu_started) * 1000.0
        prev_wall, prev_cpu = stage_ms.get(stage, (0.0, 0.0))
        stage_ms[stage] = (prev_wall + wall_ms, prev_cpu + cpu_ms)


def _format_stage_ms(stage_ms: StageTimings) -> str:
    return " ".join(f"{stage}={wall:.0f}/{cpu:.0f}" for stage, (wall, cpu) in stage_ms.items())


def _create_onnx_session(
    model_id: str,
    providers: list[Any],
    *,
    allow_download: bool = True,
    stage_ms: StageTimings | None = None,
) -> Any:
    """Resolve and load the model's ONNX artifact, trying candidates in order.

    A candidate is skipped on download miss (file not in the repo), on
    session-load failure, or on smoke-run failure (e.g. the weight-only int8
    artifact uses the MatMulNBits contrib op, which some onnxruntime builds
    accept at load and then reject at execution — those installs fall through to
    the fp32 artifact instead of losing Kompress). See :func:`_smoke_run`.

    When ``allow_download`` is ``False`` candidates are resolved from the local
    cache only; if none is cached, :class:`KompressModelNotCached` is raised
    instead of hitting the network. ``onnxruntime`` is imported only after a
    candidate resolves, so a cache-only miss never requires it.

    ``stage_ms``, when given, accumulates the cost of ``artifact_resolve``,
    ``onnxruntime_import``, ``session_build`` and ``smoke_run`` across every
    candidate tried. See :func:`_timed_stage`.
    """
    last_err: Exception | None = None
    cache_miss = False
    refused: KompressModelNotCached | None = None
    ort: Any = None
    for filename in _onnx_filename_candidates():
        try:
            with _timed_stage(stage_ms, "artifact_resolve"):
                onnx_path = _hf_artifact(
                    model_id, filename, allow_network=allow_download and refused is None
                )
        except KompressModelNotCached as exc:
            # Only _hf_artifact's air-gap translation raises this here. It says
            # THIS candidate is not cached; a later one may be. Keep looking,
            # cache-only, so the refusal is logged once and never retried.
            refused = exc
            continue
        except Exception as exc:
            last_err = exc
            cache_miss = cache_miss or isinstance(exc, _NOT_CACHED_ERRORS)
            logger.debug("ONNX artifact %r unavailable for %s: %s", filename, model_id, exc)
            continue
        if ort is None:
            with _timed_stage(stage_ms, "onnxruntime_import"):
                import onnxruntime

            ort = onnxruntime
        try:
            with _timed_stage(stage_ms, "session_build"):
                session = ort.InferenceSession(
                    onnx_path,
                    _onnx_session_options(ort),
                    providers=providers,
                )
            with _timed_stage(stage_ms, "smoke_run"):
                _smoke_run(session)
            shrink_cpu_arena_after_each_run(session)
            return session
        except Exception as exc:
            last_err = exc
            logger.warning(
                "ONNX artifact %r from %s is unusable (%s); trying next candidate",
                filename,
                model_id,
                exc,
            )
    if refused is not None:
        raise refused
    if not allow_download and cache_miss:
        raise KompressModelNotCached(model_id) from last_err
    detail = f": {last_err}" if last_err is not None else ""
    raise FileNotFoundError(
        f"No loadable ONNX artifact in {model_id}; tried {_onnx_filename_candidates()}{detail}"
    ) from last_err


def _load_kompress_onnx(
    model_id: str,
    *,
    use_coreml: bool = False,
    allow_download: bool = True,
    deadline: float | None = None,
) -> tuple[Any, Any, str]:
    """Download ONNX INT8 model from HuggingFace and load with onnxruntime.

    When ``allow_download`` is ``False`` the model and tokenizer are loaded from
    the local cache only; a cache miss raises :class:`KompressModelNotCached`
    instead of hitting the network.
    """
    stage_ms: StageTimings = {}
    if model_id in _kompress_cache:
        # Already loaded: no import, no lock, no budget.
        return _kompress_cache[model_id]

    if deadline is None:
        deadline = time.monotonic() + _load_lock_budget_seconds()
    # Imported BEFORE the lock on purpose. This import pulls torch in through
    # dlopen and has been measured at 156.9s wall for 2.8s CPU on a degraded
    # filesystem; holding the load lock across it means every other kompress
    # caller waits minutes (#4967). Outside the lock only the importer does --
    # and it is bounded by the same deadline, because importlib serialises a
    # first import behind its own lock, so "just importing" waits too.
    auto_tokenizer: Any = None
    with _timed_stage(stage_ms, "transformers_import"):
        try:
            auto_tokenizer = _import_auto_tokenizer(model_id, deadline)
        except ImportError:
            pass

    with _kompress_load_lock(model_id, deadline):
        if model_id in _kompress_cache:
            return _kompress_cache[model_id]

        # Logged before any cache lookup: the artifacts usually come from disk
        # (startup prefetch), and _hf_artifact goes to the Hub only on a miss.
        logger.info("Loading Kompress ONNX model from %s ...", model_id)
        load_started = time.perf_counter()
        load_cpu_started = time.thread_time()

        backend = "onnx_coreml" if use_coreml else "onnx"
        providers: list[Any]
        if use_coreml:
            from headroom import paths as _paths

            coreml_cache_dir = os.environ.get(KOMPRESS_COREML_CACHE_DIR_ENV, "").strip()
            cache_dir = (
                coreml_cache_dir
                if coreml_cache_dir
                else str(_paths.workspace_dir() / "cache" / "coreml")
            )
            os.makedirs(cache_dir, exist_ok=True)
            providers = [
                (
                    "CoreMLExecutionProvider",
                    {
                        "ModelFormat": "NeuralNetwork",
                        "MLComputeUnits": "ALL",
                        "RequireStaticInputShapes": "1",
                        "ModelCacheDirectory": cache_dir,
                    },
                ),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        session = _create_onnx_session(
            model_id, providers, allow_download=allow_download, stage_ms=stage_ms
        )
        model = _OnnxModel(session)

        with _timed_stage(stage_ms, "tokenizer_load"):
            if auto_tokenizer is None:
                auto_tokenizer = _import_auto_tokenizer(model_id, deadline)
            tokenizer = _load_modernbert_tokenizer(auto_tokenizer, allow_download=allow_download)

        _kompress_cache[model_id] = (model, tokenizer, backend)
        logger.info(
            "Kompress ONNX loaded: %s backend=%s total_ms=%.0f/%.0f stages_ms(wall/cpu): %s",
            model_id,
            backend,
            (time.perf_counter() - load_started) * 1000.0,
            (time.thread_time() - load_cpu_started) * 1000.0,
            _format_stage_ms(stage_ms),
        )
        return model, tokenizer, backend


_MODERNBERT_TOKENIZER_REPO = "answerdotai/ModernBERT-base"


def _load_modernbert_tokenizer(auto_tokenizer: Any, *, allow_download: bool) -> Any:
    """Load the ModernBERT tokenizer, cache-only when ``allow_download`` is False.

    Always tries the local cache FIRST, even when downloading is allowed. With
    ``local_files_only=False`` transformers re-validates against the Hub on every
    load — a tree listing plus a HEAD per tokenizer file — even when the repo is
    fully cached. MEASURED ~900ms warm-cache versus ~150ms local-only, i.e. ~750ms
    of pure network round-trip on every process start, and it is also what makes
    a cold start slow on a bad network rather than merely offline.

    Same files, same tokenizer, so the loaded object is identical; this only
    changes whether the Hub is consulted to confirm what is already on disk.
    Goes through ``onnx_runtime.hf_from_pretrained_local_first`` (via
    :func:`_hf_pretrained`), the ``from_pretrained`` twin of the
    ``hf_hub_download_local_first`` the ONNX half of this loader uses, so a cache
    miss under ``HEADROOM_OFFLINE`` is refused before any remote attempt even
    when ``HF_HUB_OFFLINE=0`` is set explicitly.

    The load is pinned to the same immutable revision as the model artifacts
    (``onnx_runtime._PINNED_REVISIONS``): the ONNX export was produced against
    that tokenizer snapshot, so a floating ``main`` could shift token ids under
    the shipped weights without any code change. ``HEADROOM_HF_PIN=off`` floats
    it, exactly as for the weights.
    """
    return _hf_pretrained(
        auto_tokenizer.from_pretrained,
        _MODERNBERT_TOKENIZER_REPO,
        purpose="ModernBERT tokenizer",
        allow_download=allow_download,
        revision=_resolve_revision(_MODERNBERT_TOKENIZER_REPO, None),
    )


# Sub-state-dict keys inside a merged v2-style checkpoint (see
# scripts/export_kompress_v2_onnx.py, which this mirrors).
_MERGED_CHECKPOINT_KEYS = ("encoder_state_dict", "token_head_state_dict", "span_conv_state_dict")


def _load_merged_state_dict(model: Any, ckpt_path: str, model_id: str) -> None:
    """Load a merged v2-style checkpoint (LoRA already folded into the encoder).

    The checkpoint is a dict of per-submodule state-dicts
    (``encoder_state_dict`` / ``token_head_state_dict`` / ``span_conv_state_dict``)
    rather than a single flat state-dict, so each piece is loaded into its
    matching submodule directly instead of via a single ``load_state_dict``
    call on the whole model.
    """
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu")
    missing_sections = [k for k in _MERGED_CHECKPOINT_KEYS if k not in ckpt]
    if missing_sections:
        raise RuntimeError(
            f"merged.pt for {model_id} is missing {missing_sections}; found keys: "
            f"{sorted(ckpt)}. This checkpoint format is not what the loader expects."
        )

    for section, submodule in (
        ("encoder_state_dict", model.encoder),
        ("token_head_state_dict", model.token_head),
        ("span_conv_state_dict", model.span_conv),
    ):
        missing, unexpected = submodule.load_state_dict(ckpt[section], strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"{model_id} {section}: state_dict mismatch against {type(submodule).__name__} "
                f"(missing={list(missing)[:5]}, unexpected={list(unexpected)[:5]}). "
                "The checkpoint no longer matches HeadroomCompressorModel's architecture."
            )


def _load_plain_state_dict(model: Any, weights_path: str, model_id: str) -> None:
    """Load a plain, already-merged full state-dict (the pre-v2 / non-PEFT format)."""
    from safetensors.torch import load_file

    state_dict = load_file(weights_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"{model_id} model.safetensors: state_dict mismatch against "
            f"HeadroomCompressorModel (missing={list(missing)[:5]}, "
            f"unexpected={list(unexpected)[:5]}). Refusing to run with unloaded weights."
        )


# Encoders a Kompress checkpoint may name in ``base_model_name``. Each is pinned
# in ``_PINNED_REVISIONS``; anything else in checkpoint metadata is refused.
_KOMPRESS_ENCODERS = frozenset({_MODERNBERT_TOKENIZER_REPO, "answerdotai/ModernBERT-large"})


def _weights_cached(model_id: str) -> bool:
    for filename in ("merged.pt", "model.safetensors"):
        try:
            _hf_artifact(model_id, filename, allow_network=False)
            return True
        except _NOT_CACHED_ERRORS:
            continue
    return False


def _encoder_name(model_id: str, *, allow_download: bool) -> str:
    """The ModernBERT encoder a Kompress repo was fine-tuned from.

    Read from the repo's ``config.json`` (``base_model_name``), so
    ``kompress-v2-large`` gets ModernBERT-large: building the base-size encoder
    and loading large's 1024-wide weights into it fails. When the config is
    unavailable (absent from the repo, not cached on a cache-only load, refused
    under ``HEADROOM_OFFLINE``, or unfetchable while the weights are already
    cached, e.g. a private repo answering 401) or lacks the field,
    ModernBERT-base is used, as before; a large checkpoint then fails its
    state-dict check loudly. A name outside ``_KOMPRESS_ENCODERS`` is refused.
    """
    try:
        config_path = _hf_artifact(model_id, "config.json", allow_network=allow_download)
    except KompressModelNotCached:
        return _MODERNBERT_TOKENIZER_REPO
    except _NOT_CACHED_ERRORS as exc:
        if (
            allow_download
            and not isinstance(exc, EntryNotFoundError)
            and not _weights_cached(model_id)
        ):
            raise
        logger.info(
            "Kompress: no encoder config for %s (%s); using %s",
            model_id,
            type(exc).__name__,
            _MODERNBERT_TOKENIZER_REPO,
        )
        return _MODERNBERT_TOKENIZER_REPO
    with open(config_path, encoding="utf-8") as fh:
        name = json.load(fh).get("base_model_name")
    if name is None or name == "":
        return _MODERNBERT_TOKENIZER_REPO
    if not isinstance(name, str) or name not in _KOMPRESS_ENCODERS:
        raise RuntimeError(
            f"{model_id} config.json names encoder {name!r}, which Kompress does not "
            f"support; expected one of {sorted(_KOMPRESS_ENCODERS)}."
        )
    return name


def _load_pytorch_weights(model: Any, model_id: str, *, allow_download: bool) -> None:
    """Load PyTorch weights into ``model``, preferring the merged v2 checkpoint.

    ``merged.pt`` (when the repo ships one) holds LoRA-merged sub-state-dicts
    keyed by submodule name. In a PEFT-trained repo, ``model.safetensors`` is
    the *unmerged* adapter checkpoint (encoder keys prefixed
    ``encoder.base_model.model...``) and does not map onto this module tree at
    all, so it is only used as a fallback for repos that never shipped a
    merged checkpoint (e.g. the original non-LoRA kompress-base).

    In cache-only mode (``allow_download=False``) a ``merged.pt`` cache miss is
    ambiguous: it could mean the repo has no merged checkpoint (safe to use the
    plain fallback), or it could mean the repo has one but it just is not
    downloaded yet (in which case a *stale* cached ``model.safetensors`` from a
    prior run must not be used, since for a PEFT repo it is the wrong format).
    ``hf_entry_known_absent`` disambiguates without a network call, using
    HuggingFace Hub's own cache of confirmed-404 lookups.
    """
    try:
        ckpt_path = _hf_artifact(model_id, "merged.pt", allow_network=allow_download)
    except _NOT_CACHED_ERRORS as exc:
        if not allow_download:
            if not hf_entry_known_absent(model_id, "merged.pt"):
                raise KompressModelNotCached(model_id) from exc
            try:
                weights_path = hf_hub_download_local_first(
                    model_id, "model.safetensors", allow_network=False
                )
            except _NOT_CACHED_ERRORS:
                raise KompressModelNotCached(model_id) from exc
            _load_plain_state_dict(model, weights_path, model_id)
            return
        if isinstance(exc, EntryNotFoundError):
            # merged.pt genuinely does not exist in this repo (confirmed by a
            # real network lookup, not just a cache miss) - fall back to the
            # plain format instead of treating it as a download failure.
            weights_path = _hf_artifact(model_id, "model.safetensors", allow_network=allow_download)
            _load_plain_state_dict(model, weights_path, model_id)
            return
        raise
    else:
        _load_merged_state_dict(model, ckpt_path, model_id)


def _load_kompress_pytorch(
    model_id: str,
    device: str = "auto",
    *,
    allow_download: bool = True,
    deadline: float | None = None,
) -> tuple[Any, Any, str]:
    """Download PyTorch model from HuggingFace and load with torch.

    When ``allow_download`` is ``False`` weights and tokenizer are loaded from
    the local cache only; a cache miss raises :class:`KompressModelNotCached`.
    """
    if model_id in _kompress_cache:
        # Already loaded: no import, no lock, no budget.
        return _kompress_cache[model_id]

    if deadline is None:
        deadline = time.monotonic() + _load_lock_budget_seconds()

    # First touch of the ML stack is minutes of dlopen on a degraded filesystem,
    # so it spends the same contention budget as the lock.
    torch, AutoTokenizer = _import_ml_stack(model_id, deadline)

    with _kompress_load_lock(model_id, deadline):
        if model_id in _kompress_cache:
            return _kompress_cache[model_id]

        logger.info("Downloading Kompress PyTorch model from %s ...", model_id)

        HeadroomCompressorModel = _get_model_class()
        encoder = _encoder_name(model_id, allow_download=allow_download)
        try:
            model = HeadroomCompressorModel(encoder, allow_download=allow_download)
        except _NOT_CACHED_ERRORS as exc:
            if allow_download:
                raise
            raise KompressModelNotCached(encoder) from exc

        _load_pytorch_weights(model, model_id, allow_download=allow_download)

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        model.to(device)
        model.eval()

        tokenizer = _load_modernbert_tokenizer(AutoTokenizer, allow_download=allow_download)
        _validate_pytorch_device(model, tokenizer, device)

        _kompress_cache[model_id] = (model, tokenizer, "pytorch")
        logger.info("Kompress PyTorch loaded on %s (%s)", device, model_id)
        return model, tokenizer, "pytorch"


def _validate_pytorch_device(model: Any, tokenizer: Any, device: str) -> None:
    if device == "cpu":
        return

    encoding = tokenizer(
        ["headroom", "kompress", "probe"],
        is_split_into_words=True,
        truncation=True,
        max_length=512,
        padding=True,
        return_tensors="pt",
    )
    semaphore, _wait_ms = _acquire_execution_slot(
        "pytorch",
        device,
        timeout_seconds=None,
    )
    assert semaphore is not None
    with contextlib.ExitStack() as stack:
        stack.callback(semaphore.release)
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        scores = model.get_scores(input_ids, attention_mask)
        _ = scores[0].detach().cpu()


def _load_kompress(
    model_id: str = HF_MODEL_ID, device: str = "auto", *, allow_download: bool = True
) -> tuple[Any, Any, str]:
    """Load Kompress model, returns (model, tokenizer, backend).

    The default keeps the historic behavior: try ONNX CPU first
    (lightweight), then fall back to PyTorch. Operators can override via
    HEADROOM_KOMPRESS_BACKEND:

    - auto: ONNX CPU first, then PyTorch.
    - onnx / onnx_cpu: force ONNX CPU.
    - onnx_coreml: force ONNX Runtime CoreML provider with CPU fallback.
    - pytorch: force PyTorch with the configured device.
    - pytorch_mps: force PyTorch on Apple's MPS backend.

    When ``allow_download`` is ``False`` the model is loaded from the local
    cache only and a cache miss raises :class:`KompressModelNotCached` rather
    than fetching from the network.

    Models are cached by model_id — multiple models can coexist.

    One contention budget covers the whole call: the first-time import, the lock
    wait, and -- in ``auto`` mode -- every backend the dispatcher tries. A busy
    result is final rather than a fallback trigger, so a second backend cannot
    spend the same budget again.
    """
    if model_id in _kompress_cache:
        return _kompress_cache[model_id]

    deadline = time.monotonic() + _load_lock_budget_seconds()
    backend = _selected_backend()
    if backend in ("onnx", "onnx_cpu"):
        return _load_kompress_onnx(
            model_id, use_coreml=False, allow_download=allow_download, deadline=deadline
        )

    if backend == "onnx_coreml":
        return _load_kompress_onnx(
            model_id, use_coreml=True, allow_download=allow_download, deadline=deadline
        )

    if backend in ("pytorch", "pytorch_mps"):
        forced_device = "mps" if backend == "pytorch_mps" else device
        try:
            return _load_kompress_pytorch(
                model_id, forced_device, allow_download=allow_download, deadline=deadline
            )
        except (KompressModelNotCached, KompressModelBusy):
            raise
        except Exception as exc:
            if backend != "pytorch_mps":
                raise
            logger.warning(
                "Kompress PyTorch MPS validation failed for %s; falling back to ONNX CPU: %s",
                model_id,
                exc,
            )
            # Same budget as the rest of the call: this probe imports onnxruntime.
            if _probe_within(model_id, deadline, "probe-onnx", _is_onnx_available):
                return _load_kompress_onnx(
                    model_id,
                    use_coreml=False,
                    allow_download=allow_download,
                    deadline=deadline,
                )
            return _load_kompress_pytorch(
                model_id, "cpu", allow_download=allow_download, deadline=deadline
            )

    # Auto mode: preserve stable default behavior. This avoids changing
    # compression quality/perf characteristics for existing installs while
    # allowing opt-in MPS/CoreML experiments via HEADROOM_KOMPRESS_BACKEND.
    onnx_error: Exception | None = None
    # Each probe imports its own native dependency (onnxruntime; then
    # safetensors/torch) *before* transformers, so bounding only the transformers
    # import let the first, unbounded one wait out the caller's whole budget: with
    # transformers already loaded a 20 ms call blocked for 150 ms+ until the pause
    # was released. Both complete probes now run on the import worker under this
    # one deadline. A starved probe raises KompressModelBusy -- contention, not
    # absence -- so it must not be read as "this backend is missing".
    onnx_available = _probe_within(model_id, deadline, "probe-onnx", _is_onnx_available)
    if onnx_available:
        try:
            return _load_kompress_onnx(
                model_id, use_coreml=False, allow_download=allow_download, deadline=deadline
            )
        except KompressModelBusy:
            # Another thread is mid-load and this caller's budget is spent.
            # Falling through to PyTorch would queue on the very same lock for a
            # second full budget and report busy twice as late.
            raise
        except KompressModelNotCached:
            # Cache-only miss: don't trigger a PyTorch network download as a
            # fallback — propagate so the caller can defer.
            if not allow_download:
                raise
        except Exception as e:
            onnx_error = e
            logger.warning("ONNX load failed for %s, trying PyTorch: %s", model_id, e)

    if _probe_within(model_id, deadline, "probe-pytorch", _is_pytorch_available):
        return _load_kompress_pytorch(
            model_id, device, allow_download=allow_download, deadline=deadline
        )

    # Both probes answer "is the ML stack even importable here"; if the budget
    # ran out before either could tell, that is contention, not absence -- report
    # busy rather than "requires onnxruntime or torch". Reaching here without a
    # starved probe means both answered False: a genuine no-backend install.
    if onnx_error is not None:
        # onnxruntime IS installed and was tried, but loading failed. The
        # "requires onnxruntime or torch" message would be a lie that sends the
        # operator to reinstall extras that are already present (issue #4207:
        # an unwritable $HOME fails the HuggingFace download, which surfaces as
        # "No loadable ONNX artifact" and was then reported as a missing
        # dependency). Re-raise the real error instead, chained so the original
        # traceback is preserved.
        raise RuntimeError(
            f"Kompress ONNX backend failed for {model_id}: {onnx_error}"
        ) from onnx_error

    raise ImportError(
        "Kompress requires onnxruntime or torch. Install with: pip install headroom-ai[proxy]"
    )


def unload_kompress_model(model_id: str | None = None) -> bool:
    """Unload Kompress model(s) to free memory.

    Args:
        model_id: Specific model to unload. If None, unloads all cached models.
    """
    with _kompress_lock:
        if model_id is not None:
            if model_id in _kompress_cache:
                del _kompress_cache[model_id]
            else:
                return False
        elif _kompress_cache:
            _kompress_cache.clear()
        else:
            return False

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    gc.collect()
    trim_process_heap()
    return True


# ── Background model download ─────────────────────────────────────────
#
# The proxy request path must never block on a cold model download. A first
# deep-path request would otherwise resolve the 274MB ONNX artifact via an
# inline hf_hub_download on the request thread, where it races the proxy's
# compression timeout (HEADROOM_COMPRESSION_TIMEOUT_SECONDS, default 30s). The
# fetch is cancelled mid-transfer, the blob never finalizes in the HF cache,
# and every subsequent request re-hangs and fails open. Instead the request
# path resolves the model cache-only (allow_download=False) and pulls it down
# once here, in a daemon thread that the compression timeout does not bound.

_download_threads: dict[str, threading.Thread] = {}
_download_threads_lock = threading.Lock()

#: Retry backoff for a FAILED background download, in seconds. A finished-or-failed
#: thread is replaced on the next call so a transient network blip recovers, but
#: without a floor an unreachable Hub means every request spawns a fresh download
#: thread for the life of the process — each one importing transformers and
#: resolving the Hub, all holding the GIL against the event loop. The window grows
#: per consecutive failure and resets on success, so the happy path and the
#: transient-failure path are both unchanged; only the permanently-broken case is
#: bounded.
_DOWNLOAD_RETRY_BASE_SECONDS = 5.0
_DOWNLOAD_RETRY_MAX_SECONDS = 300.0
_download_failures: dict[str, tuple[int, float]] = {}


def _record_download_failure(model_id: str) -> None:
    with _download_threads_lock:
        failures, _ = _download_failures.get(model_id, (0, 0.0))
        _download_failures[model_id] = (failures + 1, time.monotonic())


def _clear_download_failures(model_id: str) -> None:
    with _download_threads_lock:
        _download_failures.pop(model_id, None)


def _download_retry_blocked(model_id: str) -> bool:
    """True when the last attempt failed and the backoff window has not elapsed.

    Caller must hold ``_download_threads_lock``.
    """
    entry = _download_failures.get(model_id)
    if entry is None:
        return False
    failures, last_attempt = entry
    # Stop doubling at the cap: computing 2 ** (failures - 1) first can
    # overflow when converted to float after a long run of failed downloads.
    window = min(_DOWNLOAD_RETRY_BASE_SECONDS, _DOWNLOAD_RETRY_MAX_SECONDS)
    for _ in range(failures - 1):
        if window >= _DOWNLOAD_RETRY_MAX_SECONDS:
            break
        window = min(window * 2, _DOWNLOAD_RETRY_MAX_SECONDS)
    return bool((time.monotonic() - last_attempt) < window)


def _background_download(model_id: str, device: str) -> None:
    try:
        logger.info("Kompress: downloading model %s in the background ...", model_id)
        _load_kompress(model_id, device, allow_download=True)
        logger.info("Kompress: background model download complete for %s", model_id)
    except OfflineEgressBlocked as blocked:
        # Explicit, because OfflineEgressBlocked is a BaseException and would
        # otherwise reach threading.excepthook as a bare traceback on every
        # air-gapped startup with a cold cache. This is a background *refresh*,
        # not the request path: the refusal is reported once, at WARNING, and
        # the compressor keeps whatever is already cached. Do NOT widen this to
        # `except Exception` — that is the shape the guard exists to defeat.
        _record_download_failure(model_id)
        logger.warning(
            "Kompress: background model download refused for %s (%s is set): %s. "
            "The model will only load if its artifacts are already cached.",
            model_id,
            OFFLINE_ENV,
            blocked,
        )
    except Exception as exc:
        _record_download_failure(model_id)
        logger.warning("Kompress: background model download failed for %s: %s", model_id, exc)
    else:
        _clear_download_failures(model_id)


def ensure_background_download(model_id: str = HF_MODEL_ID, device: str = "auto") -> None:
    """Start a one-shot background download of the model if it isn't cached.

    Idempotent and non-blocking: at most one download thread runs per model_id,
    and a finished or failed thread is replaced on the next call so a transient
    network failure can be retried by a later request — subject to a growing
    backoff after consecutive failures, so an unreachable Hub cannot turn every
    request into another download thread. Once the download
    completes the deep path activates on subsequent requests without ever
    blocking one on the network.
    """
    if model_id in _kompress_cache:
        return
    with _download_threads_lock:
        if model_id in _kompress_cache:
            return
        existing = _download_threads.get(model_id)
        if existing is not None and existing.is_alive():
            return
        if _download_retry_blocked(model_id):
            return
        thread = threading.Thread(
            target=_background_download,
            args=(model_id, device),
            name=f"kompress-download-{model_id.replace('/', '-')}",
            daemon=True,
        )
        _download_threads[model_id] = thread
        thread.start()


def is_kompress_load_in_progress(model_id: str = HF_MODEL_ID) -> bool:
    """True while a registered thread (prefetch, download or warm-up) is working on ``model_id``."""
    with _download_threads_lock:
        thread = _download_threads.get(model_id)
    return thread is not None and thread.is_alive()


def start_kompress_warmup_thread(model_id: str, warm: Callable[[], None]) -> threading.Thread:
    """Run ``warm`` on a daemon ``kompress-warmup`` thread registered as ``model_id``'s loader.

    The proxy's post-startup warm-up loads the model on its own thread. Unless
    that thread is in the per-model registry, a request arriving mid-warm-up
    finds the model not ready, sees no live loader, and has
    :func:`ensure_background_download` start a second thread that only queues
    on ``_kompress_lock`` and then returns the warm-up's cache entry. Registered
    before it starts, so the warm-up's initial delay is covered too.

    If a prefetch or download thread is already registered, the warm-up takes
    its place in the registry and waits for it to finish before running
    ``warm``. Without the wait, a warm-up that failed while a startup prefetch
    was still downloading would leave the registry pointing at a dead thread,
    and the next request would start another download next to the hidden
    prefetch. Waiting also keeps the warm-up from fetching the same files at
    the same time. Once the warm-up finishes, a failed one included, the next
    :func:`ensure_background_download` call replaces the dead entry as usual.
    """
    with _download_threads_lock:
        previous = _download_threads.get(model_id)

        def _run() -> None:
            # Registry entries are always started threads, so join() is safe;
            # it returns at once for one that has already finished.
            if previous is not None:
                previous.join()
            warm()

        thread = threading.Thread(target=_run, name="kompress-warmup", daemon=True)
        _download_threads[model_id] = thread
        thread.start()
    return thread


def prefetch_kompress_artifacts(model_id: str = HF_MODEL_ID) -> bool:
    """Download the model's ONNX artifact to the local cache. No native init.

    Deliberately weaker than :func:`warm_kompress_model`: it resolves files over
    plain huggingface_hub HTTP and never constructs an ``InferenceSession`` or
    imports ``transformers``. That distinction is the whole point — entering
    Kompress *native* init on the proxy's startup path segfaults in
    libarrow/jemalloc on RHEL/CentOS 7-family hosts (#1908, fixed by #2001), so
    startup may prefetch bytes but must not build the model.

    Stops at the first candidate that resolves: the loader tries them in the same
    order, so fetching the rest would be wasted bandwidth.

    Returns ``True`` if an artifact is now cached locally.
    """
    if model_id in _kompress_cache:
        return True
    for filename in _onnx_filename_candidates():
        try:
            hf_hub_download_local_first(model_id, filename, allow_network=True)
            return True
        except OfflineEgressBlocked as blocked:
            # Same reasoning as _background_download: explicit because it is a
            # BaseException, reported rather than swallowed, and terminal for
            # the whole loop — every candidate would be refused for the same
            # reason, so retrying them just logs the same refusal four times.
            logger.warning(
                "Kompress: artifact prefetch refused for %s (%s is set): %s",
                model_id,
                OFFLINE_ENV,
                blocked,
            )
            return False
        except Exception as exc:
            logger.debug("Kompress prefetch: %r unavailable for %s: %s", filename, model_id, exc)
    return False


def ensure_background_prefetch(model_id: str = HF_MODEL_ID) -> bool:
    """Start a one-shot background artifact prefetch. Non-blocking, idempotent.

    Returns ``True`` when a prefetch is running or was started, ``False`` when the
    model is already cached (nothing to do) or Kompress isn't installed. Shares the
    per-model thread registry with :func:`ensure_background_download` so the two
    can't race to fetch the same files.
    """
    if not is_kompress_available() or model_id in _kompress_cache:
        return False
    with _download_threads_lock:
        if model_id in _kompress_cache:
            return False
        existing = _download_threads.get(model_id)
        if existing is not None and existing.is_alive():
            return True

        def _run() -> None:
            logger.info("Kompress: prefetching model artifacts for %s ...", model_id)
            if prefetch_kompress_artifacts(model_id):
                logger.info(
                    "Kompress: artifact prefetch complete for %s; the model loads on "
                    "first use without a download stall.",
                    model_id,
                )
            else:
                logger.warning("Kompress: artifact prefetch found no usable file for %s", model_id)

        thread = threading.Thread(
            target=_run,
            name=f"kompress-prefetch-{model_id.replace('/', '-')}",
            daemon=True,
        )
        _download_threads[model_id] = thread
        thread.start()
        return True


def warm_kompress_model(
    model_id: str = HF_MODEL_ID,
    device: str = "cpu",
    *,
    allow_download: bool = True,
) -> bool:
    """Synchronously load the Kompress model, blocking until it is ready.

    Unlike :func:`ensure_background_download` (which loads in a daemon thread and
    lets early requests pass through uncompressed while the download runs), this
    blocks the caller so the *next* compression uses the model rather than
    passing through. Intended for batch/eval contexts that must measure real
    compression, not passthrough.

    Returns ``True`` if the model is loaded and ready, ``False`` if Kompress is
    unavailable or the load failed.
    """
    if not is_kompress_available():
        return False
    try:
        _load_kompress(model_id, device, allow_download=allow_download)
        return model_id in _kompress_cache
    except Exception as exc:  # pragma: no cover - network/model load failure
        logger.warning("Kompress: synchronous warm failed for %s: %s", model_id, exc)
        return False


# ── Compressor ────────────────────────────────────────────────────────


@dataclass
class KompressConfig:
    """Configuration for Kompress compression.

    The model_id, chunk_words, and score_threshold are coupled: a model
    trained on 50-word chunks needs chunk_words=50 at inference. The
    defaults match kompress-v2-base. For domain-specific models, set all three.

    Example — financial documents::

        KompressConfig(
            model_id="chopratejas/kompress-finance",
            chunk_words=50,
            score_threshold=0.5,
        )
    """

    device: str = "auto"
    enable_ccr: bool = True
    model_id: str = HF_MODEL_ID
    chunk_words: int = 350
    score_threshold: float = 0.5
    # Lossy word-dropping below this size is a net loss: the CCR retrieval
    # marker alone is ~20 words, and short blocks are disproportionately
    # instruction-like (sanitizer banners, section headers) where dropped
    # words read as garbling rather than compression. Values below the
    # historical floor of 10 are clamped up to it.
    min_input_words: int = 64


@dataclass
class KompressResult:
    """Result of Kompress compression."""

    compressed: str
    original: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    cache_key: str | None = None
    model_used: str = HF_MODEL_ID

    @property
    def tokens_saved(self) -> int:
        return max(0, self.original_tokens - self.compressed_tokens)

    @property
    def savings_percentage(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return (self.tokens_saved / self.original_tokens) * 100


_payload_encoder: Any = None


def _payload_encoding() -> Any:
    """The cl100k_base encoder, or None while it cannot load.

    A refused or timed-out vocabulary load is not remembered here: the
    bounded loader fails fast while it cannot load and returns the vocabulary
    once it is cached, so the BPE unit comes back without a restart. Only a
    missing or broken tiktoken disables the encoder for the process.
    """
    global _payload_encoder
    if _payload_encoder is None:
        try:
            from headroom.tokenizers.tiktoken_counter import TiktokenLoadError, load_encoding

            try:
                # The bounded, offline-aware loader: a bare tiktoken.get_encoding
                # downloads a cold vocab with no timeout, even under HEADROOM_OFFLINE.
                _payload_encoder = load_encoding("cl100k_base")
            except TiktokenLoadError:
                return None
        except Exception:
            _payload_encoder = False
    return _payload_encoder or None


def payload_token_counts(*texts: str) -> tuple[int, ...]:
    """Token counts of complete payloads, all in one unit.

    The unit is cl100k_base (tiktoken, a hard dependency), used as a fixed
    estimate. Actual model tokenizers, including those of other OpenAI
    models, can differ. Without an encoder, the fallback compares character
    counts; that heuristic is not a bound on provider token counts.

    The unit is resolved once for all ``texts``, so counts that are compared
    with each other never mix characters and BPE tokens, even when the
    vocabulary becomes available between two of them.

    The CCR gate measures the whole original and the whole candidate-plus-
    marker with this, never a marker-only cost against a word count: the
    marker is 36-45 tokens for 12 words, the words Kompress drops can be one
    token each, and the word left at the head of the candidate can tokenize
    differently from its space-prefixed form in the source. Only a comparison
    of the two complete texts in one unit establishes that the shipped
    payload is smaller.
    """
    encoder = _payload_encoding()
    if encoder is not None:
        try:
            return tuple(len(encoder.encode(text, disallowed_special=())) for text in texts)
        except Exception:
            pass
    return tuple(len(text) for text in texts)


def payload_tokens(text: str) -> int:
    """Token count of one payload, in :func:`payload_token_counts`' unit.

    Two calls can resolve different units; compare counts from a single
    :func:`payload_token_counts` call instead.
    """
    return payload_token_counts(text)[0]


def ccr_retrieval_marker(
    n_words: int, compressed_count: int, ccr_source: str, cache_key: str
) -> str:
    """The retrieval marker appended after a lossy Kompress pass.

    Says "words" — Kompress drops words from prose; the counts are word
    counts. The old wording said "items", which models (and humans) read
    as an item-structured payload that compression mangled. The source
    line span is reported so a reader can tell content was compressed
    away rather than absent (#2586).
    """
    source_lines = ccr_source.count("\n") + 1
    line_word = "line" if source_lines == 1 else "lines"
    return (
        f"\n[{n_words} words compressed to {compressed_count}"
        f" (from {source_lines} source {line_word})."
        " Original content preserved."
        f" Retrieve more: hash={cache_key}]"
    )


def store_kompress_in_ccr(
    original: str, compressed: str, original_tokens: int, *, record_toin: bool = True
) -> str | None:
    """Store an original->compressed mapping in the proxy-local CCR store and
    return its retrieval hash (or None on any failure).

    Module-level so both the in-process compressor and the remote client
    (:mod:`headroom.transforms.kompress_remote`) share one CCR policy. Model-free
    — touches only the compression store + telemetry, never the ONNX model — so
    it works in a sandboxed proxy installed without the ``[ml]`` extra.

    ``record_toin=False`` still stores in CCR (the compressed output stays
    retrievable) but skips the TOIN observation for this call. Callers pass
    it when the request's ``CompressionPolicy`` has ``toin_read_only=True``
    (Subscription, F2.2), mirroring ``SmartCrusher.crush(record_toin=...)``.
    """
    try:
        from ..cache.compression_store import get_compression_store

        signature = _kompress_content_signature(original)
        compressed_tokens = len(compressed.split())
        store = get_compression_store()
        cache_key = store.store(
            original,
            compressed,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            # No item counts: kompress compresses prose, not item lists.
            # These fields used to carry the word counts, so a retrieval
            # of a 33-word banner reported "original_item_count: 33" — a
            # model (and a debugging human) reads that as a 33-item data
            # structure that compression mangled. Token counts already
            # carry the size story in their own fields above.
            tool_signature_hash=signature.structure_hash,
            compression_strategy="kompress",
        )
        if record_toin:
            with contextlib.suppress(Exception):
                from ..telemetry import get_toin

                get_toin().record_compression(
                    tool_signature=signature,
                    original_count=original_tokens,
                    compressed_count=compressed_tokens,
                    original_tokens=original_tokens,
                    compressed_tokens=compressed_tokens,
                    strategy="kompress",
                )
        return cache_key
    except Exception as e:
        # Store backends can echo the payload in errors, so no level logs it;
        # describe_exception keeps only types and code locations.
        logger.warning(
            "Kompress CCR store write failed (%s); output is not retrievable", safe_id(e)
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Kompress CCR store failure detail: %s", describe_exception(e))
        return None


class KompressCompressor(Transform):
    """Kompress: ModernBERT token compressor.

    Auto-downloads the model from HuggingFace on first use.
    Configure via KompressConfig to select model, chunk size, and threshold.

    Model loading is deferred until first use (lazy loading). The ONNX model
    load takes ~19.5s on cold start, so deferring it to the first compression
    call keeps startup fast. The ``preload()`` method can force early loading
    when background warmup is desired.

    Production behavior:
    - Model load failures are caught and logged; compression falls back to
      passthrough (content returned unchanged) so the pipeline never crashes.
    - ``is_model_loaded()`` returns True/False for health checks without I/O.
    - ``is_ready()`` is the hot-path variant (no lock, no I/O).
    """

    name: str = "kompress_compressor"

    # ``compress()`` accepts ``_deadline_started_at``, so a caller that
    # compresses many blocks for ONE request can hand every call the same
    # origin and have the deadline bound the request. It also accepts
    # ``_time_budget_cap_seconds``, which lowers this call's time budget to
    # what the caller's request-scoped ML budget has left. Duck-typed rather than
    # isinstance-checked at the call site because ``RemoteKompressCompressor``
    # is the other compressor the router may get back: its ``compress()`` takes
    # the cap (flagged by ``accepts_time_budget_cap``) but not the deadline
    # origin.
    shares_request_deadline: bool = True
    accepts_time_budget_cap: bool = True

    def __init__(self, config: KompressConfig | None = None):
        self.config = config or KompressConfig()
        # Set by the preload canary when inference is too slow to be useful, or by
        # the failure latch when inference raises repeatedly; compress()/
        # compress_batch() then pass content through untouched.
        self._degraded_reason: str | None = None
        self._canary_thread: threading.Thread | None = None
        # Consecutive inference failures — reset by any success, so a transient
        # error can't accumulate toward the latch across a healthy run.
        self._inference_failures: int = 0

    # -- Lazy model loading ------------------------------------------------
    # The ONNX/PyTorch model is loaded on first use, not at __init__ time.
    # _ensure_model_loaded() is the single choke-point for loading; callers
    # that need the model (compress, compress_batch, preload) go through it.
    # After the first successful load the result is served from the module-
    # level _kompress_cache (shared across instances with the same model_id).

    def _ensure_model_loaded(self, *, allow_download: bool = True) -> tuple[Any, Any, str]:
        """Lazily load the Kompress model on first compression call.

        Returns ``(model, tokenizer, backend)``.  If the model is already in
        the module-level ``_kompress_cache`` this is a fast dict lookup (no
        I/O).  On a cold cache the expensive ONNX/PyTorch load happens here,
        *not* at ``__init__`` time, keeping startup non-blocking.

        Args:
            allow_download: When ``False`` the model is loaded from the local
                cache only; a cache miss raises :class:`KompressModelNotCached`
                instead of fetching from the network.

        Raises:
            KompressModelNotCached: When ``allow_download=False`` and the
                model is not in the local cache.
            ImportError: When neither onnxruntime nor torch is installed.
        """
        model_id = self.config.model_id
        if model_id in _kompress_cache:
            return _kompress_cache[model_id]
        # Production: log load timing so cold-start latency is observable.
        t0 = time.perf_counter()
        logger.info(
            "Kompress: lazy-loading model %s (allow_download=%s) ...",
            model_id,
            allow_download,
        )
        try:
            result = _load_kompress(model_id, self.config.device, allow_download=allow_download)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "Kompress: model %s loaded in %.0fms (backend=%s)",
                model_id,
                elapsed_ms,
                result[2],
            )
            return result
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.warning(
                "Kompress: model load FAILED for %s after %.0fms; "
                "compression will fall back to passthrough",
                model_id,
                elapsed_ms,
            )
            raise

    def preload(self, *, allow_download: bool = True) -> str:
        """Load the backing model/tokenizer and return the selected backend.

        When ``allow_download`` is ``False`` the model is loaded from the local
        cache only; if it is not cached, :class:`KompressModelNotCached` is
        raised so the caller can defer the download to first use. Startup eager
        preload uses this so a cold cache cannot block the proxy from binding
        its port.

        On a successful load this also kicks off a timed canary inference on a
        background thread: a machine where one small forward pass takes
        multiple seconds (seen with degraded ONNX runtimes on Windows) can
        never finish real compression inside the proxy's stage timeout, so
        Kompress fail-safes to passthrough once the probe verdict lands. The
        probe must NOT run inline — preload blocks proxy startup (the HTTP
        server binds after it), and on slow hardware the probe itself takes
        tens of seconds. Until the verdict, the per-call acquire/budget bounds
        keep any slow inference from wedging requests.
        """

        model, tokenizer, backend = _load_kompress(
            self.config.model_id, self.config.device, allow_download=allow_download
        )

        threshold = _canary_threshold_seconds()
        if threshold is not None:
            self._canary_thread = threading.Thread(
                target=self._run_canary,
                args=(model, tokenizer, backend, threshold),
                name="kompress-canary",
                daemon=True,
            )
            self._canary_thread.start()
        return backend

    def _run_canary(self, model: Any, tokenizer: Any, backend: str, threshold: float) -> None:
        try:
            elapsed = self._timed_canary(model, tokenizer, backend)
            if elapsed > threshold:
                # One retry: the first Run pays one-off kernel/allocator
                # warmup that shouldn't condemn a healthy machine.
                elapsed = self._timed_canary(model, tokenizer, backend)
        except Exception as e:
            # The canary must never poison the compressor — compress() has
            # its own error handling for whatever is wrong with the model.
            logger.debug("Kompress canary probe skipped: %s", e)
            return

        if elapsed > threshold:
            self._degraded_reason = (
                f"canary inference took {elapsed:.1f}s (threshold {threshold:.1f}s)"
            )
            logger.warning(
                "Kompress canary inference took %.1fs (threshold %.1fs, %d-word probe) — "
                "ML compression DISABLED for this run; content passes through "
                "uncompressed instead of timing out every request. On Windows ensure "
                "the ONNX CPU arena is enabled (%s=1); tune or disable this check "
                "via %s.",
                elapsed,
                threshold,
                len(_canary_words()),
                ONNX_CPU_ARENA_ENV,
                KOMPRESS_CANARY_THRESHOLD_ENV,
            )
        else:
            logger.debug("Kompress canary inference: %.0fms", elapsed * 1000)

    def _timed_canary(self, model: Any, tokenizer: Any, backend: str) -> float:
        """Run one small inference and return its wall-clock seconds."""
        words = _canary_words()
        is_onnx = backend.startswith("onnx")
        encoding = tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="np" if is_onnx else "pt",
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        device_type = _model_device_type(model, backend)
        semaphore, _wait_ms = _acquire_execution_slot(
            backend,
            device_type,
            timeout_seconds=None,
        )
        assert semaphore is not None
        started = time.perf_counter()
        with contextlib.ExitStack() as stack:
            stack.callback(semaphore.release)
            if not is_onnx:
                device = next(model.parameters()).device
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
            model.get_keep_mask(input_ids, attention_mask)
        return time.perf_counter() - started

    def is_ready(self) -> bool:
        """True if the model is loaded so :meth:`compress` won't touch the network.

        A plain cache-membership check — no lock, no I/O — safe to call on the
        hot request path to decide whether to run the deep compressor or skip it.
        """
        return self.config.model_id in _kompress_cache

    def ready_backend(self) -> str | None:
        """Return the cached backend without triggering a load."""
        entry = _kompress_cache.get(self.config.model_id)
        return entry[2] if entry is not None else None

    def is_model_loaded(self) -> bool:
        """Health-check: True if the Kompress model is in memory and ready.

        Equivalent to :meth:`is_ready` but named for monitoring/health-check
        APIs. Returns True without I/O — safe to call on every request.
        """
        return self.is_ready()

    def ensure_background_load(self) -> None:
        """Kick off a one-shot, non-blocking background download of the model.

        No-op when the model is already cached or a download is already running.
        """
        ensure_background_download(self.config.model_id, self.config.device)

    def is_loading(self) -> bool:
        """True while a background thread is fetching or loading this model."""
        return is_kompress_load_in_progress(self.config.model_id)

    def compress(
        self,
        content: str,
        context: str = "",
        content_type: str | None = None,
        question: str | None = None,
        target_ratio: float | None = None,
        *,
        allow_download: bool = True,
        ccr_original: str | None = None,
        record_toin: bool = True,
        _deadline_started_at: float | None = None,
        _time_budget_cap_seconds: float | None = None,
    ) -> KompressResult:
        """Compress content using Kompress model.

        Args:
            content: Text to compress.
            context: Optional surrounding context (unused by model).
            content_type: Ignored — model decides importance per content type.
            question: Ignored — reserved for future QA-aware compression.
            target_ratio: If None (default), model decides how much to keep using
                score threshold. If set (e.g. 0.3), forces that keep ratio.
                The proxy never sets this — only user-facing API does.
            allow_download: When False, load the model from the local cache only;
                a cache miss passes through instead of fetching from the network.
                The proxy sets this False so a cold model never blocks the request
                thread (see ``ensure_background_download``); direct callers keep
                the historic auto-download-on-first-use behavior.
            ccr_original: Text to store in CCR instead of ``content``. Used when
                ``content`` is a tag-protected placeholder intermediate
                ({{HEADROOM_TAG_N}}); passing the pre-protection original keeps a
                later full retrieval lossless. Defaults to ``content``.
            record_toin: When False, the CCR store still records the mapping
                but no TOIN observation is written for this call. The router
                passes it when the request policy is ``toin_read_only``
                (Subscription, F2.2).

        Returns:
            KompressResult with compressed text.
        """
        t_deadline = time.perf_counter() if _deadline_started_at is None else _deadline_started_at
        words, line_ids = _words_by_line(content)
        n_words = len(words)

        if n_words < max(10, self.config.min_input_words) or self._degraded_reason is not None:
            return self._passthrough(content, n_words)

        protected_line_ids = _tabular_protected_line_ids(content)
        if _fully_protected(content, words, line_ids, protected_line_ids, ccr_original):
            return self._passthrough(content, n_words)

        # Cooperative wall-clock budget (#1171): kompress ONNX inference is
        # O(tokens) and non-preemptible once the request's asyncio timeout fires,
        # so one large block can run for minutes holding a worker (the leak ->
        # executor-saturation -> queue-timeout cascade). Bail at the next chunk
        # boundary past this budget, keeping the unprocessed tail verbatim. 0
        # disables. Env HEADROOM_COMPRESSION_DEADLINE_MS overrides (default 20s).
        # Cached per instance: operator config, read once -- not per compress() call.
        deadline_s = getattr(self, "_deadline_s", None)
        if deadline_s is None:
            deadline_s = _request_deadline_seconds()
            self._deadline_s = deadline_s

        try:
            model, tokenizer, backend = self._ensure_model_loaded(
                allow_download=allow_download,
            )
            is_onnx = backend.startswith("onnx")
            device_type = _model_device_type(model, backend)

            if self._should_batch_single_content(model, backend):
                batch_result = self.compress_batch(
                    [content],
                    context=context,
                    content_type=content_type,
                    question=question,
                    target_ratio=[target_ratio],
                    batch_size=_batch_size(),
                    ccr_originals=[ccr_original],
                    record_toin=record_toin,
                    _deadline_started_at=t_deadline,
                    _time_budget_cap_seconds=_time_budget_cap_seconds,
                )
                if batch_result:
                    return batch_result[0]

            max_chunk_words = self.config.chunk_words
            kept_ids: set[int] = set()
            inference_ms = 0.0
            chunk_count = 0

            acquire_timeout = _acquire_timeout_seconds()
            budget = _capped_time_budget(_time_budget_cap_seconds)
            deadline = time.monotonic() + budget if budget is not None else None

            # The model sees at most 512 tokens per chunk. A 350-word chunk of
            # URLs, code or citation markers tokenizes past that, and a word
            # beyond the cut gets no keep decision at all. Advance by the words
            # the tokenizer kept whole, so the rest start the next chunk and
            # every word is scored or kept.
            chunk_start = 0
            while chunk_start < n_words:
                remaining: float | None = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        _log_giveup(
                            "time budget exhausted",
                            backend=backend,
                            device_type=device_type,
                            n_words=n_words,
                        )
                        return self._passthrough(content, n_words)

                if deadline_s and (time.perf_counter() - t_deadline) > deadline_s:
                    # Keep everything from here on verbatim and stop: a partial
                    # compression that returns NOW beats a full one that leaks a
                    # non-preemptible worker for minutes (#1171).
                    kept_ids.update(range(chunk_start, n_words))
                    logger.warning(
                        "Kompress hit %.1fs deadline after %d/%d words (%d chunks done); "
                        "kept remainder verbatim to free the request thread (#1171)",
                        deadline_s,
                        chunk_start,
                        n_words,
                        chunk_count,
                    )
                    break
                chunk_count += 1
                chunk_words = words[chunk_start : chunk_start + max_chunk_words]

                # ONNX uses numpy tensors, PyTorch uses torch tensors
                return_tensors = "np" if is_onnx else "pt"
                encoding = tokenizer(
                    chunk_words,
                    is_split_into_words=True,
                    truncation=True,
                    max_length=_KOMPRESS_MAX_TOKENS,
                    padding=True,
                    return_tensors=return_tensors,
                )

                input_ids = encoding["input_ids"]
                attention_mask = encoding["attention_mask"]
                word_ids = encoding.word_ids(batch_index=0)
                # One row, so no padding: every token in it is real.
                scored = _words_seen_whole(word_ids, len(word_ids), len(chunk_words))
                if scored == 0:
                    # One word fills the window by itself (a long URL or a
                    # minified line). The model cannot see it whole: keep it.
                    kept_ids.add(chunk_start)
                    chunk_start += 1
                    continue

                if not is_onnx:
                    device = next(model.parameters()).device

                request_remaining: float | None = None
                if deadline_s:
                    request_remaining = deadline_s - (time.perf_counter() - t_deadline)
                    if request_remaining <= 0:
                        kept_ids.update(range(chunk_start, n_words))
                        logger.warning(
                            "Kompress hit %.1fs deadline before acquire after %d/%d words "
                            "(%d chunks done); kept remainder verbatim to free the request "
                            "thread (#1171)",
                            deadline_s,
                            chunk_start,
                            n_words,
                            chunk_count,
                        )
                        break

                acquire_bounds = [
                    bound
                    for bound in (
                        _execution_wait_budget_seconds(),
                        acquire_timeout,
                        remaining,
                        request_remaining,
                    )
                    if bound is not None
                ]
                execution_timeout = max(0.0, min(acquire_bounds)) if acquire_bounds else None
                semaphore, _wait_ms = _acquire_execution_slot(
                    backend,
                    device_type,
                    timeout_seconds=execution_timeout,
                )
                if semaphore is None:
                    logger.warning(
                        "Kompress execution saturated after %.2fms; skipping chunk=%d "
                        "for backend=%s device=%s after deadline path",
                        _wait_ms,
                        chunk_start,
                        backend,
                        device_type,
                    )
                    return self._passthrough(content, n_words)

                with contextlib.ExitStack() as stack:
                    stack.callback(semaphore.release)
                    if not is_onnx:
                        input_ids = input_ids.to(device)
                        attention_mask = attention_mask.to(device)
                    inference_started = time.perf_counter()
                    if target_ratio is not None:
                        scores = model.get_scores(input_ids, attention_mask)
                        if is_onnx:
                            score_list = scores[0]  # numpy: [seq_len]
                        else:
                            score_list = scores[0].cpu()
                    else:
                        keep_mask = model.get_keep_mask(input_ids, attention_mask)
                        if is_onnx:
                            mask_list = keep_mask[0]  # list of bools
                        else:
                            mask_list = keep_mask[0].cpu()
                    inference_ms += (time.perf_counter() - inference_started) * 1000

                # A word past `scored` is a prefix the cut left behind: it is
                # rescored with the next chunk and must not take a slot here.
                if target_ratio is not None:
                    word_scores: dict[int, float] = {}
                    for idx, wid in enumerate(word_ids):
                        if wid is None or wid >= scored:
                            continue
                        s = float(score_list[idx])
                        if wid not in word_scores or s > word_scores[wid]:
                            word_scores[wid] = s
                    if word_scores:
                        # Preserve the established top-k behavior unless an
                        # operator explicitly opts into diversity-aware MMR.
                        if DIVERSITY_LAMBDA_ENV in os.environ:
                            local_keep = _diversity_select_words(
                                word_scores,
                                chunk_words,
                                chunk_start,
                                target_ratio,
                            )
                        else:
                            ranked = sorted(
                                word_scores, key=lambda wid: word_scores[wid], reverse=True
                            )
                            local_keep = set(ranked[: max(1, int(len(ranked) * target_ratio))])
                        for wid in local_keep:
                            kept_ids.add(wid + chunk_start)
                else:
                    for idx, wid in enumerate(word_ids):
                        if wid is None or wid >= scored:
                            continue
                        if bool(mask_list[idx]):
                            kept_ids.add(wid + chunk_start)

                chunk_start += scored

            # A field group may cross a scoring chunk boundary.
            _add_kompress_must_keep_words(kept_ids, words, 0, line_ids)
            for i, line_id in enumerate(line_ids):
                if line_id in protected_line_ids:
                    kept_ids.add(i)

            if not kept_ids:
                if inference_ms >= 1000.0:
                    logger.info(
                        "Kompress slow passthrough backend=%s device=%s words=%d chunks=%d "
                        "inference_ms=%.0f",
                        backend,
                        device_type,
                        n_words,
                        chunk_count,
                        inference_ms,
                    )
                return self._passthrough(content, n_words)

            compressed_words = [words[w] for w in sorted(kept_ids) if w < n_words]
            compressed = _join_kept_words_by_line(words, line_ids, kept_ids)
            compressed_count = len(compressed_words)
            cache_key: str | None = None
            original_tokens = n_words
            compressed_tokens = compressed_count

            # CCR marker: anything the lossy pass shrank must stay retrievable,
            # and the complete marked payload must be smaller than the
            # original. Both are measured whole, in one unit (payload_token_counts);
            # a candidate that is not is passed through. The accounting then
            # reports that same measurement, so ``tokens_saved`` describes
            # the shipped payload rather than a word count.
            if self.config.enable_ccr:
                ccr_source = ccr_original if ccr_original is not None else content
                ccr_source_tokens = len(ccr_source.split())
                gate: dict[str, bool] = {} if record_toin else {"record_toin": False}
                cache_key = self._store_in_ccr(ccr_source, compressed, ccr_source_tokens, **gate)
                if cache_key:
                    # Report the source line span so a reader can tell content was
                    # compressed away rather than absent — "items" counts words, which
                    # does not map to lines and reads as evidence of absence (#2586).
                    marked = compressed + ccr_retrieval_marker(
                        n_words, compressed_count, ccr_source, cache_key
                    )
                    original_tokens, compressed_tokens = payload_token_counts(content, marked)
                    if compressed_tokens >= original_tokens:
                        return self._passthrough(content, n_words)
                    compressed = marked
                else:  # the store refused it: no marker, so nothing may be cut
                    return self._passthrough(content, n_words)

            ratio = compressed_tokens / original_tokens if original_tokens else 1.0
            result = KompressResult(
                compressed=compressed,
                original=content,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                compression_ratio=ratio,
                cache_key=cache_key,
                model_used=self.config.model_id,
            )

            if inference_ms >= 1000.0:
                logger.info(
                    "Kompress slow compress backend=%s device=%s words=%d chunks=%d "
                    "inference_ms=%.0f ratio=%.3f saved=%d",
                    backend,
                    device_type,
                    n_words,
                    chunk_count,
                    inference_ms,
                    ratio,
                    result.tokens_saved,
                )

            # A real inference landed — clear the strike count so only CONSECUTIVE
            # failures can reach the latch.
            self._inference_failures = 0
            return result

        except KompressModelNotCached:
            logger.debug(
                "Kompress model %s not cached; passing through without compression",
                self.config.model_id,
            )
            return self._passthrough(content, n_words)
        except Exception as e:
            self._record_inference_failure(e)
            return self._passthrough(content, n_words)

    def _record_inference_failure(self, exc: BaseException) -> None:
        """Log a failed inference, and latch to degraded after repeated failures.

        A model that fails once may be transient; one that fails every call is
        broken for this process and will never recover on its own. Without a latch
        that state is a per-request WARNING forever — the reported case logged 207
        identical lines across three days while every request silently went
        uncompressed, which read as noise rather than "ML compression is dead".
        Latching converts it into one actionable line plus a `/debug/warmup`
        signal, and stops paying for a call that cannot succeed.
        """
        self._inference_failures += 1
        if self._degraded_reason is not None:
            return
        if self._inference_failures < _INFERENCE_FAILURE_LATCH:
            logger.warning(
                "Kompress compression failed (%d/%d before disabling): %s",
                self._inference_failures,
                _INFERENCE_FAILURE_LATCH,
                exc,
            )
            return
        self._degraded_reason = f"{self._inference_failures} consecutive inference failures: {exc}"
        logger.error(
            "Kompress inference failed %d times consecutively (%s) — ML compression "
            "DISABLED for this run; content passes through uncompressed. Pin a working "
            "ONNX artifact via %s=onnx/kompress-fp32.onnx, or report the error above.",
            self._inference_failures,
            exc,
            KOMPRESS_ONNX_FILENAME_ENV,
        )

    def compress_batch(
        self,
        contents: list[str],
        context: str = "",
        content_type: str | None = None,
        question: str | None = None,
        target_ratio: float | list[float | None] | None = None,
        batch_size: int = 32,
        *,
        ccr_originals: list[str | None] | None = None,
        record_toin: bool = True,
        _deadline_started_at: float | None = None,
        _time_budget_cap_seconds: float | None = None,
    ) -> list[KompressResult]:
        """Compress multiple texts. Uses batched inference on GPU, sequential on CPU.

        On GPU (PyTorch + CUDA / MPS), runs a single batched forward pass per
        chunk batch, amortizing model inference across N texts. On CPU (ONNX
        or PyTorch), falls back to sequential ``compress()`` calls because
        ONNX Runtime's CPU provider does not parallelize across the batch
        dimension for this model (empirically 0.7-0.9x vs sequential).

        The fallback is transparent: callers get the best available
        performance per device without needing to detect the backend
        themselves.

        Measured performance (RTX 3080 Ti, ~350-word inputs):

            GPU batched vs sequential:
                N=3:  1.76x speedup
                N=5:  2.08x speedup
                N=12: 2.18x speedup
                N=24: 2.34x speedup

            CPU (ONNX, 16 logical threads): falls back to sequential;
                net effect is parity with direct ``compress()`` in a loop.

        Args:
            contents: List of texts to compress. May contain short texts or
                empty strings — those pass through without a model call.
            context: Unused (parity with ``compress``).
            content_type: Unused (parity with ``compress``).
            question: Unused (parity with ``compress``).
            target_ratio: Compression target, one of:

                * ``None`` — model decides per text (same as :meth:`compress`).
                * ``float`` — applied uniformly to every text in the batch.
                * ``list`` of ``float | None`` — per-text ratio; must match
                  ``len(contents)``. ``None`` entries let the model decide for
                  that text.

            batch_size: Maximum number of chunks per forward pass on the
                batched path (GPU only — ignored on CPU fallback). Default
                ``32`` is a reasonable balance for ModernBERT on GPU.

        Returns:
            List of :class:`KompressResult`, one per input text, in input order.
            Empty input returns empty list. Failed texts fall back to
            passthrough rather than raising.

        Notes:
            On the batched GPU path, scoring uses ``get_scores`` uniformly
            (threshold at 0.5 when ``target_ratio`` is ``None``). This
            matches the ONNX non-batched behavior exactly. The PyTorch
            non-batched path applies an additional borderline + span-boost
            rule, so results may differ by a small fraction of tokens on
            ``target_ratio=None`` calls via the batched path vs direct
            :meth:`compress` on PyTorch. Call :meth:`compress` directly if
            the exact PyTorch borderline behavior is required.
        """
        n = len(contents)
        if n == 0:
            return []
        t_deadline = time.perf_counter() if _deadline_started_at is None else _deadline_started_at

        # Normalize target_ratio to a per-text list
        if isinstance(target_ratio, list):
            if len(target_ratio) != n:
                raise ValueError(
                    f"target_ratio list length {len(target_ratio)} does not match "
                    f"contents length {n}"
                )
            ratios: list[float | None] = list(target_ratio)
        else:
            ratios = [target_ratio] * n

        # Normalize ccr_originals to a per-text list (CCR stores these instead of
        # the possibly tag-protected ``contents`` entries; see ``compress``).
        if ccr_originals is not None:
            if len(ccr_originals) != n:
                raise ValueError(
                    f"ccr_originals list length {len(ccr_originals)} does not match "
                    f"contents length {n}"
                )
            ccr_sources: list[str | None] = list(ccr_originals)
        else:
            ccr_sources = [None] * n

        if getattr(self, "_degraded_reason", None) is not None:
            return [self._passthrough(c, len(c.split())) for c in contents]

        # Backend detection loads the model. Only preflight a cold batch,
        # stopping at the first input that could benefit from inference.
        if self.config.model_id not in _kompress_cache:
            passthrough = []
            for content, original in zip(contents, ccr_sources, strict=True):
                words, line_ids = _words_by_line(content)
                if len(words) >= max(10, self.config.min_input_words) and not _fully_protected(
                    content, words, line_ids, _tabular_protected_line_ids(content), original
                ):
                    break
                passthrough.append(self._passthrough(content, len(words)))
            else:
                return passthrough

        # Fast path: on backends where batch-dim parallelism does NOT help
        # (ONNX CPU, PyTorch CPU), fall back to sequential `compress()`
        # internally. This keeps the public API consistent while avoiding the
        # per-item slowdown measured on ONNX CPU (~0.7-0.9x vs sequential).
        # GPU users still benefit from the batched forward pass below.
        if self._should_use_sequential_fallback():
            # The cap is for the whole batch, so each item gets what is left.
            cap_ends_at = (
                None
                if _time_budget_cap_seconds is None
                else time.monotonic() + _time_budget_cap_seconds
            )
            return [
                self.compress(
                    content,
                    context=context,
                    content_type=content_type,
                    question=question,
                    target_ratio=r,
                    ccr_original=ccr_source,
                    record_toin=record_toin,
                    _deadline_started_at=t_deadline,
                    _time_budget_cap_seconds=(
                        None if cap_ends_at is None else cap_ends_at - time.monotonic()
                    ),
                )
                for content, r, ccr_source in zip(contents, ratios, ccr_sources, strict=True)
            ]

        results: list[KompressResult | None] = [None] * n
        word_lists: list[list[str]] = []
        line_id_lists: list[list[int]] = []
        protected_line_ids_list: list[set[int]] = []
        for c in contents:
            words, line_ids = _words_by_line(c)
            word_lists.append(words)
            line_id_lists.append(line_ids)
            protected_line_ids_list.append(_tabular_protected_line_ids(c))

        # Short texts short-circuit to passthrough — no model call needed.
        max_chunk_words = self.config.chunk_words
        _floor = max(10, self.config.min_input_words)
        chunk_queue: list[tuple[int, int, list[str], float | None]] = []
        for i, (words, ratio) in enumerate(zip(word_lists, ratios, strict=True)):
            if len(words) < _floor or _fully_protected(
                contents[i], words, line_id_lists[i], protected_line_ids_list[i], ccr_sources[i]
            ):
                results[i] = self._passthrough(contents[i], len(words))
                continue
            for chunk_start in range(0, len(words), max_chunk_words):
                chunk_words = words[chunk_start : chunk_start + max_chunk_words]
                chunk_queue.append((i, chunk_start, chunk_words, ratio))

        if not chunk_queue:
            # Every input was short or protected — all passthrough, no model needed.
            return [r for r in results if r is not None]

        # Load model once for the whole batch.
        try:
            model, tokenizer, backend = self._ensure_model_loaded()
        except Exception as e:
            logger.warning("Kompress load failed for batch: %s — passthrough all", e)
            for i in range(n):
                if results[i] is None:
                    results[i] = self._passthrough(contents[i], len(word_lists[i]))
            return [r for r in results if r is not None]

        is_onnx = backend.startswith("onnx")
        device_type = _model_device_type(model, backend)
        kept_ids_per_text: dict[int, set[int]] = {i: set() for i in range(n) if results[i] is None}
        inference_ms = 0.0
        deadline_s = getattr(self, "_deadline_s", None)
        if deadline_s is None:
            deadline_s = _request_deadline_seconds()
            self._deadline_s = deadline_s

        acquire_timeout = _acquire_timeout_seconds()
        budget = _capped_time_budget(_time_budget_cap_seconds)
        deadline = time.monotonic() + budget if budget is not None else None

        def _bail_remaining(reason: str, batch_start: int) -> None:
            # A text with ANY unprocessed chunk must pass through whole —
            # compressing from partial chunk coverage would silently drop the
            # words of the chunks that never ran.
            _log_giveup(
                reason,
                backend=backend,
                device_type=device_type,
                n_words=sum(len(c[2]) for c in chunk_queue[batch_start:]),
            )
            for text_idx, _, _, _ in chunk_queue[batch_start:]:
                if results[text_idx] is None:
                    results[text_idx] = self._passthrough(
                        contents[text_idx], len(word_lists[text_idx])
                    )
                    kept_ids_per_text.pop(text_idx, None)

        for batch_start in range(0, len(chunk_queue), batch_size):
            remaining: float | None = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _bail_remaining("time budget exhausted", batch_start)
                    break
            if deadline_s and (deadline_s - (time.perf_counter() - t_deadline)) <= 0:
                _bail_remaining("request deadline exhausted", batch_start)
                break

            batch = chunk_queue[batch_start : batch_start + batch_size]
            batch_word_lists = [c[2] for c in batch]

            try:
                return_tensors = "np" if is_onnx else "pt"
                encoding = tokenizer(
                    batch_word_lists,
                    is_split_into_words=True,
                    truncation=True,
                    max_length=_KOMPRESS_MAX_TOKENS,
                    padding=True,
                    return_tensors=return_tensors,
                )

                input_ids = encoding["input_ids"]
                attention_mask = encoding["attention_mask"]
                word_id_rows = [encoding.word_ids(batch_index=i) for i in range(len(batch))]
                row_tokens = _row_token_counts(word_id_rows)

                if not is_onnx:
                    device = next(model.parameters()).device

                request_remaining: float | None = None
                if deadline_s:
                    request_remaining = deadline_s - (time.perf_counter() - t_deadline)
                    if request_remaining <= 0:
                        _bail_remaining("request deadline exhausted", batch_start)
                        break

                # Single forward pass for all chunks in this batch.
                acquire_bounds = [
                    bound
                    for bound in (
                        _execution_wait_budget_seconds(),
                        acquire_timeout,
                        remaining,
                        request_remaining,
                    )
                    if bound is not None
                ]
                execution_timeout = max(0.0, min(acquire_bounds)) if acquire_bounds else None
                semaphore, wait_ms = _acquire_execution_slot(
                    backend,
                    device_type,
                    timeout_seconds=execution_timeout,
                )
                if semaphore is None:
                    logger.warning(
                        "Kompress execution saturated at batch start after %.2fms; "
                        "passing through remaining batch inputs",
                        wait_ms,
                    )
                    _bail_remaining("model busy (semaphore acquire timed out)", batch_start)
                    break

                with contextlib.ExitStack() as stack:
                    stack.callback(semaphore.release)
                    if not is_onnx:
                        input_ids = input_ids.to(device)
                        attention_mask = attention_mask.to(device)
                    inference_started = time.perf_counter()
                    scores = model.get_scores(input_ids, attention_mask)
                    inference_ms += (time.perf_counter() - inference_started) * 1000

                for batch_idx, (text_idx, chunk_start, chunk_words, ratio) in enumerate(batch):
                    word_ids = word_id_rows[batch_idx]
                    score_list = scores[batch_idx] if is_onnx else scores[batch_idx].cpu()

                    # Words past the 512-token cut, and the word the cut may
                    # have split, were never scored whole. The batch is built
                    # before tokenizing, so instead of re-chunking (the single
                    # path does) keep them: an unscored word is not a word the
                    # model chose to drop.
                    scored = _words_seen_whole(word_ids, row_tokens[batch_idx], len(chunk_words))
                    kept_ids_per_text[text_idx].update(
                        range(chunk_start + scored, chunk_start + len(chunk_words))
                    )

                    # Token -> word reduction (max score per word). Words from
                    # `scored` on are kept above and must not take a slot here.
                    word_scores: dict[int, float] = {}
                    for idx, wid in enumerate(word_ids):
                        if wid is None or wid >= scored:
                            continue
                        s = float(score_list[idx])
                        if wid not in word_scores or s > word_scores[wid]:
                            word_scores[wid] = s

                    if not word_scores:
                        continue

                    if ratio is not None:
                        # Diversity-aware selection: centroid scoring + MMR
                        local_keep = _diversity_select_words(
                            word_scores,
                            chunk_words,
                            chunk_start,
                            ratio,
                        )
                        for wid in local_keep:
                            kept_ids_per_text[text_idx].add(wid + chunk_start)
                    else:
                        # Threshold from config (default 0.5, matches ONNX get_keep_mask).
                        for wid, score in word_scores.items():
                            if score > self.config.score_threshold:
                                kept_ids_per_text[text_idx].add(wid + chunk_start)

            except Exception as e:
                logger.warning(
                    "Kompress batch forward pass failed: %s — passthrough affected texts", e
                )
                for text_idx, _, _, _ in batch:
                    if results[text_idx] is None:
                        results[text_idx] = self._passthrough(
                            contents[text_idx], len(word_lists[text_idx])
                        )
                        kept_ids_per_text.pop(text_idx, None)

        # Reconstruct compressed text for each non-passthrough result.
        for text_idx, kept_ids in kept_ids_per_text.items():
            if results[text_idx] is not None:
                continue
            content = contents[text_idx]
            words = word_lists[text_idx]
            line_ids = line_id_lists[text_idx]
            n_words = len(words)

            # A field group may cross a scoring chunk boundary.
            _add_kompress_must_keep_words(kept_ids, words, 0, line_ids)
            for i, line_id in enumerate(line_ids):
                if line_id in protected_line_ids_list[text_idx]:
                    kept_ids.add(i)

            if not kept_ids:
                results[text_idx] = self._passthrough(content, n_words)
                continue

            compressed_words = [words[w] for w in sorted(kept_ids) if w < n_words]
            compressed = _join_kept_words_by_line(words, line_ids, kept_ids)
            compressed_count = len(compressed_words)
            cache_key: str | None = None
            original_tokens = n_words
            compressed_tokens = compressed_count

            # Same gate and accounting as the single path.
            if self.config.enable_ccr:
                ccr_source = ccr_sources[text_idx]
                if ccr_source is None:
                    ccr_source = content
                ccr_source_tokens = len(ccr_source.split())
                gate: dict[str, bool] = {} if record_toin else {"record_toin": False}
                cache_key = self._store_in_ccr(ccr_source, compressed, ccr_source_tokens, **gate)
                if cache_key:
                    # Report the source line span so a reader can tell content was
                    # compressed away rather than absent — "items" counts words, which
                    # does not map to lines and reads as evidence of absence (#2586).
                    marked = compressed + ccr_retrieval_marker(
                        n_words, compressed_count, ccr_source, cache_key
                    )
                    original_tokens, compressed_tokens = payload_token_counts(content, marked)
                    if compressed_tokens >= original_tokens:
                        results[text_idx] = self._passthrough(content, n_words)
                        continue
                    compressed = marked
                else:  # the store refused it: no marker, so nothing may be cut
                    results[text_idx] = self._passthrough(content, n_words)
                    continue

            results[text_idx] = KompressResult(
                compressed=compressed,
                original=content,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                compression_ratio=compressed_tokens / original_tokens if original_tokens else 1.0,
                cache_key=cache_key,
                model_used=self.config.model_id,
            )

        # Safety: every slot must be populated.
        final: list[KompressResult] = []
        for i, r in enumerate(results):
            if r is None:
                final.append(self._passthrough(contents[i], len(word_lists[i])))
            else:
                final.append(r)
        if inference_ms >= 1000.0:
            total_words = sum(len(words) for words in word_lists)
            total_saved = sum(r.tokens_saved for r in final)
            logger.info(
                "Kompress slow batch backend=%s device=%s items=%d chunks=%d "
                "batch_size=%d words=%d inference_ms=%.0f saved=%d",
                backend,
                device_type,
                n,
                len(chunk_queue),
                batch_size,
                total_words,
                inference_ms,
                total_saved,
            )
        return final

    def _should_batch_single_content(self, model: Any, backend: str) -> bool:
        if backend != "pytorch":
            return False
        device_type = _model_device_type(model, backend)
        return device_type in {"cuda", "mps"}

    def _should_use_sequential_fallback(self) -> bool:
        """Return True if batched inference wouldn't speed up on this backend.

        Empirically measured:
          - ONNX CPU: no batch-dim parallelism; batched is 0.7-0.9x vs sequential.
          - PyTorch CPU: typically similar (conservative fallback).
          - PyTorch + CUDA: 2.0-2.3x speedup at N>=3 — use batched path.

        When the model isn't loaded yet, returns ``True`` (sequential) to avoid
        an expensive eager load just to check the backend type. After the first
        compression call the model is cached and the backend is known, so
        subsequent batch calls correctly decide. This is the lazy-loading path
        that keeps startup non-blocking.
        """
        model_id = self.config.model_id
        # Fast path: if the model is already loaded, check the cached backend.
        # This is the common case after the first compression call.
        if model_id not in _kompress_cache:
            # Model not loaded yet — default to sequential (conservative).
            # Avoids an expensive eager load (ONNX ~19.5s) just to determine
            # the backend type. The backend will be known after the first
            # compress() call, at which point this check will take the fast
            # path above.
            return True

        model, _tokenizer, backend = _kompress_cache[model_id]

        if backend.startswith("onnx"):
            return True  # ONNX EPs don't parallelize the batch dim
        if backend == "pytorch":
            try:
                import torch

                if hasattr(model, "parameters"):
                    device = next(model.parameters()).device
                    if device.type in ("cuda", "mps"):
                        return False  # GPU/MPS benefits from batching
                _ = torch
            except ImportError:
                return True
        return True  # Conservative default: sequential

    def _passthrough(self, content: str, n_words: int) -> KompressResult:
        return KompressResult(
            compressed=content,
            original=content,
            original_tokens=n_words,
            compressed_tokens=n_words,
            compression_ratio=1.0,
            model_used=self.config.model_id,
        )

    def apply(
        self,
        messages: list[dict[str, Any]],
        tokenizer: Tokenizer,
        **kwargs: Any,
    ) -> TransformResult:
        """Apply Kompress compression to messages (Transform interface)."""
        policy = kwargs.get("compression_policy")
        record_toin = not (policy is not None and policy.toin_read_only)
        tokens_before = sum(tokenizer.count_text(str(m.get("content", ""))) for m in messages)
        transformed = []
        transforms_applied = []

        for message in messages:
            role = message.get("role", "")
            content = message.get("content", "")

            if not isinstance(content, str) or len(content.split()) < max(
                10, self.config.min_input_words
            ):
                transformed.append(message)
                continue

            # Compress tool outputs and long assistant messages
            # Model decides how much — no hardcoded ratios
            if role in ("tool", "assistant"):
                result = self.compress(content, record_toin=record_toin)
                if result.compression_ratio < 0.9:
                    transformed.append({**message, "content": result.compressed})
                    transforms_applied.append(f"kompress:{role}:{result.compression_ratio:.2f}")
                else:
                    transformed.append(message)
            else:
                transformed.append(message)

        tokens_after = sum(tokenizer.count_text(str(m.get("content", ""))) for m in transformed)

        return TransformResult(
            messages=transformed,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            transforms_applied=transforms_applied or ["kompress:noop"],
        )

    def _store_in_ccr(
        self, original: str, compressed: str, original_tokens: int, *, record_toin: bool = True
    ) -> str | None:
        return store_kompress_in_ccr(original, compressed, original_tokens, record_toin=record_toin)
