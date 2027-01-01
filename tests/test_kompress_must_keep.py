"""Tests for the must-keep token override in kompress_compressor."""

from __future__ import annotations

import os

from headroom.transforms import kompress_compressor as kc
from headroom.transforms.kompress_compressor import (
    _KOMPRESS_MUST_KEEP_ENV,
    _KOMPRESS_MUST_KEEP_RE,
    KompressCompressor,
    KompressConfig,
)


class _Enc(dict):
    def word_ids(self, batch_index=0):
        return self["_word_ids"][batch_index]


class _Tok:
    def __call__(self, chunk_words, **kw):
        if chunk_words and isinstance(chunk_words[0], list):
            batch_words = chunk_words
        else:
            batch_words = [chunk_words]
        return _Enc(
            input_ids=[[0] * len(words) for words in batch_words],
            attention_mask=[[1] * len(words) for words in batch_words],
            _word_ids=[list(range(len(words))) for words in batch_words],
        )


class _Model:
    def get_keep_mask(self, input_ids, attention_mask):
        return [[idx == 0 for idx, _ in enumerate(row)] for row in input_ids]

    def get_scores(self, input_ids, attention_mask):
        return [[1.0 if idx == 0 else 0.0 for idx, _ in enumerate(row)] for row in input_ids]


def _install_fake_kompress(monkeypatch):
    monkeypatch.setattr(kc, "_load_kompress", lambda *a, **k: (_Model(), _Tok(), "onnx"))
    monkeypatch.setattr(kc, "_model_device_type", lambda *a, **k: "cpu")


class TestMustKeepRegex:
    def test_identifiers_survive_low_scores(self, monkeypatch):
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        words = [
            "ab3dff582d24",
            "(a123def)",
            "test_rejects_mismatch",
            "cache_key",
            "job=done",
            "_resolve_revision",
            "[status=active]",
            "(status=active).",
            "[status=active",
            "reason=timeout]",
            "[delimiter=]].",
            "delimiter=]",
            "expected=)",
            "[delimiter=]]",
            "(expected=))",
            "(status=active)",
            "➡️ab3dff582d24",
            "➡️cache_key",
        ]
        kept: set[int] = set()
        kc._add_kompress_must_keep_words(
            kept,
            words
            + [
                "defaced",
                "a123de",
                "plain",
                "a==b",
                "²ab3dff582d24",
                "²cache_key",
                "[a==b]",
                "[status=]",
                "(status=).",
                "[a==b",
                "(status=)",
            ],
            3,
        )
        assert kept == set(range(3, 3 + len(words)))

    def test_numbers(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("42")
        assert _KOMPRESS_MUST_KEEP_RE.search("3.14")
        assert _KOMPRESS_MUST_KEEP_RE.search("0x7fff2038")
        assert not _KOMPRESS_MUST_KEEP_RE.search("word0")

    def test_allcaps(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("SIGILL")
        assert _KOMPRESS_MUST_KEEP_RE.search("HTTP")
        assert _KOMPRESS_MUST_KEEP_RE.search("EOF")

    def test_dotted_paths(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("libsystem_kernel.dylib")
        assert _KOMPRESS_MUST_KEEP_RE.search("torch.nn")

    def test_unix_paths(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("/usr/lib/python3")
        assert _KOMPRESS_MUST_KEEP_RE.search("/workspace/ultrawhale")

    def test_extensions(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("model.py")
        assert _KOMPRESS_MUST_KEEP_RE.search("weights.so")

    def test_flags(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("--verbose")
        assert _KOMPRESS_MUST_KEEP_RE.search("-n")

    def test_camelcase(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("IndexError")
        assert _KOMPRESS_MUST_KEEP_RE.search("EXC_BAD_INSTRUCTION")

    def test_plain_words_not_matched(self):
        assert not _KOMPRESS_MUST_KEEP_RE.search("the")
        assert not _KOMPRESS_MUST_KEEP_RE.search("process")
        assert not _KOMPRESS_MUST_KEEP_RE.search("raised")

    def test_boolean_connectives(self):
        assert _KOMPRESS_MUST_KEEP_RE.search("or")
        assert _KOMPRESS_MUST_KEEP_RE.search("and")
        assert _KOMPRESS_MUST_KEEP_RE.search("nor")
        assert _KOMPRESS_MUST_KEEP_RE.search("xor")
        assert _KOMPRESS_MUST_KEEP_RE.search("or,")
        assert _KOMPRESS_MUST_KEEP_RE.search("(and)")
        # Tokens that merely contain a connective are not connectives.
        for word in ("orange", "random", "android", "core", "sort", "concat", "node"):
            assert not _KOMPRESS_MUST_KEEP_RE.search(word), word


class TestBooleanConnectivesCompression:
    """`and`/`or` hold a condition together, so dropping one changes the
    predicate rather than degrading the sentence. Issue #3545 measured 12 of 40
    `or` lost from a repeated Python return line on the released compressor,
    while `not` from the very same line survived because negation is already
    pinned -- the result still reads as a line of Python and nothing marks it
    as altered."""

    CODE = 'return name == "__init__" or not name.startswith("_") alpha beta gamma delta'

    def _compress(self, monkeypatch, env):
        _install_fake_kompress(monkeypatch)
        if env:
            monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        else:
            monkeypatch.setenv(_KOMPRESS_MUST_KEEP_ENV, "0")
        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_batch_single_content", lambda *a, **k: False)
        return compressor.compress(self.CODE)

    def test_keeps_both_operands_of_a_negated_disjunction(self, monkeypatch):
        kept = self._compress(monkeypatch, env=True).compressed.split()
        assert "not" in kept
        assert "or" in kept

    def test_batch_path_keeps_connectives_too(self, monkeypatch):
        _install_fake_kompress(monkeypatch)
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_use_sequential_fallback", lambda: False)

        [result] = compressor.compress_batch(
            ["alpha beta gamma delta epsilon zeta eta theta iota kappa one and two or three"],
            batch_size=8,
        )

        kept = result.compressed.split()
        assert "and" in kept
        assert "or" in kept

    def test_disabling_must_keep_leaves_the_connective_to_the_model(self, monkeypatch):
        kept = self._compress(monkeypatch, env=False).compressed.split()
        assert "or" not in kept
        assert "not" not in kept


class TestMustKeepEnvVar:
    def test_env_var_name(self):
        assert _KOMPRESS_MUST_KEEP_ENV == "HEADROOM_KOMPRESS_MUST_KEEP"

    def test_env_var_default_is_enabled(self, monkeypatch):
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        assert os.environ.get(_KOMPRESS_MUST_KEEP_ENV, "1") != "0"

    def test_env_var_can_disable(self, monkeypatch):
        monkeypatch.setenv(_KOMPRESS_MUST_KEEP_ENV, "0")
        assert os.environ.get(_KOMPRESS_MUST_KEEP_ENV, "1") == "0"


class TestMustKeepCompression:
    def test_field_group_values_preserve_closers(self, monkeypatch):
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        for group in [
            "[status=active (region=west reason=timeout )]",
            "(status=active [region=west reason=timeout ])",
            "[status=active (region=west reason=timeout )];",
            "[status=active (region=west detail=) file=/tmp/report] state=ready ) ]",
            "(status=active [region=west detail=] file=/tmp/report) state=ready ] )",
            "[status=active (region=west detail=) file=/tmp/report] state=ready code=200 ) reason=ok ]",
            "[status=active (region=west detail=) file=/tmp/report] ) ]",
            "(status=active [region=west detail=] file=/tmp/report) ] )",
            "(request=fetch (context=worker [region=west (job=done detail=) reason=timeout] ) )",
            "[request=fetch [context=worker (region=west [job=done detail=] reason=timeout), ] ]",
            "[status=active (region=west detail=) file=/tmp/report]draft.log ) ]",
            "(status=active [region=west detail=] file=/tmp/report)draft.log ] )",
            "[status=active (region=west detail=) reason=timeout ]",
            "[status=active (region=west detail=) reason=timeout ) ]",
            "[status=active (region=west detail=) ) reason=timeout ]",
            "(status=active [region=west detail=] reason=timeout )",
            "[status=active (region=west detail=) ]",
            "[status=active (region=west detail=) ) ]",
            "(status=active [region=west detail=] )",
            "(status=active [region=west detail=] ] )",
            "[status=active delimiter=] ]",
            "(status=active delimiter=) )",
            r"[pattern=\] status=ready ]",
            r"(pattern=\) status=ready )",
            r"[path=\\server\share\[logs] status=ready ]",
            r"[path=..\logs\[archive] status=ready ]",
            r"[path=logs\[archive] status=ready ]",
            r"[path=\[archive] status=ready ]",
            r"[path=/tmp/report\] status=ready ]",
            r"(file=./report\) status=ready )",
            r"[path=C:logs\[archive] status=ready ]",
            r"[path=\\server\[share] status=ready ]",
            r"[pattern=logs\] status=ready ]",
            r"[path=C:\logs\[archive] status=ready ]",
            "[status=active url=/api?mode=full ]",
            '[pattern="]" status=active ]',
            '(pattern="[" status=active )',
            "[pattern=']' status=active ]",
            '[pattern="a\\"]" status=active ]',
            "[status=active (region=west owner=O'Brien) ]",
            "(status=active [region=west owner=O'Brien] )",
            "[status=active (region=west owner=O'Brien's) ]",
            "[status=active (region=west owner='O'Brien') ]",
            "[status=active (region=west height=6'2\") ]",
            "[status=active (region=west owner=R'Kelly) ]",
            '[pattern=r"]" status=active ]',
            "(pattern=rb'[' status=active )",
            '(pattern=prefix"[" status=active )',
            "(pattern=prefix'[' status=active )",
            "[path=/home/O'Connor/report[Q1's].txt status=active ]",
            "[status=active (path=/home/O'Connor/report[Q1's]) ]",
            "(path=/home/O'Connor/report(Q1's).txt status=active )",
            "[pattern=r'abc[' status=active ]",
            "[status=active (pattern=prefix'(') ]",
            '[status=active (pattern=prefix"abc(") ]',
            '(status=active [pattern=prefix"abc["] )',
            "[status=active (pattern=prefix'abc(') ]",
            '[status=active (dimensions=6"x(8") ) ]',
            '[status=active dimensions=6"×(8")×2ft ]',
            '[status=active (dimensions=6"x2ft(8") ) ]',
            '[status=active (size=1/2"W×(3/4"H)) ]',
            '[status=active (pattern=6"abc(8") ]',
            '[status=active (pattern=v2"abc(3") ]',
            '(status=active [pattern=v2"abc[3"] )',
            '[status=active (pattern=v2"x(3") ]',
            '[status=active (pattern=v2.0"x(3") ]',
            '(status=active [pattern=v2.0.1"x[3"] )',
            '[status=active (pattern=v2-1"x(3") ]',
            '[status=active (dimensions=2.5"x(3.5")) ]',
            '[status=active (size=1-1/2"x(3")) ]',
            '[status=active (dimensions=6.5"×(8")) ]',
            '[status=active dimensions=6"x(8") ]',
            "[status=active (height=6'2\"x(8'1\")) ]",
            '(pattern=v2"abc[" status=active )',
            "[path=O'Connor\"[\"/report[Q1's].txt status=active ]",
            '[status=active message="disk full" ]',
            '(status=active message="disk is full" )',
            '[status=active (message="disk full") ]',
            '[message="disk full", region=west ]',
            "[status=active message='disk full' ]",
            "[status=active message='can't open file' ]",
            '[status=active message="a ] b" region=west ]',
            '[status=active message="say \\"hi there\\" now" ]',
            '[status=active pattern=r"a [" ]',
            "[status=active pattern=rb'a (' ]",
            '[status=active path="C:\\my docs\\" region=west ]',
            '[a="x y",b="z w" ]',
            'message="disk full"',
            "message='disk is full',",
            '[status=active message=" disk full " ]',
            "[owner=R'Kelly pattern=']' ]",
            '[status=active message="key=value missing" ]',
            '(status=active message="a=1 b=2" )',
            '[query="a=b c" region=west ]',
            '[message="a=b" status=active ]',
            "[status=active message='x==y failed' ]",
            '[status=active pattern=r"a=b c" ]',
            "[status=active message='can't set a=b' ]",
            'message="key=value missing"',
            '[status=active message="=] a" ]',
            '[owner="disk pattern="]" ]',
            '(owner="disk pattern=")" )',
            '[message="set a=",b="c d" ]',
        ]:
            kept = set()
            words = group.split()
            kc._add_kompress_must_keep_words(kept, words, 0)
            assert kept == set(range(len(words))), group

    def test_field_closers_stop_at_the_matching_delimiter(self, monkeypatch):
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        for field, closer in [("[status=active]/worker", "];"), ("(status=active)/worker", ")")]:
            kept = set()
            kc._add_kompress_must_keep_words(kept, [field, closer], 0)
            assert kept == {0}

        for token in ("))", "])", ");text", ";"):
            kept = set()
            kc._add_kompress_must_keep_words(kept, ["[status=active", "(region=west", token], 0)
            assert kept == {0, 1}, token

        kept = set()
        kc._add_kompress_must_keep_words(kept, ["[status=items[0]", "];"], 0)
        assert kept == {0, 1}

    def test_quoted_values_end_at_the_matching_quote(self, monkeypatch):
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        for text, expected in [
            ('a=="b=c d"', ""),
            ('[a=="b=c" ]', ""),
            ('message="disk full', 'message="disk'),
            ('[status=active size=6" free ]', '[status=active size=6"'),
            (
                '[status=active owner="disk region="west" ]',
                '[status=active owner="disk region="west" ]',
            ),
            ('message="disk full" now', 'message="disk full"'),
            ("owner=O'Brien met O'Connor", "owner=O'Brien"),
        ]:
            kept = set()
            words = text.split()
            kc._add_kompress_must_keep_words(kept, words, 0)
            assert " ".join(words[i] for i in sorted(kept)) == expected

        # The quote closes on another line, so only the first word is a field.
        kept = set()
        kc._add_kompress_must_keep_words(kept, ['[message="disk', 'full"', "]"], 0, [0, 1, 1])
        assert kept == {0}

    def test_field_closers_stay_on_their_source_line(self, monkeypatch):
        _install_fake_kompress(monkeypatch)
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_batch_single_content", lambda *a, **k: False)
        monkeypatch.setattr(compressor, "_should_use_sequential_fallback", lambda: False)
        text = "alpha beta gamma [status=active reason=timeout ] (job=done ) [key=value\n] tail"
        expected = "alpha [status=active reason=timeout ] (job=done ) [key=value"
        assert compressor.compress(text).compressed == expected
        assert compressor.compress_batch([text], batch_size=8)[0].compressed == expected

    def test_compress_keeps_must_keep_word_when_model_drops_it(self, monkeypatch):
        _install_fake_kompress(monkeypatch)
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)

        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_batch_single_content", lambda *a, **k: False)

        result = compressor.compress(
            "alpha beta gamma delta epsilon zeta eta theta iota kappa 0x7fff2038 omega"
        )

        assert result.compressed.split() == ["alpha", "0x7fff2038"]

    def test_compress_can_disable_must_keep_override(self, monkeypatch):
        _install_fake_kompress(monkeypatch)
        monkeypatch.setenv(_KOMPRESS_MUST_KEEP_ENV, "0")

        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_batch_single_content", lambda *a, **k: False)

        result = compressor.compress(
            "alpha beta gamma delta epsilon zeta eta theta iota kappa 0x7fff2038 omega"
        )

        assert result.compressed.split() == ["alpha"]

    def test_compress_batch_keeps_must_keep_word_when_score_is_low(self, monkeypatch):
        _install_fake_kompress(monkeypatch)
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)

        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_use_sequential_fallback", lambda: False)

        [result] = compressor.compress_batch(
            ["alpha beta gamma delta epsilon zeta eta theta iota kappa 0x7fff2038 omega"],
            batch_size=8,
        )

        assert result.compressed.split() == ["alpha", "0x7fff2038"]


class _TruncatingTok:
    """Tokenizer that models ``truncation=True, max_length=512``.

    Every word costs ``tokens_per_word`` tokens, which is how a chunk of
    token-heavy words (logs, IDs, paths, numbers) runs past the token limit
    before its word budget is used up. Words past the limit get no
    ``word_id`` at all, exactly as the real tokenizer reports them. The cut
    can also land inside a word: that word keeps the tokens that fit and
    the rest of it never reaches the tokenizer.
    """

    def __init__(self, tokens_per_word: int = 1, max_length: int = 512):
        self.tokens_per_word = tokens_per_word
        self.max_length = max_length

    def __call__(self, chunk_words, **kw):
        batch_words = (
            chunk_words if (chunk_words and isinstance(chunk_words[0], list)) else [chunk_words]
        )
        word_ids = []
        for words in batch_words:
            ids: list[int] = []
            used = 0
            for idx in range(len(words)):
                room = self.max_length - used
                if room <= 0:
                    break
                take = min(self.tokens_per_word, room)
                ids.extend([idx] * take)
                used += take
            word_ids.append(ids)
        return _Enc(
            input_ids=[[0] * len(ids) for ids in word_ids],
            attention_mask=[[1] * len(ids) for ids in word_ids],
            _word_ids=word_ids,
        )


class TestTruncatedWordsCompression:
    """Words past the tokenizer's 512-token cut are never dropped unseen (#4309).

    Chunks are cut by words (``chunk_words``) but tokenized with
    ``truncation=True, max_length=512``. A chunk of token-heavy words hits
    the token limit well before its word budget, so the tail of the chunk had
    no score and was dropped silently from the default proxy path
    (``target_ratio=None``). The sequential path now scores that tail as the
    next window and the model's decision on it stands; the batch path builds
    its chunks before tokenizing, so it keeps the tail verbatim instead.
    """

    # One chunk is `chunk_words` words long, so 350 words is exactly one.
    CHUNK_WORDS = 350

    def _words(self, count: int) -> list[str]:
        return [f"word{i}" for i in range(count)]

    def _install(self, monkeypatch, tokens_per_word):
        monkeypatch.setattr(
            kc,
            "_load_kompress",
            lambda *a, **k: (_Model(), _TruncatingTok(tokens_per_word), "onnx"),
        )
        monkeypatch.setattr(kc, "_model_device_type", lambda *a, **k: "cpu")
        monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)

    def _compress(self, monkeypatch, tokens_per_word):
        self._install(monkeypatch, tokens_per_word)
        words = self._words(self.CHUNK_WORDS)
        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_batch_single_content", lambda *a, **k: False)
        kept = compressor.compress(" ".join(words)).compressed.split()
        return kept, words

    def test_words_past_the_truncation_point_are_scored(self, monkeypatch):
        # Two tokens per word: the 350-word chunk needs 700 tokens, so the
        # tokenizer cuts it at 512. Words 0-254 are scored in the first
        # window; word 255 (the cut may have split it) and the 94 the
        # tokenizer never saw start the next window. The fake model keeps the
        # first word of each window, so the second window's decision decides
        # their fate, not a blanket keep.
        kept, words = self._compress(monkeypatch, tokens_per_word=2)
        assert kept == [words[0], words[255]]

    def test_the_word_the_cut_landed_in_is_scored_whole(self, monkeypatch):
        # Three tokens per word: the cut at 512 falls inside word 170, whose
        # last token never reached the tokenizer. The model only saw part of
        # that word, so it is not judged there: it opens the next window and
        # is scored whole. That window is cut inside word 340 the same way,
        # and the last ten words fit in a third.
        kept, words = self._compress(monkeypatch, tokens_per_word=3)
        assert kept == [words[0], words[170], words[340]]

    def test_fully_covered_chunk_is_unchanged(self, monkeypatch):
        # One token per word: the chunk fits in 512 tokens, so nothing was
        # truncated and the model's own choice stands. It kept the first word
        # and dropped the rest.
        kept, words = self._compress(monkeypatch, tokens_per_word=1)
        assert kept == [words[0]]

    def test_batch_path_keeps_truncated_words_too(self, monkeypatch):
        self._install(monkeypatch, 2)
        words = self._words(self.CHUNK_WORDS)
        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_use_sequential_fallback", lambda: False)

        [result] = compressor.compress_batch([" ".join(words)], batch_size=8)

        assert result.compressed.split() == [words[0]] + words[255:]

    def test_a_forced_ratio_still_gets_its_budget(self, monkeypatch):
        # A forced ratio selects scored words within each token window.
        self._install(monkeypatch, 2)
        words = self._words(self.CHUNK_WORDS)
        compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
        monkeypatch.setattr(compressor, "_should_batch_single_content", lambda *a, **k: False)

        kept = compressor.compress(" ".join(words), target_ratio=0.5).compressed.split()

        # Main now scores the formerly unseen tail in another window.
        # Windows score 255 and 95 complete words, each applying the
        # requested ratio independently with rounding down (127 + 47).
        assert kept == words[:127] + words[255:302]


def test_all_protected_text_skips_model_in_single_and_batch(monkeypatch):
    import pytest

    monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
    monkeypatch.setattr(kc, "_load_kompress", lambda *a, **k: pytest.fail("unneeded inference"))
    compressor = KompressCompressor(KompressConfig(enable_ccr=True, min_input_words=10))
    monkeypatch.setattr(kc, "_kompress_cache", {})
    text = "\n".join(f"ERROR {i} /tmp/data.json" for i in range(10))
    for result in (compressor.compress(text), *compressor.compress_batch([text, text])):
        assert result.compressed == text
        assert result.tokens_saved == 0


def test_protected_shortcut_preserves_mixed_batch_and_override(monkeypatch):
    _install_fake_kompress(monkeypatch)
    monkeypatch.delenv(_KOMPRESS_MUST_KEEP_ENV, raising=False)
    compressor = KompressCompressor(KompressConfig(enable_ccr=False, min_input_words=10))
    monkeypatch.setattr(compressor, "_should_use_sequential_fallback", lambda: False)
    text = " ".join(str(i) for i in range(12))
    ordinary = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
    results = compressor.compress_batch([text, ordinary])
    assert [r.compressed for r in results] == [text, "alpha"]
    assert compressor.compress(text.replace(" ", "  ")).compressed == text
    monkeypatch.setenv(_KOMPRESS_MUST_KEEP_ENV, "0")
    assert compressor.compress(text).compressed == "0"
