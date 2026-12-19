"""Cross-turn dedup: cache-safety (prefix-monotonicity) + accuracy (info-preserving)."""

import re

from headroom.transforms.cross_turn_dedup import (
    DedupBlock,
    _num_and_key,
    dedup_blocks,
    is_prefix_monotonic,
)

# Compact fold pointer: ``[↑<N>L same as msg <ref>[ <±delta>L]: '<anchor>']`` —
# span length + referenced msg + optional line-number offset + a truncated
# first-line anchor (no explicit line range; recovery locates the span by anchor).
_FOLD_RE = re.compile(r"\[↑(\d+)L same as msg (\d+)(?: ([+-]\d+)L)?: '([^']*)'\]")


def _blk(text, turn, protected=False):
    return DedupBlock(text=text, turn=turn, protected=protected)


def _code(prefix, n):
    # A realistic, non-trivial multi-line source span.
    return "\n".join(
        f"{prefix}    result_{i} = compute_overdraft(business_id={i}, amount={i * 100})"
        for i in range(n)
    )


def _reconstruct(orig_blocks, out_blocks):
    """Replace each fold pointer with the referenced msg's original lines and assert
    it reproduces the original block — proves references are faithful & in-context.

    The compact pointer names the ref msg + span length + a first-line anchor (not
    an explicit line range), so recovery locates the span by its anchor in the
    referenced message and takes ``<N>`` lines. (All test spans are unnumbered, so
    delta is always absent; a non-zero delta would renumber on the way out.)"""
    by_turn = {b.turn: b.text.split("\n") for b in orig_blocks}

    def _content(line):
        return _num_and_key(line)[2].strip()

    for orig, out in zip(orig_blocks, out_blocks):
        if orig.protected:
            assert out.text == orig.text
            continue
        rebuilt = []
        for line in out.text.split("\n"):
            m = _FOLD_RE.search(line)
            if m and line.lstrip().startswith("[↑"):
                assert m.group(3) is None, "unexpected delta for an unnumbered span"
                n, ref, anchor = int(m.group(1)), int(m.group(2)), m.group(4)
                assert ref < orig.turn, "reference must point to an EARLIER msg"
                core = anchor[:-3] if anchor.endswith("...") else anchor
                ref_lines = by_turn[ref]
                idx = next(i for i, rl in enumerate(ref_lines) if _content(rl).startswith(core))
                rebuilt.extend(ref_lines[idx : idx + n])
            else:
                rebuilt.append(line)
        assert "\n".join(rebuilt) == orig.text, f"turn {orig.turn} not faithfully reconstructable"


def test_verbatim_reread_is_folded_keep_earliest():
    span = _code("", 8)
    blocks = [_blk(f"cat merge.py\n{span}\ntail", 1), _blk(f"sed run\n{span}\nmore", 5)]
    out, stats = dedup_blocks(blocks)
    assert out[0].text == blocks[0].text  # earliest untouched
    assert "[↑" in out[1].text  # later occurrence folded
    assert stats["spans_folded"] == 1
    _reconstruct(blocks, out)


def test_cache_safety_prefix_monotonic():
    span = _code("x", 10)
    blocks = [
        _blk("intro line one\nintro line two\n" + span, 1),
        _blk("unrelated diff output\n@@ -1 +1 @@\n-a\n+b", 2),
        _blk("here again:\n" + span, 3),
        _blk("and once more\n" + span + "\ntrailer", 4),
    ]
    assert is_prefix_monotonic(blocks) is True


def test_fold_resolves_to_the_first_visible_occurrence_of_its_anchor():
    for earlier, later in [
        ("Integration results", "Integration results"),
        ("Compilation phase alpha", "Compilation phase bravo"),
        ("    module utils (old)", "module utils"),
        ("Building tests now", "Building tests..."),
    ]:
        first = earlier + "\n" + _code("old", 3)
        second = later + "\n" + _code("new", 3)
        blocks = [_blk(first + "\n" + second, 1, protected=True), _blk(second, 2)]
        out, stats = dedup_blocks(blocks)

        _reconstruct(blocks, out)
        # Keep the ambiguous line, but still fold the uniquely anchored tail.
        assert stats["spans_folded"] == 1
        assert out[1].text.startswith(later + "\n[↑3L")
        assert is_prefix_monotonic(blocks)


def test_renumbered_fold_does_not_point_at_an_earlier_section():
    first = "10:Build result\n11:compile failed for target A\n12:exit code 1"
    second = "40:Build result\n41:compile passed for target B\n42:exit code 0"
    later = "45:Build result\n46:compile passed for target B\n47:exit code 0"
    blocks = [_blk(first + "\n" + second, 1), _blk(later, 2)]
    out, _ = dedup_blocks(blocks)
    _reconstruct_numbered(blocks, out)


def test_below_min_lines_not_folded():
    span = _code("", 2)  # below min_lines (3)
    blocks = [_blk(span, 1), _blk(span, 2)]
    out, stats = dedup_blocks(blocks)
    assert stats["spans_folded"] == 0
    assert out[1].text == blocks[1].text


def test_trivial_repeated_lines_not_folded():
    junk = "\n".join(["}"] * 20)  # trivial lines only
    blocks = [_blk(junk, 1), _blk(junk, 2)]
    out, stats = dedup_blocks(blocks)
    assert stats["spans_folded"] == 0


def test_deterministic():
    span = _code("z", 9)
    blocks = [_blk(span, 1), _blk("mid\n" + span, 2), _blk(span, 3)]
    a, _ = dedup_blocks(blocks)
    b, _ = dedup_blocks(blocks)
    assert [x.text for x in a] == [x.text for x in b]


def test_protected_block_not_rewritten_but_is_reference_target():
    span = _code("", 8)
    blocks = [
        _blk(span, 1, protected=True),  # cache_control block — never rewritten
        _blk("later:\n" + span, 2),  # should still fold against the protected one
    ]
    out, stats = dedup_blocks(blocks)
    assert out[0].text == blocks[0].text
    assert "[↑" in out[1].text
    _reconstruct(blocks, out)


def test_info_preserving_reconstruction_multiref():
    s1 = _code("a", 7)
    s2 = _code("b", 8)
    blocks = [
        _blk("h1\n" + s1, 1),
        _blk("h2\n" + s2, 2),
        _blk("mix\n" + s1 + "\n---\n" + s2, 3),  # two folds in one block
    ]
    out, stats = dedup_blocks(blocks)
    assert stats["spans_folded"] == 2
    _reconstruct(blocks, out)


# --------------------------------------------------------------------------
# Numbered (renumber-fold) path: a leading line-number lets the same content
# fold across a uniform shift, with the offset carried in the pointer so the
# original bytes recover as ``str(int(number) + delta)``. That recovery is
# byte-exact ONLY for UNPADDED numbers: a leading-zero prefix (a timestamped
# log row, ``08:00:01``) loses its pad on renumber (``int("08") + 1`` -> ``"9"``,
# not ``"09"``), so it must not fold under a delta. The helper below renumbers
# exactly as the module documents, so the round-trip assertion is faithful.
# --------------------------------------------------------------------------
def _reconstruct_numbered(orig_blocks, out_blocks):
    """Like ``_reconstruct`` but honours a non-zero delta: recover each folded
    span from the referenced msg, renumbering leading line numbers by the stated
    offset (``str(int(number) + delta) + key``), then assert byte-exact bytes."""
    by_turn = {b.turn: b.text.split("\n") for b in orig_blocks}

    def _content(line):
        return _num_and_key(line)[2].strip()

    for orig, out in zip(orig_blocks, out_blocks):
        if orig.protected:
            assert out.text == orig.text
            continue
        rebuilt = []
        for line in out.text.split("\n"):
            m = _FOLD_RE.search(line)
            if m and line.lstrip().startswith("[↑"):
                n, ref = int(m.group(1)), int(m.group(2))
                delta = int(m.group(3)) if m.group(3) else 0
                anchor = m.group(4)
                assert ref < orig.turn, "reference must point to an EARLIER msg"
                core = anchor[:-3] if anchor.endswith("...") else anchor
                ref_lines = by_turn[ref]
                idx = next(i for i, rl in enumerate(ref_lines) if _content(rl).startswith(core))
                for rl in ref_lines[idx : idx + n]:
                    num, key, _c = _num_and_key(rl)  # key keeps the separator
                    rebuilt.append(f"{num + delta}{key}" if (num is not None and delta) else rl)
            else:
                rebuilt.append(line)
        assert "\n".join(rebuilt) == orig.text, f"turn {orig.turn} not faithfully reconstructable"


def _log(prefixes):
    # Timestamped probe rows: identical content, distinct LEADING-ZERO hour.
    return "\n".join(f"{p}:00:01 probe ok latency=12ms region=us-east-1" for p in prefixes)


def test_zero_padded_prefix_not_folded_lossily():
    # A leading-zero numeric prefix shifted by a uniform +1 looks like a renumber
    # (keys match, delta is uniform), but recovery via int(number)+delta drops the
    # pad, so the fold would NOT round-trip. It must be left verbatim instead.
    blocks = [
        _blk("probe window A\n" + _log(["06", "07", "08"]) + "\ndone A", 1),
        _blk("probe window B\n" + _log(["07", "08", "09"]) + "\ndone B", 5),
    ]
    out, stats = dedup_blocks(blocks)
    assert stats["spans_folded"] == 0
    assert out[1].text == blocks[1].text and "[↑" not in out[1].text
    _reconstruct_numbered(blocks, out)  # trivially exact: nothing folded


def test_unpadded_renumber_still_folds_and_recovers_exactly():
    # The intended feature: an UNPADDED grep -n / sed -n read re-displayed after an
    # edit shifted every line number by a constant still folds, and the pointer's
    # delta recovers the exact numbered bytes. The fix must not regress this.
    span = [
        "    result_0 = compute_overdraft(business_id=0, amount=0)",
        "    result_1 = compute_overdraft(business_id=1, amount=100)",
        "    result_2 = compute_overdraft(business_id=2, amount=200)",
    ]
    b1 = "read A\n" + "\n".join(f"{10 + i}:{s}" for i, s in enumerate(span)) + "\nend A"
    b2 = "read B\n" + "\n".join(f"{15 + i}:{s}" for i, s in enumerate(span)) + "\nend B"
    blocks = [_blk(b1, 1), _blk(b2, 3)]
    out, stats = dedup_blocks(blocks)
    assert stats["spans_folded"] == 1
    assert "+5L" in out[1].text  # uniform +5 shift carried in the pointer
    _reconstruct_numbered(blocks, out)


def test_padded_content_exact_redisplay_still_folds():
    # Surgical-scope guard: the fix only blocks the LOSSY renumbered fold. The same
    # zero-padded rows re-displayed VERBATIM (delta 0) are still a byte-identical
    # fold and must continue to compress.
    log = _log(["06", "07", "08"])
    blocks = [
        _blk("probe window A\n" + log + "\ndone A", 1),
        _blk("re-check\n" + log + "\ntail", 4),
    ]
    out, stats = dedup_blocks(blocks)
    assert stats["spans_folded"] == 1
    m = _FOLD_RE.search(out[1].text)
    assert m is not None and m.group(3) is None  # folded, delta-free (byte-identical)
    _reconstruct_numbered(blocks, out)


# --------------------------------------------------------------------------
# Integration: full router.apply() path (content-block tool_result format)
# --------------------------------------------------------------------------
def _mk_tok():
    from headroom.providers import OpenAIProvider
    from headroom.tokenizer import Tokenizer

    return Tokenizer(OpenAIProvider().get_token_counter("gpt-4o"), "gpt-4o")


def _toolmsg(text, tid):
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tid, "content": text}],
    }


def _apply_fresh(messages):
    # Fresh router per call: tests the pure-function (prefix-monotonic) property,
    # not cross-call cache state.
    import copy

    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    r = ContentRouter(ContentRouterConfig(lossless=True, enable_cross_turn_dedup=True))
    return r.apply(copy.deepcopy(messages), _mk_tok()).messages


def test_apply_dedups_reread_and_keeps_prefix_stable():
    span = "\n".join(
        f"    result_{i} = compute_overdraft(business_id={i}, amount={i * 100})" for i in range(12)
    )
    m1 = [
        {"role": "user", "content": "fix the overdraft bug"},
        {"role": "assistant", "content": "cat merge.py"},
        _toolmsg(f"$ cat merge.py\n{span}\n# end", "t1"),
    ]
    m2 = m1 + [
        {"role": "assistant", "content": "sed -n range"},
        _toolmsg(f"$ sed -n 1,20p merge.py\n{span}\n# more", "t2"),
    ]
    out1 = _apply_fresh(m1)
    out2 = _apply_fresh(m2)

    # Dedup fired on the later re-read (turn t2), earliest (t1) untouched.
    later = out2[-1]["content"][0]["content"]
    earlier = out2[2]["content"][0]["content"]
    assert "[↑" in later
    assert "[↑" not in earlier and span in earlier

    # CACHE-SAFETY at the router level: appending turn t2 did NOT change any
    # earlier message's emitted bytes → the prompt-cache prefix is stable.
    def _tool_texts(msgs):
        return [
            b["content"]
            for m in msgs
            if isinstance(m.get("content"), list)
            for b in m["content"]
            if isinstance(b, dict) and b.get("type") == "tool_result"
        ]

    assert _tool_texts(out2)[:1] == _tool_texts(out1)  # t1 block byte-identical


def test_anchor_is_scoped_to_message_across_tool_results():
    failed = "Integration results\nFAILED test_save_customer_record\nFAILED test_close_order"
    passed = failed.replace("FAILED", "PASSED")
    both = _toolmsg(failed, "left")
    both["content"].extend(_toolmsg(passed, "right")["content"])
    messages = [
        {"role": "user", "content": "compare both runs"},
        both,
        {"role": "assistant", "content": "show one run"},
        _toolmsg(passed, "again"),
    ]

    out = _apply_fresh(messages)
    assert out[-1]["content"][0]["content"] == passed


def test_apply_recovers_excerpt_from_emitted_multipart_message():
    failed = "Integration results\nFAILED test_save_customer_record\nFAILED test_close_order"
    passed = failed.replace("FAILED", "PASSED")
    summary = "Coverage increased to 97%\nBuild accepted for staging"
    excerpt = "PASSED test_close_order\n" + summary
    for heading in ["PASSED test_close_order", "Unrelated results"]:
        old = heading + "\nCoverage still at 5%\nBuild failed for staging"
        parts = [{"type": "text", "text": "old report"}, {"type": "text", "text": old}]
        both = _toolmsg(parts, "left")
        both["content"].extend(_toolmsg(passed + "\n" + summary, "right")["content"])
        messages = [
            _toolmsg(failed + "\n" + passed, "runs"),
            both,
            _toolmsg(excerpt, "latest"),
        ]
        out = _apply_fresh(messages)
        left, right = out[1]["content"]
        assert left["content"] == parts
        # Look up the pointer in the actual emitted text, in display order.
        visible = [part["text"] for part in left["content"]] + [right["content"]]
        ref = _blk("\n".join(visible), 1, protected=True)
        later = out[2]["content"][0]["content"]
        _reconstruct([ref, _blk(excerpt, 2)], [ref, _blk(later, 2)])
        if heading == "Unrelated results":
            assert "[↑3L same as msg 1" in later


def test_preserved_text_is_never_a_fold_target():
    old = "PASSED test_close_order\nCoverage still at 5%\nBuild failed for staging"
    text = {"type": "text", "text": old}
    multipart = _toolmsg([text, {"type": "text", "text": "details"}], "left")["content"][0]
    for preceding in [multipart, text]:
        new = old.replace("still at 5%", "now at 97%").replace("failed", "passed")
        both = _toolmsg([{"type": "text", "text": new}], "right")
        both["content"].insert(0, preceding)
        out = _apply_fresh([both, _toolmsg(new + "\n" + old, "again")])
        assert out[0] == both
        assert out[1]["content"][0]["content"] == new + "\n" + old


def test_apply_no_dedup_when_flag_off():
    span = "\n".join(f"    v_{i} = f({i})" for i in range(12))
    import copy

    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    msgs = [
        _toolmsg(f"a\n{span}", "t1"),
        _toolmsg(f"b\n{span}", "t2"),
    ]
    r = ContentRouter(ContentRouterConfig(lossless=True, enable_cross_turn_dedup=False))
    out = r.apply(copy.deepcopy(msgs), _mk_tok()).messages
    joined = "".join(b["content"] for m in out for b in m["content"] if isinstance(b, dict))
    assert "[↑" not in joined


def test_apply_dedup_runs_in_ccr_mode_too():
    # Dedup is no longer gated to lossless mode: with lossless=False (CCR) and
    # the flag on, an exact re-read still folds to an in-context pointer.
    span = "\n".join(f"    total_{i} = reconcile(entry_id={i}, ledger=book_{i})" for i in range(12))
    import copy

    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    msgs = [
        _toolmsg(f"$ cat ledger.py\n{span}\n# eof", "t1"),
        {"role": "assistant", "content": "re-check"},
        _toolmsg(f"$ cat ledger.py\n{span}\n# eof", "t2"),  # exact re-run
    ]
    r = ContentRouter(ContentRouterConfig(lossless=False, enable_cross_turn_dedup=True))
    out = r.apply(copy.deepcopy(msgs), _mk_tok()).messages
    joined = "".join(
        b["content"]
        for m in out
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if isinstance(b, dict)
    )
    assert "[↑" in joined  # dedup fired despite lossless=False


# --------------------------------------------------------------------------
# No dangling reference: dedup folds only against content present in the array
# it processes (it runs last, over the final sent messages). If compaction
# already removed the original, there is nothing earlier to reference → verbatim.
# --------------------------------------------------------------------------
def test_no_fold_when_original_absent_fallback():
    span = _code("", 8)
    # Only the LATER read survives; its original was compacted out of the array.
    blocks = [_blk("unrelated log\n" + _code("z", 8), 1), _blk(f"sed\n{span}\nmore", 5)]
    out, stats = dedup_blocks(blocks)
    assert stats["spans_folded"] == 0
    assert out[1].text == blocks[1].text and "[↑" not in out[1].text


# --------------------------------------------------------------------------
# Shape-agnostic CODE-READ coverage: a file read gets deduped wherever it lands
# — role:tool, role:function, or a text-harness role:user string — keyed off the
# read OUTCOME, never ordinary user prose.
# --------------------------------------------------------------------------
def _dedup_only(messages):
    """Run ONLY the cross-turn dedup pass (no per-block compression) on a raw
    message array, isolating extraction + fold across message shapes."""
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    r = ContentRouter(ContentRouterConfig(lossless=True, enable_cross_turn_dedup=True))
    return r._cross_turn_dedup_messages(messages, 0, [], None)


def _readspan():
    return "\n".join(f"    result_{i} = compute_overdraft(business_id={i})" for i in range(10))


def test_dedup_folds_user_string_read_observation():
    # Text-harness shape: the read output arrives as a role:user STRING after an
    # assistant fenced `cat`. The later identical read folds; earliest stays intact.
    span = _readspan()
    asst = {"role": "assistant", "content": "```bash\ncat report.py\n```"}
    msgs = [
        asst,
        {"role": "user", "content": span},  # read #1 (reference target)
        asst,
        {"role": "user", "content": span},  # read #2 (duplicate) -> folds
    ]
    out = _dedup_only(msgs)
    assert "[↑" in out[3]["content"]
    assert out[1]["content"] == span


def test_dedup_never_rewrites_nested_cache_control_tool_result():
    # Anthropic list-form tool_result whose text sub-block carries the client's
    # cache_control marker: the block may already be cached under that key, so
    # it is a reference target only. Control: the same block unmarked folds.
    span = _readspan()

    def tr(tid, text, marked):
        sub = {"type": "text", "text": text}
        if marked:
            sub["cache_control"] = {"type": "ephemeral"}
        block = {"type": "tool_result", "tool_use_id": tid, "content": [sub]}
        return {"role": "user", "content": [block]}

    for marked in (False, True):
        msgs = [tr("t1", f"a\n{span}", False), tr("t2", f"b\n{span}", marked)]
        later = _dedup_only(msgs)[1]["content"][0]["content"][0]
        assert ("[↑" in later["text"]) is not marked
        if marked:
            assert later == msgs[1]["content"][0]["content"][0]


def test_dedup_does_not_fold_plain_user_prose():
    # A duplicated ORDINARY user message (no preceding read command) must stay
    # verbatim — user intent is never folded.
    prose = "\n".join(f"please also make sure case {i} is handled carefully" for i in range(10))
    msgs = [
        {"role": "user", "content": prose},
        {"role": "assistant", "content": "understood"},
        {"role": "user", "content": prose},  # duplicate prose -> must NOT fold
    ]
    out = _dedup_only(msgs)
    assert "[↑" not in out[2]["content"] and out[2]["content"] == prose


def test_dedup_folds_role_function_output():
    # Legacy OpenAI role:function tool output — same operation, different label.
    span = _readspan()
    msgs = [
        {"role": "function", "name": "read_file", "content": span},
        {"role": "assistant", "content": "let me re-check"},
        {"role": "function", "name": "read_file", "content": span},  # dup -> folds
    ]
    out = _dedup_only(msgs)
    assert "[↑" in out[2]["content"]


# --------------------------------------------------------------------------
# Recoverability gate (unresolvable-pointer paths). The fold rewrites a
# repeated span to a bare `[↑NL same as msg M]` pointer naming Headroom's
# internal message index. On the OpenAI chat-completions streaming path
# (wrap copilot) no CCR retrieval tool can be injected and the client never
# shows the model numbered messages, so the pointer is unresolvable: the
# model reads it as deleted content and retry-loops. `apply()` therefore
# accepts `cross_turn_dedup_recoverable=False` — the same recoverability
# posture as the lossy `lossy_unrecoverable_skipped` guard — and keeps the
# repeated bytes verbatim. Default True preserves every other path.
# --------------------------------------------------------------------------
def _apply_with_recoverable(messages, recoverable):
    import copy

    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    r = ContentRouter(ContentRouterConfig(lossless=True, enable_cross_turn_dedup=True))
    return r.apply(
        copy.deepcopy(messages), _mk_tok(), cross_turn_dedup_recoverable=recoverable
    ).messages


def test_apply_unrecoverable_path_keeps_verbatim_bytes():
    # The OpenAI chat streaming shape (role:tool strings): with dedup ENABLED
    # but the path flagged unrecoverable, the re-read must NOT fold — the
    # request keeps the verbatim bytes, no bare pointer.
    span = _readspan()
    msgs = [
        {"role": "tool", "tool_call_id": "c1", "content": f"$ cat f.py\n{span}"},
        {"role": "assistant", "content": "again"},
        {"role": "tool", "tool_call_id": "c2", "content": f"$ cat f.py\n{span}"},
    ]
    out = _apply_with_recoverable(msgs, recoverable=False)
    assert out[2]["content"] == f"$ cat f.py\n{span}"  # verbatim, no pointer
    assert "[↑" not in out[2]["content"]


def test_apply_unrecoverable_gate_also_covers_tool_result_blocks():
    # Anthropic tool_result block shape, same gate: nothing folds when the
    # caller reports the pointer is unresolvable on this path.
    span = _readspan()
    msgs = [_toolmsg(f"a\n{span}", "t1"), _toolmsg(f"b\n{span}", "t2")]
    out = _apply_with_recoverable(msgs, recoverable=False)
    joined = "".join(b["content"] for m in out for b in m["content"] if isinstance(b, dict))
    assert "[↑" not in joined
    assert out[-1]["content"][0]["content"] == f"b\n{span}"  # verbatim bytes kept


def test_apply_recoverable_default_and_true_still_fold():
    # The recoverable paths (Anthropic, buffered/non-streaming chat — anywhere
    # the reference resolves) keep folding: default kwarg-absent behavior is
    # unchanged, and an explicit True folds too.
    span = _readspan()
    msgs = [
        {"role": "tool", "tool_call_id": "c1", "content": f"$ cat f.py\n{span}"},
        {"role": "assistant", "content": "again"},
        {"role": "tool", "tool_call_id": "c2", "content": f"$ cat f.py\n{span}"},
    ]
    import copy

    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    default_out = (
        ContentRouter(ContentRouterConfig(lossless=True, enable_cross_turn_dedup=True))
        .apply(copy.deepcopy(msgs), _mk_tok())
        .messages
    )
    assert "[↑" in default_out[2]["content"]  # no kwarg -> still folds

    true_out = _apply_with_recoverable(msgs, recoverable=True)
    assert "[↑" in true_out[2]["content"]  # explicit recoverable -> folds


def _five_numbered(digits):
    return "\n".join("1" * digits + f":alpha line {i} of the file contents" for i in range(5))


def test_long_digit_run_does_not_disable_dedup():
    # int() raises ValueError on 4,301+ digits; that must not skip dedup.
    for digits in (10, 4300, 4301):
        t = _five_numbered(digits)
        out, stats = dedup_blocks([_blk(t, 1), _blk(t, 2)])
        assert stats["spans_folded"] == 1, digits
        assert out[1].text != t


def test_fold_never_longer_than_span():
    # A 40-char 3-line span would fold into a 43-char pointer: leave it alone.
    t = "a" * 21 + "\n" + "b" * 9 + "\n" + "c" * 8
    assert len(t) == 40
    out, stats = dedup_blocks([_blk(t, 1), _blk(t, 2)])
    assert stats["spans_folded"] == 0
    assert out[1].text == t
    # Byte boundary: the pointer's "↑" is 3 UTF-8 bytes. A 44-char span has a
    # 43-char pointer (shorter in characters) that is 45 bytes, so folding
    # would grow the output; it must stay. A 46-byte span folds.
    t44 = "a" * 25 + "\n" + "b" * 9 + "\n" + "c" * 8
    assert len(t44) == 44
    out, stats = dedup_blocks([_blk(t44, 1), _blk(t44, 2)])
    assert stats["spans_folded"] == 0
    assert out[1].text == t44
    t46 = "a" * 27 + "\n" + "b" * 9 + "\n" + "c" * 8
    out, stats = dedup_blocks([_blk(t46, 1), _blk(t46, 2)])
    assert stats["spans_folded"] == 1
    assert len(out[1].text.encode("utf-8")) < len(t46.encode("utf-8"))
    # A long span still folds.
    long_t = _code("", 5)
    out, stats = dedup_blocks([_blk(long_t, 1), _blk(long_t, 2)])
    assert stats["spans_folded"] == 1
    assert len(out[1].text) < len(long_t)


# --------------------------------------------------------------------------
# Shell file reads under HEADROOM_PROTECT_READS (#5064): same rule as the
# Responses path's read_protected_call_ids.
# --------------------------------------------------------------------------
def _bash_turn(tid, command, output):
    return [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": command}}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tid,
                    "content": [{"type": "text", "text": output}],
                }
            ],
        },
    ]


def _second_bash_output(command, output):
    msgs = _bash_turn("t1", command, output) + _bash_turn("t2", command, output)
    return _apply_fresh(msgs)[3]["content"][0]["content"][0]["text"]


_PY_SOURCE = "\n".join(
    f"def handler_{i}(request):\n    return compute_overdraft(request, business_id={i})\n"
    for i in range(8)
)


def test_protected_shell_read_is_not_folded(monkeypatch):
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    assert _second_bash_output("cat merge.py", _PY_SOURCE) == _PY_SOURCE


def test_shell_read_folds_without_read_protection(monkeypatch):
    monkeypatch.delenv("HEADROOM_PROTECT_READS", raising=False)
    assert "[↑" in _second_bash_output("cat merge.py", _PY_SOURCE)


def test_non_read_shell_output_folds_under_read_protection(monkeypatch):
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    assert "[↑" in _second_bash_output("pytest -q tests/test_merge.py", _PY_SOURCE)
